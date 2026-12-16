import math
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch.optim.swa_utils import SWALR, AveragedModel, update_bn

from src.config import DataConfig, ModelConfig, TrainConfig
from src.data.data_dataloader import build_dataloaders
from src.models.model_metrics import predict, select_threshold
from src.models.model_mlp import MLP
from src.models.model_plots import plot_training
from src.utils import get_device, make_run_dir, obj_to_dict, save_json, set_seed


class FocalLoss(nn.Module):
    def __init__(self, gamma: float, pos_weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("pos_weight", pos_weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none", pos_weight=self.pos_weight
        )
        p = torch.sigmoid(logits)
        pt = torch.where(targets == 1, p, 1 - p)
        return ((1 - pt).pow(self.gamma) * ce).mean()


def build_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(
            model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )
    if cfg.optimizer == "lars":
        return torch.optim.SGD(
            model.parameters(),
            lr=cfg.learning_rate,
            momentum=0.9,
            weight_decay=cfg.weight_decay,
            nesterov=True,
        )
    raise ValueError(f"unknown optimizer: {cfg.optimizer}")


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: TrainConfig):
    if cfg.lr_scheduler == "none":
        return None
    if cfg.lr_scheduler == "cosine":

        def lr_lambda(epoch: int) -> float:
            if cfg.warmup_epochs > 0 and epoch < cfg.warmup_epochs:
                return (epoch + 1) / cfg.warmup_epochs
            progress = (epoch - cfg.warmup_epochs) / max(cfg.num_epochs - cfg.warmup_epochs, 1)
            return 0.5 * (1 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    if cfg.lr_scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5
        )
    raise ValueError(f"unknown scheduler: {cfg.lr_scheduler}")


def compute_pos_weight(dataset) -> float:
    pos = int((dataset.y == 1).sum().item())
    neg = int((dataset.y == 0).sum().item())
    return neg / pos if pos else 1.0


def build_criterion(cfg: TrainConfig, pos_weight: float, device: torch.device) -> nn.Module:
    pw = torch.tensor([pos_weight], device=device)
    if cfg.loss == "bce_with_logits":
        return nn.BCEWithLogitsLoss(pos_weight=pw)
    if cfg.loss == "focal":
        return FocalLoss(cfg.focal_gamma, pos_weight=pw)
    raise ValueError(f"unknown loss: {cfg.loss}")


def smooth_targets(y: torch.Tensor, smoothing: float) -> torch.Tensor:
    if smoothing <= 0:
        return y
    return y * (1 - smoothing) + 0.5 * smoothing


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float,
    smoothing: float,
) -> tuple[float, float]:
    model.train()
    running = 0.0
    grad_norm = 0.0
    steps = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        y = smooth_targets(y, smoothing)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        grad_norm += torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item()
        optimizer.step()
        running += loss.item() * x.size(0)
        steps += 1
    return running / len(loader.dataset), grad_norm / max(steps, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module, loader, criterion: nn.Module, device: torch.device, smoothing: float
):
    model.eval()
    running = 0.0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        y = smooth_targets(y, smoothing)
        running += criterion(model(x), y).item() * x.size(0)
    loss = running / len(loader.dataset)
    y_true, y_prob = predict(model, loader, device)
    return loss, y_true, y_prob


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    history: dict,
    best_score: float,
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "history": history,
            "best_score": best_score,
        },
        path,
    )


def save_swa(swa_model, train_loader, device: torch.device, run_dir: Path) -> Path | None:
    if swa_model is None:
        return None
    update_bn(train_loader, swa_model, device)
    state = {
        k.replace("module.", "", 1): v
        for k, v in swa_model.state_dict().items()
        if k != "n_averaged"
    }
    path = run_dir / "swa.pt"
    torch.save(state, path)
    return path


def fit(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    data_cfg: DataConfig,
    experiment_name: str,
    resume: bool = False,
) -> dict:
    set_seed(train_cfg.seed)
    device = get_device()
    train_loader, val_loader, _ = build_dataloaders(
        data_cfg, weighted_train=(train_cfg.sampler == "weighted")
    )

    input_size = train_loader.dataset.x.shape[1]
    model = MLP(input_size, model_cfg).to(device)
    optimizer = build_optimizer(model, train_cfg)
    pos_weight = (
        compute_pos_weight(train_loader.dataset)
        if train_cfg.pos_weight == "auto"
        else float(train_cfg.pos_weight)
    )
    criterion = build_criterion(train_cfg, pos_weight, device)

    run_dir = make_run_dir(data_cfg.artifacts_dir, experiment_name)
    last_path = run_dir / "last.pt"
    best_path = run_dir / "best.pt"
    history: dict = {
        "train_loss": [],
        "val_loss": [],
        "val_score": [],
        "val_pr_auc": [],
        "grad_norm": [],
        "lr": [],
    }
    best_score = -1.0
    best_threshold = 0.5
    start_epoch = 0

    if resume and last_path.exists():
        ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        history = ckpt["history"]
        best_score = ckpt["best_score"]
        start_epoch = ckpt["epoch"] + 1

    scheduler = build_scheduler(optimizer, train_cfg)

    swa_model = None
    swa_scheduler = None
    if train_cfg.use_swa:
        swa_model = AveragedModel(model)
        swa_scheduler = SWALR(optimizer, swa_lr=train_cfg.swa_lr)

    mlflow.set_tracking_uri(f"sqlite:///{data_cfg.artifacts_dir / 'mlflow.db'}")
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_dir.name):
        mlflow.log_params(
            {
                **obj_to_dict(model_cfg),
                **obj_to_dict(train_cfg),
                "input_size": input_size,
                "pos_weight": pos_weight,
                "device": str(device),
            }
        )
        patience_counter = 0
        for epoch in range(start_epoch, train_cfg.num_epochs):
            train_loss, grad_norm = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                train_cfg.grad_clip,
                train_cfg.label_smoothing,
            )
            val_loss, y_true, y_prob = evaluate(
                model, val_loader, criterion, device, train_cfg.label_smoothing
            )
            threshold, val_score = select_threshold(
                y_true, y_prob, train_cfg.threshold_metric, train_cfg.beta, train_cfg.recall_target
            )
            val_pr_auc = float(average_precision_score(y_true, y_prob))
            lr = optimizer.param_groups[0]["lr"]
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_score"].append(val_score)
            history["val_pr_auc"].append(val_pr_auc)
            history["grad_norm"].append(grad_norm)
            history["lr"].append(lr)
            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_score": val_score,
                    "val_pr_auc": val_pr_auc,
                    "grad_norm": grad_norm,
                    "lr": lr,
                },
                step=epoch,
            )
            print(
                f"epoch {epoch + 1}/{train_cfg.num_epochs} "
                f"train {train_loss:.4f} val {val_loss:.4f} "
                f"score {val_score:.4f} pr_auc {val_pr_auc:.4f} lr {lr:.5f}"
            )
            save_checkpoint(last_path, model, optimizer, epoch, history, best_score)

            if val_score > best_score + 1e-4:
                best_score = val_score
                best_threshold = threshold
                patience_counter = 0
                torch.save(model.state_dict(), best_path)
            else:
                patience_counter += 1
                if patience_counter >= train_cfg.patience:
                    print("early stopping")
                    break

            if swa_model is not None and epoch >= train_cfg.swa_start_epoch:
                swa_model.update_parameters(model)
                swa_scheduler.step()

            if scheduler is not None:
                if train_cfg.lr_scheduler == "plateau":
                    scheduler.step(val_loss)
                else:
                    scheduler.step()

        swa_path = save_swa(swa_model, train_loader, device, run_dir)

        plot_path = run_dir / "training.png"
        plot_training(history, plot_path)
        save_json(run_dir / "history.json", history)
        save_json(
            run_dir / "best.json", {"best_score": best_score, "best_threshold": best_threshold}
        )
        mlflow.log_artifact(str(plot_path))
        mlflow.log_artifact(str(best_path))
        if swa_path is not None:
            mlflow.log_artifact(str(swa_path))

    return {
        "run_dir": run_dir,
        "history": history,
        "best_path": best_path,
        "swa_path": swa_path,
        "best_score": best_score,
        "best_threshold": best_threshold,
        "device": device,
    }
