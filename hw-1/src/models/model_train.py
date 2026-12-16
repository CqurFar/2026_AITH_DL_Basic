import os
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import torch
import torch.nn as nn

from src.config import DataConfig, ModelConfig, TrainConfig
from src.data.data_dataloader import build_dataloaders
from src.models.model_mlp import MLP
from src.models.model_plots import plot_losses
from src.utils import get_device, make_run_dir, obj_to_dict, save_json, set_seed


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


def compute_pos_weight(dataset) -> float:
    pos = int((dataset.y == 1).sum().item())
    neg = int((dataset.y == 0).sum().item())
    return neg / pos if pos else 1.0


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float,
    pos_weight: float,
) -> tuple[float, float]:
    model.train()
    running = 0.0
    grad_norm = 0.0
    steps = 0
    pw = torch.tensor(pos_weight, device=device)
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        weight = torch.where(y == 1, pw, torch.tensor(1.0, device=device))
        loss = (loss * weight).mean()
        loss.backward()
        grad_norm += torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item()
        optimizer.step()
        running += loss.item() * x.size(0)
        steps += 1
    return running / len(loader.dataset), grad_norm / max(steps, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    pos_weight: float,
) -> float:
    model.eval()
    running = 0.0
    pw = torch.tensor(pos_weight, device=device)
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        loss = criterion(model(x), y)
        weight = torch.where(y == 1, pw, torch.tensor(1.0, device=device))
        running += (loss * weight).mean().item() * x.size(0)
    return running / len(loader.dataset)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    history: dict,
    best_val: float,
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "history": history,
            "best_val_loss": best_val,
        },
        path,
    )


def fit(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    data_cfg: DataConfig,
    experiment_name: str,
    resume: bool = False,
) -> dict:
    set_seed(train_cfg.seed)
    device = get_device()
    train_loader, val_loader, _ = build_dataloaders(data_cfg)

    input_size = train_loader.dataset.x.shape[1]
    model = MLP(input_size, model_cfg).to(device)
    optimizer = build_optimizer(model, train_cfg)
    criterion = nn.BCELoss(reduction="none")
    pos_weight = (
        compute_pos_weight(train_loader.dataset)
        if train_cfg.pos_weight == "auto"
        else float(train_cfg.pos_weight)
    )

    run_dir = make_run_dir(data_cfg.artifacts_dir, experiment_name)
    last_path = run_dir / "last.pt"
    best_path = run_dir / "best.pt"
    history: dict = {"train_loss": [], "val_loss": [], "grad_norm": []}
    best_val = float("inf")
    start_epoch = 0

    if resume and last_path.exists():
        ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        history = ckpt["history"]
        best_val = ckpt["best_val_loss"]
        start_epoch = ckpt["epoch"] + 1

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
                model, train_loader, criterion, optimizer, device, train_cfg.grad_clip, pos_weight
            )
            val_loss = evaluate(model, val_loader, criterion, device, pos_weight)
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["grad_norm"].append(grad_norm)
            mlflow.log_metrics(
                {"train_loss": train_loss, "val_loss": val_loss, "grad_norm": grad_norm}, step=epoch
            )
            print(
                f"epoch {epoch + 1}/{train_cfg.num_epochs} "
                f"train {train_loss:.4f} val {val_loss:.4f} grad {grad_norm:.4f}"
            )
            save_checkpoint(last_path, model, optimizer, epoch, history, best_val)

            if val_loss < best_val - 1e-4:
                best_val = val_loss
                patience_counter = 0
                torch.save(model.state_dict(), best_path)
            else:
                patience_counter += 1
                if patience_counter >= train_cfg.patience:
                    print("early stopping")
                    break

        plot_path = run_dir / "losses.png"
        plot_losses(history, plot_path)
        save_json(run_dir / "history.json", history)
        mlflow.log_artifact(str(plot_path))
        mlflow.log_artifact(str(best_path))

    return {"run_dir": run_dir, "history": history, "best_path": best_path, "device": device}
