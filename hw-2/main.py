import hashlib
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torchvision
from pytorch_lightning.callbacks import (
    Callback,
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
    TQDMProgressBar,
)
from pytorch_lightning.loggers import TensorBoardLogger
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.data import DataLoader, TensorDataset
from torchmetrics import MetricCollection
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassAUROC,
    MulticlassF1Score,
)
from torchvision import datasets

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
LOGS_DIR = ARTIFACTS_DIR / "logs"
EXPERIMENTS_DIR = ARTIFACTS_DIR / "experiments"
FINAL_PATH = ROOT / "final.json"
FINAL_DATA_PATH = DATA_DIR / "final.json"
SEED = 42
BATCH_SIZE = 128
NUM_CLASSES = 10
MAX_EPOCHS = 30
NUM_WORKERS = 4
VAL_SIZE = 6000
LR = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
GRAD_CLIP = 1.0


def _save_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _ensure_dirs() -> None:
    for path in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, LOGS_DIR, EXPERIMENTS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def _raw_exists() -> bool:
    folder = RAW_DIR / "FashionMNIST" / "raw"
    return folder.exists() and any(folder.iterdir())


def download() -> None:
    _ensure_dirs()
    for train in (True, False):
        datasets.FashionMNIST(RAW_DIR, train=train, download=True)
    print(f"raw data saved to {RAW_DIR}")


def _load_raw_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    if not _raw_exists():
        raise FileNotFoundError(f"raw data not found in {RAW_DIR}; run: python main.py download")
    train_ds = datasets.FashionMNIST(RAW_DIR, train=True, download=False)
    test_ds = datasets.FashionMNIST(RAW_DIR, train=False, download=False)
    return (
        train_ds.data.numpy().astype(np.uint8),
        np.asarray(train_ds.targets, dtype=np.int64),
        test_ds.data.numpy().astype(np.uint8),
        np.asarray(test_ds.targets, dtype=np.int64),
        list(train_ds.classes),
    )


def _image_hashes(images: np.ndarray) -> list[str]:
    return [hashlib.sha1(image.tobytes()).hexdigest() for image in images]


def _audit_stats(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    classes: list[str],
) -> dict:
    h_train = _image_hashes(x_train)
    h_test = _image_hashes(x_test)
    train_set = set(h_train)
    test_set = set(h_test)
    train_split, val_split = train_test_split(
        np.arange(len(y_train)), test_size=VAL_SIZE, stratify=y_train, random_state=SEED
    )
    train_hashes = {h_train[i] for i in train_split}
    val_hashes = {h_train[i] for i in val_split}
    train_float = x_train.astype(np.float32) / 255.0
    test_float = x_test.astype(np.float32) / 255.0
    return {
        "train_shape": list(x_train.shape),
        "test_shape": list(x_test.shape),
        "classes": classes,
        "train_class_counts": np.bincount(y_train, minlength=NUM_CLASSES).tolist(),
        "test_class_counts": np.bincount(y_test, minlength=NUM_CLASSES).tolist(),
        "train_mean": float(train_float.mean()),
        "train_std": float(train_float.std()),
        "test_mean": float(test_float.mean()),
        "test_std": float(test_float.std()),
        "split": {
            "train": int(len(train_split)),
            "val": int(len(val_split)),
            "test": int(len(y_test)),
        },
        "split_class_counts": {
            "train": np.bincount(y_train[train_split], minlength=NUM_CLASSES).tolist(),
            "val": np.bincount(y_train[val_split], minlength=NUM_CLASSES).tolist(),
            "test": np.bincount(y_test, minlength=NUM_CLASSES).tolist(),
        },
        "checks": {
            "train_duplicates": len(h_train) - len(train_set),
            "test_duplicates": len(h_test) - len(test_set),
            "train_test_overlap": len(train_set & test_set),
            "train_val_overlap": len(train_hashes & val_hashes),
        },
    }


def eda() -> dict:
    _ensure_dirs()
    x_train, y_train, x_test, y_test, classes = _load_raw_arrays()
    stats = _audit_stats(x_train, y_train, x_test, y_test, classes)
    _save_json(EXPERIMENTS_DIR / "eda.json", stats)
    print(json.dumps(stats, indent=2))
    return stats


def _prepare_processed() -> dict:
    _ensure_dirs()
    x_train, y_train, x_test, y_test, classes = _load_raw_arrays()
    if x_train.shape != (60000, 28, 28) or x_test.shape != (10000, 28, 28):
        raise ValueError("unexpected FashionMNIST shapes")
    if y_train.min() < 0 or y_train.max() >= NUM_CLASSES or y_test.max() >= NUM_CLASSES:
        raise ValueError("unexpected labels")
    stats = _audit_stats(x_train, y_train, x_test, y_test, classes)
    if stats["checks"]["train_duplicates"] or stats["checks"]["test_duplicates"]:
        raise ValueError("duplicate images found")
    if stats["checks"]["train_test_overlap"] or stats["checks"]["train_val_overlap"]:
        raise ValueError("overlap between splits found")
    idx = np.arange(len(y_train))
    train_idx, val_idx = train_test_split(
        idx, test_size=VAL_SIZE, stratify=y_train, random_state=SEED
    )
    train_idx = np.sort(train_idx)
    val_idx = np.sort(val_idx)
    train_float = x_train[train_idx].astype(np.float32) / 255.0
    mean = float(train_float.mean())
    std = float(train_float.std())

    def normalize(images: np.ndarray) -> torch.Tensor:
        values = (images.astype(np.float32) / 255.0 - mean) / std
        return torch.from_numpy(values[:, None, :, :])

    splits = {
        "train": (x_train[train_idx], y_train[train_idx]),
        "val": (x_train[val_idx], y_train[val_idx]),
        "test": (x_test, y_test),
    }
    for split, (images, labels) in splits.items():
        payload = {"x": normalize(images), "y": torch.from_numpy(labels.astype(np.int64))}
        torch.save(payload, PROCESSED_DIR / f"{split}.pt")
    meta = {
        "dataset": "FashionMNIST",
        "source": "torchvision.datasets.FashionMNIST",
        "seed": SEED,
        "split": stats["split"],
        "classes": classes,
        "class_counts": {
            "train": stats["split_class_counts"]["train"],
            "val": stats["split_class_counts"]["val"],
            "test": stats["split_class_counts"]["test"],
        },
        "normalization": {
            "mean": [mean],
            "std": [std],
            "fitted_on": "train_split_54000",
        },
        "shape": [1, 28, 28],
        "dtype": "float32",
        "checks": stats["checks"],
    }
    _save_json(PROCESSED_DIR / "meta.json", meta)
    print(f"processed data saved to {PROCESSED_DIR}")
    return meta


def prepare() -> dict:
    _ensure_dirs()
    if not _raw_exists():
        download()
    meta = _prepare_processed()
    print(json.dumps(meta, indent=2))
    return meta


class FashionMNISTDataModule(pl.LightningDataModule):
    def __init__(
        self,
        raw_dir: Path = RAW_DIR,
        processed_dir: Path = PROCESSED_DIR,
        batch_size: int = BATCH_SIZE,
        num_workers: int = NUM_WORKERS,
        val_size: int = VAL_SIZE,
        seed: int = SEED,
    ):
        super().__init__()
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_size = val_size
        self.seed = seed
        self.train_dataset: TensorDataset | None = None
        self.val_dataset: TensorDataset | None = None
        self.test_dataset: TensorDataset | None = None

    def _processed_ready(self) -> bool:
        files = [self.processed_dir / f"{split}.pt" for split in ("train", "val", "test")]
        return all(path.exists() for path in files) and (self.processed_dir / "meta.json").exists()

    def prepare_data(self) -> None:
        if not _raw_exists():
            download()
        if not self._processed_ready():
            _prepare_processed()

    def _load(self, split: str) -> TensorDataset:
        path = self.processed_dir / f"{split}.pt"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run: python main.py prepare")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        return TensorDataset(payload["x"], payload["y"])

    def setup(self, stage: str | None = None) -> None:
        if stage in (None, "fit", "validate"):
            self.train_dataset = self._load("train")
            self.val_dataset = self._load("val")
        if stage in (None, "test"):
            self.test_dataset = self._load("test")

    def _make_loader(self, dataset: TensorDataset, shuffle: bool) -> DataLoader:
        kwargs = {
            "batch_size": self.batch_size,
            "shuffle": shuffle,
            "num_workers": self.num_workers,
            "pin_memory": torch.cuda.is_available(),
        }
        if self.num_workers > 0:
            kwargs.update(persistent_workers=True, prefetch_factor=2)
        return DataLoader(dataset, **kwargs)

    def train_dataloader(self) -> DataLoader:
        return self._make_loader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._make_loader(self.val_dataset, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self._make_loader(self.test_dataset, shuffle=False)


class FashionMNIST(pl.LightningModule):
    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        lr: float = LR,
        weight_decay: float = WEIGHT_DECAY,
        label_smoothing: float = LABEL_SMOOTHING,
        dropout: float = 0.2,
        max_epochs: int = MAX_EPOCHS,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, num_classes)
        )
        self.loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        metrics = MetricCollection(
            {
                "accuracy": MulticlassAccuracy(num_classes=num_classes),
                "f1": MulticlassF1Score(num_classes=num_classes, average="macro"),
                "roc_auc": MulticlassAUROC(num_classes=num_classes, average="macro"),
            }
        )
        self.val_metrics = metrics.clone(prefix="val_")
        self.test_metrics = metrics.clone(prefix="test_")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int):
        x, y = batch
        loss = self.loss_fn(self(x), y)
        self.log(
            "train_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=x.size(0),
        )
        self.log("train_loss_step", loss.detach(), on_step=True, on_epoch=False, logger=True)
        return loss

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)
        self.val_metrics.update(torch.softmax(logits, dim=1), y)
        self.log(
            "val_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=x.size(0),
        )

    def on_validation_epoch_end(self) -> None:
        self.log_dict(self.val_metrics.compute(), on_epoch=True, prog_bar=True)
        self.val_metrics.reset()

    def test_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)
        self.test_metrics.update(torch.softmax(logits, dim=1), y)
        self.log("test_loss", loss, on_step=False, on_epoch=True, batch_size=x.size(0))

    def on_test_epoch_end(self) -> None:
        self.log_dict(self.test_metrics.compute(), on_epoch=True)
        self.test_metrics.reset()

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.hparams.max_epochs, eta_min=1e-6
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }


class GradientStatsCallback(Callback):
    def __init__(self, clip_val: float = GRAD_CLIP):
        super().__init__()
        self.clip_val = clip_val
        self.grad_norms: list[float] = []
        self.loss_steps: list[float] = []

    def _writer(self, trainer):
        return getattr(getattr(trainer, "logger", None), "experiment", None)

    def on_before_optimizer_step(self, trainer, pl_module, optimizer) -> None:
        squared = 0.0
        for parameter in pl_module.parameters():
            if parameter.grad is not None:
                squared += float(parameter.grad.detach().pow(2).sum().item())
        value = squared**0.5
        self.grad_norms.append(value)
        writer = self._writer(trainer)
        if writer is not None and hasattr(writer, "add_scalar"):
            writer.add_scalar("grad_norm", value, trainer.global_step)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        if isinstance(outputs, dict):
            outputs = outputs.get("loss")
        if outputs is None:
            return
        value = float(outputs.detach().item()) if torch.is_tensor(outputs) else float(outputs)
        self.loss_steps.append(value)
        writer = self._writer(trainer)
        if writer is not None and hasattr(writer, "add_scalar"):
            writer.add_scalar("train_loss_step", value, trainer.global_step)


def _distribution_stats(values: list[float], clip_val: float) -> dict:
    if not values:
        return {}
    array = np.asarray(values, dtype=float)
    return {
        "n": int(len(array)),
        "mean": float(array.mean()),
        "std": float(array.std()),
        "cv": float(array.std() / max(abs(array.mean()), 1e-12)),
        "min": float(array.min()),
        "p50": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "max": float(array.max()),
        "frac_gt_clip": float((array > clip_val).mean()),
    }


def _curve_stats(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    if len(array) < 3:
        return {}
    diff1 = np.diff(array)
    diff2 = np.diff(array, 2)
    trend = np.convolve(array, np.ones(5) / 5, mode="same")
    residual = array[2:-2] - trend[2:-2] if len(array) >= 5 else array - array.mean()
    return {
        "mean_abs_d1": float(np.mean(np.abs(diff1))),
        "max_abs_d1": float(np.max(np.abs(diff1))),
        "mean_abs_d2": float(np.mean(np.abs(diff2))),
        "resid_std": float(np.std(residual)),
    }


def _read_tb_scalars(log_dir: Path) -> dict[str, list[dict]]:
    accumulator = EventAccumulator(str(log_dir), size_guidance={"scalars": 0})
    accumulator.Reload()
    return {
        tag: [{"step": event.step, "value": event.value} for event in accumulator.Scalars(tag)]
        for tag in accumulator.Tags()["scalars"]
    }


def _save_history(log_dir: Path, path: Path) -> dict[str, list[float]]:
    scalars = _read_tb_scalars(log_dir)
    epoch_tags = (
        "train_loss",
        "val_loss",
        "val_f1",
        "val_roc_auc",
        "val_accuracy",
        "lr-AdamW",
        "test_loss",
        "test_accuracy",
        "test_f1",
        "test_roc_auc",
    )
    history = {
        tag: [point["value"] for point in scalars[tag]] for tag in epoch_tags if tag in scalars
    }
    _save_json(path, history)
    return history


def _plot_training(log_dir: Path, output_path: Path) -> None:
    scalars = _read_tb_scalars(log_dir)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    def add_plot(ax, tags, title, ylabel):
        for tag, label in tags:
            if tag not in scalars:
                continue
            points = scalars[tag]
            ax.plot([p["step"] for p in points], [p["value"] for p in points], label=label)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True)
        ax.legend()

    add_plot(axes[0, 0], [("train_loss", "train"), ("val_loss", "val")], "Loss", "loss")
    add_plot(
        axes[0, 1],
        [("val_f1", "val F1 macro"), ("val_roc_auc", "val ROC AUC macro")],
        "Validation metrics",
        "score",
    )
    add_plot(axes[1, 0], [("lr-AdamW", "lr")], "Learning rate", "lr")
    add_plot(
        axes[1, 1],
        [("grad_norm", "grad norm"), ("train_loss_step", "step loss")],
        "Step statistics",
        "value",
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _build_interpretation(history: dict, run_info: dict) -> str:
    lines = []
    train = history.get("train_loss", [])
    val = history.get("val_loss", [])
    f1_values = history.get("val_f1", [])
    auc_values = history.get("val_roc_auc", [])
    if train and val:
        lines.append(
            f"Loss: train {train[0]:.4f} -> {train[-1]:.4f}, "
            f"val {val[0]:.4f} -> {val[-1]:.4f}, final gap {val[-1] - train[-1]:+.4f}"
        )
        lines.append(f"Epochs: {len(train)}")
    if f1_values:
        best_epoch = max(range(len(f1_values)), key=f1_values.__getitem__)
        lines.append(
            f"val_f1_macro: best {f1_values[best_epoch]:.4f} at epoch {best_epoch + 1}, "
            f"final {f1_values[-1]:.4f}"
        )
    if auc_values:
        lines.append(f"val_roc_auc_macro: best {max(auc_values):.4f}, final {auc_values[-1]:.4f}")
    if run_info:
        lines.append(
            f"Best checkpoint: {run_info.get('best_checkpoint')}; "
            f"best val_f1: {run_info.get('best_val_f1')}; "
            f"epochs run: {run_info.get('epochs_run')}"
        )
    if val and train:
        convergence = "val loss decreased" if val[-1] < val[0] else "val loss did not decrease"
        gap = val[-1] - train[-1]
        overfit = "no strong overfitting" if gap <= 0.05 else "check overfitting"
        lines.append(f"Convergence: {convergence}; {overfit} (val-train gap {gap:+.4f})")
    return "\n".join(lines)


def _checkpoint_epoch(path: Path) -> int | None:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    epoch = checkpoint.get("epoch")
    return int(epoch) if epoch is not None else None


def train() -> dict:
    _ensure_dirs()
    run_models = MODELS_DIR / "fashionmnist"
    run_logs = LOGS_DIR / "fashionmnist"
    shutil.rmtree(run_models, ignore_errors=True)
    shutil.rmtree(run_logs, ignore_errors=True)
    pl.seed_everything(SEED, workers=True)
    datamodule = FashionMNISTDataModule()
    model = FashionMNIST()
    logger = TensorBoardLogger(save_dir=str(LOGS_DIR), name="fashionmnist")
    checkpoint = ModelCheckpoint(
        dirpath=str(run_models),
        monitor="val_f1",
        mode="max",
        save_top_k=1,
        save_last=True,
        filename="best-{epoch:02d}-{val_f1:.4f}",
    )
    early_stop = EarlyStopping(monitor="val_f1", mode="max", patience=5, min_delta=1e-4)
    grad_callback = GradientStatsCallback()
    trainer = pl.Trainer(
        max_epochs=MAX_EPOCHS,
        accelerator="auto",
        devices=1,
        deterministic=True,
        gradient_clip_val=GRAD_CLIP,
        gradient_clip_algorithm="norm",
        logger=logger,
        callbacks=[
            checkpoint,
            early_stop,
            LearningRateMonitor(logging_interval="epoch"),
            TQDMProgressBar(refresh_rate=10),
            grad_callback,
        ],
        log_every_n_steps=50,
    )
    trainer.fit(model, datamodule=datamodule)
    if hasattr(logger.experiment, "flush"):
        logger.experiment.flush()
    history = _save_history(logger.log_dir, EXPERIMENTS_DIR / "history.json")
    _plot_training(logger.log_dir, EXPERIMENTS_DIR / "training_curves.png")
    grad_stats = {
        "grad_norm": _distribution_stats(grad_callback.grad_norms, GRAD_CLIP),
        "loss_step": _distribution_stats(grad_callback.loss_steps, GRAD_CLIP),
        "grad_clip_val": GRAD_CLIP,
    }
    _save_json(EXPERIMENTS_DIR / "grad_stats.json", grad_stats)
    best_path = Path(checkpoint.best_model_path)
    run_info = {
        "best_val_f1": float(checkpoint.best_model_score),
        "best_checkpoint": str(best_path),
        "best_epoch": _checkpoint_epoch(best_path),
        "epochs_run": int(trainer.current_epoch + 1),
        "logger_log_dir": str(logger.log_dir),
        "tensorboard_version": int(logger.version),
        "smoothness": {
            tag: _curve_stats(values)
            for tag, values in history.items()
            if tag in ("train_loss", "val_loss", "val_f1", "val_roc_auc")
        },
        "grad_stats": grad_stats,
    }
    _save_json(EXPERIMENTS_DIR / "run_info.json", run_info)
    (EXPERIMENTS_DIR / "interpretation.txt").write_text(
        _build_interpretation(history, run_info), encoding="utf-8"
    )
    print(
        f"training finished: best val F1 {run_info['best_val_f1']:.4f}, "
        f"epoch {run_info['best_epoch']}"
    )
    return run_info


def _find_best_checkpoint() -> Path:
    run_info_path = EXPERIMENTS_DIR / "run_info.json"
    if run_info_path.exists():
        info = json.loads(run_info_path.read_text(encoding="utf-8"))
        candidate = Path(info.get("best_checkpoint", ""))
        if candidate.exists():
            return candidate
    candidates = sorted((MODELS_DIR / "fashionmnist").glob("best-*.ckpt"))
    if not candidates:
        raise FileNotFoundError("best checkpoint not found; run: python main.py train")
    return candidates[-1]


def _predict_dataset(
    model: FashionMNIST,
    dataset: TensorDataset,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    model.eval()
    labels = []
    probabilities = []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))
            probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
            labels.append(y.numpy())
    return np.concatenate(labels).astype(np.int64), np.concatenate(probabilities)


def _metrics_from_probabilities(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_true_tensor = torch.from_numpy(y_true)
    y_prob_tensor = torch.from_numpy(y_prob)
    accuracy = MulticlassAccuracy(num_classes=NUM_CLASSES)(y_prob_tensor, y_true_tensor)
    f1 = MulticlassF1Score(num_classes=NUM_CLASSES, average="macro")(y_prob_tensor, y_true_tensor)
    roc_auc = MulticlassAUROC(num_classes=NUM_CLASSES, average="macro")(
        y_prob_tensor, y_true_tensor
    )
    return {
        "accuracy": float(accuracy),
        "f1_macro": float(f1),
        "roc_auc_macro": float(roc_auc),
    }


def _trainer_metrics(result: list[dict], prefix: str) -> dict:
    values = result[0] if isinstance(result, list) else result
    return {
        "loss": float(values.get(f"{prefix}_loss", float("nan"))),
        "accuracy": float(values.get(f"{prefix}_accuracy", float("nan"))),
        "f1_macro": float(values.get(f"{prefix}_f1", float("nan"))),
        "roc_auc_macro": float(values.get(f"{prefix}_roc_auc", float("nan"))),
    }


def _relative(path: Path) -> str:
    return str(path.relative_to(ROOT))


def evaluate() -> dict:
    _ensure_dirs()
    best_path = _find_best_checkpoint()
    meta_path = PROCESSED_DIR / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError("processed meta.json not found; run: python main.py prepare")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    classes = meta["classes"]
    datamodule = FashionMNISTDataModule()
    datamodule.setup()
    model = FashionMNIST()
    shutil.rmtree(LOGS_DIR / "fashionmnist_eval", ignore_errors=True)
    logger = TensorBoardLogger(save_dir=str(LOGS_DIR), name="fashionmnist_eval")
    trainer = pl.Trainer(
        accelerator="auto",
        devices=1,
        logger=logger,
        enable_checkpointing=False,
        enable_progress_bar=True,
        deterministic=True,
        callbacks=[TQDMProgressBar(refresh_rate=10)],
    )
    validation_result = trainer.validate(model, datamodule=datamodule, ckpt_path=str(best_path))
    test_result = trainer.test(model, datamodule=datamodule, ckpt_path=str(best_path))
    val_metrics = _trainer_metrics(validation_result, "val")
    test_metrics = _trainer_metrics(test_result, "test")
    state = torch.load(best_path, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict(state)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    predictions = {}
    test_labels = test_preds = None
    for split, dataset in (
        ("train", datamodule.train_dataset),
        ("val", datamodule.val_dataset),
        ("test", datamodule.test_dataset),
    ):
        y_true, y_prob = _predict_dataset(model, dataset, device)
        y_pred = y_prob.argmax(axis=1)
        torch.save(
            {
                "y_true": torch.from_numpy(y_true),
                "y_prob": torch.from_numpy(y_prob),
                "y_pred": torch.from_numpy(y_pred),
            },
            EXPERIMENTS_DIR / f"predictions_{split}.pt",
        )
        predictions[split] = _metrics_from_probabilities(y_true, y_prob)
        if split == "test":
            test_labels, test_preds = y_true, y_pred
    report = classification_report(test_labels, test_preds, target_names=classes, digits=4)
    (EXPERIMENTS_DIR / "classification_report_test.txt").write_text(report, encoding="utf-8")
    print(report)
    matrix = confusion_matrix(test_labels, test_preds)
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(NUM_CLASSES), labels=classes, rotation=45, ha="right")
    ax.set_yticks(range(NUM_CLASSES), labels=classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("FashionMNIST test confusion matrix")
    for row in range(NUM_CLASSES):
        for col in range(NUM_CLASSES):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(EXPERIMENTS_DIR / "confusion_matrix_test.png", dpi=150)
    plt.close(fig)
    run_info_path = EXPERIMENTS_DIR / "run_info.json"
    run_info = (
        json.loads(run_info_path.read_text(encoding="utf-8")) if run_info_path.exists() else {}
    )
    history_path = EXPERIMENTS_DIR / "history.json"
    if history_path.exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))
        interpretation = _build_interpretation(history, run_info)
        interpretation += f"\nval metrics: {val_metrics}\ntest metrics: {test_metrics}"
        (EXPERIMENTS_DIR / "interpretation.txt").write_text(interpretation, encoding="utf-8")
    final = {
        "task": "fashion_mnist_classification",
        "seed": SEED,
        "split": meta["split"],
        "normalization": meta["normalization"],
        "preprocessing": {"augmentation": None},
        "model": {
            "class": "FashionMNIST",
            "params": sum(parameter.numel() for parameter in model.parameters()),
            "architecture": (
                "Conv32x2-BN-ReLU-Pool-Dropout2d-Conv64x2-BN-ReLU-Pool-"
                "Dropout2d-Conv128-BN-ReLU-GAP-Dropout-Linear10"
            ),
        },
        "training": {
            "loss": f"CrossEntropyLoss(label_smoothing={LABEL_SMOOTHING})",
            "optimizer": "AdamW",
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "scheduler": "CosineAnnealingLR",
            "max_epochs": MAX_EPOCHS,
            "batch_size": BATCH_SIZE,
            "gradient_clip_val": GRAD_CLIP,
            "gradient_clip_algorithm": "norm",
            "best_checkpoint": _relative(best_path),
            "best_epoch": run_info.get("best_epoch"),
            "tensorboard_log_dir": run_info.get("logger_log_dir"),
        },
        "val": val_metrics,
        "test": test_metrics,
        "predictions": predictions,
        "artifacts": {
            "best_checkpoint": _relative(best_path),
            "models_dir": _relative(MODELS_DIR),
            "logs_dir": _relative(LOGS_DIR),
            "experiments_dir": _relative(EXPERIMENTS_DIR),
            "run_info": _relative(EXPERIMENTS_DIR / "run_info.json"),
            "history": _relative(EXPERIMENTS_DIR / "history.json"),
            "grad_stats": _relative(EXPERIMENTS_DIR / "grad_stats.json"),
            "classification_report": _relative(EXPERIMENTS_DIR / "classification_report_test.txt"),
            "confusion_matrix": _relative(EXPERIMENTS_DIR / "confusion_matrix_test.png"),
            "training_curves": _relative(EXPERIMENTS_DIR / "training_curves.png"),
            "interpretation": _relative(EXPERIMENTS_DIR / "interpretation.txt"),
            "predictions_test": _relative(EXPERIMENTS_DIR / "predictions_test.pt"),
        },
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "pytorch_lightning": pl.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    _save_json(FINAL_PATH, final)
    _save_json(FINAL_DATA_PATH, final)
    _save_json(EXPERIMENTS_DIR / "evaluation.json", final)
    print(f"final saved to {FINAL_PATH} and {FINAL_DATA_PATH}")
    return final


def run_all() -> None:
    download()
    eda()
    prepare()
    train()
    evaluate()


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "run-all"
    commands = {
        "download": download,
        "eda": eda,
        "prepare": prepare,
        "train": train,
        "evaluate": evaluate,
        "run-all": run_all,
    }
    if command not in commands:
        print("unknown command; available: " + ", ".join(commands))
        raise SystemExit(1)
    commands[command]()


if __name__ == "__main__":
    main()
