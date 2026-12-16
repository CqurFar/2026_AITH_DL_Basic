from pathlib import Path

import numpy as np
import torch

from src.config import DataConfig, ModelConfig, TrainConfig
from src.data.data_dataloader import build_dataloaders
from src.models.model_metrics import compute_metrics, predict, report
from src.models.model_mlp import MLP
from src.utils import get_device, save_json


def predict_split(
    model_cfg: ModelConfig, data_cfg: DataConfig, weights_path: Path, split: str = "test"
) -> tuple[np.ndarray, np.ndarray]:
    device = get_device()
    loaders = build_dataloaders(data_cfg)
    loader = {"train": loaders[0], "val": loaders[1], "test": loaders[2]}[split]
    model = MLP(loader.dataset.x.shape[1], model_cfg).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    return predict(model, loader, device)


def evaluate_test(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    data_cfg: DataConfig,
    weights_path: Path,
    run_dir: Path,
    threshold: float,
) -> dict:
    y_true, y_prob = predict_split(model_cfg, data_cfg, weights_path, "test")
    metrics = compute_metrics(y_true, y_prob, threshold=threshold, beta=train_cfg.beta)
    y_pred = (y_prob >= threshold).astype(int)
    rep = report(y_true, y_pred)

    print(rep)
    print(f"threshold: {threshold:.3f}")
    print(metrics)
    save_json(run_dir / "test_metrics.json", {"threshold": threshold, **metrics})
    (run_dir / "classification_report.txt").write_text(rep, encoding="utf-8")
    return metrics
