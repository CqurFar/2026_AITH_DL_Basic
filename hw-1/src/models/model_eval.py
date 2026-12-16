from pathlib import Path

import torch

from src.config import DataConfig, ModelConfig, TrainConfig
from src.data.data_dataloader import build_dataloaders
from src.models.model_metrics import compute_metrics, predict, report, select_threshold
from src.models.model_mlp import MLP
from src.utils import get_device, save_json


def evaluate_test(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    data_cfg: DataConfig,
    best_path: Path,
    run_dir: Path,
) -> dict:
    device = get_device()
    _, _, test_loader = build_dataloaders(data_cfg)
    input_size = test_loader.dataset.x.shape[1]

    model = MLP(input_size, model_cfg).to(device)
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))

    y_true, y_prob = predict(model, test_loader, device)
    threshold, _ = select_threshold(
        y_true, y_prob, train_cfg.threshold_metric, train_cfg.beta, train_cfg.recall_target
    )
    metrics = compute_metrics(y_true, y_prob, threshold=threshold, beta=train_cfg.beta)
    y_pred = (y_prob >= threshold).astype(int)
    rep = report(y_true, y_pred)

    print(rep)
    print(f"threshold: {threshold:.3f}")
    print(metrics)
    save_json(run_dir / "test_metrics.json", {"threshold": threshold, **metrics})
    (run_dir / "classification_report.txt").write_text(rep, encoding="utf-8")
    return metrics
