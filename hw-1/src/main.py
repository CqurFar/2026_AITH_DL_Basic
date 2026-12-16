import json
import sys
from pathlib import Path

from src.config import DataConfig, ModelConfig, TrainConfig
from src.data import data_eda, data_get, data_prepare
from src.models import model_eval, model_experiments, model_train


def latest_run_dir(data_cfg: DataConfig) -> Path:
    runs = sorted((data_cfg.artifacts_dir / "runs").glob("improved_*"))
    if not runs:
        raise FileNotFoundError("no improved runs found, run train first")
    return runs[-1]


def train() -> dict:
    data_cfg = DataConfig()
    model_cfg = ModelConfig()
    train_cfg = TrainConfig()
    return model_train.fit(model_cfg, train_cfg, data_cfg, experiment_name="improved")


def experiments() -> None:
    model_experiments.run_experiments(DataConfig(), TrainConfig())


def final_experiments() -> None:
    model_experiments.run_final_experiments(DataConfig(), TrainConfig())


def architecture_experiments() -> None:
    model_experiments.run_architecture_experiments(DataConfig(), TrainConfig())


def evaluate() -> None:
    data_cfg = DataConfig()
    model_cfg = ModelConfig()
    train_cfg = TrainConfig()
    run_dir = latest_run_dir(data_cfg)
    threshold = json.loads((run_dir / "best.json").read_text())["best_threshold"]
    model_eval.evaluate_test(
        model_cfg, train_cfg, data_cfg, run_dir / "best.pt", run_dir, threshold=threshold
    )


def run_all() -> None:
    data_prepare.main()
    result = train()
    model_eval.evaluate_test(
        ModelConfig(),
        TrainConfig(),
        DataConfig(),
        Path(result["best_path"]),
        result["run_dir"],
        threshold=result["best_threshold"],
    )


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "run-all"
    if command == "download":
        data_get.main()
    elif command == "eda":
        data_eda.main()
    elif command == "prepare":
        data_prepare.main()
    elif command == "train":
        train()
    elif command == "experiments":
        experiments()
    elif command == "final":
        final_experiments()
    elif command == "arch":
        architecture_experiments()
    elif command == "evaluate":
        evaluate()
    elif command == "run-all":
        run_all()
    else:
        print("unknown command")


if __name__ == "__main__":
    main()
