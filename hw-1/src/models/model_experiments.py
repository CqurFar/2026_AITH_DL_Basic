from src.config import DataConfig, ExperimentConfig, ModelConfig, TrainConfig
from src.models import model_eval, model_train
from src.utils import save_json


def run_experiments(data_cfg: DataConfig, train_cfg: TrainConfig) -> list[dict]:
    exp_cfg = ExperimentConfig()
    model_cfg = ModelConfig()
    model_cfg.hidden_sizes = [256, 128, 64]

    results: list[dict] = []
    for i, variant in enumerate(exp_cfg.variants):
        tc = TrainConfig()
        for key, value in vars(train_cfg).items():
            setattr(tc, key, value)
        tc.loss = variant["loss"]
        tc.threshold_metric = variant["threshold_metric"]
        tc.sampler = variant["sampler"]

        name = f"imb_{i:02d}"
        result = model_train.fit(model_cfg, tc, data_cfg, experiment_name=name)
        test_metrics = model_eval.evaluate_test(
            model_cfg, tc, data_cfg, result["best_path"], result["run_dir"]
        )
        results.append({"variant": variant, "best_val_score": result["best_score"], **test_metrics})
        print(f"[{name}] {variant} -> val_score {result['best_score']:.4f}, test {test_metrics}")

    summary_path = data_cfg.artifacts_dir / "imbalance_summary.json"
    save_json(summary_path, results)
    print(f"saved: {summary_path}")
    return results


def main() -> None:
    run_experiments(DataConfig(), TrainConfig())


if __name__ == "__main__":
    main()
