from src.config import DataConfig, ExperimentConfig, ModelConfig, TrainConfig
from src.models import model_eval, model_train
from src.utils import save_json


def run_experiments(data_cfg: DataConfig, train_cfg: TrainConfig) -> list[dict]:
    exp_cfg = ExperimentConfig()
    results: list[dict] = []
    for i, variant in enumerate(exp_cfg.variants):
        model_cfg = ModelConfig()
        model_cfg.hidden_sizes = variant["hidden_sizes"]
        model_cfg.bn_position = variant["bn_position"]
        model_cfg.dropout_prob = variant["dropout_prob"]

        name = f"exp_{i:02d}"
        result = model_train.fit(model_cfg, train_cfg, data_cfg, experiment_name=name)
        test_metrics = model_eval.evaluate_test(
            model_cfg, data_cfg, result["best_path"], result["run_dir"]
        )
        results.append(
            {
                "variant": variant,
                "best_val_f1": result["best_f1"],
                **test_metrics,
            }
        )
        print(f"[{name}] {variant} -> val_f1 {result['best_f1']:.4f}, test {test_metrics}")

    summary_path = data_cfg.artifacts_dir / "experiments_summary.json"
    save_json(summary_path, results)
    print(f"saved: {summary_path}")
    return results


def main() -> None:
    run_experiments(DataConfig(), TrainConfig())


if __name__ == "__main__":
    main()
