import numpy as np

from src.config import DataConfig, ExperimentConfig, ModelConfig, TrainConfig
from src.models import model_eval, model_train
from src.models.model_metrics import compute_metrics, select_threshold
from src.utils import save_json


def _copy_train_cfg(src: TrainConfig) -> TrainConfig:
    dst = TrainConfig()
    for key, value in vars(src).items():
        setattr(dst, key, value)
    return dst


def run_experiments(data_cfg: DataConfig, train_cfg: TrainConfig) -> list[dict]:
    exp_cfg = ExperimentConfig()
    model_cfg = ModelConfig()
    model_cfg.hidden_sizes = [256, 128, 64]

    results: list[dict] = []
    for i, variant in enumerate(exp_cfg.variants):
        tc = _copy_train_cfg(train_cfg)
        tc.loss = variant["loss"]
        tc.threshold_metric = variant["threshold_metric"]
        tc.sampler = variant["sampler"]

        name = f"imb_{i:02d}"
        result = model_train.fit(model_cfg, tc, data_cfg, experiment_name=name)
        test_metrics = model_eval.evaluate_test(
            model_cfg,
            tc,
            data_cfg,
            result["best_path"],
            result["run_dir"],
            threshold=result["best_threshold"],
        )
        results.append({"variant": variant, "best_val_score": result["best_score"], **test_metrics})
        print(f"[{name}] {variant} -> val_score {result['best_score']:.4f}, test {test_metrics}")

    summary_path = data_cfg.artifacts_dir / "imbalance_summary.json"
    save_json(summary_path, results)
    print(f"saved: {summary_path}")
    return results


def run_final_experiments(data_cfg: DataConfig, train_cfg: TrainConfig) -> list[dict]:
    model_cfg = ModelConfig()
    variants = [
        ("fin_base", {}),
        ("fin_ls005", {"label_smoothing": 0.05}),
        ("fin_ls010", {"label_smoothing": 0.1}),
        ("fin_swa", {"use_swa": True, "swa_start_epoch": 80}),
        ("fin_ls_swa", {"label_smoothing": 0.05, "use_swa": True, "swa_start_epoch": 80}),
    ]

    results: list[dict] = []
    for name, overrides in variants:
        tc = _copy_train_cfg(train_cfg)
        for key, value in overrides.items():
            setattr(tc, key, value)
        result = model_train.fit(model_cfg, tc, data_cfg, experiment_name=name)
        weights = (
            result["swa_path"]
            if (overrides.get("use_swa") and result["swa_path"])
            else result["best_path"]
        )
        test_metrics = model_eval.evaluate_test(
            model_cfg, tc, data_cfg, weights, result["run_dir"], threshold=result["best_threshold"]
        )
        results.append(
            {
                "name": name,
                "overrides": overrides,
                "best_val_score": result["best_score"],
                **test_metrics,
            }
        )
        print(f"[{name}] {overrides} -> test {test_metrics}")

    seeds = [42, 7, 123]
    val_probs = []
    test_probs = []
    val_labels = None
    test_labels = None
    for seed in seeds:
        tc = _copy_train_cfg(train_cfg)
        tc.seed = seed
        result = model_train.fit(model_cfg, tc, data_cfg, experiment_name=f"fin_ens_seed{seed}")
        yv, pv = model_eval.predict_split(model_cfg, data_cfg, result["best_path"], "val")
        yt, pt = model_eval.predict_split(model_cfg, data_cfg, result["best_path"], "test")
        val_labels = yv
        test_labels = yt
        val_probs.append(pv)
        test_probs.append(pt)
    mean_val = np.mean(np.stack(val_probs), axis=0)
    mean_test = np.mean(np.stack(test_probs), axis=0)
    threshold, _ = select_threshold(
        val_labels, mean_val, "fbeta", train_cfg.beta, train_cfg.recall_target
    )
    ens_metrics = compute_metrics(test_labels, mean_test, threshold=threshold, beta=train_cfg.beta)
    results.append(
        {
            "name": "fin_ensemble",
            "overrides": {"seeds": seeds},
            "best_val_score": None,
            **ens_metrics,
        }
    )
    print(f"[fin_ensemble] seeds={seeds} -> test {ens_metrics}")

    summary_path = data_cfg.artifacts_dir / "final_summary.json"
    save_json(summary_path, results)
    print(f"saved: {summary_path}")
    return results


def run_architecture_experiments(data_cfg: DataConfig, train_cfg: TrainConfig) -> list[dict]:
    variants = [
        {
            "hidden_sizes": [25, 25],
            "use_batch_norm": False,
            "dropout_prob": 0.0,
            "bn_position": "after",
        },
        {
            "hidden_sizes": [128, 64, 32],
            "use_batch_norm": True,
            "dropout_prob": 0.0,
            "bn_position": "after",
        },
        {
            "hidden_sizes": [128, 64, 32],
            "use_batch_norm": True,
            "dropout_prob": 0.1,
            "bn_position": "after",
        },
        {
            "hidden_sizes": [128, 64, 32],
            "use_batch_norm": True,
            "dropout_prob": 0.3,
            "bn_position": "after",
        },
        {
            "hidden_sizes": [128, 64, 32],
            "use_batch_norm": True,
            "dropout_prob": 0.1,
            "bn_position": "before",
        },
        {
            "hidden_sizes": [128, 64, 32],
            "use_batch_norm": True,
            "dropout_prob": 0.1,
            "bn_position": "after",
            "dropout_position": "before_bn",
        },
        {
            "hidden_sizes": [256, 128, 64],
            "use_batch_norm": True,
            "dropout_prob": 0.1,
            "bn_position": "after",
        },
        {
            "hidden_sizes": [128, 64, 32, 16],
            "use_batch_norm": True,
            "dropout_prob": 0.1,
            "bn_position": "after",
        },
    ]

    results: list[dict] = []
    for i, variant in enumerate(variants):
        model_cfg = ModelConfig()
        for key, value in variant.items():
            setattr(model_cfg, key, value)

        name = f"arch_{i:02d}"
        result = model_train.fit(model_cfg, train_cfg, data_cfg, experiment_name=name)
        test_metrics = model_eval.evaluate_test(
            model_cfg,
            train_cfg,
            data_cfg,
            result["best_path"],
            result["run_dir"],
            threshold=result["best_threshold"],
        )
        results.append({"variant": variant, "best_val_score": result["best_score"], **test_metrics})
        print(f"[{name}] {variant} -> val_score {result['best_score']:.4f}, test {test_metrics}")

    summary_path = data_cfg.artifacts_dir / "architecture_summary.json"
    save_json(summary_path, results)
    print(f"saved: {summary_path}")
    return results


def main() -> None:
    run_experiments(DataConfig(), TrainConfig())


if __name__ == "__main__":
    main()
