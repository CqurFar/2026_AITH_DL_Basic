from pathlib import Path

import torch


class DataConfig:
    def __init__(self):
        self.source_url = "https://raw.githubusercontent.com/pacifikus/itmo_dl_course/master/HW/hw_1/cybersequrity.csv"
        self.raw_dir = Path(__file__).resolve().parents[1] / "data" / "raw"
        self.raw_filename = "cybersequrity.csv"
        self.processed_dir = Path(__file__).resolve().parents[1] / "data" / "processed"
        self.train_path = self.processed_dir / "train.parquet"
        self.val_path = self.processed_dir / "val.parquet"
        self.test_path = self.processed_dir / "test.parquet"
        self.artifacts_dir = Path(__file__).resolve().parents[1] / "artifacts" / "hw-1"
        self.target_column = "Class"
        self.drop_features = ["anomaly"]
        self.train_size = 0.6
        self.val_size = 0.2
        self.random_state = 42
        self.categorical_columns = [
            "svcscan.fs_drivers",
            "callbacks.ngeneric",
            "callbacks.nanonymous",
            "psxview.not_in_eprocess_pool",
        ]
        self.near_constant_threshold = 0.98
        self.correlation_threshold = 0.15
        self.skew_threshold = 0.5
        self.anomaly_contamination = "auto"
        self.target_encoding_smooth = 1.0
        self.target_encoding_cv = 5
        self.batch_size = 128
        self.num_workers = 2
        self.pin_memory = True
        self.prefetch_factor = 2
        self.persistent_workers = True
        self.drop_last = False

        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)


class ModelConfig:
    def __init__(self):
        self.num_labels = 1
        self.hidden_sizes = [256, 128, 64]
        self.activation = "leaky_relu"
        self.negative_slope = 0.01
        self.use_batch_norm = True
        self.bn_position = "after"
        self.dropout_prob = 0.1
        self.dropout_position = "after_bn"
        self.bias = False


class TrainConfig:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.num_epochs = 120
        self.learning_rate = 1e-3
        self.optimizer = "adamw"
        self.weight_decay = 1e-4
        self.pos_weight = "auto"
        self.loss = "bce_with_logits"
        self.focal_gamma = 2.0
        self.threshold_metric = "fbeta"
        self.beta = 2.0
        self.recall_target = 0.85
        self.sampler = "weighted"
        self.label_smoothing = 0.0
        self.use_swa = False
        self.swa_start_epoch = 80
        self.swa_lr = 1e-4
        self.lr_scheduler = "cosine"
        self.warmup_epochs = 5
        self.patience = 15
        self.grad_clip = 1.0
        self.early_stop_metric = "val_f1"
        self.seed = DataConfig().random_state


class ExperimentConfig:
    def __init__(self):
        self.variants = [
            {"loss": "bce_with_logits", "threshold_metric": "f1", "sampler": "none"},
            {"loss": "bce_with_logits", "threshold_metric": "fbeta", "sampler": "none"},
            {"loss": "bce_with_logits", "threshold_metric": "recall", "sampler": "none"},
            {"loss": "focal", "threshold_metric": "fbeta", "sampler": "none"},
            {"loss": "focal", "threshold_metric": "fbeta", "sampler": "weighted"},
            {"loss": "bce_with_logits", "threshold_metric": "fbeta", "sampler": "weighted"},
        ]
