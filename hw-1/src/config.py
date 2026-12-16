from pathlib import Path


class DataConfig:
    def __init__(self):
        self.source_url = "https://raw.githubusercontent.com/pacifikus/itmo_dl_course/master/HW/hw_1/cybersequrity.csv"
        self.raw_dir = Path(__file__).resolve().parents[1] / "data" / "raw"
        self.raw_filename = "cybersequrity.csv"
        self.processed_dir = Path(__file__).resolve().parents[1] / "data" / "processed"
        self.train_path = self.processed_dir / "train.parquet"
        self.val_path = self.processed_dir / "val.parquet"
        self.test_path = self.processed_dir / "test.parquet"
        self.target_column = "Class"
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
        self.batch_size = 64
        self.num_workers = 0
        self.pin_memory = True
        self.prefetch_factor = 2
        self.persistent_workers = False
        self.drop_last = False

        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
