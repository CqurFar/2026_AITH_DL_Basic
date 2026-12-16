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

        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
