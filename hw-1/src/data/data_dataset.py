import polars as pl
import torch
from torch.utils.data import Dataset


class CustomDataset(Dataset):
    def __init__(self, df: pl.DataFrame, target: str, drop_features: list[str] | None = None):
        drop = set(drop_features or []) | {target}
        cols = [c for c in df.columns if c not in drop]
        self.x = torch.from_numpy(df.select(cols).to_numpy().copy()).float()
        self.y = torch.from_numpy(df[target].to_numpy().copy().reshape(-1, 1)).float()

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[index], self.y[index]
