from functools import partial

import polars as pl
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.config import DataConfig
from src.data.data_dataset import CustomDataset
from src.utils import worker_init_fn


def _common_kwargs(cfg: DataConfig) -> dict:
    pin = cfg.pin_memory and torch.cuda.is_available()
    kwargs: dict = {
        "batch_size": cfg.batch_size,
        "num_workers": cfg.num_workers,
        "pin_memory": pin,
        "drop_last": cfg.drop_last,
        "worker_init_fn": partial(worker_init_fn, seed=cfg.random_state),
    }
    if cfg.num_workers > 0:
        kwargs["persistent_workers"] = cfg.persistent_workers
        kwargs["prefetch_factor"] = cfg.prefetch_factor
    return kwargs


def _weighted_sampler(dataset) -> WeightedRandomSampler:
    y = dataset.y.ravel().long()
    weights = 1.0 / torch.bincount(y).float()
    return WeightedRandomSampler(weights[y].tolist(), num_samples=len(y), replacement=True)


def build_dataloaders(
    cfg: DataConfig, weighted_train: bool = False
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_df = pl.read_parquet(cfg.train_path)
    val_df = pl.read_parquet(cfg.val_path)
    test_df = pl.read_parquet(cfg.test_path)

    train_dataset = CustomDataset(train_df, cfg.target_column, cfg.drop_features)
    val_dataset = CustomDataset(val_df, cfg.target_column, cfg.drop_features)
    test_dataset = CustomDataset(test_df, cfg.target_column, cfg.drop_features)

    generator = torch.Generator()
    generator.manual_seed(cfg.random_state)
    common = _common_kwargs(cfg)

    if weighted_train:
        train_loader = DataLoader(train_dataset, sampler=_weighted_sampler(train_dataset), **common)
    else:
        train_loader = DataLoader(train_dataset, shuffle=True, generator=generator, **common)

    val_loader = DataLoader(val_dataset, shuffle=False, **common)
    test_loader = DataLoader(test_dataset, shuffle=False, **common)
    return train_loader, val_loader, test_loader


def main() -> None:
    cfg = DataConfig()
    train_loader, val_loader, test_loader = build_dataloaders(cfg)
    x, y = next(iter(train_loader))
    print(f"train batches: {len(train_loader)}, val: {len(val_loader)}, test: {len(test_loader)}")
    print(f"batch x: {tuple(x.shape)}, y: {tuple(y.shape)}")


if __name__ == "__main__":
    main()
