from functools import partial

import polars as pl
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.config import DataConfig
from src.data.data_dataset import CustomDataset
from src.utils import worker_init_fn


def _base_kwargs(cfg: DataConfig, generator: torch.Generator) -> dict:
    pin = cfg.pin_memory and torch.cuda.is_available()
    worker_init = partial(worker_init_fn, seed=cfg.random_state)
    kwargs: dict = {
        "batch_size": cfg.batch_size,
        "num_workers": cfg.num_workers,
        "pin_memory": pin,
        "drop_last": cfg.drop_last,
        "worker_init_fn": worker_init,
    }
    if cfg.num_workers > 0:
        kwargs["persistent_workers"] = cfg.persistent_workers
        kwargs["prefetch_factor"] = cfg.prefetch_factor
    kwargs["generator"] = generator
    return kwargs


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
    kwargs = _base_kwargs(cfg, generator)

    if weighted_train:
        y = train_dataset.y.ravel().long()
        counts = torch.bincount(y)
        weights = 1.0 / counts.float()
        sample_weights = weights[y]
        sampler = WeightedRandomSampler(
            sample_weights.tolist(), num_samples=len(sample_weights), replacement=True
        )
        train_loader = DataLoader(
            train_dataset, sampler=sampler, **{k: v for k, v in kwargs.items() if k != "generator"}
        )
    else:
        train_loader = DataLoader(train_dataset, shuffle=True, **kwargs)

    val_loader = DataLoader(
        val_dataset, shuffle=False, **{k: v for k, v in kwargs.items() if k != "generator"}
    )
    test_loader = DataLoader(
        test_dataset, shuffle=False, **{k: v for k, v in kwargs.items() if k != "generator"}
    )
    return train_loader, val_loader, test_loader


def main() -> None:
    cfg = DataConfig()
    train_loader, val_loader, test_loader = build_dataloaders(cfg)
    x, y = next(iter(train_loader))
    print(f"train batches: {len(train_loader)}, val: {len(val_loader)}, test: {len(test_loader)}")
    print(f"batch x: {tuple(x.shape)}, y: {tuple(y.shape)}")


if __name__ == "__main__":
    main()
