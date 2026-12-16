import torch
from torch.utils.data import DataLoader

from src.config import DataConfig
from src.data.data_dataset import TabularDataset


def build_dataloaders(cfg: DataConfig) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_dataset = TabularDataset(cfg.train_path, cfg.target_column)
    val_dataset = TabularDataset(cfg.val_path, cfg.target_column)
    test_dataset = TabularDataset(cfg.test_path, cfg.target_column)

    pin = cfg.pin_memory and torch.cuda.is_available()
    common: dict = {
        "batch_size": cfg.batch_size,
        "num_workers": cfg.num_workers,
        "pin_memory": pin,
        "drop_last": cfg.drop_last,
    }
    if cfg.num_workers > 0:
        common["persistent_workers"] = cfg.persistent_workers
        common["prefetch_factor"] = cfg.prefetch_factor

    train_loader = DataLoader(train_dataset, shuffle=True, **common)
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
