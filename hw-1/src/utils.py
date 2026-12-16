import json
import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def worker_init_fn(worker_id: int, seed: int) -> None:
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)


def make_run_dir(artifacts_dir: Path, name: str) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = artifacts_dir / "runs" / f"{name}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_json(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def obj_to_dict(obj: object) -> dict:
    return {k: str(v) if isinstance(v, Path) else v for k, v in vars(obj).items()}


def progress(iterable, **kwargs):
    return tqdm(iterable, **kwargs)
