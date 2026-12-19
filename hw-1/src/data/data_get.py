import shutil
import urllib.request
from pathlib import Path

from src.config import DataConfig


def download_dataset(force: bool = False) -> Path:
    cfg = DataConfig()
    url = cfg.source_url
    destination = cfg.raw_dir / cfg.raw_filename

    if destination.exists() and destination.stat().st_size > 0 and not force:
        print(f"Dataset already exists: {destination}")
        return destination

    tmp_path = destination.with_suffix(destination.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, tmp_path.open("wb") as file:
            shutil.copyfileobj(response, file)
        if tmp_path.stat().st_size == 0:
            raise ValueError(f"Downloaded file is empty: {url}")
        tmp_path.replace(destination)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    print(f"Dataset downloaded to: {destination}")
    return destination


def main() -> None:
    download_dataset()


if __name__ == "__main__":
    main()
