from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_training(history: dict, path: Path) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(18, 4))
    ax[0].plot(history["train_loss"], label="train")
    ax[0].plot(history["val_loss"], label="val")
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("loss")
    ax[0].set_title("train/val loss")
    ax[0].legend()
    ax[1].plot(history["grad_norm"], label="grad norm")
    ax[1].set_xlabel("epoch")
    ax[1].set_title("gradient norm")
    ax[1].legend()
    ax[2].plot(history["val_score"], label="val score")
    ax[2].plot(history["val_pr_auc"], label="val pr_auc")
    ax[2].set_xlabel("epoch")
    ax[2].set_title("validation score / pr_auc")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
