# tools/verify_dataloaders.py
import torch
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from torchvision.utils import make_grid
import yaml

# adjust import path so project modules are found
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))

from data.datasets import get_dataloaders, set_seed

def load_cfg(path="configs/default.yaml"):
    import yaml
    with open(path, "r") as f:
        return yaml.safe_load(f)

def show_batch(images, labels, class_names=None, nrow=8, save_path=None):
    grid = make_grid(images.cpu(), nrow=nrow, normalize=True, scale_each=True)
    npimg = grid.permute(1,2,0).numpy()
    plt.figure(figsize=(12,6))
    plt.imshow(npimg)
    plt.axis('off')
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()
    if class_names is not None:
        print("Labels (first row):", [class_names[int(l)] for l in labels[:nrow].cpu().numpy()])

def verify_dataset(name, cfg):
    print(f"\n=== Verifying {name} ===")
    train_loader, val_loader, num_classes = get_dataloaders(name, cfg, split_small=cfg.get("small_subset", True))
    print("num_classes:", num_classes)
    train_len = len(train_loader.dataset) if hasattr(train_loader.dataset, "__len__") else "unknown"
    val_len = len(val_loader.dataset) if hasattr(val_loader.dataset, "__len__") else "unknown"
    print("Train size (items):", train_len)
    print("Val size (items):", val_len)
    batch = next(iter(train_loader))
    images, labels = batch
    print("Batch images shape:", images.shape)
    print("Batch labels shape:", labels.shape)
    # show a grid of images
    try:
        show_batch(images[:32], labels[:32], nrow=8, save_path=f"verify_{name}.png")
    except Exception as e:
        print("Could not show images (headless env?):", e)

if __name__ == "__main__":
    print("Verifying dataloaders...")
    cfg = load_cfg()
    set_seed(cfg.get("seed", 42))
    for ds in ["cifar10", "eurosat"]:
        try:
            verify_dataset(ds, cfg)
        except Exception as e:
            print(f"Error verifying {ds}: {e}")
