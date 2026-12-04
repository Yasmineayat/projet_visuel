"""Fonctions utilitaires : graine, device, grilles d'images."""
import random
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision.utils import make_grid


def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to01(x):
    """[-1,1] -> [0,1]"""
    return (x.clamp(-1, 1) + 1) / 2


def save_grid(x, path, nrow=8, title=None):
    """x: tenseur (N,3,H,W) dans [-1,1]."""
    g = make_grid(to01(x.detach().cpu()), nrow=nrow, padding=2)
    plt.figure(figsize=(nrow * 1.2, max(1, len(x) // nrow) * 1.2 + 0.4))
    plt.imshow(g.permute(1, 2, 0).numpy())
    plt.axis("off")
    if title:
        plt.title(title, fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
