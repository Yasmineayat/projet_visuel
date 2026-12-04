"""Chargement de MedMNIST+ (DermaMNIST par defaut).

Les images sont renvoyees sous forme de tenseurs float32 dans [-1, 1], forme (N, 3, H, W).
Le mode `fake=True` genere des donnees aleatoires desequilibrees pour tester le code
sans telechargement (utile pour verifier le pipeline).
"""
import os
import numpy as np
import torch

DERMA_CLASSES = [
    "actinic keratoses", "basal cell carcinoma", "benign keratosis",
    "dermatofibroma", "melanoma", "melanocytic nevi", "vascular lesions",
]


def _fake(split, size, n_classes=7):
    rng = np.random.RandomState({"train": 0, "val": 1, "test": 2}[split])
    n = {"train": 700, "val": 100, "test": 200}[split]
    p = np.array([0.1, 0.12, 0.15, 0.03, 0.15, 0.4, 0.05])
    y = rng.choice(n_classes, size=n, p=p / p.sum())
    X = rng.rand(n, size, size, 3).astype("float32")
    X += y[:, None, None, None] * 0.05  # signal faible lie a la classe
    return np.clip(X, 0, 1), y


def load_split(split="train", size=64, flag="dermamnist", root=None, fake=False):
    if root is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cand = os.path.join(base_dir, "data", "raw")
        if os.path.exists(cand):
            root = cand
        elif os.path.exists("data/raw"):
            root = "data/raw"
        else:
            root = cand
    if fake:
        X, y = _fake(split, size)
        X = torch.from_numpy(X).permute(0, 3, 1, 2)
    else:
        import medmnist
        from medmnist import INFO
        cls = getattr(medmnist, INFO[flag]["python_class"])
        os.makedirs(root, exist_ok=True)
        ds = cls(split=split, download=True, size=size, root=root)
        X = torch.from_numpy(ds.imgs).float() / 255.0
        if X.ndim == 3:                       # niveaux de gris -> 3 canaux
            X = X.unsqueeze(-1).repeat(1, 1, 1, 3)
        X = X.permute(0, 3, 1, 2)
        y = ds.labels.squeeze().astype("int64")
    X = X * 2 - 1
    return X.float(), torch.from_numpy(np.asarray(y)).long()


def subsample(X, y, max_n=10000, seed=0, keep_class=None):
    """Sous-echantillonnage aleatoire ; garde toutes les images de `keep_class`."""
    if len(X) <= max_n:
        return X, y
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(X), generator=g)
    if keep_class is not None:
        keep = (y == keep_class).nonzero().squeeze(1)
        others = idx[~torch.isin(idx, keep)][: max_n - len(keep)]
        idx = torch.cat([keep, others])
    else:
        idx = idx[:max_n]
    return X[idx], y[idx]


def rare_class(y):
    counts = torch.bincount(y)
    return int(counts.argmin()), counts
