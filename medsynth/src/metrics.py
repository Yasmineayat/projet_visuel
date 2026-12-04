"""Metriques de qualite et de memorisation des images generees."""
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .utils import to01


def fid_kid(real, fake, device, max_n=2000):
    """FID et KID (torchmetrics). real/fake dans [-1,1], forme (N,3,H,W).

    Attention : le FID est biaise avec peu d'images -> comparer des modeles avec le MEME nombre
    d'images generees. Le KID est plus fiable sur petits echantillons.
    """
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.kid import KernelInceptionDistance
    n = min(len(real), len(fake), max_n)
    r, f = to01(real[:n]), to01(fake[:n])
    fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
    kid = KernelInceptionDistance(subset_size=min(100, n), normalize=True).to(device)
    for i in range(0, n, 100):
        for met in (fid, kid):
            met.update(r[i:i + 100].to(device), real=True)
            met.update(f[i:i + 100].to(device), real=False)
    kid_mean, kid_std = kid.compute()
    return dict(fid=float(fid.compute()), kid=float(kid_mean), kid_std=float(kid_std))


def _nn_dist(A, B, chunk=256):
    """Distance L2 (par pixel) du plus proche voisin de chaque element de A dans B."""
    a = A.flatten(1)
    b = B.flatten(1)
    dists, idxs = [], []
    for i in range(0, len(a), chunk):
        d = torch.cdist(a[i:i + chunk], b) / a.shape[1] ** 0.5
        m, j = d.min(1)
        dists.append(m); idxs.append(j)
    return torch.cat(dists), torch.cat(idxs)


def memorization_report(fake, train, test, save_path=None, k=8, percentile=5):
    """Test de copie : un modele qui recopie produit des images TRES proches d'une image d'entrainement.

    Reference : distance (test reel -> entrainement). On compte la part d'images generees dont la
    distance est inferieure au `percentile`-eme percentile de cette reference.
    """
    d_fake, idx_fake = _nn_dist(fake, train)
    d_test, _ = _nn_dist(test, train)
    thr = float(np.percentile(d_test.numpy(), percentile))
    res = dict(
        nn_fake_median=float(d_fake.median()),
        nn_test_median=float(d_test.median()),
        threshold=thr,
        frac_below_threshold=float((d_fake < thr).float().mean()),
    )
    if save_path:
        order = d_fake.argsort()[:k]
        fig, ax = plt.subplots(2, k, figsize=(k * 1.3, 3.0))
        for c, o in enumerate(order):
            ax[0, c].imshow(to01(fake[o]).permute(1, 2, 0)); ax[0, c].axis("off")
            ax[1, c].imshow(to01(train[idx_fake[o]]).permute(1, 2, 0)); ax[1, c].axis("off")
            ax[0, c].set_title(f"{d_fake[o]:.3f}", fontsize=7)
        ax[0, 0].text(-0.1, 0.5, "genere", transform=ax[0, 0].transAxes, rotation=90, va="center", ha="right")
        ax[1, 0].text(-0.1, 0.5, "plus proche\nentrainement", transform=ax[1, 0].transAxes,
                      rotation=90, va="center", ha="right", fontsize=7)
        plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()
    return res
