"""Entrainement du CVAE ou du GAN conditionnel.

Exemples :
    python -m src.train_gen --model cvae --config configs/cvae.yaml
    python -m src.train_gen --model cgan --config configs/cgan.yaml
    python -m src.train_gen --model cvae --config configs/cvae.yaml --fake --epochs 1   # test rapide
"""
import argparse
import os
import time
import yaml
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from .data import load_split, subsample, rare_class
from .models import CVAE, Generator, Discriminator, cvae_loss
from .utils import set_seed, get_device, save_grid


def make_loader(X, y, batch_size, rare_boost=0.5):
    """Sur-echantillonnage doux des classes rares : poids = freq^(-rare_boost)."""
    counts = torch.bincount(y).float()
    w = (counts ** (-rare_boost))[y]
    sampler = WeightedRandomSampler(w, num_samples=len(y), replacement=True)
    return DataLoader(TensorDataset(X, y), batch_size=batch_size, sampler=sampler,
                      drop_last=True, num_workers=0)


def train(cfg, model_name, fake=False):
    set_seed(cfg["seed"])
    dev = get_device()
    X, y = load_split("train", cfg["size"], cfg["flag"], fake=fake)
    rc, counts = rare_class(y)
    X, y = subsample(X, y, cfg["max_train"], cfg["seed"], keep_class=rc)
    n_classes = int(counts.numel())
    print(f"[data] train={len(X)} classes={n_classes} classe rare={rc} effectifs={counts.tolist()}")
    loader = make_loader(X, y, cfg["batch_size"], cfg.get("rare_boost", 0.5))
    out = cfg["out_dir"]
    os.makedirs(out, exist_ok=True)
    fixed_y = torch.arange(n_classes).repeat_interleave(8).to(dev)
    t0 = time.time()
    log = []

    if model_name == "cvae":
        model = CVAE(n_classes, cfg["size"], cfg["z_dim"]).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        for ep in range(cfg["epochs"]):
            model.train()
            beta = cfg["beta"] * min(1.0, (ep + 1) / max(1, cfg["epochs"] // 5))  # warm-up KL
            tot = rec_t = kld_t = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(dev), yb.to(dev)
                recon, mu, lv = model(xb, yb)
                loss, rec, kld = cvae_loss(recon, xb, mu, lv, beta)
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item(); rec_t += rec.item(); kld_t += kld.item()
            n = len(loader)
            log.append(dict(epoch=ep + 1, loss=tot / n, rec=rec_t / n, kld=kld_t / n))
            print(f"ep {ep+1}/{cfg['epochs']} loss={tot/n:.2f} rec={rec_t/n:.2f} kld={kld_t/n:.2f}")
            if (ep + 1) % cfg.get("sample_every", 10) == 0 or ep + 1 == cfg["epochs"]:
                model.eval()
                save_grid(model.sample(fixed_y), f"{out}/cvae_samples_ep{ep+1}.png", nrow=8,
                          title="CVAE - une ligne par classe (synthetique)")
        ckpt = dict(model=model.state_dict(), kind="cvae", n_classes=n_classes, size=cfg["size"],
                    z_dim=cfg["z_dim"], rare_class=rc)
    else:
        base = cfg.get("base", 64)
        G = Generator(n_classes, cfg["size"], cfg["z_dim"], base=base).to(dev)
        D = Discriminator(n_classes, cfg["size"], base=base).to(dev)
        oG = torch.optim.Adam(G.parameters(), lr=cfg["lr_g"], betas=(0.0, 0.9))
        oD = torch.optim.Adam(D.parameters(), lr=cfg["lr_d"], betas=(0.0, 0.9))
        for ep in range(cfg["epochs"]):
            G.train(); D.train()
            ld = lg = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(dev), yb.to(dev)
                z = torch.randn(len(xb), cfg["z_dim"], device=dev)
                fake_x = G(z, yb)
                # --- discriminateur (perte hinge)
                d_loss = F.relu(1 - D(xb, yb)).mean() + F.relu(1 + D(fake_x.detach(), yb)).mean()
                oD.zero_grad(); d_loss.backward(); oD.step()
                # --- generateur
                g_loss = -D(fake_x, yb).mean()
                oG.zero_grad(); g_loss.backward(); oG.step()
                ld += d_loss.item(); lg += g_loss.item()
            n = len(loader)
            log.append(dict(epoch=ep + 1, d_loss=ld / n, g_loss=lg / n))
            print(f"ep {ep+1}/{cfg['epochs']} D={ld/n:.3f} G={lg/n:.3f}")
            if (ep + 1) % cfg.get("sample_every", 10) == 0 or ep + 1 == cfg["epochs"]:
                G.eval()
                save_grid(G.sample(fixed_y), f"{out}/cgan_samples_ep{ep+1}.png", nrow=8,
                          title="cGAN - une ligne par classe (synthetique)")
        ckpt = dict(model=G.state_dict(), kind="cgan", n_classes=n_classes, size=cfg["size"],
                    z_dim=cfg["z_dim"], base=base, rare_class=rc)

    torch.save(ckpt, f"{out}/{model_name}.pt")
    import pandas as pd
    pd.DataFrame(log).to_csv(f"{out}/{model_name}_log.csv", index=False)
    print(f"[done] {model_name} en {time.time()-t0:.0f}s -> {out}/{model_name}.pt")


def load_generator(path, device):
    """Recharge un generateur (CVAE ou cGAN) depuis un checkpoint."""
    ck = torch.load(path, map_location=device)
    if ck["kind"] == "cvae":
        m = CVAE(ck["n_classes"], ck["size"], ck["z_dim"])
    else:
        m = Generator(ck["n_classes"], ck["size"], ck["z_dim"], base=ck.get("base", 64))
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), ck


@torch.no_grad()
def generate(model, labels, device, batch=256):
    """Genere une image synthetique par etiquette. Retourne un tenseur CPU dans [-1,1]."""
    outs = []
    for i in range(0, len(labels), batch):
        yb = labels[i:i + batch].to(device)
        outs.append(model.sample(yb).cpu())
    return torch.cat(outs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cvae", "cgan"], required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.epochs:
        cfg["epochs"] = a.epochs
    train(cfg, a.model, fake=a.fake)
