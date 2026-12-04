"""Qualite (FID/KID) + test de memorisation + figure de comparaison des generateurs.

    python -m src.run_eval_gen --config configs/utility.yaml
"""
import argparse
import json
import os
import yaml
import torch

from .data import load_split, subsample, rare_class
from .train_gen import load_generator, generate
from .metrics import fid_kid, memorization_report
from .utils import get_device, save_grid, set_seed


def main(cfg, fake=False, n_gen=1000, skip_fid=False):
    dev = get_device()
    out = cfg["out_dir"]
    os.makedirs(out, exist_ok=True)
    set_seed(0)
    Xtr, ytr = load_split("train", cfg["size"], cfg["flag"], fake=fake)
    Xte, yte = load_split("test", cfg["size"], cfg["flag"], fake=fake)
    rc, counts = rare_class(ytr)
    Xtr, ytr = subsample(Xtr, ytr, cfg["max_train"], 0, keep_class=rc)
    nc = int(counts.numel())
    report = {}
    # figure comparative : meme classes, meme ordre, 8 images par classe
    rows = [("reel", torch.cat([Xtr[ytr == c][:8] for c in range(nc)]))]
    for name, path in cfg["ckpts"].items():
        if not os.path.exists(path):
            continue
        g, _ = load_generator(path, dev)
        labels = torch.arange(nc).repeat_interleave(8)
        rows.append((name, generate(g, labels, dev)))
        # tirage de n_gen images respectant les proportions du jeu reel
        lab = ytr[torch.randperm(len(ytr))[:n_gen]]
        fake_imgs = generate(g, lab, dev)
        r = {}
        if not skip_fid:
            try:
                r.update(fid_kid(Xte, fake_imgs, dev))
            except Exception as e:
                print("FID/KID indisponible :", e)
        r.update(memorization_report(fake_imgs, Xtr, Xte, f"{out}/memorization_{name}.png"))
        # memorisation restreinte a la classe rare
        rare_imgs = generate(g, torch.full((200,), rc, dtype=torch.long), dev)
        r["rare_class_memorization"] = memorization_report(
            rare_imgs, Xtr[ytr == rc], Xte[yte == rc] if (yte == rc).sum() > 5 else Xte,
            f"{out}/memorization_rare_{name}.png")
        report[name] = r
        print(name, r)
    save_grid(torch.cat([x for _, x in rows]), f"{out}/comparison_real_cvae_cgan.png", nrow=8,
              title="Lignes : " + " | ".join(n for n, _ in rows) + "  (une ligne par classe, 1 bloc/modele)")
    json.dump(report, open(f"{out}/generation_eval.json", "w"), indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--skip_fid", action="store_true")
    a = ap.parse_args()
    main(yaml.safe_load(open(a.config)), a.fake, skip_fid=a.skip_fid)
