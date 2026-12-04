"""Experiences d'utilite : classe rare + images synthetiques, et TSTR.

    python -m src.run_utility --config configs/utility.yaml
    python -m src.run_utility --config configs/utility.yaml --fake --quick
"""
import argparse
import os
import yaml
import torch
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import load_split, subsample, rare_class
from .classifier import train_classifier, evaluate
from .train_gen import load_generator, generate
from .utils import get_device, set_seed


def main(cfg, fake=False, quick=False):
    dev = get_device()
    out = cfg["out_dir"]
    os.makedirs(out, exist_ok=True)
    Xtr, ytr = load_split("train", cfg["size"], cfg["flag"], fake=fake)
    Xva, yva = load_split("val", cfg["size"], cfg["flag"], fake=fake)
    Xte, yte = load_split("test", cfg["size"], cfg["flag"], fake=fake)
    rc, counts = rare_class(ytr)
    Xtr, ytr = subsample(Xtr, ytr, 120 if quick else cfg["max_train"], 0, keep_class=rc)
    if quick:                                  # mini-test : verifie seulement que le code tourne
        Xva, yva, Xte, yte = Xva[:40], yva[:40], Xte[:40], yte[:40]
    nc = int(counts.numel())
    epochs = 1 if quick else cfg["clf_epochs"]
    seeds = cfg["seeds"][:1] if quick else cfg["seeds"]
    extras = cfg["extra_counts"][:2] if quick else cfg["extra_counts"]
    print(f"classe rare = {rc}, effectifs train = {counts.tolist()}")

    gens = {}
    for name, path in cfg["ckpts"].items():
        if os.path.exists(path):
            gens[name] = load_generator(path, dev)[0]
        else:
            print(f"[!] checkpoint absent : {path} (ignore)")

    rows = []
    def log(**kw):
        rows.append(kw); print(kw, flush=True)

    # ---------- 1) baseline + augmentation de la classe rare (reel + synthetique) ----------
    for gname in ["none"] + list(gens):
        for n_extra in extras:
            if gname == "none" and n_extra != 0:
                continue
            if gname != "none" and n_extra == 0:
                continue
            for seed in seeds:
                print(f"[run_utility] Augment: generator={gname}, extra={n_extra}, seed={seed}...", flush=True)
                set_seed(seed)
                X, y = Xtr, ytr
                if gname != "none":
                    labels = torch.full((n_extra,), rc, dtype=torch.long)
                    Xs = generate(gens[gname], labels, dev)
                    X, y = torch.cat([Xtr, Xs]), torch.cat([ytr, labels])   # SEULEMENT dans le train
                m = train_classifier(X, y, Xva, yva, dev, nc, rc, epochs,
                                     cfg["clf_batch_size"], cfg["clf_lr"], seed)
                log(experiment="augment", generator=gname, n_extra=n_extra, seed=seed,
                    **evaluate(m, Xte, yte, dev, rc, nc))

    # ---------- 2) TSTR : entrainer uniquement sur du synthetique, tester sur du reel ----------
    per_class = 8 if quick else cfg["tstr_per_class"]
    for gname, g in gens.items():
        for seed in seeds:
            print(f"[run_utility] TSTR: generator={gname}, per_class={per_class}, seed={seed}...", flush=True)
            set_seed(seed)
            labels = torch.arange(nc).repeat_interleave(per_class)
            Xs = generate(g, labels, dev)
            m = train_classifier(Xs, labels, Xva, yva, dev, nc, rc, epochs,
                                 cfg["clf_batch_size"], cfg["clf_lr"], seed)
            log(experiment="tstr", generator=gname, n_extra=per_class * nc, seed=seed,
                **evaluate(m, Xte, yte, dev, rc, nc))
    # reference TRTR (reel -> reel) = baseline "none" ci-dessus

    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/utility_runs.csv", index=False)
    metrics = ["acc", "bal_acc", "f1_macro", "rare_recall", "rare_f1"]
    summ = df.groupby(["experiment", "generator", "n_extra"])[metrics].agg(["mean", "std"]).round(3)
    summ.to_csv(f"{out}/utility_summary.csv")
    print(summ)

    # figure : rappel de la classe rare en fonction du nombre d'images ajoutees
    aug = df[df.experiment == "augment"]
    base = aug[aug.generator == "none"]
    plt.figure(figsize=(5, 3.5))
    if len(base):
        plt.axhline(base.rare_recall.mean(), color="k", ls="--", label="baseline (reel seul)")
    for gname in gens:
        s = aug[aug.generator == gname].groupby("n_extra").rare_recall.agg(["mean", "std"])
        if len(s):
            plt.errorbar(s.index, s["mean"], yerr=s["std"].fillna(0), marker="o", capsize=3, label=gname)
    plt.xlabel("images synthetiques ajoutees (classe rare)")
    plt.ylabel("rappel classe rare (test reel)")
    plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(f"{out}/rare_recall_vs_synthetic.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    main(yaml.safe_load(open(a.config)), a.fake, a.quick)
