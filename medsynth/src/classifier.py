"""Entrainement et evaluation du classifieur (ResNet18) pour tester l'utilite des images."""
import copy
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, recall_score, balanced_accuracy_score, accuracy_score

from .models import Classifier


def _augment(x):
    """Retournements aleatoires (simples, peu risques en dermoscopie)."""
    if torch.rand(1) < 0.5:
        x = x.flip(3)
    if torch.rand(1) < 0.5:
        x = x.flip(2)
    return x


@torch.no_grad()
def predict(model, X, device, batch=64):
    model.eval()
    preds = []
    for i in range(0, len(X), batch):
        preds.append(model(X[i:i + batch].to(device)).argmax(1).cpu())
    return torch.cat(preds)


def evaluate(model, X, y, device, rare_cls, n_classes):
    p = predict(model, X, device).numpy()
    t = y.numpy()
    labels = list(range(n_classes))
    rec = recall_score(t, p, labels=labels, average=None, zero_division=0)
    f1 = f1_score(t, p, labels=labels, average=None, zero_division=0)
    return dict(
        acc=accuracy_score(t, p),
        bal_acc=balanced_accuracy_score(t, p),
        f1_macro=float(f1.mean()),
        rare_recall=float(rec[rare_cls]),
        rare_f1=float(f1[rare_cls]),
    )


def train_classifier(Xtr, ytr, Xval, yval, device, n_classes, rare_cls,
                     epochs=30, batch_size=128, lr=1e-3, seed=0):
    """Entraine et retourne le modele du meilleur epoch (F1 macro sur la validation REELLE)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Classifier(n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state = -1, None
    n = len(Xtr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n - batch_size + 1, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = _augment(Xtr[idx]).to(device), ytr[idx].to(device)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        m = evaluate(model, Xval, yval, device, rare_cls, n_classes)
        if m["f1_macro"] > best:
            best, best_state = m["f1_macro"], copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model
