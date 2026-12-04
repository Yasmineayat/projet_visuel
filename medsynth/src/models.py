"""Modeles : CVAE, GAN conditionnel (generateur + discriminateur), classifieur."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from torchvision.models import resnet18


def _n_up(size):
    return int(math.log2(size // 4))  # 64 -> 4 ; 128 -> 5


# ----------------------------------------------------------------- CVAE
class CVAE(nn.Module):
    def __init__(self, n_classes=7, size=64, z_dim=128, base=32):
        super().__init__()
        self.n_classes, self.size, self.z_dim = n_classes, size, z_dim
        n = _n_up(size)
        chs = [base * min(2 ** i, 8) for i in range(n)]
        enc, c_in = [], 3 + n_classes
        for c in chs:
            enc += [nn.Conv2d(c_in, c, 4, 2, 1), nn.BatchNorm2d(c), nn.LeakyReLU(0.2, True)]
            c_in = c
        self.enc = nn.Sequential(*enc)
        self.feat = chs[-1] * 4 * 4
        self.mu = nn.Linear(self.feat, z_dim)
        self.logvar = nn.Linear(self.feat, z_dim)
        self.fc = nn.Linear(z_dim + n_classes, self.feat)
        self.c_last = chs[-1]
        dec = []
        rev = chs[::-1]
        for i, c in enumerate(rev):
            c_out = rev[i + 1] if i + 1 < len(rev) else base
            dec += [nn.ConvTranspose2d(c, c_out, 4, 2, 1), nn.BatchNorm2d(c_out), nn.ReLU(True)]
        dec += [nn.Conv2d(base, 3, 3, 1, 1), nn.Tanh()]
        self.dec = nn.Sequential(*dec)

    def encode(self, x, y):
        oh = F.one_hot(y, self.n_classes).float()[:, :, None, None].expand(-1, -1, self.size, self.size)
        h = self.enc(torch.cat([x, oh], 1)).flatten(1)
        return self.mu(h), self.logvar(h)

    def decode(self, z, y):
        oh = F.one_hot(y, self.n_classes).float()
        h = self.fc(torch.cat([z, oh], 1)).view(-1, self.c_last, 4, 4)
        return self.dec(h)

    def forward(self, x, y):
        mu, logvar = self.encode(x, y)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z, y), mu, logvar

    @torch.no_grad()
    def sample(self, y, temperature=1.0):
        z = torch.randn(len(y), self.z_dim, device=y.device) * temperature
        return self.decode(z, y)


def cvae_loss(recon, x, mu, logvar, beta=1.0):
    rec = F.l1_loss(recon, x, reduction="sum") / x.size(0)
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
    return rec + beta * kld, rec, kld


# ----------------------------------------------------------------- cGAN
class Generator(nn.Module):
    def __init__(self, n_classes=7, size=64, z_dim=128, base=64):
        super().__init__()
        self.n_classes, self.z_dim = n_classes, z_dim
        n = _n_up(size)
        chs = [base * min(2 ** (n - 1 - i), 8) for i in range(n)]  # decroissant
        self.emb = nn.Embedding(n_classes, z_dim)
        self.fc = nn.Linear(z_dim, chs[0] * 4 * 4)
        self.c0 = chs[0]
        layers = []
        for i, c in enumerate(chs):
            c_out = chs[i + 1] if i + 1 < len(chs) else base
            layers += [nn.ConvTranspose2d(c, c_out, 4, 2, 1), nn.BatchNorm2d(c_out), nn.ReLU(True)]
        layers += [nn.Conv2d(base, 3, 3, 1, 1), nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def forward(self, z, y):
        h = self.fc(z * self.emb(y)).view(-1, self.c0, 4, 4)
        return self.net(h)

    @torch.no_grad()
    def sample(self, y):
        z = torch.randn(len(y), self.z_dim, device=y.device)
        return self(z, y)


class Discriminator(nn.Module):
    """Discriminateur a projection (Miyato & Koyama) avec spectral norm."""
    def __init__(self, n_classes=7, size=64, base=64):
        super().__init__()
        n = _n_up(size)
        chs = [base * min(2 ** i, 8) for i in range(n)]
        layers, c_in = [], 3
        for c in chs:
            layers += [spectral_norm(nn.Conv2d(c_in, c, 4, 2, 1)), nn.LeakyReLU(0.2, True)]
            c_in = c
        self.net = nn.Sequential(*layers)
        self.lin = spectral_norm(nn.Linear(chs[-1] * 4 * 4, 1))
        self.emb = spectral_norm(nn.Embedding(n_classes, chs[-1] * 4 * 4))

    def forward(self, x, y):
        h = self.net(x).flatten(1)
        return self.lin(h).squeeze(1) + (self.emb(y) * h).sum(1)


# ----------------------------------------------------------------- classifieur
class Classifier(nn.Module):
    """ResNet18 adapte aux petites images (pas de maxpool, conv1 3x3)."""
    def __init__(self, n_classes=7):
        super().__init__()
        m = resnet18(weights=None)
        m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        m.maxpool = nn.Identity()
        self.fc_in = m.fc.in_features
        m.fc = nn.Identity()
        self.backbone = m
        self.head = nn.Linear(self.fc_in, n_classes)

    def features(self, x):
        return self.backbone(x)

    def forward(self, x):
        return self.head(self.backbone(x))
