"""Panda Çiziyor: minik, sınıf koşullu U-Net (DDPM).

Mimari bilerek basit tutuldu: dikkat (attention) katmanı yok, sadece conv + GroupNorm + SiLU.
Böylece aynı ağ tarayıcıda saf JavaScript ile birebir çalıştırılabiliyor (web/engine.js).
Bu dosyadaki her değişiklik engine.js'e de yansıtılmalı.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# CIFAR-10 sırası. 10 = "boş" sınıf (classifier-free guidance için)
SINIFLAR = ["ucak", "araba", "kus", "kedi", "geyik", "kopek", "kurbaga", "at", "gemi", "kamyon"]
BOS_SINIF = 10

CFG = dict(ch=(32, 64, 128), tdim=128, edim=256, groups=8)


def zaman_gomme(t, dim):
    """Sinüzoidal zaman gömmesi. t: (B,) float. JS'de aynı formül var."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(a), torch.cos(a)], dim=1)


class ResBlok(nn.Module):
    def __init__(self, cin, cout, edim, groups):
        super().__init__()
        self.n1 = nn.GroupNorm(groups, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.e = nn.Linear(edim, cout)
        self.n2 = nn.GroupNorm(groups, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else None

    def forward(self, x, emb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.e(emb)[:, :, None, None]  # emb zaten SiLU'dan geçmiş geliyor
        h = self.c2(F.silu(self.n2(h)))
        return h + (self.skip(x) if self.skip is not None else x)


class MinikUNet(nn.Module):
    def __init__(self, ch=(32, 64, 128), tdim=128, edim=256, groups=8):
        super().__init__()
        c0, c1, c2 = ch
        self.tdim = tdim
        self.t1 = nn.Linear(tdim, edim)
        self.t2 = nn.Linear(edim, edim)
        self.sinif = nn.Embedding(11, edim)

        self.giris = nn.Conv2d(3, c0, 3, padding=1)
        # aşağı
        self.d0 = ResBlok(c0, c0, edim, groups)            # 32x32
        self.ds0 = nn.Conv2d(c0, c1, 3, stride=2, padding=1)  # -> 16x16
        self.d1 = ResBlok(c1, c1, edim, groups)            # 16x16
        self.ds1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)  # -> 8x8
        self.d2 = ResBlok(c2, c2, edim, groups)            # 8x8
        # orta
        self.m1 = ResBlok(c2, c2, edim, groups)
        self.m2 = ResBlok(c2, c2, edim, groups)
        # yukarı
        self.u2 = ResBlok(c2 * 2, c2, edim, groups)        # 8x8, d2 ile birleşir
        self.us1 = nn.Conv2d(c2, c1, 1)                    # en yakın komşu büyütme sonrası kanal azalt
        self.u1 = ResBlok(c1 * 2, c1, edim, groups)        # 16x16, d1 ile
        self.us0 = nn.Conv2d(c1, c0, 1)
        self.u0 = ResBlok(c0 * 2, c0, edim, groups)        # 32x32, d0 ile
        self.cn = nn.GroupNorm(groups, c0)
        self.cikis = nn.Conv2d(c0, 3, 3, padding=1)
        nn.init.zeros_(self.cikis.weight)
        nn.init.zeros_(self.cikis.bias)

    def forward(self, x, t, y):
        emb = self.t2(F.silu(self.t1(zaman_gomme(t, self.tdim)))) + self.sinif(y)
        emb = F.silu(emb)
        h = self.giris(x)
        s0 = self.d0(h, emb)
        s1 = self.d1(self.ds0(s0), emb)
        s2 = self.d2(self.ds1(s1), emb)
        h = self.m2(self.m1(s2, emb), emb)
        h = self.u2(torch.cat([h, s2], 1), emb)
        h = self.us1(F.interpolate(h, scale_factor=2, mode="nearest"))
        h = self.u1(torch.cat([h, s1], 1), emb)
        h = self.us0(F.interpolate(h, scale_factor=2, mode="nearest"))
        h = self.u0(torch.cat([h, s0], 1), emb)
        return self.cikis(F.silu(self.cn(h)))


# ---- difüzyon takvimi ----
T = 1000


def takvim(device="cpu"):
    betas = torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
    abar = torch.cumprod(1 - betas, 0)
    return abar.float().to(device)


@torch.no_grad()
def ddim_ornekle(model, y, adim=50, w=3.0, device="cuda", gen=None, ara=None):
    """DDIM (eta=0) + classifier-free guidance. y: (B,) sınıf indeksleri. Çıktı [-1,1]."""
    abar = takvim(device)
    B = y.shape[0]
    x = torch.randn(B, 3, 32, 32, device=device, generator=gen)
    ts = torch.linspace(T - 1, 0, adim).round().long().tolist()
    bos = torch.full_like(y, BOS_SINIF)
    for i, t in enumerate(ts):
        tt = torch.full((B,), t, device=device, dtype=torch.float32)
        e = model(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([y, bos]))
        ec, eu = e.chunk(2)
        eps = eu + w * (ec - eu)
        a = abar[t]
        a_prev = abar[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=device)
        x0 = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)
        eps = (x - a.sqrt() * x0) / (1 - a).sqrt()  # kırpılmış x0 ile tutarlı gürültü
        x =a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
        if ara is not None:
            ara(i, x0)
    return x


def parametre_say(m):
    return sum(p.numel() for p in m.parameters())
