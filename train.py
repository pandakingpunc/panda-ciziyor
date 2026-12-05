"""Panda Çiziyor eğitimi: CIFAR-10 üzerinde sınıf koşullu minik DDPM.

    python train.py --steps 200 --out runs/smoke          # kısa duman testi
    python train.py --steps 60000 --out runs/final        # tam eğitim
    python train.py --steps 60000 --out runs/final --resume

Her --ckpt adımda ara kayıt (last.pt), her --grid adımda samples/ altına örnek grid.
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F
import torchvision
from torchvision.utils import save_image

from model import CFG, SINIFLAR, BOS_SINIF, T, MinikUNet, takvim, ddim_ornekle, parametre_say


def cifar_yukle(kok, device):
    ds = torchvision.datasets.CIFAR10(kok, train=True, download=True)
    x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()  # uint8 N,3,32,32
    y = torch.tensor(ds.targets, dtype=torch.long)
    return x.to(device), y.to(device)


def grid_kaydet(ema, yol, device, adim=50, w=3.0):
    # her sınıftan 8 örnek: 10 satır x 8 sütun, sabit tohum (gelişim karşılaştırılabilsin)
    g = torch.Generator(device=device).manual_seed(1234)
    y = torch.arange(10, device=device).repeat_interleave(8)
    ema.eval()
    x = ddim_ornekle(ema, y, adim=adim, w=w, device=device, gen=g)
    save_image((x + 1) / 2, yol, nrow=8, padding=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--p_uncond", type=float, default=0.1)
    ap.add_argument("--out", default="runs/final")
    ap.add_argument("--data", default="data")
    ap.add_argument("--ckpt", type=int, default=2000)
    ap.add_argument("--grid", type=int, default=2000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(os.path.join(a.out, "samples"), exist_ok=True)

    X, Y = cifar_yukle(a.data, device)
    model = MinikUNet(**CFG).to(device).to(memory_format=torch.channels_last)
    ema = MinikUNet(**CFG).to(device)
    ema.load_state_dict(model.state_dict())
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    abar = takvim(device)

    adim0 = 0
    son = os.path.join(a.out, "last.pt")
    if a.resume and os.path.exists(son):
        ck = torch.load(son, map_location=device)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        adim0 = ck["step"]
        torch.set_rng_state(ck["rng"])
        print(f"devam: adım {adim0}")

    n_param = parametre_say(model)
    print(f"cihaz: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'})")
    print(f"parametre: {n_param:,} (fp16 ~{n_param * 2 / 1e6:.1f} MB)")
    print(f"veri: {X.shape[0]} resim, batch {a.bs}, hedef {a.steps} adım")

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        p = (s - a.warmup) / max(1, a.steps - a.warmup)
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))

    log = open(os.path.join(a.out, "log.jsonl"), "a", encoding="utf-8")
    t_bas = time.time()
    kayip_top, kayip_n = 0.0, 0
    model.train()
    for s in range(adim0, a.steps):
        idx = torch.randint(0, X.shape[0], (a.bs,), device=device)
        x0 = X[idx].float() / 127.5 - 1
        flip = torch.rand(a.bs, device=device) < 0.5
        x0 = torch.where(flip[:, None, None, None], x0.flip(3), x0)
        x0 = x0.contiguous(memory_format=torch.channels_last)
        y = Y[idx].clone()
        y[torch.rand(a.bs, device=device) < a.p_uncond] = BOS_SINIF
        t = torch.randint(0, T, (a.bs,), device=device)
        eps = torch.randn_like(x0)
        ab = abar[t][:, None, None, None]
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps

        for g in opt.param_groups:
            g["lr"] = lr_at(s)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            pred = model(xt, t.float(), y)
        loss = F.mse_loss(pred.float(), eps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            d = min(a.ema, (1 + s) / (10 + s))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - d)

        kayip_top += loss.item() if (s % 50 == 0 or s == a.steps - 1) else 0.0
        kayip_n += 1 if (s % 50 == 0 or s == a.steps - 1) else 0
        adim = s + 1
        if adim % 100 == 0 or adim == a.steps:
            gecen = time.time() - t_bas
            hiz = (adim - adim0) / gecen
            kalan = (a.steps - adim) / hiz
            ort = kayip_top / max(1, kayip_n)
            print(f"adım {adim:6d}/{a.steps}  kayıp {ort:.4f}  lr {lr_at(s):.2e}  {hiz:.1f} adım/sn  kalan ~{kalan/60:.0f} dk", flush=True)
            log.write(json.dumps({"step": adim, "loss": round(ort, 5), "lr": lr_at(s), "sec": round(gecen, 1)}) + "\n")
            log.flush()
            kayip_top, kayip_n = 0.0, 0
        if adim % a.grid == 0 or adim == a.steps:
            yol = os.path.join(a.out, "samples", f"adim_{adim:06d}.png")
            grid_kaydet(ema, yol, device)
            model.train()
            print(f"  grid: {yol}", flush=True)
        if adim % a.ckpt == 0 or adim == a.steps:
            ck = {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                  "step": adim, "rng": torch.get_rng_state(), "cfg": CFG}
            torch.save(ck, son + ".tmp")
            os.replace(son + ".tmp", son)
            torch.save({"ema": ema.state_dict(), "step": adim, "cfg": CFG},
                       os.path.join(a.out, f"ema_{adim:06d}.pt"))
    print(f"bitti: {(time.time() - t_bas) / 60:.1f} dk")


if __name__ == "__main__":
    main()
