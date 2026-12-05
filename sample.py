"""Eğitilmiş Panda'ya resim çizdir.

    python sample.py --class kedi --n 16
    python sample.py --class at --n 64 --ckpt runs/final/ema_040000.pt --w 5   # kendi eğittiğinle
    python sample.py --class hepsi --n 8          # her sınıftan 8'er
"""
import argparse
import os

import torch
from torchvision.utils import save_image

from model import CFG, SINIFLAR, MinikUNet, ddim_ornekle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--class", dest="sinif", default="kedi", help=", ".join(SINIFLAR) + " veya hepsi")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--ckpt", default="model/panda-ciziyor-60000.pt")
    ap.add_argument("--steps", type=int, default=50, help="DDIM adımı")
    ap.add_argument("--w", type=float, default=3.0, help="guidance gücü (0 = sınıfı umursama)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location=device)
    model = MinikUNet(**ck.get("cfg", CFG)).to(device).eval()
    model.load_state_dict(ck["ema"])

    if a.sinif == "hepsi":
        y = torch.arange(10, device=device).repeat_interleave(a.n)
        nrow = a.n
    else:
        if a.sinif not in SINIFLAR:
            raise SystemExit(f"bilinmeyen sınıf '{a.sinif}'. Seçenekler: {', '.join(SINIFLAR)}, hepsi")
        y = torch.full((a.n,), SINIFLAR.index(a.sinif), device=device)
        nrow = max(1, int(a.n ** 0.5))
    gen = torch.Generator(device=device).manual_seed(a.seed) if a.seed is not None else None
    x = ddim_ornekle(model, y, adim=a.steps, w=a.w, device=device, gen=gen)
    out = a.out or os.path.join("cizimler", f"{a.sinif}_{ck.get('step', 0)}.png")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    save_image((x + 1) / 2, out, nrow=nrow, padding=1)
    print(f"Panda {len(y)} tane '{a.sinif}' çizdi (adım {ck.get('step', '?')}): {out}")


if __name__ == "__main__":
    main()
