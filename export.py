"""Seçilen checkpoint'in EMA ağırlıklarını tarayıcı için dışa aktarır.

    python export.py runs/final/ema_060000.pt

Çıktı: web/weights/panda-ciziyor.bin (float32 düz) + .json (tensör adı/şekil/ofset)
       web/weights/parity.json (JS motoru için eşlik testi: aynı girdi -> PyTorch çıktısı)
"""
import json
import os
import sys

import numpy as np
import torch

from model import CFG, MinikUNet, parametre_say


def main():
    yol = sys.argv[1] if len(sys.argv) > 1 else "runs/final/last.pt"
    ck = torch.load(yol, map_location="cpu")
    cfg = ck.get("cfg", CFG)
    m = MinikUNet(**cfg).eval()
    m.load_state_dict(ck["ema"])
    os.makedirs("web/weights", exist_ok=True)

    tens, parcalar, off = {}, [], 0
    for k, v in m.state_dict().items():
        a = v.float().numpy().ravel()
        tens[k] = {"shape": list(v.shape), "off": off}
        parcalar.append(a)
        off += a.size
    flat = np.concatenate(parcalar).astype(np.float32)
    flat.tofile("web/weights/panda-ciziyor.bin")
    meta = {"cfg": {"ch": list(cfg["ch"]), "tdim": cfg["tdim"], "edim": cfg["edim"], "groups": cfg["groups"]},
            "tensors": tens, "params": int(parametre_say(m)), "step": int(ck.get("step", 0)),
            "kaynak": os.path.basename(yol)}
    with open("web/weights/panda-ciziyor.json", "w", encoding="utf-8") as f:
        json.dump(meta, f)

    # eşlik testi: sabit girdi
    g = torch.Generator().manual_seed(7)
    x = torch.randn(1, 3, 32, 32, generator=g)
    vakalar = []
    for t, y in [(999, 3), (500, 10), (37, 7)]:
        with torch.no_grad():
            e = m(x, torch.tensor([float(t)]), torch.tensor([y]))
        vakalar.append({"t": t, "y": y, "out": e.numpy().ravel().tolist()})
    with open("web/weights/parity.json", "w") as f:
        json.dump({"x": x.numpy().ravel().tolist(), "cases": vakalar}, f)
    print(f"dışa aktarıldı: {meta['params']:,} parametre, adım {meta['step']} -> web/weights/")


if __name__ == "__main__":
    main()
