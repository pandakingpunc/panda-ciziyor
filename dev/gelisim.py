"""Eğitim grid'lerinden gelişim görseli: aynı tohumla seçilen sınıf satırı, adım adım.
    python dev/gelisim.py runs/final/samples docs
"""
import os
import sys

from PIL import Image, ImageDraw

kok, cikis = sys.argv[1], sys.argv[2]
os.makedirs(cikis, exist_ok=True)
ADIMLAR = [1000, 2000, 3000, 5000, 10000, 20000, 40000, 60000]
SATIR = {"kedi": 3, "at": 7, "gemi": 8}
K, P = 33, 1  # grid: 32 px + 1 px boşluk
OLCEK, ETIKET = 4, 150

for sinif, r in SATIR.items():
    satirlar = []
    for a in ADIMLAR:
        g = Image.open(os.path.join(kok, f"adim_{a:06d}.png")).convert("RGB")
        satirlar.append((a, g.crop((P, P + r * K, P + 8 * K, P + r * K + 32))))
    w = ETIKET + 8 * K * OLCEK
    h = len(satirlar) * (32 * OLCEK + 8)
    img = Image.new("RGB", (w, h), (6, 8, 10))
    d = ImageDraw.Draw(img)
    for i, (a, s) in enumerate(satirlar):
        y = i * (32 * OLCEK + 8)
        img.paste(s.resize((s.width * OLCEK, 32 * OLCEK), Image.NEAREST), (ETIKET, y))
        d.text((12, y + 56), f"{a:,} adim".replace(",", "."), fill=(155, 227, 106))
    img.save(os.path.join(cikis, f"gelisim-{sinif}.png"))

g = Image.open(os.path.join(kok, "adim_060000.png")).convert("RGB")
g.resize((g.width * 2, g.height * 2), Image.NEAREST).save(os.path.join(cikis, "ornek-60000.png"))
print("tamam")
