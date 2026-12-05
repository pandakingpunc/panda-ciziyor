# Panda Çiziyor

**Dünyanın en kötü görsel üretim modeli.** [Panda doğuyor](https://github.com/pandakingpunc/panda-doguyor)'un kardeşi:
Panda konuşmayı öğrenmişti, şimdi çizmeyi öğreniyor. Pek beceremiyor.

👉 **Dene:** https://pandakingpunc.github.io/panda-ciziyor/ (ya da `index.html`'i indirip çift tıkla, internet gerekmez)

Sınıf seç (uçak, araba, kuş, kedi, geyik, köpek, kurbağa, at, gemi, kamyon), Panda saf gürültüden başlayıp adım adım
temizleyerek 32×32 piksellik bir “resim” çıkarsın. Çizerken her adımı canlı görürsün: önce renkli bir leke, sonra biraz
daha belirgin bir leke.

![60.000 adım sonunda her satır bir sınıf: uçak, araba, kuş, kedi, geyik, köpek, kurbağa, at, gemi, kamyon](docs/ornek-60000.png)

### Leke nasıl kedimsi leke oldu

Aynı başlangıç gürültüsüyle, eğitimin farklı anlarında Panda'dan istenen 8 kedi. 1.000 adımda renkli kar,
2.000'de leke, 10.000'de kahverengi leke, 60.000'de… daha kendinden emin kahverengi leke.

![Kedi satırının eğitim boyunca değişimi](docs/gelisim-kedi.png)

Atlar ve gemiler daha şanslı: [at](docs/gelisim-at.png) · [gemi](docs/gelisim-gemi.png).

## Sonuçlar

- 60.000 adım, batch 128, RTX 4060'ta **37 dakika** (~27 adım/sn). Son kayıp ~0,028.
- Uçak, araba, at, gemi, kamyon çoğunlukla tanınıyor. Kedi, köpek, kuş ve geyik çoğunlukla “doğru renkte leke”.
  Bacak sayısı garanti edilmez.
- Tarayıcıda (masaüstü, 4 Worker) 25 adımlık DDIM ile 4 resim ~6 saniye. Bir ileri geçiş ~90 ms.

## Ne var içinde

- **Model:** sınıf koşullu minik bir difüzyon modeli (DDPM). Dikkat katmanı olmayan basit bir U-Net:
  kanallar 32/64/128, GroupNorm + SiLU, sinüzoidal zaman gömmesi, 10 sınıf + classifier-free guidance için 1 “boş” sınıf.
  **1.992.483 parametre** (float16'da ~4 MB).
- **Veri:** CIFAR-10 eğitim kümesi (50.000 resim, 32×32).
- **Eğitim:** 1000 adımlı lineer beta takvimi, gürültü (ε) tahmini, AdamW, bf16, EMA. RTX 4060'ta eğitildi.
- **Örnekleme:** DDIM (10/25/50 adım) + classifier-free guidance (“İnat” kaydırıcısı).
- **Tarayıcı:** hazır kütüphane yok. U-Net ve DDIM döngüsü düz JavaScript ile yazıldı (`web/engine.js`),
  Web Worker'larda paralel çalışıyor. Ağırlıklar sayfaya gömülü (float16, base64). Tek dosya: `index.html`.
  JS motorunun çıktısı PyTorch ile karşılaştırılarak doğrulandı (en büyük fark ~2·10⁻⁶).

## Kurulum (Windows)

Python 3.10–3.12 ve NVIDIA ekran kartı (CUDA) önerilir. CPU'da da çalışır ama eğitim çok yavaş olur.

```powershell
py -3.12 -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

```powershell
.\.venv\Scripts\python.exe -m pip install numpy
```

## Eğitim

Önce kısa bir duman testi (kayıp düşüyor mu, grid kaydediliyor mu):

```powershell
.\.venv\Scripts\python.exe train.py --steps 200 --out runs/smoke --grid 200 --ckpt 200 --warmup 50 --lr 1e-3
```

Tam eğitim (CIFAR-10 ilk çalıştırmada `data/` klasörüne kendisi iner, ~170 MB):

```powershell
.\.venv\Scripts\python.exe train.py --steps 60000 --lr 3e-4 --out runs/final --grid 1000 --ckpt 2000
```

- Her 1000 adımda `runs/final/samples/adim_XXXXXX.png` kaydedilir: her satır bir sınıf, aynı tohumla, böylece
  “leke”den “kedimsi leke”ye geçişi izleyebilirsin.
- Her 2000 adımda `last.pt` (devam için) ve `ema_XXXXXX.pt` (o anki model) kaydedilir.
- Elektrik kesilirse aynı komuta `--resume` ekle, kaldığı yerden devam eder.

## Çizdirme

Eğitilmiş model repoda: `model/panda-ciziyor-60000.pt` (EMA ağırlıkları, ~8 MB). Eğitmeden direkt çizdirebilirsin:

```powershell
.\.venv\Scripts\python.exe sample.py --class kedi --n 16
```

```powershell
.\.venv\Scripts\python.exe sample.py --class hepsi --n 8 --ckpt runs/final/ema_060000.pt --w 5
```

Sınıflar: `ucak, araba, kus, kedi, geyik, kopek, kurbaga, at, gemi, kamyon` (veya `hepsi`). `--w` guidance gücü,
`--steps` DDIM adımı. Çıktı `cizimler/` klasörüne gider.

## Tarayıcı sayfasını yeniden üretmek

Node 18+ yeter, `npm install` yok.

```powershell
.\.venv\Scripts\python.exe export.py runs/final/ema_060000.pt
```

```powershell
node dev/parity.mjs
```

```powershell
node build.mjs
```

`export.py` ağırlıkları `web/weights/` altına yazar, `dev/parity.mjs` JS motorunu PyTorch çıktısıyla karşılaştırır,
`build.mjs` her şeyi tek `index.html`'e gömer.

## Dosyalar

| Dosya | Ne yapar |
| --- | --- |
| `model.py` | U-Net, difüzyon takvimi, DDIM örnekleyici |
| `train.py` | eğitim (duman testi, ara kayıt, grid, `--resume`) |
| `sample.py` | Türkçe sınıf adlarıyla çizdirme |
| `export.py` | ağırlıkları tarayıcı için dışa aktarma + eşlik testi verisi |
| `web/engine.js` | U-Net + DDIM'in saf JavaScript karşılığı |
| `web/app.js`, `web/template.html`, `web/style.css` | arayüz |
| `build.mjs` | tek dosya `index.html` üretir |
| `model/panda-ciziyor-60000.pt` | eğitilmiş model (PyTorch) |
| `web/weights/panda-ciziyor.bin` + `.json` | aynı model, tarayıcı için düz float32 |
| `dev/parity.mjs`, `dev/gelisim.py` | JS–PyTorch eşlik testi, gelişim görseli |

## Lisans

Kod: **Apache License 2.0** ([`LICENSE`](LICENSE)). Model CIFAR-10 ile eğitildi
(Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009).
