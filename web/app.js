// Panda Çiziyor arayüzü. Ağırlıkları açar, işçi (Web Worker) havuzu kurar, çizimi canlı gösterir.
(function () {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const VERI = window.PANDA_VERI; // build.mjs gömer: { meta, f16 (base64) }

  const SINIF = [
    ['ucak', 'Uçak', '✈️'], ['araba', 'Araba', '🚗'], ['kus', 'Kuş', '🐦'], ['kedi', 'Kedi', '🐱'], ['geyik', 'Geyik', '🦌'],
    ['kopek', 'Köpek', '🐶'], ['kurbaga', 'Kurbağa', '🐸'], ['at', 'At', '🐴'], ['gemi', 'Gemi', '🚢'], ['kamyon', 'Kamyon', '🚚'],
  ];
  const YORUM_CIZERKEN = [
    'Panda fırçayı ısırıyor…', 'Gürültüye kısık gözlerle bakıyor…', 'Bir şey görüyor gibi. Ya da görmüyor.',
    'Renkleri karıştırıyor, emin değil.', 'Bambu molası yok, çalışıyor.', 'Leke belirginleşiyor. Hâlâ leke.',
    'Kenarları düzeltmeye çalışıyor. Çalışıyor diyelim.', 'Burası kulak olabilir. Ya da tekerlek.',
  ];
  const YORUM_BITTI = {
    ucak: 'Uçak. Kanatları hayal gücüne bırakıldı.', araba: 'Araba. Tekerlek sayısı tartışmaya açık.',
    kus: 'Kuş. Uçuyor mu, düşüyor mu, belli değil.', kedi: 'Kedi. Kahverengi bir leke ama içten bir leke.',
    geyik: 'Geyik. Ormanda bir şey duruyor, o.', kopek: 'Köpek. Kediden farkını Panda da bilmiyor.',
    kurbaga: 'Kurbağa. Yeşil bir yumru, olabilir.', at: 'At. Bacak sayısı: evet.',
    gemi: 'Gemi. Mavi bir şeyin üstünde bir şey.', kamyon: 'Kamyon. Arabanın abisi, daha köşeli leke.',
  };

  // ---- float16 -> float32 ----
  function f16coz(b64) {
    const bin = atob(b64), n = bin.length >> 1, out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const h = bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8);
      const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
      out[i] = e === 0 ? s * f * 5.960464477539063e-8 : e === 31 ? (f ? NaN : s * Infinity) : s * Math.pow(2, e - 15) * (1 + f / 1024);
    }
    return out;
  }

  const meta = VERI.meta;
  const agirlik = f16coz(VERI.f16);
  $('rParam').textContent = (meta.params / 1e6).toFixed(2).replace('.', ',') + ' M parametre';
  $('rAdim').textContent = meta.step.toLocaleString('tr-TR') + ' adım eğitildi';
  $('teknik').textContent = `U-Net kanallar ${meta.cfg.ch.join('/')} · GroupNorm ${meta.cfg.groups} · DDIM + classifier-free guidance · ağırlıklar float16 · kaynak ${meta.kaynak}`;

  // ---- işçi havuzu ----
  const motorKod = $('motorKod').textContent;
  const isciKod = motorKod + `
    let model = null;
    self.onmessage = (e) => {
      const d = e.data;
      if (d.tip === 'yukle') { model = new self.PandaMotor.Model(d.paket); self.postMessage({ tip: 'hazir' }); return; }
      if (d.tip === 'ciz') {
        const x0 = model.sample({ sinif: d.sinif, adim: d.adim, w: d.w, seed: d.seed,
          onStep: (i, n, x) => self.postMessage({ tip: 'adim', id: d.id, i, n, x: x.slice() }) });
        self.postMessage({ tip: 'bitti', id: d.id, x: x0.slice() });
      }
    };`;
  const isciSayi = Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1));
  let isciler = [], yedekModel = null;

  function yedegeGec(err) {
    if (yedekModel) return;
    console.warn('Worker kullanılamıyor, ana iş parçacığında çizilecek', err);
    isciler.forEach((w) => w.terminate());
    isciler = [];
    yedekModel = new window.PandaMotor.Model({ cfg: meta.cfg, tensors: meta.tensors, f32: agirlik });
    hazir();
  }

  function havuzKur() {
    isciler.forEach((w) => w.terminate());
    isciler = [];
    if (yedekModel) return hazir();
    try {
      const url = URL.createObjectURL(new Blob([isciKod], { type: 'text/javascript' }));
      for (let i = 0; i < isciSayi; i++) {
        const w = new Worker(url);
        w.onmessage = (e) => { if (e.data.tip === 'hazir') hazir(); };
        w.onerror = (e) => yedegeGec(e);
        w.postMessage({ tip: 'yukle', paket: { cfg: meta.cfg, tensors: meta.tensors, f32: agirlik } });
        isciler.push(w);
      }
    } catch (err) { yedegeGec(err); }
  }

  function hazir() {
    if (!calisiyor && btn.disabled) { btn.disabled = false; btn.textContent = 'Çiz!'; }
  }

  // ---- sınıf düğmeleri ----
  let secili = 3;
  SINIF.forEach(([, ad, emo], i) => {
    const b = document.createElement('button');
    b.className = 'sinif';
    b.setAttribute('role', 'radio');
    b.setAttribute('aria-checked', i === secili ? 'true' : 'false');
    b.innerHTML = `<span>${emo}</span>${ad}`;
    b.onclick = () => { secili = i; document.querySelectorAll('.sinif').forEach((x, j) => x.setAttribute('aria-checked', j === i ? 'true' : 'false')); };
    $('siniflar').appendChild(b);
  });
  $('w').oninput = () => { $('wDeger').textContent = (+$('w').value).toFixed(1); };

  // ---- çizim ----
  function boya(cv, x) {
    const ctx = cv.getContext('2d'), im = ctx.createImageData(32, 32), d = im.data;
    for (let p = 0; p < 1024; p++) {
      for (let c = 0; c < 3; c++) d[p * 4 + c] = Math.max(0, Math.min(255, Math.round((x[c * 1024 + p] + 1) * 127.5)));
      d[p * 4 + 3] = 255;
    }
    ctx.putImageData(im, 0, 0);
  }

  function indir(cv, ad) {
    const b = document.createElement('canvas');
    b.width = b.height = 256;
    const ctx = b.getContext('2d');
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(cv, 0, 0, 256, 256);
    const a = document.createElement('a');
    a.download = ad;
    a.href = b.toDataURL('image/png');
    a.click();
  }

  let calisiyor = false, oturum = 0;
  const btn = $('ciz');

  function bitir(mesaj) {
    calisiyor = false;
    btn.classList.remove('dur');
    btn.textContent = 'Bir daha çiz!';
    if (mesaj) $('yorum').textContent = mesaj;
  }

  function baslat() {
    if (calisiyor) { // durdur
      oturum++;
      havuzKur();
      $('ilerleme').firstChild.style.width = '0';
      bitir('Panda durduruldu. Fırçayı yere bıraktı, biraz kırgın.');
      return;
    }
    const benim = ++oturum;
    const sinif = secili, [kod, ad] = SINIF[sinif];
    const adet = +$('adet').value, adim = +$('adim').value, w = +$('w').value;
    calisiyor = true;
    btn.classList.add('dur');
    btn.textContent = 'Durdur';
    $('tuvalBaslik').textContent = `Panda ${adet > 1 ? adet + ' tane ' : ''}${ad.toLocaleLowerCase('tr-TR')} çiziyor`;
    const grid = $('grid');
    grid.innerHTML = '';
    grid.style.setProperty('--kolon', String(Math.ceil(Math.sqrt(adet))));
    const kartlar = [];
    for (let i = 0; i < adet; i++) {
      const k = document.createElement('div');
      k.className = 'kart';
      k.innerHTML = '<canvas width="32" height="32"></canvas><div class="alt"><span>sırada</span><button hidden>indir</button></div>';
      grid.appendChild(k);
      kartlar.push({ cv: k.firstChild, etiket: k.querySelector('span'), dugme: k.querySelector('button'), ilerleme: 0 });
    }
    const t0 = performance.now();
    let yorumSay = 0;
    const yorumZaman = setInterval(() => {
      if (benim !== oturum || !calisiyor) return clearInterval(yorumZaman);
      $('yorum').textContent = YORUM_CIZERKEN[yorumSay++ % YORUM_CIZERKEN.length];
    }, 1800);
    $('yorum').textContent = YORUM_CIZERKEN[yorumSay++];

    const toplam = () => kartlar.reduce((s, k) => s + k.ilerleme, 0) / adet;
    const tohumTaban = (Math.random() * 1e9) | 0;
    let siradaki = 0, biten = 0;

    function kartBitti(i, x) {
      const k = kartlar[i];
      boya(k.cv, x);
      k.ilerleme = 1;
      k.etiket.textContent = `${ad} (iddiaya göre)`;
      k.dugme.hidden = false;
      k.dugme.onclick = () => indir(k.cv, `panda-${kod}-${tohumTaban + i}.png`);
      biten++;
      $('ilerleme').firstChild.style.width = (toplam() * 100).toFixed(1) + '%';
      if (biten === adet) {
        clearInterval(yorumZaman);
        const sn = ((performance.now() - t0) / 1000).toFixed(1).replace('.', ',');
        bitir(`${YORUM_BITTI[kod]} (${sn} sn sürdü)`);
      }
    }

    if (!isciler.length) { // yedek: ana iş parçacığında sırayla, ekran donmasın diye aralıklı
      const tek = (i) => {
        if (benim !== oturum) return;
        if (i >= adet) return;
        kartlar[i].etiket.textContent = 'çiziliyor…';
        setTimeout(() => {
          const x = yedekModel.sample({ sinif, adim, w, seed: tohumTaban + i });
          if (benim !== oturum) return;
          kartBitti(i, x);
          tek(i + 1);
        }, 30);
      };
      tek(0);
      return;
    }

    function isVer(wk) {
      if (benim !== oturum || siradaki >= adet) { wk.bosta = true; return; }
      const id = siradaki++;
      wk.bosta = false;
      kartlar[id].etiket.textContent = 'çiziliyor…';
      wk.onmessage = (e) => {
        const d = e.data;
        if (benim !== oturum) return;
        if (d.tip === 'adim') {
          boya(kartlar[d.id].cv, d.x);
          kartlar[d.id].ilerleme = (d.i + 1) / d.n;
          kartlar[d.id].etiket.textContent = `adım ${d.i + 1}/${d.n}`;
          $('ilerleme').firstChild.style.width = (toplam() * 100).toFixed(1) + '%';
        } else if (d.tip === 'bitti') {
          kartBitti(d.id, d.x);
          isVer(wk);
        }
      };
      wk.postMessage({ tip: 'ciz', id, sinif, adim, w, seed: tohumTaban + id });
    }
    isciler.forEach(isVer);
  }

  btn.onclick = baslat;
  havuzKur();
})();
