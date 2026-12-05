// Panda Çiziyor motoru: model.py'deki MinikUNet'in saf JavaScript karşılığı + DDIM örnekleyici.
// Hazır kütüphane yok. Tarayıcıda (Web Worker) ve Node'da (eşlik testi) aynı kod çalışır.
// Tensörler CHW düzende Float32Array. Batch = 2 (koşullu + koşulsuz, CFG için) ayrı ayrı çalıştırılır.
(function (root) {
  'use strict';

  // ---- ağırlık paketi: { cfg, tensors: {ad: {shape, off}}, f32: Float32Array } ----
  function Model(pack) {
    this.cfg = pack.cfg;
    const W = {};
    for (const k in pack.tensors) {
      const t = pack.tensors[k];
      const n = t.shape.reduce((a, b) => a * b, 1);
      W[k] = pack.f32.subarray(t.off, t.off + n);
    }
    this.W = W;
    this.buf = new Map(); // tampon havuzu
  }

  // Hızlı yol: im2col (piksel başına K=Cin*k*k değer, bitişik) + 4x4 bloklu çarpım.
  // w PyTorch düzeninde [Cout][Cin*k*k]; hem w hem col k boyunca bitişik okunur.
  let COL = new Float32Array(0);
  function conv(x, Cin, H, Wd, w, b, Cout, k, stride, out) {
    const Ho = stride === 2 ? H >> 1 : H, Wo = stride === 2 ? Wd >> 1 : Wd, HW = Ho * Wo;
    const K = Cin * k * k;
    if (COL.length < K * HW) COL = new Float32Array(K * HW);
    const col = COL;
    if (k === 1) {
      for (let ci = 0; ci < Cin; ci++) { const xi = ci * HW; for (let i = 0; i < HW; i++) col[i * K + ci] = x[xi + i]; }
    } else {
      for (let yy = 0; yy < Ho; yy++) for (let xx = 0; xx < Wo; xx++) {
        let p = (yy * Wo + xx) * K;
        for (let ci = 0; ci < Cin; ci++) {
          const xi = ci * H * Wd;
          for (let ky = 0; ky < 3; ky++) {
            const iy = yy * stride + ky - 1;
            if (iy < 0 || iy >= H) { col[p] = 0; col[p + 1] = 0; col[p + 2] = 0; p += 3; continue; }
            const r = xi + iy * Wd, ix = xx * stride - 1;
            col[p] = ix >= 0 ? x[r + ix] : 0;
            col[p + 1] = x[r + ix + 1];
            col[p + 2] = ix + 2 < Wd ? x[r + ix + 2] : 0;
            p += 3;
          }
        }
      }
    }
    let co = 0;
    for (; co + 4 <= Cout; co += 4) {
      const w0 = co * K, w1 = w0 + K, w2 = w1 + K, w3 = w2 + K;
      const b0 = b[co], b1 = b[co + 1], b2 = b[co + 2], b3 = b[co + 3];
      const o0 = co * HW, o1 = o0 + HW, o2 = o1 + HW, o3 = o2 + HW;
      for (let i = 0; i < HW; i += 4) {
        const p0 = i * K, p1 = p0 + K, p2 = p1 + K, p3 = p2 + K;
        let a00 = 0, a01 = 0, a02 = 0, a03 = 0, a10 = 0, a11 = 0, a12 = 0, a13 = 0;
        let a20 = 0, a21 = 0, a22 = 0, a23 = 0, a30 = 0, a31 = 0, a32 = 0, a33 = 0;
        for (let q = 0; q < K; q++) {
          const c0 = col[p0 + q], c1 = col[p1 + q], c2 = col[p2 + q], c3 = col[p3 + q];
          let v = w[w0 + q]; a00 += v * c0; a01 += v * c1; a02 += v * c2; a03 += v * c3;
          v = w[w1 + q]; a10 += v * c0; a11 += v * c1; a12 += v * c2; a13 += v * c3;
          v = w[w2 + q]; a20 += v * c0; a21 += v * c1; a22 += v * c2; a23 += v * c3;
          v = w[w3 + q]; a30 += v * c0; a31 += v * c1; a32 += v * c2; a33 += v * c3;
        }
        out[o0 + i] = a00 + b0; out[o0 + i + 1] = a01 + b0; out[o0 + i + 2] = a02 + b0; out[o0 + i + 3] = a03 + b0;
        out[o1 + i] = a10 + b1; out[o1 + i + 1] = a11 + b1; out[o1 + i + 2] = a12 + b1; out[o1 + i + 3] = a13 + b1;
        out[o2 + i] = a20 + b2; out[o2 + i + 1] = a21 + b2; out[o2 + i + 2] = a22 + b2; out[o2 + i + 3] = a23 + b2;
        out[o3 + i] = a30 + b3; out[o3 + i + 1] = a31 + b3; out[o3 + i + 2] = a32 + b3; out[o3 + i + 3] = a33 + b3;
      }
    }
    for (; co < Cout; co++) { // kalan kanallar (çıkış katmanı: 3)
      const w0 = co * K, o0 = co * HW, b0 = b[co];
      for (let i = 0; i < HW; i += 4) {
        const p0 = i * K, p1 = p0 + K, p2 = p1 + K, p3 = p2 + K;
        let a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (let q = 0; q < K; q++) { const v = w[w0 + q]; a0 += v * col[p0 + q]; a1 += v * col[p1 + q]; a2 += v * col[p2 + q]; a3 += v * col[p3 + q]; }
        out[o0 + i] = a0 + b0; out[o0 + i + 1] = a1 + b0; out[o0 + i + 2] = a2 + b0; out[o0 + i + 3] = a3 + b0;
      }
    }
    return out;
  }

  // Eski, basit conv (referans; testte hızlı yolla karşılaştırılır)
  function convYavas(x, Cin, H, Wd, w, b, Cout, k, stride, out) {
    const Ho = stride === 2 ? H >> 1 : H, Wo = stride === 2 ? Wd >> 1 : Wd;
    const HW = Ho * Wo;
    for (let co = 0; co < Cout; co++) {
      const bv = b[co], o = co * HW;
      for (let i = 0; i < HW; i++) out[o + i] = bv;
    }
    if (k === 1) {
      for (let co = 0; co < Cout; co++) {
        const o = co * HW, wo = co * Cin;
        for (let ci = 0; ci < Cin; ci++) {
          const wv = w[wo + ci], xi = ci * H * Wd;
          for (let i = 0; i < HW; i++) out[o + i] += wv * x[xi + i];
        }
      }
      return out;
    }
    if (stride === 1) {
      // her (co, ci, ky, kx) için tüm satırları vektör gibi tara; kenarlar ayrı
      for (let co = 0; co < Cout; co++) {
        const o = co * HW;
        for (let ci = 0; ci < Cin; ci++) {
          const xi = ci * H * Wd, wb = (co * Cin + ci) * 9;
          for (let ky = 0; ky < 3; ky++) {
            const dy = ky - 1;
            const y0 = dy < 0 ? 1 : 0, y1 = dy > 0 ? H - 1 : H;
            for (let kx = 0; kx < 3; kx++) {
              const wv = w[wb + ky * 3 + kx];
              if (wv === 0) continue;
              const dx = kx - 1;
              const x0 = dx < 0 ? 1 : 0, x1 = dx > 0 ? Wd - 1 : Wd;
              for (let yy = y0; yy < y1; yy++) {
                const orow = o + yy * Wd, irow = xi + (yy + dy) * Wd + dx;
                for (let xx = x0; xx < x1; xx++) out[orow + xx] += wv * x[irow + xx];
              }
            }
          }
        }
      }
      return out;
    }
    // stride 2, pad 1, 3x3
    for (let co = 0; co < Cout; co++) {
      const o = co * HW;
      for (let ci = 0; ci < Cin; ci++) {
        const xi = ci * H * Wd, wb = (co * Cin + ci) * 9;
        for (let ky = 0; ky < 3; ky++) {
          for (let kx = 0; kx < 3; kx++) {
            const wv = w[wb + ky * 3 + kx];
            for (let yy = 0; yy < Ho; yy++) {
              const iy = yy * 2 + ky - 1;
              if (iy < 0 || iy >= H) continue;
              const orow = o + yy * Wo, irow = xi + iy * Wd;
              for (let xx = 0; xx < Wo; xx++) {
                const ix = xx * 2 + kx - 1;
                if (ix < 0 || ix >= Wd) continue;
                out[orow + xx] += wv * x[irow + ix];
              }
            }
          }
        }
      }
    }
    return out;
  }

  // GroupNorm (eps 1e-5) + SiLU, yerinde olmayan
  function gnSilu(x, C, HW, G, g, b, out) {
    const cpg = C / G, n = cpg * HW;
    for (let gi = 0; gi < G; gi++) {
      const s = gi * n;
      let m = 0;
      for (let i = 0; i < n; i++) m += x[s + i];
      m /= n;
      let v = 0;
      for (let i = 0; i < n; i++) { const d = x[s + i] - m; v += d * d; }
      const inv = 1 / Math.sqrt(v / n + 1e-5);
      for (let c = 0; c < cpg; c++) {
        const ch = gi * cpg + c, gg = g[ch] * inv, bb = b[ch] - m * gg, o = s + c * HW;
        for (let i = 0; i < HW; i++) {
          const z = x[o + i] * gg + bb;
          out[o + i] = z / (1 + Math.exp(-z));
        }
      }
    }
    return out;
  }

  function linear(x, w, b, nin, nout, out) {
    for (let o = 0; o < nout; o++) {
      let s = b[o];
      const wo = o * nin;
      for (let i = 0; i < nin; i++) s += w[wo + i] * x[i];
      out[o] = s;
    }
    return out;
  }
  const silu = (v) => v / (1 + Math.exp(-v));

  Model.prototype.tmp = function (name, n) {
    let b = this.buf.get(name);
    if (!b || b.length < n) { b = new Float32Array(n); this.buf.set(name, b); }
    return b.length === n ? b : b.subarray(0, n);
  };

  // ResBlok: x (cin,H,W) -> yeni dizi (cout,H,W)
  Model.prototype.res = function (p, x, cin, cout, H, Wd, emb, outName) {
    const W = this.W, G = this.cfg.groups, HW = H * Wd, E = this.cfg.edim;
    const a = gnSilu(x, cin, HW, G, W[p + '.n1.weight'], W[p + '.n1.bias'], this.tmp('rA', cin * HW));
    const h = conv(a, cin, H, Wd, W[p + '.c1.weight'], W[p + '.c1.bias'], cout, 3, 1, this.tmp('rH', cout * HW));
    const e = linear(emb, W[p + '.e.weight'], W[p + '.e.bias'], E, cout, this.tmp('rE', cout));
    for (let c = 0; c < cout; c++) { const ev = e[c], o = c * HW; for (let i = 0; i < HW; i++) h[o + i] += ev; }
    const a2 = gnSilu(h, cout, HW, G, W[p + '.n2.weight'], W[p + '.n2.bias'], this.tmp('rA2', cout * HW));
    const out = conv(a2, cout, H, Wd, W[p + '.c2.weight'], W[p + '.c2.bias'], cout, 3, 1, this.tmp(outName, cout * HW));
    if (cin !== cout) {
      const sk = conv(x, cin, H, Wd, W[p + '.skip.weight'], W[p + '.skip.bias'], cout, 1, 1, this.tmp('rS', cout * HW));
      for (let i = 0; i < out.length; i++) out[i] += sk[i];
    } else {
      for (let i = 0; i < out.length; i++) out[i] += x[i];
    }
    return out;
  };

  function concat(a, b, out) { out.set(a, 0); out.set(b, a.length); return out; }
  function up2(x, C, H, Wd, out) {
    const H2 = H * 2, W2 = Wd * 2;
    for (let c = 0; c < C; c++) for (let y = 0; y < H2; y++) {
      const irow = c * H * Wd + (y >> 1) * Wd, orow = c * H2 * W2 + y * W2;
      for (let xx = 0; xx < W2; xx++) out[orow + xx] = x[irow + (xx >> 1)];
    }
    return out;
  }

  // gürültü tahmini: x (3*32*32), t (sayı), y (0..10)
  Model.prototype.forward = function (x, t, y) {
    const W = this.W, cfg = this.cfg, [c0, c1, c2] = cfg.ch, E = cfg.edim, TD = cfg.tdim;
    // zaman gömmesi
    const half = TD / 2, te = this.tmp('te', TD);
    for (let i = 0; i < half; i++) {
      const f = Math.exp(-Math.log(10000) * i / half), a = t * f;
      te[i] = Math.sin(a); te[i + half] = Math.cos(a);
    }
    const h1 = linear(te, W['t1.weight'], W['t1.bias'], TD, E, this.tmp('h1', E));
    for (let i = 0; i < E; i++) h1[i] = silu(h1[i]);
    const emb = linear(h1, W['t2.weight'], W['t2.bias'], E, E, this.tmp('emb', E));
    const se = W['sinif.weight'];
    for (let i = 0; i < E; i++) emb[i] = silu(emb[i] + se[y * E + i]);

    const g = conv(x, 3, 32, 32, W['giris.weight'], W['giris.bias'], c0, 3, 1, this.tmp('g', c0 * 1024));
    const s0 = this.res('d0', g, c0, c0, 32, 32, emb, 's0');
    const q0 = conv(s0, c0, 32, 32, W['ds0.weight'], W['ds0.bias'], c1, 3, 2, this.tmp('q0', c1 * 256));
    const s1 = this.res('d1', q0, c1, c1, 16, 16, emb, 's1');
    const q1 = conv(s1, c1, 16, 16, W['ds1.weight'], W['ds1.bias'], c2, 3, 2, this.tmp('q1', c2 * 64));
    const s2 = this.res('d2', q1, c2, c2, 8, 8, emb, 's2');
    const m1 = this.res('m1', s2, c2, c2, 8, 8, emb, 'm1');
    const m2 = this.res('m2', m1, c2, c2, 8, 8, emb, 'm2');
    const k2 = concat(m2, s2, this.tmp('k2', 2 * c2 * 64));
    const u2 = this.res('u2', k2, 2 * c2, c2, 8, 8, emb, 'u2');
    const p2 = up2(u2, c2, 8, 8, this.tmp('p2', c2 * 256));
    const v1 = conv(p2, c2, 16, 16, W['us1.weight'], W['us1.bias'], c1, 1, 1, this.tmp('v1', c1 * 256));
    const k1 = concat(v1, s1, this.tmp('k1', 2 * c1 * 256));
    const u1 = this.res('u1', k1, 2 * c1, c1, 16, 16, emb, 'u1');
    const p1 = up2(u1, c1, 16, 16, this.tmp('p1', c1 * 1024));
    const v0 = conv(p1, c1, 32, 32, W['us0.weight'], W['us0.bias'], c0, 1, 1, this.tmp('v0', c0 * 1024));
    const k0 = concat(v0, s0, this.tmp('k0', 2 * c0 * 1024));
    const u0 = this.res('u0', k0, 2 * c0, c0, 32, 32, emb, 'u0');
    const a = gnSilu(u0, c0, 1024, cfg.groups, W['cn.weight'], W['cn.bias'], this.tmp('cnA', c0 * 1024));
    return conv(a, c0, 32, 32, W['cikis.weight'], W['cikis.bias'], 3, 3, 1, this.tmp('out', 3 * 1024));
  };

  // ---- difüzyon ----
  const T = 1000;
  const ABAR = (function () {
    const a = new Float64Array(T);
    let p = 1;
    for (let i = 0; i < T; i++) { const beta = 1e-4 + (0.02 - 1e-4) * i / (T - 1); p *= 1 - beta; a[i] = p; }
    return a;
  })();

  // Basit, tohumlanabilir rastgele sayı (mulberry32) + Box-Muller
  function rng(seed) {
    let s = seed >>> 0;
    const u = () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    return () => { let a = u(); if (a < 1e-12) a = 1e-12; return Math.sqrt(-2 * Math.log(a)) * Math.cos(2 * Math.PI * u()); };
  }

  // DDIM (eta 0) + CFG. her adımda onStep(i, n, x0) çağrılır. Çıktı [-1,1] Float32Array(3072)
  Model.prototype.sample = function (opt) {
    const { sinif, adim = 25, w = 3, seed = 1, onStep } = opt;
    const N = 3 * 1024, rand = rng(seed);
    const x = new Float32Array(N);
    for (let i = 0; i < N; i++) x[i] = rand();
    const ts = [];
    for (let i = 0; i < adim; i++) ts.push(Math.round((T - 1) * (1 - i / Math.max(1, adim - 1))));
    const eps = new Float32Array(N), x0 = new Float32Array(N), ec = new Float32Array(N);
    for (let i = 0; i < ts.length; i++) {
      const t = ts[i];
      ec.set(this.forward(x, t, sinif));
      if (w !== 1) {
        const eu = this.forward(x, t, 10);
        for (let j = 0; j < N; j++) eps[j] = eu[j] + w * (ec[j] - eu[j]);
      } else eps.set(ec);
      const a = ABAR[t], ap = i + 1 < ts.length ? ABAR[ts[i + 1]] : 1;
      const sa = Math.sqrt(a), s1a = Math.sqrt(1 - a), sap = Math.sqrt(ap), s1ap = Math.sqrt(1 - ap);
      for (let j = 0; j < N; j++) {
        let v = (x[j] - s1a * eps[j]) / sa;
        v = v < -1 ? -1 : v > 1 ? 1 : v;
        x0[j] = v;
        const e = (x[j] - sa * v) / s1a;
        x[j] = sap * v + s1ap * e;
      }
      if (onStep) onStep(i, ts.length, x0);
    }
    return x0;
  };

  const SINIFLAR = ['ucak', 'araba', 'kus', 'kedi', 'geyik', 'kopek', 'kurbaga', 'at', 'gemi', 'kamyon'];
  const api = { Model, conv, convYavas, gnSilu, rng, ABAR, SINIFLAR };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.PandaMotor = api;
})(typeof self !== 'undefined' ? self : this);
