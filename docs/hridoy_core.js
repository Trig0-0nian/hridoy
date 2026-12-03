/* Hridoy core: the same signal processing and CNN as src/hridoy (Python), in plain JavaScript,
   so the demo runs fully in the browser with no server. scripts/06_parity_check.py checks that
   this file and the Python code give the same scores on held-out recordings. */
(function (root) {
  "use strict";
  const C = {
    SR: 4000, N_FFT: 256, HOP: 80, F_LO: 2, F_HI: 50, EPS: 1e-10,
    WIN_FRAMES: 197, WIN_HOP: 100, QI_LO: 2, QI_HI: 11, QI_MIN_LAG: 14, QI_MAX_LAG: 75,
  };
  const N = C.N_FFT, NB = C.F_HI - C.F_LO, NH = N / 2 + 1;

  // ---- FFT tables (radix-2, N = 256) ----
  const HANN = new Float64Array(N), COS = new Float64Array(N / 2), SIN = new Float64Array(N / 2);
  const REV = new Uint16Array(N);
  for (let i = 0; i < N; i++) HANN[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N);
  for (let i = 0; i < N / 2; i++) { COS[i] = Math.cos((2 * Math.PI * i) / N); SIN[i] = -Math.sin((2 * Math.PI * i) / N); }
  for (let i = 0, bits = Math.log2(N); i < N; i++) {
    let r = 0; for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b); REV[i] = r;
  }
  const re = new Float64Array(N), im = new Float64Array(N);

  function fftPower(x, start, mean, out, outOff) {
    for (let i = 0; i < N; i++) { const j = REV[i]; re[j] = (x[start + i] - mean) * HANN[i]; im[j] = 0; }
    for (let size = 2; size <= N; size <<= 1) {
      const half = size >> 1, step = N / size;
      for (let s = 0; s < N; s += size) {
        for (let k = 0; k < half; k++) {
          const tr = COS[k * step], ti = SIN[k * step];
          const a = s + k, b = a + half;
          const xr = re[b] * tr - im[b] * ti, xi = re[b] * ti + im[b] * tr;
          re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
        }
      }
    }
    for (let k = 0; k < NH; k++) out[outOff + k] = re[k] * re[k] + im[k] * im[k];
  }

  /** Power spectrum of every 64 ms frame. Returns {P (frames x 129), n}. */
  function powerFrames(x) {
    let mean = 0; for (let i = 0; i < x.length; i++) mean += x[i]; mean /= x.length || 1;
    let src = x;
    if (x.length < N) { src = new Float64Array(N); src.set(x); }
    const n = x.length >= N ? 1 + Math.floor((x.length - N) / C.HOP) : 1;
    const P = new Float64Array(n * NH);
    if (x.length < N) { // match numpy: pad AFTER removing the mean
      const tmp = new Float64Array(N); for (let i = 0; i < x.length; i++) tmp[i] = x[i] - mean;
      fftPower(tmp, 0, 0, P, 0);
    } else {
      for (let f = 0; f < n; f++) fftPower(src, f * C.HOP, mean, P, f * NH);
    }
    return { P, n };
  }

  /** Log power 31-766 Hz, standardised per recording. Returns {S (bins x frames, row-major), n}. */
  function logSpec(pf) {
    const { P, n } = pf, S = new Float32Array(NB * n);
    let sum = 0;
    const tmp = new Float64Array(NB * n);
    for (let f = 0; f < n; f++) for (let b = 0; b < NB; b++) {
      const v = Math.log10(P[f * NH + C.F_LO + b] + C.EPS); tmp[b * n + f] = v; sum += v;
    }
    const mu = sum / tmp.length; let ss = 0;
    for (let i = 0; i < tmp.length; i++) ss += (tmp[i] - mu) ** 2;
    const sd = Math.sqrt(ss / tmp.length) + 1e-6;
    for (let i = 0; i < tmp.length; i++) S[i] = (tmp[i] - mu) / sd;
    return { S, n };
  }

  /** 0..1: how strongly the 31-156 Hz energy repeats at a heart-rate period. */
  function quality(pf) {
    const { P, n } = pf, e = new Float64Array(n);
    let mean = 0;
    for (let f = 0; f < n; f++) {
      let s = 0; for (let b = C.QI_LO; b < C.QI_HI; b++) s += P[f * NH + b];
      e[f] = Math.log10(s + C.EPS); mean += e[f];
    }
    mean /= n || 1;
    let denom = 0; for (let f = 0; f < n; f++) { e[f] -= mean; denom += e[f] * e[f]; }
    if (denom <= 0 || n <= C.QI_MAX_LAG + 1) return 0;
    let best = 0;
    for (let k = C.QI_MIN_LAG; k <= C.QI_MAX_LAG; k++) {
      let r = 0; for (let t = 0; t + k < n; t++) r += e[t] * e[t + k];
      best = Math.max(best, r / denom);
    }
    return best;
  }

  /** Overlapping 4 s windows (bins x 197). Short recordings are zero-padded. */
  function windows(spec) {
    const { S, n } = spec, W = C.WIN_FRAMES, out = [];
    if (n < W) {
      const w = new Float32Array(NB * W);
      for (let b = 0; b < NB; b++) for (let f = 0; f < n; f++) w[b * W + f] = S[b * n + f];
      out.push({ data: w, start: 0 }); return out;
    }
    for (let s = 0; s + W <= n; s += C.WIN_HOP) {
      const w = new Float32Array(NB * W);
      for (let b = 0; b < NB; b++) w.set(S.subarray(b * n + s, b * n + s + W), b * W);
      out.push({ data: w, start: s });
    }
    return out;
  }

  // ---- CNN (BatchNorm already folded into each conv by scripts/05_export_web.py) ----
  function b64f32(s) {
    const bin = typeof atob === "function" ? atob(s) : Buffer.from(s, "base64").toString("binary");
    const u8 = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return new Float32Array(u8.buffer);
  }
  function loadModel(m) {
    return { convs: m.convs.map(c => ({ cin: c.cin, cout: c.cout, w: b64f32(c.w), b: b64f32(c.b), pool: c.pool })),
             hw: b64f32(m.head.w), hb: b64f32(m.head.b)[0] };
  }
  function conv3x3Relu(x, cin, H, W, w, b, cout) {
    const y = new Float32Array(cout * H * W);
    for (let o = 0; o < cout; o++) {
      const yo = o * H * W;
      for (let i = 0; i < H * W; i++) y[yo + i] = b[o];
      for (let c = 0; c < cin; c++) {
        const xc = c * H * W, wb = (o * cin + c) * 9;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const k = w[wb + (dy + 1) * 3 + (dx + 1)];
          if (k === 0) continue;
          const y0 = Math.max(0, -dy), y1 = Math.min(H, H - dy), x0 = Math.max(0, -dx), x1 = Math.min(W, W - dx);
          for (let r = y0; r < y1; r++) {
            const yr = yo + r * W, xr = xc + (r + dy) * W + dx;
            for (let q = x0; q < x1; q++) y[yr + q] += k * x[xr + q];
          }
        }
      }
      for (let i = 0; i < H * W; i++) if (y[yo + i] < 0) y[yo + i] = 0;
    }
    return y;
  }
  function maxPool2(x, c, H, W) {
    const h = Math.floor(H / 2), w = Math.floor(W / 2), y = new Float32Array(c * h * w);
    for (let k = 0; k < c; k++) for (let r = 0; r < h; r++) for (let q = 0; q < w; q++) {
      const a = k * H * W + 2 * r * W + 2 * q;
      y[k * h * w + r * w + q] = Math.max(x[a], x[a + 1], x[a + W], x[a + W + 1]);
    }
    return { y, h, w };
  }
  function forward(model, win) {
    let x = win, H = NB, W = C.WIN_FRAMES, ch = 1;
    for (const c of model.convs) {
      x = conv3x3Relu(x, ch, H, W, c.w, c.b, c.cout); ch = c.cout;
      if (c.pool) { const p = maxPool2(x, ch, H, W); x = p.y; H = p.h; W = p.w; }
    }
    let z = model.hb;
    for (let k = 0; k < ch; k++) {
      let s = 0; for (let i = 0; i < H * W; i++) s += x[k * H * W + i];
      z += model.hw[k] * (s / (H * W));
    }
    return 1 / (1 + Math.exp(-z));
  }

  /** Everything for one recording: spectrogram, quality, per-window murmur probability, mean score. */
  function analyse(model, x) {
    const pf = powerFrames(x), spec = logSpec(pf), q = quality(pf);
    const wins = windows(spec), probs = wins.map(w => forward(model, w.data));
    const score = probs.reduce((a, b) => a + b, 0) / probs.length;
    return { spec, quality: q, probs, starts: wins.map(w => w.start), score };
  }

  function decide(childScore, childQuality, rule) {
    if (childScore >= rule.tau) return "Refer";
    if (childQuality < rule.q_gate) return "Re-record";
    return "No murmur found";
  }

  const api = { C, powerFrames, logSpec, quality, windows, loadModel, forward, analyse, decide, b64f32 };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.Hridoy = api;
})(typeof window !== "undefined" ? window : globalThis);
