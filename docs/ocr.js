// ocr.js - the same steps as model.py, rewritten in JavaScript so the model
// can run inside the browser (no Python, no server).
//
// A "gray image" here is { data: Uint8Array, w, h } with 0 = black, 255 = white.

const IMG_H = 64;
const IMG_W = 800;

// ---------------------------------------------------------------------------
// Pillow-identical helpers
// ---------------------------------------------------------------------------

// RGBA pixels -> grayscale, same formula Pillow uses for convert("L")
function rgbaToGray(rgba, w, h) {
  const out = new Uint8Array(w * h);
  for (let i = 0, p = 0; i < out.length; i++, p += 4) {
    out[i] = (rgba[p] * 19595 + rgba[p + 1] * 38470 + rgba[p + 2] * 7471 + 0x8000) >> 16;
  }
  return { data: out, w, h };
}

// Pillow's BILINEAR resize (with its anti-aliasing when shrinking)
function coeffs(inSize, outSize) {
  const scale = inSize / outSize;
  const filterscale = Math.max(scale, 1);
  const support = 1.0 * filterscale;
  const list = [];
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    const ss = 1 / filterscale;
    let xmin = Math.max(Math.trunc(center - support + 0.5), 0);
    let xmax = Math.min(Math.trunc(center + support + 0.5), inSize) - xmin;
    const k = [];
    let ww = 0;
    for (let x = 0; x < xmax; x++) {
      let t = (x + xmin - center + 0.5) * ss;
      if (t < 0) t = -t;
      const w = t < 1 ? 1 - t : 0;
      k.push(w);
      ww += w;
    }
    const kk = k.map((w) => {
      const v = ww !== 0 ? (w / ww) * 4194304 : 0; // 1 << 22
      return v < 0 ? Math.trunc(-0.5 + v) : Math.trunc(0.5 + v);
    });
    list.push({ xmin, k: kk });
  }
  return list;
}

function clip8(ss) {
  const v = Math.floor(ss / 4194304);
  return v < 0 ? 0 : v > 255 ? 255 : v;
}

function resize(img, nw, nh) {
  const { data, w, h } = img;
  let tmp = data, tw = w;
  if (nw !== w) {
    const cs = coeffs(w, nw);
    tmp = new Uint8Array(nw * h);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < nw; x++) {
        const { xmin, k } = cs[x];
        let ss = 2097152; // 1 << 21 (rounding)
        for (let i = 0; i < k.length; i++) ss += data[row + xmin + i] * k[i];
        tmp[y * nw + x] = clip8(ss);
      }
    }
    tw = nw;
  }
  if (nh === h) return { data: tmp, w: tw, h };
  const cs = coeffs(h, nh);
  const out = new Uint8Array(tw * nh);
  for (let y = 0; y < nh; y++) {
    const { xmin, k } = cs[y];
    for (let x = 0; x < tw; x++) {
      let ss = 2097152;
      for (let i = 0; i < k.length; i++) ss += tmp[(xmin + i) * tw + x] * k[i];
      out[y * tw + x] = clip8(ss);
    }
  }
  return { data: out, w: tw, h: nh };
}

// ImageOps.autocontrast (cutoff 0)
function autocontrast(img) {
  const hist = new Array(256).fill(0);
  for (const v of img.data) hist[v]++;
  let lo = 0, hi = 255;
  while (lo < 256 && hist[lo] === 0) lo++;
  while (hi >= 0 && hist[hi] === 0) hi--;
  const out = new Uint8Array(img.data.length);
  if (hi <= lo) { out.set(img.data); return { data: out, w: img.w, h: img.h }; }
  const scale = 255 / (hi - lo), offset = -lo * scale;
  const lut = new Uint8Array(256);
  for (let i = 0; i < 256; i++) {
    let ix = Math.trunc(i * scale + offset);
    lut[i] = ix < 0 ? 0 : ix > 255 ? 255 : ix;
  }
  for (let i = 0; i < out.length; i++) out[i] = lut[img.data[i]];
  return { data: out, w: img.w, h: img.h };
}

// ---------------------------------------------------------------------------
// 1) picture -> numbers  (model.py: preprocess + to_tensor)
// ---------------------------------------------------------------------------
function preprocess(img) {
  const newW = Math.max(1, Math.min(IMG_W, Math.trunc((img.w * IMG_H) / img.h)));
  const r = resize(img, newW, IMG_H);
  const t = new Float32Array(IMG_H * IMG_W); // paper = 0 after inverting
  for (let y = 0; y < IMG_H; y++)
    for (let x = 0; x < newW; x++) t[y * IMG_W + x] = (255 - r.data[y * newW + x]) / 255;
  return t;
}

// ---------------------------------------------------------------------------
// 3) model output -> text (greedy CTC decode)
// ---------------------------------------------------------------------------
function greedyDecode(logits, T, C, chars) {
  let out = "", prev = 0;
  for (let t = 0; t < T; t++) {
    let best = 0, bv = -Infinity;
    for (let c = 0; c < C; c++) {
      const v = logits[t * C + c];
      if (v > bv) { bv = v; best = c; }
    }
    if (best !== prev && best !== 0) out += chars[best - 1];
    prev = best;
  }
  return out;
}

// ---------------------------------------------------------------------------
// 5) whole pages: clean, cut into lines
// ---------------------------------------------------------------------------
function otsu(data) {
  const hist = new Float64Array(256);
  for (const v of data) hist[v]++;
  const total = data.length;
  let sumAll = 0;
  for (let i = 0; i < 256; i++) sumAll += i * hist[i];
  let bestT = 0, bestVar = 0, wBg = 0, sumBg = 0;
  for (let t = 0; t < 256; t++) {
    wBg += hist[t];
    if (wBg === 0 || wBg === total) continue;
    sumBg += t * hist[t];
    const mBg = sumBg / wBg, mFg = (sumAll - sumBg) / (total - wBg);
    const v = wBg * (total - wBg) * (mBg - mFg) ** 2;
    if (v > bestVar) { bestT = t; bestVar = v; }
  }
  return bestT;
}

function removeLongLines(ink, w, h, minLen) {
  const out = ink.slice();
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let count = 0;
    for (let x = 0; x < w; x++) count += ink[row + x];
    if (count < minLen) continue;
    let x = 0;
    while (x < w) {
      if (!ink[row + x]) { x++; continue; }
      let e = x;
      while (e < w && ink[row + e]) e++;
      if (e - x >= minLen) out.fill(0, row + x, row + e);
      x = e;
    }
  }
  return out;
}

function cleanPage(img) {
  const g = autocontrast(img);
  const { w, h } = g, gray = g.data;
  const th = Math.min(otsu(gray), 170);
  let ink = new Uint8Array(w * h);
  for (let i = 0; i < ink.length; i++) ink[i] = gray[i] < th ? 1 : 0;

  // margin line: a column coloured in most rows
  for (let x = 0; x < w; x++) {
    let c = 0;
    for (let y = 0; y < h; y++) if (gray[y * w + x] < 235) c++;
    if (c / h > 0.6) {
      for (let y = 0; y < h; y++)
        for (let xx = Math.max(0, x - 2); xx < Math.min(w, x + 3); xx++) ink[y * w + xx] = 0;
    }
  }

  ink = removeLongLines(ink, w, h, Math.max(45, Math.floor(w / 18)));

  const clean = new Uint8Array(w * h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      let keep = ink[i];
      if (!keep && gray[i] < 200) {
        keep = (y > 0 && ink[i - w]) || (y < h - 1 && ink[i + w]) ||
               (x > 0 && ink[i - 1]) || (x < w - 1 && ink[i + 1]) ? 1 : 0;
      }
      clean[i] = keep ? gray[i] : 255;
    }
  return { gray: { data: clean, w, h }, ink };
}

function crop(img, left, top, right, bottom) {
  const w = right - left, h = bottom - top;
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++)
    out.set(img.data.subarray((top + y) * img.w + left, (top + y) * img.w + right), y * w);
  return { data: out, w, h };
}

function splitLines(img) {
  const { gray, ink } = cleanPage(img);
  const { w, h } = gray;
  const minInk = Math.max(2, 0.01 * w);
  const hasText = [];
  for (let y = 0; y < h; y++) {
    let s = 0;
    for (let x = 0; x < w; x++) s += ink[y * w + x];
    hasText.push(s > minInk);
  }
  const bands = [];
  let start = null;
  hasText.forEach((t, y) => {
    if (t && start === null) start = y;
    else if (!t && start !== null) { bands.push([start, y]); start = null; }
  });
  if (start !== null) bands.push([start, h]);

  const merged = [];
  for (const b of bands) {
    if (merged.length && b[0] - merged[merged.length - 1][1] < 6) merged[merged.length - 1][1] = b[1];
    else merged.push([b[0], b[1]]);
  }
  if (!merged.length) return [];
  const hs = merged.map(([a, b]) => b - a).sort((p, q) => p - q);
  const m = hs.length;
  const typical = m % 2 ? hs[(m - 1) / 2] : (hs[m / 2 - 1] + hs[m / 2]) / 2;

  const lines = [];
  for (const [a, b] of merged) {
    if (b - a < 0.35 * typical) continue;
    const pad = Math.trunc(0.25 * (b - a));
    const top = Math.max(0, a - pad), bottom = Math.min(h, b + pad);
    let c0 = -1, c1 = -1;
    for (let x = 0; x < w; x++) {
      for (let y = a; y < b; y++) if (ink[y * w + x]) { if (c0 < 0) c0 = x; c1 = x; break; }
    }
    const left = Math.max(0, c0 - 10), right = Math.min(w, c1 + 10);
    lines.push(crop(gray, left, top, right, bottom));
  }
  return lines;
}

function tidy(text) {
  text = text.replace(/ +([,.;:!?)])/g, "$1");
  text = text.replace(/\( +/g, "(");
  return text.replace(/ {2,}/g, " ").trim();
}

// ---------------------------------------------------------------------------
// Reading: needs an ONNX Runtime session (browser or Node) + chars
// ---------------------------------------------------------------------------
async function readLine(ort, session, chars, img) {
  const x = new ort.Tensor("float32", preprocess(img), [1, 1, IMG_H, IMG_W]);
  const res = await session.run({ image: x });
  const out = res.logits;
  return greedyDecode(out.data, out.dims[1], out.dims[2], chars);
}

async function readPage(ort, session, chars, img, onLine) {
  const lines = splitLines(img);
  if (lines.length <= 1) return { text: tidy(await readLine(ort, session, chars, img)), lines };
  const texts = [];
  for (let i = 0; i < lines.length; i++) {
    texts.push(tidy(await readLine(ort, session, chars, lines[i])));
    if (onLine) onLine(i + 1, lines.length);
  }
  return { text: texts.join("\n"), lines };
}

const OCR = { rgbaToGray, preprocess, splitLines, cleanPage, readLine, readPage, tidy, resize };
if (typeof module !== "undefined") module.exports = OCR;
else window.OCR = OCR;
