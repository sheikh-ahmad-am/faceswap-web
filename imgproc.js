// imgproc.js — pure-JS image math mirroring OpenCV calls used by InsightFace.
// Shared by the browser app (app.js) and the Node test (test/node-test.mjs).
// Images are { w, h, channels, data } with data a Float32Array, RGB(A) interleaved,
// values 0..255 (floats). Grayscale images have channels === 1.

export function makeImage(w, h, channels, fill = 0) {
  const data = new Float32Array(w * h * channels);
  if (fill !== 0) data.fill(fill);
  return { w, h, channels, data };
}

// ---- 2x2 SVD (analytic), returns { U: [[..],[..]], s: [s1, s2], Vt: [[..],[..]] } ----
export function svd2x2(a, b, c, d) {
  // A = [[a, b], [c, d]]; SVD via eigendecomposition of A^T A.
  const p = a * a + c * c;
  const q = a * b + c * d;
  const r = b * b + d * d;
  const tr = p + r;
  const det = p * r - q * q;
  const disc = Math.sqrt(Math.max(0, (p - r) * (p - r) + 4 * q * q));
  let l1 = (tr + disc) / 2;
  let l2 = (tr - disc) / 2;
  if (l2 < 0) l2 = 0;
  if (l1 < 0) l1 = 0;
  const s1 = Math.sqrt(l1);
  const s2 = Math.sqrt(l2);
  // V: eigenvector of A^T A for l1.
  let v1;
  if (Math.abs(q) > 1e-12) {
    v1 = [q, l1 - p];
    const n = Math.hypot(v1[0], v1[1]);
    if (n > 1e-12) { v1 = [v1[0] / n, v1[1] / n]; }
    else v1 = [1, 0];
  } else if (p >= r) {
    v1 = [1, 0];
  } else {
    v1 = [0, 1];
  }
  const v2 = [-v1[1], v1[0]];
  // U columns: u_i = A v_i / s_i (fall back to perpendicular when s ~ 0).
  let u1;
  if (s1 > 1e-12) {
    u1 = [(a * v1[0] + b * v1[1]) / s1, (c * v1[0] + d * v1[1]) / s1];
  } else {
    u1 = [1, 0];
  }
  let u2;
  if (s2 > 1e-12) {
    u2 = [(a * v2[0] + b * v2[1]) / s2, (c * v2[0] + d * v2[1]) / s2];
  } else {
    u2 = [-u1[1], u1[0]];
  }
  return {
    U: [[u1[0], u2[0]], [u1[1], u2[1]]],
    s: [s1, s2],
    Vt: [[v1[0], v1[1]], [v2[0], v2[1]]],
  };
}

// ---- Similarity transform (skimage Umeyama), src landmarks -> dst template ----
// lmk: [[x,y] x5]. Returns M = [a, b, tx, d, e, ty] (2x3, row-major).
export const ARC_DST = [
  [38.2946, 51.6963],
  [73.5318, 51.5014],
  [56.0252, 71.7366],
  [41.5493, 92.3655],
  [70.7299, 92.2041],
];

export function estimateNorm(lmk, imageSize) {
  let ratio, diffX;
  if (imageSize % 112 === 0) {
    ratio = imageSize / 112.0;
    diffX = 0;
  } else {
    ratio = imageSize / 128.0;
    diffX = 8.0 * ratio;
  }
  const dst = ARC_DST.map(([x, y]) => [x * ratio + diffX, y * ratio]);
  const n = lmk.length;
  let sx = 0, sy = 0, dx = 0, dy = 0;
  for (let i = 0; i < n; i++) { sx += lmk[i][0]; sy += lmk[i][1]; dx += dst[i][0]; dy += dst[i][1]; }
  const srcMean = [sx / n, sy / n];
  const dstMean = [dx / n, dy / n];
  // A = dst_demean^T @ src_demean / n
  let A00 = 0, A01 = 0, A10 = 0, A11 = 0;
  let varSum = 0;
  for (let i = 0; i < n; i++) {
    const sxi = lmk[i][0] - srcMean[0];
    const syi = lmk[i][1] - srcMean[1];
    const dxi = dst[i][0] - dstMean[0];
    const dyi = dst[i][1] - dstMean[1];
    A00 += dxi * sxi; A01 += dxi * syi;
    A10 += dyi * sxi; A11 += dyi * syi;
    varSum += sxi * sxi + syi * syi;
  }
  A00 /= n; A01 /= n; A10 /= n; A11 /= n;
  varSum /= n;
  const { U, s, Vt } = svd2x2(A00, A01, A10, A11);
  const detA = A00 * A11 - A01 * A10;
  const d = [1, 1];
  if (detA < 0) d[1] = -1;
  // R = U @ diag(d) @ Vt
  const R00 = U[0][0] * d[0] * Vt[0][0] + U[0][1] * d[1] * Vt[1][0];
  const R01 = U[0][0] * d[0] * Vt[0][1] + U[0][1] * d[1] * Vt[1][1];
  const R10 = U[1][0] * d[0] * Vt[0][0] + U[1][1] * d[1] * Vt[1][0];
  const R11 = U[1][0] * d[0] * Vt[0][1] + U[1][1] * d[1] * Vt[1][1];
  const scale = (s[0] * d[0] + s[1] * d[1]) / varSum;
  const tx = dstMean[0] - scale * (R00 * srcMean[0] + R01 * srcMean[1]);
  const ty = dstMean[1] - scale * (R10 * srcMean[0] + R11 * srcMean[1]);
  return [scale * R00, scale * R01, tx, scale * R10, scale * R11, ty];
}

// Invert a 2x3 affine matrix [a,b,tx, d,e,ty].
export function invertAffine(M) {
  const [a, b, tx, d, e, ty] = M;
  const det = a * e - b * d;
  return [
    e / det, -b / det, (b * ty - tx * e) / det,
    -d / det, a / det, (tx * d - a * ty) / det,
  ];
}

// cv2.warpAffine semantics: out(x,y) = src( inv(M) . (x,y) ), bilinear, border 0.
export function warpAffine(src, M, outW, outH) {
  const inv = invertAffine(M);
  const { w, h, channels: ch, data } = src;
  const out = makeImage(outW, outH, ch);
  const od = out.data;
  for (let y = 0; y < outH; y++) {
    for (let x = 0; x < outW; x++) {
      const sx = inv[0] * x + inv[1] * y + inv[2];
      const sy = inv[3] * x + inv[4] * y + inv[5];
      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      const fx = sx - x0;
      const fy = sy - y0;
      const oIdx = (y * outW + x) * ch;
      for (let c = 0; c < ch; c++) {
        let v = 0;
        // (x0,y0)
        if (x0 >= 0 && x0 < w && y0 >= 0 && y0 < h) v += (1 - fx) * (1 - fy) * data[(y0 * w + x0) * ch + c];
        if (x0 + 1 >= 0 && x0 + 1 < w && y0 >= 0 && y0 < h) v += fx * (1 - fy) * data[(y0 * w + x0 + 1) * ch + c];
        if (x0 >= 0 && x0 < w && y0 + 1 >= 0 && y0 + 1 < h) v += (1 - fx) * fy * data[((y0 + 1) * w + x0) * ch + c];
        if (x0 + 1 >= 0 && x0 + 1 < w && y0 + 1 >= 0 && y0 + 1 < h) v += fx * fy * data[((y0 + 1) * w + x0 + 1) * ch + c];
        od[oIdx + c] = v;
      }
    }
  }
  return out;
}

// cv2.resize INTER_LINEAR (align_corners=False), clamp-to-edge at borders.
export function resizeBilinear(src, dstW, dstH) {
  const { w, h, channels: ch, data } = src;
  const out = makeImage(dstW, dstH, ch);
  const od = out.data;
  const scaleX = w / dstW;
  const scaleY = h / dstH;
  for (let y = 0; y < dstH; y++) {
    let sy = (y + 0.5) * scaleY - 0.5;
    let y0 = Math.floor(sy);
    let fy = sy - y0;
    if (y0 < 0) { y0 = 0; fy = 0; }
    if (y0 >= h - 1) { y0 = h - 2 < 0 ? 0 : h - 2; fy = 1; }
    if (h === 1) { y0 = 0; fy = 0; }
    for (let x = 0; x < dstW; x++) {
      let sx = (x + 0.5) * scaleX - 0.5;
      let x0 = Math.floor(sx);
      let fx = sx - x0;
      if (x0 < 0) { x0 = 0; fx = 0; }
      if (x0 >= w - 1) { x0 = w - 2 < 0 ? 0 : w - 2; fx = 1; }
      if (w === 1) { x0 = 0; fx = 0; }
      const oIdx = (y * dstW + x) * ch;
      const i00 = (y0 * w + x0) * ch;
      const i10 = (y0 * w + x0 + 1) * ch;
      const i01 = ((y0 + 1) * w + x0) * ch;
      const i11 = ((y0 + 1) * w + x0 + 1) * ch;
      for (let c = 0; c < ch; c++) {
        od[oIdx + c] =
          (1 - fx) * (1 - fy) * data[i00 + c] +
          fx * (1 - fy) * data[i10 + c] +
          (1 - fx) * fy * data[i01 + c] +
          fx * fy * data[i11 + c];
      }
    }
  }
  return out;
}

// Sliding-window minimum over a 1-D array (window 2r+1 centred, OOB ignored).
function slidingWindowMin(arr, k) {
  const n = arr.length;
  const r = Math.floor(k / 2);
  const out = new Float32Array(n);
  const dq = [];
  const push = (j) => {
    while (dq.length && arr[dq[dq.length - 1]] >= arr[j]) dq.pop();
    dq.push(j);
  };
  for (let j = 0; j <= Math.min(r, n - 1); j++) push(j);
  for (let i = 0; i < n; i++) {
    while (dq.length && dq[0] < i - r) dq.shift();
    out[i] = dq.length ? arr[dq[0]] : Infinity;
    const nxt = i + r + 1;
    if (nxt < n) push(nxt);
  }
  return out;
}

// Morphological erosion on single-channel float images (square all-ones kernel,
// 1 iteration). Separable sliding-window min — O(w*h), same result as the naive
// 2-D min (OOB treated as +inf, i.e. ignored). Used on the paste-back mask.
export function erode(src, k) {
  const { w, h, data } = src;
  const tmp = new Float32Array(data.length);
  for (let y = 0; y < h; y++) {
    const row = slidingWindowMin(data.subarray(y * w, (y + 1) * w), k);
    tmp.set(row, y * w);
  }
  const out = makeImage(w, h, 1);
  const col = new Float32Array(h);
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) col[y] = tmp[y * w + x];
    const cmin = slidingWindowMin(col, k);
    for (let y = 0; y < h; y++) out.data[y * w + x] = cmin[y];
  }
  return out;
}

// GaussianBlur, separable, sigma=0 auto (OpenCV: 0.3*((ksize-1)*0.5 - 1) + 0.8),
// border BORDER_REFLECT_101.
export function gaussianBlur(src, ksize) {
  const sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8;
  const half = Math.floor(ksize / 2);
  const kernel = new Float64Array(ksize);
  let sum = 0;
  for (let i = 0; i < ksize; i++) {
    const x = i - half;
    kernel[i] = Math.exp(-(x * x) / (2 * sigma * sigma));
    sum += kernel[i];
  }
  for (let i = 0; i < ksize; i++) kernel[i] /= sum;
  const { w, h, channels: ch, data } = src;
  const reflect = (idx, len) => {
    if (len === 1) return 0;
    let v = idx;
    while (v < 0 || v >= len) {
      if (v < 0) v = -v;
      if (v >= len) v = 2 * len - 2 - v;
    }
    return v;
  };
  const tmp = new Float32Array(data.length);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      for (let c = 0; c < ch; c++) {
        let acc = 0;
        for (let i = 0; i < ksize; i++) {
          const xx = reflect(x + i - half, w);
          acc += kernel[i] * data[(y * w + xx) * ch + c];
        }
        tmp[(y * w + x) * ch + c] = acc;
      }
    }
  }
  const out = makeImage(w, h, ch);
  const od = out.data;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      for (let c = 0; c < ch; c++) {
        let acc = 0;
        for (let i = 0; i < ksize; i++) {
          const yy = reflect(y + i - half, h);
          acc += kernel[i] * tmp[(yy * w + x) * ch + c];
        }
        od[(y * w + x) * ch + c] = acc;
      }
    }
  }
  return out;
}

// Mean absolute difference between two RGB images (0..255), same size.
export function meanAbsDiff(a, b) {
  const n = a.data.length;
  let sum = 0, max = 0, over10 = 0;
  for (let i = 0; i < n; i++) {
    const d = Math.abs(a.data[i] - b.data[i]);
    sum += d;
    if (d > max) max = d;
    if (d > 10) over10++;
  }
  return { mean: sum / n, max, pctOver10: (100 * over10) / n };
}
