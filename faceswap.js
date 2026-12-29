// faceswap.js — InsightFace pipeline in pure JS (no DOM, no Node APIs).
// Mirrors ~/workspace/faceswap/swap.py exactly:
//   SCRFD det_10g (640x640, NMS 0.4, thresh 0.5) -> 5-pt landmarks
//   ArcFace w600k_r50 on 112x112 aligned crop -> 512-dim normed embedding
//   inswapper_128 (target aligned 128 crop + latent) -> paste-back blend
// `ort` is the onnxruntime module (onnxruntime-node in the test, onnxruntime-web
// in the browser). Images are { w, h, channels, data } Float32Array RGB 0..255.

import { estimateNorm, warpAffine, invertAffine, resizeBilinear, erode, gaussianBlur, makeImage } from './imgproc.js';

const DET_SIZE = 640;
const STRIDES = [8, 16, 32];

function toNCHW(img) {
  const { w, h, channels: ch, data } = img;
  const out = new Float32Array(ch * w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      for (let c = 0; c < ch; c++) {
        out[c * w * h + y * w + x] = data[(y * w + x) * ch + c];
      }
    }
  }
  return out;
}

function fromCHW(chw, w, h, ch) {
  const data = new Float32Array(w * h * ch);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      for (let c = 0; c < ch; c++) {
        data[(y * w + x) * ch + c] = chw[c * w * h + y * w + x];
      }
    }
  }
  return { w, h, channels: ch, data };
}

async function runSession(ort, session, feeds) {
  const out = await session.run(feeds);
  const result = [];
  for (const name of session.outputNames) result.push(out[name]);
  return result;
}

function nms(dets, thresh) {
  // dets: [{bbox:[x1,y1,x2,y2], score}] sorted by score desc. Returns kept indices.
  const n = dets.length;
  const areas = dets.map((d) => (d.bbox[2] - d.bbox[0] + 1) * (d.bbox[3] - d.bbox[1] + 1));
  const order = dets.map((_, i) => i);
  const keep = [];
  let remaining = order.slice();
  while (remaining.length > 0) {
    const i = remaining[0];
    keep.push(i);
    const next = [];
    for (let j = 1; j < remaining.length; j++) {
      const k = remaining[j];
      const xx1 = Math.max(dets[i].bbox[0], dets[k].bbox[0]);
      const yy1 = Math.max(dets[i].bbox[1], dets[k].bbox[1]);
      const xx2 = Math.min(dets[i].bbox[2], dets[k].bbox[2]);
      const yy2 = Math.min(dets[i].bbox[3], dets[k].bbox[3]);
      const w = Math.max(0, xx2 - xx1 + 1);
      const hh = Math.max(0, yy2 - yy1 + 1);
      const inter = w * hh;
      const ovr = inter / (areas[i] + areas[k] - inter);
      if (ovr <= thresh) next.push(k);
    }
    remaining = next;
  }
  return keep;
}

// SCRFD detect. Returns faces sorted by score desc: { bbox, score, kps: [[x,y] x5] }.
export async function detectFaces(ort, img, detSession, threshold = 0.5) {
  const { w: iw, h: ih } = img;
  // Letterbox into 640x640 (insightface scrfd._detect_candidates).
  const imRatio = ih / iw;
  const modelRatio = 1.0;
  let newW, newH;
  if (imRatio > modelRatio) {
    newH = DET_SIZE;
    newW = Math.floor(newH / imRatio);
  } else {
    newW = DET_SIZE;
    newH = Math.floor(newW * imRatio);
  }
  const detScale = newH / ih;
  const resized = resizeBilinear(img, newW, newH);
  const canvas = makeImage(DET_SIZE, DET_SIZE, 3, 0);
  for (let y = 0; y < newH; y++) {
    for (let x = 0; x < newW; x++) {
      for (let c = 0; c < 3; c++) {
        canvas.data[(y * DET_SIZE + x) * 3 + c] = resized.data[(y * newW + x) * 3 + c];
      }
    }
  }
  // Blob: (RGB - 127.5) / 128, NCHW.
  const nchw = toNCHW(canvas);
  for (let i = 0; i < nchw.length; i++) nchw[i] = (nchw[i] - 127.5) / 128.0;
  const inputName = detSession.inputNames[0];
  const outs = await runSession(ort, detSession, {
    [inputName]: new ort.Tensor('float32', nchw, [1, 3, DET_SIZE, DET_SIZE]),
  });
  // outs order: score8, score16, score32, bbox8, bbox16, bbox32, kps8, kps16, kps32
  const candidates = [];
  for (let idx = 0; idx < 3; idx++) {
    const stride = STRIDES[idx];
    const scores = outs[idx].data; // [N, 1]
    const bboxes = outs[idx + 3].data; // [N, 4]
    const kpss = outs[idx + 6].data; // [N, 10]
    const H = DET_SIZE / stride;
    const W = DET_SIZE / stride;
    const N = H * W * 2;
    // Anchor centers: mgrid row-major, each center duplicated (2 anchors).
    for (let a = 0; a < N; a++) {
      const score = scores[a];
      if (score < threshold) continue;
      const cell = Math.floor(a / 2);
      const cy = Math.floor(cell / W);
      const cx = cell % W;
      const px = cx * stride;
      const py = cy * stride;
      const d0 = bboxes[a * 4 + 0] * stride;
      const d1 = bboxes[a * 4 + 1] * stride;
      const d2 = bboxes[a * 4 + 2] * stride;
      const d3 = bboxes[a * 4 + 3] * stride;
      const kps = [];
      for (let j = 0; j < 5; j++) {
        kps.push([px + kpss[a * 10 + j * 2] * stride, py + kpss[a * 10 + j * 2 + 1] * stride]);
      }
      candidates.push({
        bbox: [px - d0, py - d1, px + d2, py + d3],
        score,
        kps,
      });
    }
  }
  candidates.sort((a, b) => b.score - a.score);
  const keep = nms(candidates, 0.4);
  return keep.map((i) => {
    const f = candidates[i];
    return {
      bbox: f.bbox.map((v) => v / detScale),
      score: f.score,
      kps: f.kps.map(([x, y]) => [x / detScale, y / detScale]),
    };
  });
}

export function largestFace(faces) {
  if (!faces || faces.length === 0) return null;
  let best = faces[0];
  let bestArea = -1;
  for (const f of faces) {
    const area = (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]);
    if (area > bestArea) { bestArea = area; best = f; }
  }
  return best;
}

// ArcFace w600k_r50: 112x112 aligned crop, (RGB-127.5)/127.5 -> L2-normalized 512-dim.
export async function getEmbedding(ort, img, face, recSession) {
  const M = estimateNorm(face.kps, 112);
  const aligned = warpAffine(img, M, 112, 112);
  const nchw = toNCHW(aligned);
  for (let i = 0; i < nchw.length; i++) nchw[i] = (nchw[i] - 127.5) / 127.5;
  const inputName = recSession.inputNames[0];
  const outs = await runSession(ort, recSession, {
    [inputName]: new ort.Tensor('float32', nchw, [1, 3, 112, 112]),
  });
  const emb = Float32Array.from(outs[0].data);
  let norm = 0;
  for (let i = 0; i < 512; i++) norm += emb[i] * emb[i];
  norm = Math.sqrt(norm);
  for (let i = 0; i < 512; i++) emb[i] /= norm;
  return emb;
}

// latent = normalize( normedEmbedding @ emap ), emap is Float32Array 512*512 row-major.
export function computeLatent(normedEmbedding, emap) {
  const latent = new Float32Array(512);
  for (let j = 0; j < 512; j++) {
    let acc = 0;
    for (let i = 0; i < 512; i++) acc += normedEmbedding[i] * emap[i * 512 + j];
    latent[j] = acc;
  }
  let norm = 0;
  for (let i = 0; i < 512; i++) norm += latent[i] * latent[i];
  norm = Math.sqrt(norm);
  for (let i = 0; i < 512; i++) latent[i] /= norm;
  return latent;
}

// inswapper_128 + paste-back (mirrors insightface INSwapper.get with paste_back=True).
// NOTE: insightface computes fake_diff, dilates and blurs it, then discards it
// (the "#img_mask = fake_diff" line is commented out) — so it is skipped here.
export async function swapFace(ort, targetImg, targetFace, latent, swapSession) {
  const M = estimateNorm(targetFace.kps, 128);
  const aimg = warpAffine(targetImg, M, 128, 128);
  const blob = toNCHW(aimg);
  for (let i = 0; i < blob.length; i++) blob[i] /= 255.0;
  const outs = await runSession(ort, swapSession, {
    target: new ort.Tensor('float32', blob, [1, 3, 128, 128]),
    source: new ort.Tensor('float32', latent, [1, 512]),
  });
  const pred = outs[0].data; // [1,3,128,128] RGB float 0..1
  const fake = fromCHW(pred, 128, 128, 3);
  for (let i = 0; i < fake.data.length; i++) {
    fake.data[i] = Math.min(255, Math.max(0, 255 * fake.data[i]));
  }
  const IM = invertAffine(M);
  const warpedFake = warpAffine(fake, IM, targetImg.w, targetImg.h);
  const white = makeImage(128, 128, 1, 255);
  const warpedWhite = warpAffine(white, IM, targetImg.w, targetImg.h);
  // Threshold white mask: >20 -> 255.
  const mask = warpedWhite;
  for (let i = 0; i < mask.data.length; i++) {
    if (mask.data[i] > 20) mask.data[i] = 255;
  }
  // Mask size from the thresholded mask (before erosion).
  let minH = Infinity, maxH = -Infinity, minW = Infinity, maxW = -Infinity;
  for (let y = 0; y < mask.h; y++) {
    for (let x = 0; x < mask.w; x++) {
      if (mask.data[y * mask.w + x] === 255) {
        if (y < minH) minH = y;
        if (y > maxH) maxH = y;
        if (x < minW) minW = x;
        if (x > maxW) maxW = x;
      }
    }
  }
  const maskH = maxH - minH;
  const maskW = maxW - minW;
  const maskSize = Math.floor(Math.sqrt(maskH * maskW));
  const kErode = Math.max(Math.floor(maskSize / 10), 10);
  const eroded = erode(mask, kErode);
  const kBlur = Math.max(Math.floor(maskSize / 20), 5);
  const blurred = gaussianBlur(eroded, 2 * kBlur + 1);
  // Merge: mask * fake + (1 - mask) * target.
  const out = makeImage(targetImg.w, targetImg.h, 3);
  const n = targetImg.w * targetImg.h;
  for (let p = 0; p < n; p++) {
    const m = blurred.data[p] / 255.0;
    for (let c = 0; c < 3; c++) {
      out.data[p * 3 + c] =
        m * warpedFake.data[p * 3 + c] + (1 - m) * targetImg.data[p * 3 + c];
    }
  }
  return out;
}

// Full pipeline: source image -> target image -> swapped image.
// sessions: { det, rec, swap }, emap: Float32Array 512*512.
export async function swapImages(ort, srcImg, tgtImg, sessions, emap, onProgress) {
  const log = onProgress || (() => {});
  log('detecting source face…');
  const srcFaces = await detectFaces(ort, srcImg, sessions.det);
  if (srcFaces.length === 0) throw new Error('No face found in the source photo.');
  const srcFace = largestFace(srcFaces);
  log('detecting target face…');
  const tgtFaces = await detectFaces(ort, tgtImg, sessions.det);
  if (tgtFaces.length === 0) throw new Error('No face found in the target photo.');
  const tgtFace = largestFace(tgtFaces);
  log('reading source face…');
  const emb = await getEmbedding(ort, srcImg, srcFace, sessions.rec);
  const latent = computeLatent(emb, emap);
  log('swapping…');
  const result = await swapFace(ort, tgtImg, tgtFace, latent, sessions.swap);
  return { result, srcFace, tgtFace };
}
