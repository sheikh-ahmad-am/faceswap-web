// app.js — browser UI + model loading for the static face swap site.
// Pipeline lives in faceswap.js / imgproc.js (same code the Node test verified
// against the Python InsightFace app). All inference runs locally via
// onnxruntime-web (WebGPU when available, WASM fallback).
import { resizeBilinear } from './imgproc.js';
import { detectFaces, largestFace, getEmbedding, computeLatent, swapFace } from './faceswap.js';

const ORT_VERSION = '1.20.1';
const MODELS = {
  det: { el: 'm-det', url: 'models/det_10g.onnx', label: 'Face detector', size: 16923827 },
  rec: { el: 'm-rec', url: 'https://huggingface.co/richarrrddd/w600k_r50_v1/resolve/main/w600k_r50.onnx', label: 'Face reader', size: 174383860 },
  swap: { el: 'm-swap', url: 'https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx', label: 'Face swapper', size: 554253681 },
};
const EMAP_URL = 'models/emap.bin';
const MAX_TARGET_EDGE = 2048; // cap target photo so paste-back stays fast on phones

const $ = (id) => document.getElementById(id);
const statusEl = $('status');
const errorEl = $('error');
const warnEl = $('warn');
const swapBtn = $('swap-btn');

let ort = window.ort || null;
let sessions = null; // { det, rec, swap }
let emap = null; // Float32Array 512*512
let srcImg = null; // { w, h, channels, data }
let tgtImg = null;
let resultUrl = null;

// ---------- UI helpers ----------
function setStatus(text) { statusEl.textContent = text || ''; }
function showError(text) { errorEl.hidden = !text; errorEl.textContent = text || ''; }
function showWarn(text) { warnEl.hidden = !text; warnEl.textContent = text || ''; }
function setModel(id, pct, statusText, cls) {
  const root = $(MODELS[id].el);
  const fill = root.querySelector('.fill');
  const st = root.querySelector('.model-status');
  if (pct != null) fill.style.width = `${Math.min(100, Math.max(0, pct))}%`;
  if (statusText != null) { st.textContent = statusText; st.className = 'model-status' + (cls ? ' ' + cls : ''); }
  if (cls === 'cached') fill.classList.add('cached');
}
function fmtMB(bytes) { return (bytes / 1048576).toFixed(bytes > 100 * 1048576 ? 0 : 1) + ' MB'; }
function updateSwapButton() {
  swapBtn.disabled = !(sessions && srcImg && tgtImg);
}

// ---------- IndexedDB cache (models survive reloads) ----------
const DB_NAME = 'faceswap-cache';
const STORE = 'models';
function openDB() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}
async function idbGet(key) {
  try {
    const db = await openDB();
    return await new Promise((resolve, reject) => {
      const req = db.transaction(STORE, 'readonly').objectStore(STORE).get(key);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => reject(req.error);
    });
  } catch { return null; }
}
async function idbPut(key, value) {
  const db = await openDB();
  await new Promise((resolve, reject) => {
    const req = db.transaction(STORE, 'readwrite').objectStore(STORE).put(value, key);
    req.onsuccess = () => resolve();
    req.onerror = () => reject(req.error);
  });
}

// Fetch with progress; uses the IDB cache when present.
async function fetchModel(url, cacheKey, onProgress) {
  const cached = await idbGet(cacheKey);
  if (cached) {
    onProgress(cached.byteLength, cached.byteLength, true);
    return cached;
  }
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} while downloading ${url}`);
  const total = parseInt(resp.headers.get('content-length') || '0', 10) || null;
  const reader = resp.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    onProgress(received, total, false);
  }
  const buf = new Uint8Array(received);
  let off = 0;
  for (const c of chunks) { buf.set(c, off); off += c.length; }
  const ab = buf.buffer;
  try { await idbPut(cacheKey, ab); } catch { /* storage full/blocked: continue uncached */ }
  return ab;
}

async function createSession(buf, label) {
  const tries = [];
  if (navigator.gpu) tries.push('webgpu');
  tries.push('wasm');
  let lastErr = null;
  for (const provider of tries) {
    try {
      return await ort.InferenceSession.create(buf, { executionProviders: [provider] });
    } catch (e) { lastErr = e; }
  }
  throw new Error(`${label} could not start (${lastErr && lastErr.message ? lastErr.message : lastErr})`);
}

// ---------- Boot: load models ----------
async function boot() {
  if (!ort) {
    $('models-hint').textContent = 'could not load onnxruntime-web from the CDN — check your connection and reload.';
    showError('The AI runtime (onnxruntime-web) did not load. Please check your connection and reload the page.');
    return;
  }
  ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
  setStatus('Loading AI models…');
  try {
    const [detBuf, recBuf, swapBuf, emapBuf] = await Promise.all([
      fetchModel(MODELS.det.url, 'det_10g.onnx', (got, total, cached) => {
        setModel('det', total ? (100 * got) / total : null, cached ? 'cached ✓' : `${fmtMB(got)}${total ? ' / ' + fmtMB(total) : ''}`, cached ? 'cached' : '');
      }),
      fetchModel(MODELS.rec.url, 'w600k_r50.onnx', (got, total, cached) => {
        setModel('rec', total ? (100 * got) / total : null, cached ? 'cached ✓' : `${fmtMB(got)}${total ? ' / ' + fmtMB(total) : ''}`, cached ? 'cached' : '');
      }),
      fetchModel(MODELS.swap.url, 'inswapper_128.onnx', (got, total, cached) => {
        setModel('swap', total ? (100 * got) / total : null, cached ? 'cached ✓' : `${fmtMB(got)}${total ? ' / ' + fmtMB(total) : ''}`, cached ? 'cached' : '');
      }),
      fetch(EMAP_URL).then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status} for ${EMAP_URL}`);
        return r.arrayBuffer();
      }),
    ]);
    emap = new Float32Array(emapBuf);
    if (emap.length !== 512 * 512) throw new Error('emap.bin has the wrong size');

    setStatus('Starting face detector…');
    const det = await createSession(detBuf, MODELS.det.label);
    setModel('det', 100, 'ready ✓', 'done');
    setStatus('Starting face reader…');
    const rec = await createSession(recBuf, MODELS.rec.label);
    setModel('rec', 100, 'ready ✓', 'done');
    setStatus('Starting face swapper (this one is big, a few seconds)…');
    const swap = await createSession(swapBuf, MODELS.swap.label);
    setModel('swap', 100, 'ready ✓', 'done');
    sessions = { det, rec, swap };
    $('models-hint').textContent = 'ready ✓';
    setStatus('Models ready — pick two photos and press Swap.');
    updateSwapButton();
  } catch (e) {
    console.error(e);
    $('models-hint').textContent = 'failed';
    showError(`Could not load the AI models: ${e.message}. Check your connection (first visit needs Wi-Fi, ~745 MB) and reload.`);
    setStatus('');
  }
}

// ---------- Photo picking ----------
async function fileToImage(file) {
  let bmp;
  try {
    bmp = await createImageBitmap(file, { imageOrientation: 'fromImage' });
  } catch {
    bmp = await createImageBitmap(file);
  }
  const canvas = document.createElement('canvas');
  canvas.width = bmp.width;
  canvas.height = bmp.height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  const { data } = ctx.getImageData(0, 0, bmp.width, bmp.height);
  const rgb = new Float32Array(bmp.width * bmp.height * 3);
  for (let i = 0, j = 0; i < data.length; i += 4, j += 3) {
    rgb[j] = data[i]; rgb[j + 1] = data[i + 1]; rgb[j + 2] = data[i + 2];
  }
  bmp.close();
  return { w: bmp.width, h: bmp.height, channels: 3, data: rgb };
}

function capImage(img, maxEdge) {
  const edge = Math.max(img.w, img.h);
  if (edge <= maxEdge) return img;
  const nw = Math.round((img.w * maxEdge) / edge);
  const nh = Math.round((img.h * maxEdge) / edge);
  return resizeBilinear(img, nw, nh);
}

async function onPick(which, file) {
  if (!file) return;
  showError('');
  showWarn('');
  const prev = $(which === 'src' ? 'prev-src' : 'prev-tgt');
  const info = $(which === 'src' ? 'info-src' : 'info-tgt');
  prev.src = URL.createObjectURL(file);
  prev.hidden = false;
  info.textContent = 'Reading photo…';
  try {
    let img = await fileToImage(file);
    if (which === 'tgt') {
      const before = `${img.w}×${img.h}`;
      img = capImage(img, MAX_TARGET_EDGE);
      const after = `${img.w}×${img.h}`;
      info.textContent = `Photo ${after}${before !== after ? ` (scaled down from ${before} for speed)` : ''}`;
    } else {
      info.textContent = `Photo ${img.w}×${img.h}`;
    }
    if (which === 'src') srcImg = img; else tgtImg = img;
  } catch (e) {
    console.error(e);
    info.textContent = '';
    showError(`Could not read that photo (${e.message}). Try a JPG or PNG.`);
    if (which === 'src') srcImg = null; else tgtImg = null;
  }
  updateSwapButton();
}

$('file-src').addEventListener('change', (e) => onPick('src', e.target.files[0]));
$('file-tgt').addEventListener('change', (e) => onPick('tgt', e.target.files[0]));

// ---------- Swap ----------
function imageToCanvas(img) {
  const canvas = document.createElement('canvas');
  canvas.width = img.w;
  canvas.height = img.h;
  const ctx = canvas.getContext('2d');
  const imageData = ctx.createImageData(img.w, img.h);
  for (let i = 0, j = 0; i < imageData.data.length; i += 4, j += 3) {
    imageData.data[i] = Math.max(0, Math.min(255, Math.round(img.data[j])));
    imageData.data[i + 1] = Math.max(0, Math.min(255, Math.round(img.data[j + 1])));
    imageData.data[i + 2] = Math.max(0, Math.min(255, Math.round(img.data[j + 2])));
    imageData.data[i + 3] = 255;
  }
  ctx.putImageData(imageData, 0, 0);
  return canvas;
}

swapBtn.addEventListener('click', async () => {
  if (!sessions || !srcImg || !tgtImg) return;
  swapBtn.disabled = true;
  showError('');
  showWarn('');
  $('result-card').hidden = true;
  const t0 = performance.now();
  try {
    setStatus('Finding the source face…');
    const srcFaces = await detectFaces(ort, srcImg, sessions.det);
    if (srcFaces.length === 0) throw new Error('No face found in the SOURCE photo. Pick a clear, front-facing photo.');
    const srcFace = largestFace(srcFaces);
    const srcW = srcFace.bbox[2] - srcFace.bbox[0];
    if (srcW < 100) {
      showWarn('The source face is small / blurry — the swap may look rough. A bigger, clearer face photo works better.');
    } else if (srcFaces.length > 1) {
      showWarn(`Found ${srcFaces.length} faces in the source photo — using the largest one.`);
    }

    setStatus('Finding the face in the target photo…');
    const tgtFaces = await detectFaces(ort, tgtImg, sessions.det);
    if (tgtFaces.length === 0) throw new Error('No face found in the TARGET photo. Pick a photo with a clear, front-facing face.');
    const tgtFace = largestFace(tgtFaces);
    if (tgtFaces.length > 1) {
      showWarn(`Found ${tgtFaces.length} faces in the target photo — swapping the largest one.`);
    }

    setStatus('Reading the source face…');
    const emb = await getEmbedding(ort, srcImg, srcFace, sessions.rec);
    const latent = computeLatent(emb, emap);
    setStatus('Swapping… (a few seconds)');
    const result = await swapFace(ort, tgtImg, tgtFace, latent, sessions.swap);

    const canvas = imageToCanvas(result);
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
    if (resultUrl) URL.revokeObjectURL(resultUrl);
    resultUrl = URL.createObjectURL(blob);
    $('result-img').src = resultUrl;
    $('download-btn').href = resultUrl;
    $('result-card').hidden = false;
    $('result-card').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    setStatus(`Done in ${((performance.now() - t0) / 1000).toFixed(1)}s — all on your phone, nothing uploaded.`);
  } catch (e) {
    console.error(e);
    showError(e.message || String(e));
    setStatus('');
  } finally {
    swapBtn.disabled = false;
    updateSwapButton();
  }
});

$('clear-cache').addEventListener('click', async () => {
  try {
    await new Promise((resolve, reject) => {
      const req = indexedDB.deleteDatabase(DB_NAME);
      req.onsuccess = () => resolve();
      req.onerror = () => reject(req.error);
    });
    alert('Cached models cleared. Reload the page to download them again.');
  } catch {
    alert('Could not clear the cache.');
  }
});

boot();
