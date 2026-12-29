// app.js — browser UI + model loading for the static face swap site.
// Pipeline lives in faceswap.js / imgproc.js (same code the Node test verified
// against the Python InsightFace app). All inference runs locally via
// onnxruntime-web (WebGPU when available, WASM fallback).
import { resizeBilinear } from './imgproc.js';
import { detectFaces, largestFace, getEmbedding, computeLatent, swapFace } from './faceswap.js';
import { History, canvasToHistoryBlobs, ageLabel, formatDateTime } from './history.js';

const ORT_VERSION = '1.20.1';
const MODELS = {
  det: { el: 'm-det', url: 'models/det_10g.onnx', cacheKey: 'det_10g.onnx', label: 'Face detector', size: 16923827 },
  rec: { el: 'm-rec', url: 'https://huggingface.co/richarrrddd/w600k_r50_v1/resolve/main/w600k_r50.onnx', cacheKey: 'w600k_r50.onnx', label: 'Face reader', size: 174383860 },
  swap: { el: 'm-swap', url: 'https://huggingface.co/hacksider/deep-live-cam/resolve/main/inswapper_128_fp16.onnx', fallbackUrl: 'https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx', cacheKey: 'inswapper_128_fp16.onnx', fallbackCacheKey: 'inswapper_128.onnx', label: 'Face swapper', size: 277680638 },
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
let history = null; // History instance (local-only, IndexedDB)
let historyUrls = []; // object URLs created for the gallery — revoked on re-render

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

// A step that never finishes must never hang silently: race it against a
// clock and turn the stall into a visible error with the step name in it.
function withTimeout(promise, ms, label) {
  let t;
  const to = new Promise((_, reject) => {
    t = setTimeout(() => reject(new Error(`${label} timed out after ${Math.round(ms / 1000)}s — the browser may be low on memory or storage`)), ms);
  });
  return Promise.race([promise.finally(() => clearTimeout(t)), to]);
}

// ---------- Model cache (Cache Storage: built for large files) ----------
// WHY NOT IndexedDB: Chrome caps ONE IndexedDB value at ~127 MB, and a
// 554 MB structured-clone round-trip wedges the page (verified in headless
// Chrome, 29 Dec 2026: the 554 MB put failed with "too large, max 133169152
// bytes" on one profile and wedged the renderer on another — and the cache
// never persisted, so every reload re-downloaded). Cache Storage stores whole
// Responses on disk with no cloning: 554 MB put 20.9s, read 2.2s, exact
// bytes, survives reloads (same headless-Chrome run).
const CACHE_NAME = 'faceswap-models-v1';
const LEGACY_IDB_DB = 'faceswap-cache'; // v1 stored the small detector here; cleared by "Clear cached models"

// Fetch with progress, streaming straight into Cache Storage.
//
// MEMORY (why this matters): the old code read the whole download into
// JS chunks, built a Blob, then called blob.arrayBuffer() — so a 554 MB
// model peaked at ~1.1 GB of live JS bytes (chunks + blob + arrayBuffer
// copy) before the ONNX session's own WASM copy. On the user's phone
// (vivo Y20G) that killed the renderer tab every time the download
// crossed ~400 MB — twice, despite good internet (29 Dec 2026). The new
// path never holds the file in JS memory: Cache Storage pulls the
// download through a ReadableStream whose pull() reads one chunk from
// the network only when the cache asks for it, so backpressure holds
// the in-flight memory at ~one chunk. (A tee() version of this was
// tried first and did NOT backpressure — the tee queued ~230 MB in the
// JS heap on a fast network because Cache Storage consumes slower than
// localhost delivers. Pull-based flow is what actually holds.)
// The swapper is also the fp16 model now (265 MB, not 554 MB) — same
// swap quality (Node test: mean pixel diff 1.33 vs fp32, visually
// identical), half the download and half the session-creation peak.
async function fetchModel(url, cacheKey, onProgress, setPhase) {
  const cache = await caches.open(CACHE_NAME);
  const hit = await cache.match(cacheKey);
  if (hit) {
    setPhase('cached ✓ — reading…');
    const ab = await withTimeout(hit.arrayBuffer(), 120000, `reading cached ${cacheKey}`);
    onProgress(ab.byteLength, ab.byteLength, true);
    return ab;
  }
  setPhase('downloading…');
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} while downloading ${url}`);
  const total = parseInt(resp.headers.get('content-length') || '0', 10) || null;
  // Pull-based streaming into Cache Storage: the cache pulls one chunk
  // at a time from this stream, and each pull() reads one chunk from
  // the network only then. If the cache (disk) is slower than the
  // network, the network stalls instead of queueing in JS memory.
  const reader = resp.body.getReader();
  let received = 0;
  const stream = new ReadableStream({
    async pull(controller) {
      const { done, value } = await reader.read();
      if (done) { controller.close(); return; }
      received += value.length;
      onProgress(received, total, false);
      controller.enqueue(value);
    },
    cancel() { reader.cancel().catch(() => {}); },
  });
  // The download finished; wait for the cache write to land. If the
  // cache write failed, the bytes are gone (they were never held in
  // memory) — fall back to a plain buffered download so this visit
  // still works.
  setPhase('saving to cache…');
  const putPromise = cache.put(cacheKey, new Response(stream, { headers: resp.headers }));
  try {
    await withTimeout(putPromise, 300000, `saving ${cacheKey} to cache`);
  } catch (e) {
    try { reader.releaseLock(); } catch { /* already released */ }
    showWarn(`Could not save ${cacheKey} to the on-device cache (${e.message}) — downloading it into memory for this visit instead; it will download again next visit too.`);
    return fetchModelBuffered(url, cacheKey, onProgress, setPhase);
  }
  try { reader.releaseLock(); } catch { /* already released */ }
  // Read the just-cached entry back for the session. (One ArrayBuffer,
  // freed right after the session is created in loadOne.)
  const saved = await cache.match(cacheKey);
  if (!saved) throw new Error(`cache lost ${cacheKey} right after saving it`);
  setPhase('reading from cache…');
  return withTimeout(saved.arrayBuffer(), 120000, `reading cached ${cacheKey}`);
}

// Buffered fallback: only used when the streaming cache write fails (or
// the stream cannot be tee'd). Holds the whole file in memory once —
// the old behaviour — so it can still crash a low-memory phone; it
// exists so a cache failure alone does not kill the visit.
async function fetchModelBuffered(url, cacheKey, onProgress, setPhase) {
  const cache = await caches.open(CACHE_NAME);
  setPhase('downloading…');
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
  const blob = new Blob(chunks);
  chunks.length = 0;
  setPhase('saving to cache…');
  try {
    await withTimeout(cache.put(cacheKey, new Response(blob)), 300000, `saving ${cacheKey} to cache`);
  } catch (e) {
    // A failed cache write must NOT kill this visit — the bytes are already
    // in hand. Warn visibly (it will just download again next visit).
    showWarn(`Could not save ${cacheKey} to the on-device cache (${e.message}) — it will download again next visit, but the swap still works now.`);
  }
  return blob.arrayBuffer();
}

async function createSession(buf, label) {
  const errors = [];
  if (navigator.gpu) {
    try {
      return await withTimeout(
        ort.InferenceSession.create(buf, { executionProviders: ['webgpu'] }),
        60000, `${label} (WebGPU)`);
    } catch (e) { errors.push(`WebGPU: ${e && e.message ? e.message : e}`); }
  }
  try {
    return await withTimeout(
      ort.InferenceSession.create(buf, { executionProviders: ['wasm'] }),
      300000, `${label} (WASM)`);
  } catch (e) { errors.push(`WASM: ${e && e.message ? e.message : e}`); }
  throw new Error(`${label} could not start — ${errors.join(' | ')}`);
}

// Load ONE model end-to-end (download/cache → session), then drop the raw
// bytes so peak memory stays at ~one model, not all three at once (~745 MB
// of buffers + their chunk copies wedged the old parallel boot). If the
// primary source fails, try the fallback URL (swapper only: fp32 inswapper
// from the original mirror). Throws an error prefixed with the exact step
// that failed.
async function loadOne(id) {
  const M = MODELS[id];
  let step = `${M.label} — downloading`;
  const setPhase = (text) => {
    step = `${M.label} — ${text}`;
    setModel(id, null, text);
    setStatus(step + '…');
  };
  const progress = (got, total, cached) => {
    setModel(id, total ? (100 * got) / total : null, cached ? 'cached ✓' : `${fmtMB(got)}${total ? ' / ' + fmtMB(total) : ''}`, cached ? 'cached' : '');
  };
  try {
    let buf;
    let fromFallback = false;
    try {
      buf = await fetchModel(M.url, M.cacheKey, progress, setPhase);
    } catch (e) {
      if (!M.fallbackUrl) throw e;
      setPhase('first source failed — trying the backup…');
      setStatus(`${M.label} — first source failed (${e.message || e}), trying the backup…`);
      buf = await fetchModel(M.fallbackUrl, M.fallbackCacheKey || M.cacheKey, progress, setPhase);
      fromFallback = true;
    }
    step = `${M.label} — starting session`;
    setModel(id, 100, 'starting session…');
    setStatus(step + '…');
    const session = await createSession(buf, M.label);
    // The session holds its own copy of the weights in WASM memory — drop
    // the raw bytes now so the next model starts from a clean slate.
    buf = null;
    setModel(id, 100, 'ready ✓', 'done');
    setStatus(`${M.label} ready ✓`);
    return { session, fromFallback };
  } catch (e) {
    setModel(id, 100, 'failed: ' + (e.message || e), 'err');
    throw new Error(`${step}: ${e.message || e}`);
  }
}

// ---------- Boot: load models, one at a time ----------
async function boot() {
  if (!ort) {
    $('models-hint').textContent = 'could not load onnxruntime-web from the CDN — check your connection and reload.';
    showError('The AI runtime (onnxruntime-web) did not load. Please check your connection and reload the page.');
    return;
  }
  ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
  // No cross-origin isolation on GitHub Pages, so WASM threads would fall
  // back to single-thread anyway — pin it explicitly and skip the
  // SharedArrayBuffer path entirely.
  ort.env.wasm.numThreads = 1;
  setStatus('Loading AI models…');
  try {
    // Tiny bundled file first: fails fast if the site itself is broken.
    setStatus('Loading face map…');
    const emapBuf = await (async () => {
      const r = await fetch(EMAP_URL);
      if (!r.ok) throw new Error(`HTTP ${r.status} for ${EMAP_URL}`);
      return r.arrayBuffer();
    })();
    emap = new Float32Array(emapBuf);
    if (emap.length !== 512 * 512) throw new Error('emap.bin has the wrong size');

    const det = (await loadOne('det')).session;
    const rec = (await loadOne('rec')).session;
    const swapRes = await loadOne('swap');
    const swap = swapRes.session;
    sessions = { det, rec, swap };
    // Earlier versions cached the 554 MB fp32 swapper under
    // 'inswapper_128.onnx'. The fp16 model replaces it — delete the old
    // entry now so the phone is not carrying both (~830 MB) in storage.
    // BUT only when the fp16 primary actually loaded: if the fp32
    // fallback was used, 'inswapper_128.onnx' holds the LIVE model, and
    // deleting it would force a re-download on every visit.
    if (!swapRes.fromFallback) {
      try {
        const cache = await caches.open(CACHE_NAME);
        await cache.delete('inswapper_128.onnx');
      } catch { /* best effort — a stale cache entry is harmless */ }
    }
    $('models-hint').textContent = 'ready ✓';
    setStatus('Models ready — pick two photos and press Swap.');
    updateSwapButton();
  } catch (e) {
    console.error(e);
    $('models-hint').textContent = 'failed';
    showError(`Could not load the AI models. ${e.message}. Check your connection (first visit needs Wi-Fi, ~470 MB) and reload the page. If it keeps failing, tap "Clear cached models" below and reload.`);
    setStatus('');
  }
}

// ---------- Photo picking ----------
async function fileToImage(file) {
  let bmp;
  try {
    // NOTE: the enum value is 'from-image' (hyphenated). 'fromImage' is not
    // a valid ImageOrientation and throws.
    bmp = await createImageBitmap(file, { imageOrientation: 'from-image' });
  } catch {
    bmp = await createImageBitmap(file);
  }
  // NB: bmp.width/height read 0 AFTER bmp.close() — capture them first.
  // (v1 called close() before the return and silently produced 0×0 images,
  // which is why the first live test showed "Photo 0×0" and "No face found".)
  const w = bmp.width;
  const h = bmp.height;
  if (!w || !h) { bmp.close(); throw new Error('photo decoded to 0×0 — try a different file'); }
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  const { data } = ctx.getImageData(0, 0, w, h);
  const rgb = new Float32Array(w * h * 3);
  for (let i = 0, j = 0; i < data.length; i += 4, j += 3) {
    rgb[j] = data[i]; rgb[j + 1] = data[i + 1]; rgb[j + 2] = data[i + 2];
  }
  bmp.close();
  return { w, h, channels: 3, data: rgb };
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

// ---------- History (local-only, IndexedDB) ----------
// Runs independently of model loading — a swap is saved here even if the
// models were already ready. A history failure never breaks the swap.
async function initHistory() {
  try {
    history = await History.open();
    // Best effort: ask the browser to keep the History store (and the
    // model cache) when it is short on space. Never blocks the swap.
    if (navigator.storage && navigator.storage.persist) {
      navigator.storage.persist().catch(() => {});
    }
    await renderHistory();
  } catch (e) {
    console.error('History unavailable:', e);
    $('history-empty').hidden = true;
    const el = $('history-error');
    el.hidden = false;
    el.textContent = 'History is unavailable in this browser mode (private browsing?) — swaps still work, they just will not be saved.';
  }
}

async function renderHistory() {
  if (!history) return;
  const listEl = $('history-list');
  const emptyEl = $('history-empty');
  const clearBtn = $('history-clear');
  for (const u of historyUrls) URL.revokeObjectURL(u);
  historyUrls = [];
  let items = [];
  try {
    items = await history.list();
  } catch (e) {
    // Reads can flake when the disk is nearly full (a transaction that
    // worked a moment ago can fail while LevelDB compacts). Retry once
    // before showing an empty gallery for data that is actually there.
    console.error('Could not read History (retrying once):', e);
    await new Promise((r) => setTimeout(r, 500));
    try {
      items = await history.list();
    } catch (e2) {
      console.error('Could not read History:', e2);
    }
  }
  listEl.innerHTML = '';
  emptyEl.hidden = items.length > 0;
  clearBtn.hidden = items.length === 0;
  for (const it of items) {
    const thumbUrl = URL.createObjectURL(it.thumb);
    const fullUrl = URL.createObjectURL(it.blob);
    historyUrls.push(thumbUrl, fullUrl);
    const card = document.createElement('div');
    card.className = 'history-item';
    const img = document.createElement('img');
    img.src = thumbUrl;
    img.alt = 'Past swap';
    img.className = 'history-thumb';
    img.loading = 'lazy';
    const meta = document.createElement('div');
    meta.className = 'history-meta';
    const when = document.createElement('div');
    when.className = 'history-when';
    when.textContent = `${formatDateTime(it.createdAt)} · ${ageLabel(it.createdAt)}`;
    const actions = document.createElement('div');
    actions.className = 'history-actions';
    const dl = document.createElement('a');
    dl.href = fullUrl;
    dl.download = `face-swap-${new Date(it.createdAt).toISOString().slice(0, 19).replace(/[:T]/g, '-')}.jpg`;
    dl.className = 'history-btn';
    dl.textContent = 'Download';
    const del = document.createElement('button');
    del.className = 'history-btn danger';
    del.textContent = 'Delete';
    del.addEventListener('click', async () => {
      await history.remove(it.id);
      await renderHistory();
    });
    actions.append(dl, del);
    meta.append(when, actions);
    card.append(img, meta);
    listEl.append(card);
  }
}

$('history-clear').addEventListener('click', async () => {
  if (!history) return;
  if (!confirm('Delete all saved swaps from History? This cannot be undone.')) return;
  await history.clear();
  await renderHistory();
});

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
    if (history) {
      try {
        await history.add(await canvasToHistoryBlobs(canvas));
        await renderHistory();
      } catch (e) {
        console.error('Could not save to History:', e);
        const name = (e && e.name) || 'Error';
        const msg = (e && e.message) || String(e);
        showWarn(`Swap worked, but this result could not be saved to History — ${name}: ${msg} (step: saving the result to on-device History). Freeing some storage and swapping again usually fixes it.`);
        // Refresh the gallery anyway: the recovery may have pruned old
        // entries, so the displayed list can be stale.
        await renderHistory();
      }
    }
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
  const errs = [];
  try { await caches.delete(CACHE_NAME); } catch (e) { errs.push(e); }
  try {
    await new Promise((resolve, reject) => {
      const req = indexedDB.deleteDatabase(LEGACY_IDB_DB);
      req.onsuccess = () => resolve();
      req.onerror = () => reject(req.error);
    });
  } catch (e) { errs.push(e); }
  alert(errs.length ? 'Could not clear the cache.' : 'Cached models cleared. Reload the page to download them again.');
});

boot();
initHistory();
