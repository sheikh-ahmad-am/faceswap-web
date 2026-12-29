# Face Swap — static website (GitHub Pages)

100% in-browser face swap. Same InsightFace engine as the Python app in
`~/workspace/faceswap/` (SCRFD + ArcFace w600k_r50 + inswapper_128), re-implemented
in vanilla JS with ONNX Runtime Web. No server, no uploads — photos never leave
the phone.

## Files

| File | What it is |
|---|---|
| `index.html` | Page + UI |
| `style.css` | Dark mobile-friendly theme |
| `app.js` | Browser UI, model loading (progress + Cache Storage cache), WebGPU→WASM fallback |
| `history.js` | Local-only History (IndexedDB): save / list / delete / clear, 2-day auto-delete, 20 cap |
| `faceswap.js` | The pipeline: detect → align → embed → swap → paste-back (shared with the Node test) |
| `imgproc.js` | Pure-JS image math mirroring OpenCV (warpAffine, resize, erode, GaussianBlur, Umeyama similarity transform) |
| `models/det_10g.onnx` | SCRFD detector, bundled in the repo (16,923,827 bytes) |
| `models/emap.bin` | inswapper latent-mapping matrix (512×512 float32, 1,048,576 bytes), extracted from inswapper_128.onnx |
| `test/node-test.mjs` | Node test — runs the exact browser pipeline with onnxruntime-node + sharp |
| `test/history-test.mjs` | Node test — History rules (cap, TTL, delete, clear, age labels) with an in-memory store |
| `test/node-swap-test.jpg` | Node test output (verified vs the Python app) |

## Models — sizes and sources

| Model | Bytes | Loads from |
|---|---|---|
| `det_10g.onnx` (SCRFD) | 16,923,827 | Bundled in the repo (`models/`) |
| `w600k_r50.onnx` (ArcFace) | 174,383,860 | Runtime, Hugging Face: `https://huggingface.co/richarrrddd/w600k_r50_v1/resolve/main/w600k_r50.onnx` |
| `inswapper_128.onnx` | 554,253,681 | Runtime, Hugging Face: `https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx` |
| `emap.bin` | 1,048,576 | Bundled in the repo (`models/`) — last initializer of inswapper_128.onnx |

Only the two files under 100 MB are bundled — GitHub rejects files over 100 MB.
The two big models load at runtime from Hugging Face (both verified public,
not gated, final CDN answers `access-control-allow-origin: *`, sizes match the
local copies byte-for-byte) and are cached in **Cache Storage** after the first
visit, so repeat visits load instantly. First visit downloads ~745 MB total.

## Caching — why Cache Storage, not IndexedDB (fixed 29 Dec 2026)

v1 cached models as single IndexedDB values. That can never work for the big
models: Chrome caps ONE IndexedDB value at ~127 MB, and a 554 MB
structured-clone round-trip wedges the page. Observed in a real browser test
(29 Dec, ~30 min): downloads reached 100% but the Swap button never enabled,
no error was shown, and a reload re-downloaded everything from scratch.
Reproduced in headless Chrome the same day:

- IDB put of the 554 MB buffer: **failed** with "too large, max 133169152
  bytes" on a small-profile run; on a real-disk profile the put "succeeded"
  but the page then wedged (read-back never completed).
- Cache Storage put of the same 554 MB: **20.9s**, read-back **2.2s**, exact
  bytes; the 174 MB reader: put 1.7s, read 0.9s. Both survive reloads.
- ONNX session creation from the buffer was never the problem: WASM sessions
  for all three models create in 1–3.5s (WebGPU fails fast in headless
  Chrome, "no available backend", and falls back to WASM).

The fix (v2, `app.js` only): models load **one at a time** (download →
session → drop the raw bytes, so peak memory is ~one model, not all three);
big models are stored via Cache Storage as whole Responses (no cloning);
every step has a visible per-model status (`downloading…` / `saving to
cache…` / `starting session…` / `ready ✓` / `failed: …`) and a timeout that
turns a stall into an error instead of an infinite "loading…". A failed
cache write only warns — the swap still works that visit.

## History (added 29 Dec 2026)

After every successful swap the result is saved to a History gallery on the
page (newest first): thumbnail, date/time + age ("just now", "5 min ago",
"yesterday"), a per-item Download and Delete button, and a "Clear all
history" button (with a confirm). Entries older than **2 days auto-delete**
(pruned on page load and on every save); at most the **20 most recent**
swaps are kept. Each entry stores the result as a JPEG (max 1600px long
edge) plus a small thumbnail — a few hundred KB per entry, ~8 MB worst
case for a full History.

Storage is **local-only IndexedDB on the user's phone** — nothing is
uploaded anywhere. (The ~127 MB IndexedDB single-value cap does not apply:
entries are tiny; only the 554 MB model needed Cache Storage.) If IndexedDB
is unavailable (e.g. private browsing), the page shows a note in the
History section and swaps still work — they just are not saved. A History
failure never breaks the swap itself.

Verified by `node test/history-test.mjs` (19 checks: cap, TTL boundary,
delete, clear, age labels, date format) and a headless-Chrome run of the
live page (swap lands in History, reload keeps it, per-item delete removes
it, Clear all empties it).

## Verification (29 Dec 2026)

Node test (`node test/node-test.mjs`, onnxruntime-node 1.20.1 + sharp) runs the
exact browser pipeline on the same two photos as the Python app:

- Landmarks vs Python: max diff **0.044 px** (source), **0.066 px** (target)
- Alignment matrices vs Python: max diff **0.056** / **0.13**
- Final image vs Python `swap-test-1.jpg`: **mean abs diff 1.12** (0–255 scale),
  max 18.0, only 0.01% of pixels differ by >10 — i.e. the JS pipeline matches
  the Python InsightFace pipeline. Output read visually: clean swap, no
  smearing, no black bands. Output: `test/node-swap-test.jpg`.

Re-run after the v2 caching fix (29 Dec 2026): Node test still passes
(pipeline files untouched). The fixed page was also loaded in headless
Chrome against local mirrors of the CDN/Hugging Face resources (the
sandbox proxy blocks Chromium's CONNECT tunnels, so the live URLs could
not be used from the headless run — the real browser reaches them fine):
cold first visit ready in 109s (all three models "ready ✓"), a real swap
of the two test photos completed in 26.5s and reads visually clean (face
visibly swapped, no smearing, no black bands), and a reload was ready in
13s with all three models cached (no re-download).

That headless run also caught a SECOND bug, in `fileToImage` (also fixed
in v2): `bmp.close()` was called BEFORE reading `bmp.width`/`bmp.height`
for the return value — after `close()` both read 0, so every photo was
silently decoded as 0×0 ("Photo 0×0", "No face found"). The width/height
are now captured before `close()`, with a guard that throws a clear error
if a photo ever decodes to 0×0. The `createImageBitmap` option was also
corrected: the enum value is `'from-image'`, not `'fromImage'` (invalid —
it threw and fell back to the no-options call).

## Deploy

Push this directory to a GitHub repo and enable Pages (branch: main, folder: /).
Or serve locally: `python3 -m http.server` in this directory.

## Known limits

- First load is heavy (~745 MB download, then cached). On slow mobile data it
  takes a while; Wi-Fi recommended.
- The 554 MB swapper needs ~1 GB RAM while running; very old / low-RAM phones
  may fail to start it (the page shows the error instead of crashing silently).
- Target photos are capped at 2048 px on the long edge for speed; the result
  is at that size.
- Only the largest face in each photo is swapped.
- `gh` CLI in this sandbox is **not** logged in — deployment from here needs a
  login first (or push from elsewhere).
