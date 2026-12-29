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
| `app.js` | Browser UI, model loading (progress + IndexedDB cache), WebGPU→WASM fallback |
| `faceswap.js` | The pipeline: detect → align → embed → swap → paste-back (shared with the Node test) |
| `imgproc.js` | Pure-JS image math mirroring OpenCV (warpAffine, resize, erode, GaussianBlur, Umeyama similarity transform) |
| `models/det_10g.onnx` | SCRFD detector, bundled in the repo (16,923,827 bytes) |
| `models/emap.bin` | inswapper latent-mapping matrix (512×512 float32, 1,048,576 bytes), extracted from inswapper_128.onnx |
| `test/node-test.mjs` | Node test — runs the exact browser pipeline with onnxruntime-node + sharp |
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
local copies byte-for-byte) and are cached in IndexedDB after the first visit,
so repeat visits load instantly. First visit downloads ~745 MB total.

## Verification (29 Dec 2026)

Node test (`node test/node-test.mjs`, onnxruntime-node 1.20.1 + sharp) runs the
exact browser pipeline on the same two photos as the Python app:

- Landmarks vs Python: max diff **0.044 px** (source), **0.066 px** (target)
- Alignment matrices vs Python: max diff **0.056** / **0.13**
- Final image vs Python `swap-test-1.jpg`: **mean abs diff 1.12** (0–255 scale),
  max 18.0, only 0.01% of pixels differ by >10 — i.e. the JS pipeline matches
  the Python InsightFace pipeline. Output read visually: clean swap, no
  smearing, no black bands. Output: `test/node-swap-test.jpg`.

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
