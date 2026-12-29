// history.js — local-only History of past swaps for the face swap site.
//
// STORAGE: IndexedDB on the user's own phone, one entry per swap:
//   { id, createdAt, blob, thumb }  — blob = result JPEG (max 1600px long
//   edge), thumb = small JPEG thumbnail. Photos NEVER leave the device —
//   nothing is uploaded anywhere, same privacy promise as the rest of the
//   site. The ~127 MB IndexedDB single-value cap that broke model caching
//   (see README) is irrelevant here: entries are a few hundred KB at most.
//
// RULES: entries older than 2 days auto-delete (pruned on open and on
// every add/list); at most 20 entries are kept (oldest beyond 20 drops).
//
// The History class takes a store object { getAll, put, delete, clear } so
// the logic is testable in Node with createMemoryStore(); the browser wires
// openIndexedDBStore(). canvasToHistoryBlobs needs a DOM canvas (browser
// only); everything else is pure and runs in Node too.

export const HISTORY_DB = 'faceswap-history';
export const HISTORY_STORE = 'items';
export const HISTORY_TTL_MS = 2 * 24 * 3600 * 1000; // 2 days
export const HISTORY_MAX = 20;
export const HISTORY_MAX_EDGE = 1600; // longest edge of the stored result
export const HISTORY_THUMB_EDGE = 240; // longest edge of the thumbnail

// ---------- Pure helpers (Node-testable) ----------

// Keep only fresh entries, newest first, at most HISTORY_MAX.
export function pruneItems(items, now = Date.now()) {
  const fresh = items.filter((it) => now - it.createdAt <= HISTORY_TTL_MS);
  fresh.sort((a, b) => b.createdAt - a.createdAt);
  return fresh.slice(0, HISTORY_MAX);
}

export function ageLabel(createdAt, now = Date.now()) {
  const diff = Math.max(0, now - createdAt);
  const mins = Math.floor(diff / 60000);
  if (mins < 1) return 'just now';
  if (mins < 60) return `${mins} min ago`;
  const hours = Math.floor(mins / 60);
  const sameDay = new Date(createdAt).toDateString() === new Date(now).toDateString();
  if (sameDay) return `${hours} hr ago`;
  const yesterday = new Date(now - 86400000).toDateString() === new Date(createdAt).toDateString();
  if (yesterday) return 'yesterday';
  return '2 days ago'; // oldest possible — anything older is pruned
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

export function formatDateTime(ts) {
  const d = new Date(ts);
  let h = d.getHours();
  const ampm = h >= 12 ? 'PM' : 'AM';
  h = h % 12 || 12;
  const mm = String(d.getMinutes()).padStart(2, '0');
  return `${d.getDate()} ${MONTHS[d.getMonth()]} ${d.getFullYear()}, ${h}:${mm} ${ampm}`;
}

// ---------- Stores (same async interface) ----------

// In-memory store — for Node tests. Same shape as the IndexedDB one.
export function createMemoryStore() {
  const map = new Map();
  return {
    getAll: async () => [...map.values()],
    put: async (item) => { map.set(item.id, item); },
    delete: async (id) => { map.delete(id); },
    clear: async () => { map.clear(); },
  };
}

// Real IndexedDB store (browser). Values are small JPEG blobs, far below
// the ~127 MB single-value cap.
export function openIndexedDBStore(dbName = HISTORY_DB, storeName = HISTORY_STORE) {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(dbName, 1);
    req.onupgradeneeded = () => { req.result.createObjectStore(storeName, { keyPath: 'id' }); };
    req.onsuccess = () => {
      const db = req.result;
      const store = (mode) => db.transaction(storeName, mode).objectStore(storeName);
      const wrap = (request) => new Promise((res, rej) => {
        request.onsuccess = () => res(request.result);
        request.onerror = () => rej(request.error);
      });
      resolve({
        getAll: () => wrap(store('readonly').getAll()),
        put: (item) => wrap(store('readwrite').put(item)),
        delete: (id) => wrap(store('readwrite').delete(id)),
        clear: () => wrap(store('readwrite').clear()),
      });
    };
    req.onerror = () => reject(req.error);
    req.onblocked = () => reject(new Error('IndexedDB open blocked by another tab'));
  });
}

// ---------- History ----------

export class History {
  constructor(store) { this.store = store; }

  static async open() {
    return new History(await openIndexedDBStore());
  }

  // Pruned, newest-first list. Pruning is written back: expired or
  // over-cap entries are deleted from the store for real.
  async list() {
    const items = await this.store.getAll();
    const kept = pruneItems(items);
    if (kept.length !== items.length) {
      const keepIds = new Set(kept.map((it) => it.id));
      for (const it of items) {
        if (!keepIds.has(it.id)) await this.store.delete(it.id);
      }
    }
    return kept;
  }

  async add({ blob, thumb }) {
    const item = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
      createdAt: Date.now(),
      blob,
      thumb,
    };
    await this.store.put(item);
    await this.list(); // enforce TTL + cap right away
    return item;
  }

  async remove(id) { await this.store.delete(id); }

  async clear() { await this.store.clear(); }
}

// ---------- Image encoding (browser only) ----------

function downscaleCanvas(canvas, maxEdge) {
  const edge = Math.max(canvas.width, canvas.height);
  if (edge <= maxEdge) return canvas;
  const c = document.createElement('canvas');
  c.width = Math.round((canvas.width * maxEdge) / edge);
  c.height = Math.round((canvas.height * maxEdge) / edge);
  c.getContext('2d').drawImage(canvas, 0, 0, c.width, c.height);
  return c;
}

function canvasToBlob(canvas, type, quality) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('could not encode image'))), type, quality);
  });
}

// Full result (JPEG, max 1600px long edge) + small thumbnail (JPEG, 240px).
export async function canvasToHistoryBlobs(canvas) {
  const blob = await canvasToBlob(downscaleCanvas(canvas, HISTORY_MAX_EDGE), 'image/jpeg', 0.85);
  const thumb = await canvasToBlob(downscaleCanvas(canvas, HISTORY_THUMB_EDGE), 'image/jpeg', 0.8);
  return { blob, thumb };
}
