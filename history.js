// history.js — local-only History of past swaps for the face swap site.
//
// STORAGE: IndexedDB on the user's own phone, one entry per swap:
//   { id, createdAt, blob, thumb }  — blob = result JPEG (max 1200px long
//   edge, quality 0.8), thumb = small JPEG thumbnail. Photos NEVER leave
//   the device — nothing is uploaded anywhere, same privacy promise as the
//   rest of the site. The ~127 MB IndexedDB single-value cap that broke
//   model caching (see README) is irrelevant here: entries are ~200 KB at most.
//
// Store writes resolve ONLY when their transaction commits (see runTx):
// a put() request can report success while its transaction later aborts
// at commit time under disk pressure — the old code trusted the request
// event and silently lost the entry (reproduced in headless Chrome with
// a squeezed disk, 29 Dec 2026: put resolved, getAll read back [], no
// warning shown). History lives in its own database
// ('faceswap-history-v2'), separate from the model cache, and add()
// prunes old entries and retries once before surfacing the real error.
//
// RULES: entries older than 2 days auto-delete (pruned on open and on
// every add/list); at most 20 entries are kept (oldest beyond 20 drops).
//
// The History class takes a store object { getAll, put, delete, clear } so
// the logic is testable in Node with createMemoryStore(); the browser wires
// openIndexedDBStore(). canvasToHistoryBlobs needs a DOM canvas (browser
// only); everything else is pure and runs in Node too.

export const HISTORY_DB = 'faceswap-history-v2';
export const HISTORY_STORE = 'items';
export const HISTORY_TTL_MS = 2 * 24 * 3600 * 1000; // 2 days
export const HISTORY_MAX = 20;
export const HISTORY_MAX_EDGE = 1200; // longest edge of the stored result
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

// One transaction per operation, resolved ONLY when the transaction
// commits — never on request success alone.
//
// WHY: a put() request can report success while its transaction later
// aborts at commit time (e.g. the disk fills up while the value is being
// written). The old wrapper listened to request success/error only, so a
// commit-time abort looked like a saved entry — History stayed empty
// with no error at all. (Reproduced in headless Chrome with a squeezed
// disk, 29 Dec 2026: put resolved, getAll read back [], no warning.)
// Now the promise resolves on tx.oncomplete (data is really on disk) and
// rejects on tx.onabort / tx.onerror with the transaction's real error.
function runTx(db, storeName, mode, fn) {
  return new Promise((resolve, reject) => {
    let tx;
    try {
      tx = db.transaction(storeName, mode);
    } catch (e) { reject(e); return; }
    const store = tx.objectStore(storeName);
    let result;
    let requestError = null;
    let settled = false;
    const done = (fn2, v) => { if (!settled) { settled = true; fn2(v); } };
    tx.oncomplete = () => done(resolve, result);
    tx.onabort = () => done(reject, tx.error || requestError || new Error('IndexedDB transaction aborted'));
    tx.onerror = () => done(reject, tx.error || requestError || new Error('IndexedDB transaction failed'));
    let req;
    try {
      req = fn(store);
    } catch (e) { done(reject, e); return; }
    req.onsuccess = () => { result = req.result; };
    req.onerror = () => { requestError = req.error; /* tx.onabort / tx.onerror will reject with it */ };
  });
}

// Real IndexedDB store (browser). Values are small JPEG blobs, far below
// the ~127 MB single-value cap.
//
// The store also carries reopen(): a disk-full failure can make Chrome
// CLOSE the database connection, after which every transaction on the
// old connection fails with InvalidStateError ("The database connection
// is closing") — even a retry that would otherwise have room. reopen()
// opens a fresh connection and rebinds the methods in place, so
// History.add can recover without a page reload.
export function openIndexedDBStore(dbName = HISTORY_DB, storeName = HISTORY_STORE) {
  return new Promise((resolve, reject) => {
    const openReq = indexedDB.open(dbName, 1);
    openReq.onupgradeneeded = () => { openReq.result.createObjectStore(storeName, { keyPath: 'id' }); };
    openReq.onsuccess = () => {
      const store = {};
      const bind = (db) => {
        store.getAll = () => runTx(db, storeName, 'readonly', (s) => s.getAll());
        store.put = (item) => runTx(db, storeName, 'readwrite', (s) => s.put(item));
        store.delete = (id) => runTx(db, storeName, 'readwrite', (s) => s.delete(id));
        store.clear = () => runTx(db, storeName, 'readwrite', (s) => s.clear());
      };
      bind(openReq.result);
      store.reopen = () => new Promise((res, rej) => {
        const req = indexedDB.open(dbName, 1);
        // If the disk-full failure made the browser drop the database
        // entirely, this open creates a fresh one — recreate the store,
        // or every later transaction fails with NotFoundError.
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains(storeName)) db.createObjectStore(storeName, { keyPath: 'id' });
        };
        req.onsuccess = () => { bind(req.result); res(); };
        req.onerror = () => rej(req.error);
        req.onblocked = () => rej(new Error('IndexedDB open blocked by another tab'));
      });
      resolve(store);
    };
    openReq.onerror = () => reject(openReq.error);
    openReq.onblocked = () => reject(new Error('IndexedDB open blocked by another tab'));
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
    try {
      await this.store.put(item);
    } catch (firstErr) {
      await this._recoverAndRetry(item, firstErr);
    }
    await this.list(); // enforce TTL + cap right away
    return item;
  }

  // Recovery after a failed put: re-open the connection if it was closed,
  // prune old entries to make room, and retry the put. A disk-full
  // failure can make the browser CLOSE the database connection, after
  // which every transaction on the old connection fails with
  // InvalidStateError ("The database connection is closing") — even a
  // retry that would otherwise have room. So any step that hits
  // InvalidStateError re-opens the connection and tries once more.
  async _recoverAndRetry(item, firstErr) {
    const reopen = async () => {
      if (typeof this.store.reopen === 'function') {
        try { await this.store.reopen(); return true; } catch { return false; }
      }
      return false;
    };
    const pruneOld = async () => {
      let pruned = 0;
      const items = await this.store.getAll();
      const kept = pruneItems(items).slice(0, 5); // keep only the 5 newest
      const keepIds = new Set(kept.map((it) => it.id));
      for (const it of items) {
        if (!keepIds.has(it.id)) { await this.store.delete(it.id); pruned++; }
      }
      return pruned;
    };
    let pruned = 0;
    if (firstErr && firstErr.name === 'InvalidStateError') await reopen();
    try {
      pruned = await pruneOld();
    } catch (e) {
      if (e && e.name === 'InvalidStateError' && await reopen()) {
        try { pruned = await pruneOld(); } catch { /* pruning failed again — the retry below reports the real error */ }
      }
    }
    try {
      await this.store.put(item);
    } catch (secondErr) {
      if (secondErr && secondErr.name === 'InvalidStateError' && await reopen()) {
        try {
          await this.store.put(item);
          return; // recovered on the final retry
        } catch (thirdErr) { secondErr = thirdErr; }
      }
      const name = (secondErr && secondErr.name) || 'Error';
      const msg = (secondErr && secondErr.message) || String(secondErr);
      const firstMsg = (firstErr && firstErr.message) || String(firstErr);
      const err = new Error(`History save failed at the IndexedDB put step — ${name}: ${msg} (first attempt also failed: ${firstMsg}; pruned ${pruned} old entries before retrying)`);
      err.name = name;
      throw err;
    }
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

// Full result (JPEG, max 1200px long edge, quality 0.8) + small thumbnail (JPEG, 240px).
export async function canvasToHistoryBlobs(canvas) {
  const blob = await canvasToBlob(downscaleCanvas(canvas, HISTORY_MAX_EDGE), 'image/jpeg', 0.8);
  const thumb = await canvasToBlob(downscaleCanvas(canvas, HISTORY_THUMB_EDGE), 'image/jpeg', 0.8);
  return { blob, thumb };
}
