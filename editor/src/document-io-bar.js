// @ts-check
// AP-02: Browser-safe, zero-dependency Stage-1 document I/O bar UI component
// (recent-files selector/list and non-mutating external-change notice banner).
//
// Invariants:
// - I8: recursively rejects aggregate/combined quality or score keys (case-insensitive) anywhere in
//       the payload tree.
// - I9: offline local-only; zero network calls, zero external dependencies, strictly DOM
//       `createElement`/`textContent` (no `innerHTML`/`outerHTML`/`insertAdjacentHTML`).
// - D-197: plain, descriptive, non-directive labels.
//
// Connections: unwired from `editor/demo/app.js` by design until R313/A870 merges and a follow-up
// lane mounts `#document-io-bar-host` in `editor/demo/app.js` with Headless Chromium E2E.
// Memory: O(entries.length) per render; no retained corpus state.

export const RECENT_FILES_SCHEMA_VERSION = 1;
export const EXTERNAL_CHANGE_STATUSES = Object.freeze([
  'unchanged',
  'changed',
  'missing',
]);

const SHA256_HEX_RE = /^[0-9a-fA-F]{64}$/;

/**
 * Forbidden aggregate/combined score keys (Invariant I8).
 * Checked case-insensitively across the entire payload tree.
 */
const FORBIDDEN_AGGREGATE_KEYS = new Set([
  'quality_score',
  'overall_score',
  'combined_score',
  'aggregate_score',
  'overall_disagreement',
  'composite_score',
  'total_score',
  'overall_quality',
  'document_score',
  'writing_score',
]);

/** @param {unknown} value @returns {value is Record<string, any>} */
function isPlainObject(value) {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/**
 * Recursively reject forbidden I8 aggregate quality/score keys anywhere in a payload tree.
 * @param {unknown} value
 * @param {string} path
 * @param {WeakSet<object>} seen
 */
function assertNoAggregateKeys(value, path, seen) {
  if (typeof value !== 'object' || value === null) return;
  if (seen.has(value)) return;
  seen.add(value);
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i += 1) {
      assertNoAggregateKeys(value[i], `${path}[${i}]`, seen);
    }
    return;
  }
  for (const key of Object.keys(value)) {
    if (FORBIDDEN_AGGREGATE_KEYS.has(key.toLowerCase())) {
      throw new RangeError(
        `Invariant I8 violation at ${path}.${key}: forbidden aggregate/score key "${key}"`,
      );
    }
    assertNoAggregateKeys(
      /** @type {Record<string, unknown>} */ (value)[key],
      `${path}.${key}`,
      seen,
    );
  }
}

/** @param {unknown} value @param {string} field @returns {string} */
function requireNonEmptyString(value, field) {
  if (typeof value !== 'string') {
    throw new TypeError(`${field} must be a non-empty string`);
  }
  if (value.trim().length === 0) {
    throw new RangeError(`${field} must be a non-empty string`);
  }
  return value;
}

/** @param {unknown} value @param {string} field @returns {string} */
function requireSha256Hex(value, field) {
  const str = requireNonEmptyString(value, field);
  if (!SHA256_HEX_RE.test(str)) {
    throw new RangeError(`${field} must be a 64-character hex SHA-256 digest`);
  }
  return str.toLowerCase();
}

/**
 * Extract a display basename from a POSIX or Windows path without Node path imports.
 * @param {string} filePath
 * @returns {string}
 */
function displayFileName(filePath) {
  const normalized = filePath.replace(/\\/g, '/').replace(/\/+$/, '');
  const idx = normalized.lastIndexOf('/');
  return idx >= 0 ? normalized.slice(idx + 1) : normalized;
}

/**
 * @typedef {{ path: string, opened_at: string, content_sha256: string | null }} RecentFileEntry
 * @typedef {{ schema_version: 1, entries: RecentFileEntry[] }} RecentFilesPayload
 * @typedef {{
 *   name: string,
 *   status: 'unchanged' | 'changed' | 'missing',
 *   expected_sha256: string,
 *   current_sha256: string | null,
 *   mtime_ns: number | null,
 * }} ExternalChangePayload
 */

/** @param {RecentFileEntry} entry @returns {RecentFileEntry} */
function cloneRecentEntry(entry) {
  return {
    path: entry.path,
    opened_at: entry.opened_at,
    content_sha256: entry.content_sha256,
  };
}

/** @param {ExternalChangePayload} change @returns {ExternalChangePayload} */
function cloneExternalChange(change) {
  return {
    name: change.name,
    status: change.status,
    expected_sha256: change.expected_sha256,
    current_sha256: change.current_sha256,
    mtime_ns: change.mtime_ns,
  };
}

/**
 * Validate a recent-files payload matching `service.document_io.RecentFilesStore` (`schema_version = 1`).
 * Pure and non-mutating; returns a defensive copy.
 * @param {any} payload
 * @returns {RecentFilesPayload}
 */
export function validateRecentFiles(payload) {
  if (!isPlainObject(payload)) {
    throw new TypeError('Recent files payload must be a plain object');
  }
  assertNoAggregateKeys(payload, 'recentFiles', new WeakSet());

  if (typeof payload.schema_version !== 'number' || !Number.isInteger(payload.schema_version)) {
    throw new TypeError('recentFiles.schema_version must be an integer');
  }
  if (payload.schema_version !== RECENT_FILES_SCHEMA_VERSION) {
    throw new RangeError(
      `Unsupported recentFiles.schema_version: expected ${RECENT_FILES_SCHEMA_VERSION}, got ${String(payload.schema_version)}`,
    );
  }
  if (!Array.isArray(payload.entries)) {
    throw new TypeError('recentFiles.entries must be an array');
  }

  /** @type {RecentFileEntry[]} */
  const entries = [];
  for (let i = 0; i < payload.entries.length; i += 1) {
    const raw = payload.entries[i];
    if (!isPlainObject(raw)) {
      throw new TypeError(`recentFiles.entries[${i}] must be a plain object`);
    }
    const path = requireNonEmptyString(raw.path, `recentFiles.entries[${i}].path`);
    if (path.includes('\0')) {
      throw new RangeError(`recentFiles.entries[${i}].path must not contain NUL bytes`);
    }
    const opened_at = requireNonEmptyString(raw.opened_at, `recentFiles.entries[${i}].opened_at`);
    /** @type {string | null} */
    let content_sha256 = null;
    if (raw.content_sha256 !== undefined && raw.content_sha256 !== null) {
      content_sha256 = requireNonEmptyString(
        raw.content_sha256,
        `recentFiles.entries[${i}].content_sha256`,
      );
    }
    entries.push({ path, opened_at, content_sha256 });
  }

  return {
    schema_version: RECENT_FILES_SCHEMA_VERSION,
    entries,
  };
}

/**
 * Validate an external-change check payload `{ name, status, expected_sha256, current_sha256, mtime_ns }`.
 * Pure and non-mutating; returns a defensive copy.
 * @param {any} payload
 * @returns {ExternalChangePayload}
 */
export function validateExternalChange(payload) {
  if (!isPlainObject(payload)) {
    throw new TypeError('External change payload must be a plain object');
  }
  assertNoAggregateKeys(payload, 'externalChange', new WeakSet());

  const name = requireNonEmptyString(payload.name, 'externalChange.name');
  if (name.includes('\0')) {
    throw new RangeError('externalChange.name must not contain NUL bytes');
  }
  if (typeof payload.status !== 'string') {
    throw new TypeError(
      `externalChange.status must be one of [${EXTERNAL_CHANGE_STATUSES.join(', ')}]`,
    );
  }
  if (!EXTERNAL_CHANGE_STATUSES.includes(payload.status)) {
    throw new RangeError(
      `externalChange.status must be one of [${EXTERNAL_CHANGE_STATUSES.join(', ')}], got "${payload.status}"`,
    );
  }
  const status = /** @type {'unchanged' | 'changed' | 'missing'} */ (payload.status);
  const expected_sha256 = requireSha256Hex(payload.expected_sha256, 'externalChange.expected_sha256');

  if (status === 'missing') {
    if (payload.current_sha256 !== null) {
      throw new RangeError('Status "missing" requires current_sha256 === null');
    }
    if (payload.mtime_ns !== null) {
      throw new RangeError('Status "missing" requires mtime_ns === null');
    }
    return {
      name,
      status,
      expected_sha256,
      current_sha256: null,
      mtime_ns: null,
    };
  }

  const current_sha256 = requireSha256Hex(payload.current_sha256, 'externalChange.current_sha256');
  if (status === 'unchanged' && current_sha256 !== expected_sha256) {
    throw new RangeError('Status "unchanged" requires current_sha256 === expected_sha256');
  }
  if (status === 'changed' && current_sha256 === expected_sha256) {
    throw new RangeError('Status "changed" requires current_sha256 !== expected_sha256');
  }

  /** @type {number | null} */
  let mtime_ns = null;
  if (payload.mtime_ns !== null && payload.mtime_ns !== undefined) {
    if (typeof payload.mtime_ns !== 'number' || !Number.isInteger(payload.mtime_ns) || payload.mtime_ns < 0) {
      throw new RangeError('externalChange.mtime_ns must be a non-negative integer or null');
    }
    mtime_ns = payload.mtime_ns;
  }

  return {
    name,
    status,
    expected_sha256,
    current_sha256,
    mtime_ns,
  };
}

/**
 * Resolve a Document instance from options or fallback.
 * @param {{ document?: Document }} [options]
 * @param {Document | null} [fallback]
 * @returns {Document}
 */
function resolveDocument(options, fallback = null) {
  const doc = options?.document ?? fallback ?? globalThis.document;
  if (!doc || typeof doc.createElement !== 'function') {
    throw new TypeError('A valid Document with createElement is required');
  }
  return doc;
}

/**
 * Build descriptive D-197 notice text for an external change status.
 * @param {ExternalChangePayload} change
 * @returns {string}
 */
function formatExternalChangeText(change) {
  if (change.status === 'missing') {
    return `${change.name} was removed or moved on disk since it was opened.`;
  }
  return `${change.name} changed on disk since it was opened.`;
}

/**
 * Internal builder returning both the rendered element and a cleanup callback that removes
 * all attached DOM event listeners.
 * @param {{
 *   recentFiles?: any,
 *   externalChange?: any,
 *   activePath?: string | null,
 * }} state
 * @param {{
 *   onOpen?: (entry: RecentFileEntry) => void,
 *   onReload?: (change: ExternalChangePayload) => void,
 *   onOverwrite?: (change: ExternalChangePayload) => void,
 *   document?: Document,
 * }} [opts]
 * @returns {{ element: HTMLElement, cleanup: () => void }}
 */
function buildDocumentIoBar(state, opts = {}) {
  if (!isPlainObject(state)) {
    throw new TypeError('renderDocumentIoBar state must be a plain object');
  }
  if (!isPlainObject(opts)) {
    throw new TypeError('renderDocumentIoBar options must be a plain object');
  }
  assertNoAggregateKeys(state, 'state', new WeakSet());

  const recentFiles = state.recentFiles !== undefined && state.recentFiles !== null
    ? validateRecentFiles(state.recentFiles)
    : { schema_version: RECENT_FILES_SCHEMA_VERSION, entries: [] };

  const externalChange = state.externalChange !== undefined && state.externalChange !== null
    ? validateExternalChange(state.externalChange)
    : null;

  const activePath = typeof state.activePath === 'string' && state.activePath.length > 0
    ? state.activePath
    : null;

  const doc = resolveDocument(opts);
  /** @type {Array<() => void>} */
  const cleanups = [];

  const root = doc.createElement('section');
  root.className = 'document-io-bar';
  root.setAttribute('aria-label', 'Document I/O');

  // Recent files region
  const recentRegion = doc.createElement('div');
  recentRegion.className = 'document-io-recent';
  recentRegion.setAttribute('role', 'region');
  recentRegion.setAttribute('aria-label', 'Recent files');

  const recentHeading = doc.createElement('span');
  recentHeading.className = 'document-io-recent-label';
  recentHeading.textContent = 'Recent files';
  recentRegion.appendChild(recentHeading);

  if (recentFiles.entries.length === 0) {
    const empty = doc.createElement('p');
    empty.className = 'document-io-empty';
    empty.textContent = 'No recent files.';
    recentRegion.appendChild(empty);
  } else {
    const list = doc.createElement('ul');
    list.className = 'document-io-recent-list';
    for (const entry of recentFiles.entries) {
      const li = doc.createElement('li');
      li.className = 'document-io-recent-entry';

      const btn = doc.createElement('button');
      btn.type = 'button';
      btn.className = 'document-io-recent-item';
      btn.setAttribute('data-path', entry.path);
      btn.title = entry.path;
      btn.textContent = `${displayFileName(entry.path)} (${entry.opened_at})`;
      if (activePath !== null && entry.path === activePath) {
        btn.setAttribute('aria-current', 'true');
      }

      const handleOpen = () => {
        if (typeof opts.onOpen === 'function') {
          opts.onOpen(cloneRecentEntry(entry));
        }
      };
      btn.addEventListener('click', handleOpen);
      cleanups.push(() => btn.removeEventListener('click', handleOpen));

      li.appendChild(btn);
      list.appendChild(li);
    }
    recentRegion.appendChild(list);
  }
  root.appendChild(recentRegion);

  // Non-mutating external-change notice banner
  if (externalChange !== null && (externalChange.status === 'changed' || externalChange.status === 'missing')) {
    const banner = doc.createElement('div');
    banner.className = 'document-io-external-change';
    banner.setAttribute('role', externalChange.status === 'missing' ? 'alert' : 'status');
    banner.setAttribute('data-external-change-status', externalChange.status);

    const msg = doc.createElement('p');
    msg.className = 'document-io-external-change-message';
    msg.textContent = formatExternalChangeText(externalChange);
    banner.appendChild(msg);

    const actions = doc.createElement('div');
    actions.className = 'document-io-external-change-actions';

    const reloadBtn = doc.createElement('button');
    reloadBtn.type = 'button';
    reloadBtn.className = 'document-io-reload';
    reloadBtn.textContent = 'Reload from disk';
    const handleReload = () => {
      if (typeof opts.onReload === 'function') {
        opts.onReload(cloneExternalChange(externalChange));
      }
    };
    reloadBtn.addEventListener('click', handleReload);
    cleanups.push(() => reloadBtn.removeEventListener('click', handleReload));
    actions.appendChild(reloadBtn);

    const overwriteBtn = doc.createElement('button');
    overwriteBtn.type = 'button';
    overwriteBtn.className = 'document-io-overwrite';
    overwriteBtn.textContent = 'Save anyway';
    const handleOverwrite = () => {
      if (typeof opts.onOverwrite === 'function') {
        opts.onOverwrite(cloneExternalChange(externalChange));
      }
    };
    overwriteBtn.addEventListener('click', handleOverwrite);
    cleanups.push(() => overwriteBtn.removeEventListener('click', handleOverwrite));
    actions.appendChild(overwriteBtn);

    banner.appendChild(actions);
    root.appendChild(banner);
  }

  return {
    element: root,
    cleanup() {
      for (const fn of cleanups) fn();
    },
  };
}

/**
 * Render a browser-safe `<section class="document-io-bar" aria-label="Document I/O">`
 * using strictly `createElement` and `textContent`.
 * @param {{
 *   recentFiles?: any,
 *   externalChange?: any,
 *   activePath?: string | null,
 * }} state
 * @param {{
 *   onOpen?: (entry: RecentFileEntry) => void,
 *   onReload?: (change: ExternalChangePayload) => void,
 *   onOverwrite?: (change: ExternalChangePayload) => void,
 *   document?: Document,
 * }} [opts]
 * @returns {HTMLElement}
 */
export function renderDocumentIoBar(state, opts = {}) {
  return buildDocumentIoBar(state, opts).element;
}

/**
 * Mount the document I/O bar inside `host`, returning `{ update(nextState, nextOpts?), destroy() }`.
 * Calling `update()` after `destroy()` is a safe no-op; `destroy()` removes listeners and
 * clears mounted content.
 * @param {HTMLElement} host
 * @param {{
 *   state?: { recentFiles?: any, externalChange?: any, activePath?: string | null },
 *   recentFiles?: any,
 *   externalChange?: any,
 *   activePath?: string | null,
 *   onOpen?: (entry: RecentFileEntry) => void,
 *   onReload?: (change: ExternalChangePayload) => void,
 *   onOverwrite?: (change: ExternalChangePayload) => void,
 *   document?: Document,
 * }} [opts]
 * @returns {{
 *   update: (
 *     nextState?: { recentFiles?: any, externalChange?: any, activePath?: string | null },
 *     nextOpts?: {
 *       onOpen?: (entry: RecentFileEntry) => void,
 *       onReload?: (change: ExternalChangePayload) => void,
 *       onOverwrite?: (change: ExternalChangePayload) => void,
 *       document?: Document,
 *     },
 *   ) => void,
 *   destroy: () => void,
 * }}
 */
export function mountDocumentIoBar(host, opts = {}) {
  if (!host || typeof host.replaceChildren !== 'function') {
    throw new TypeError('host must be a DOM element');
  }
  if (!isPlainObject(opts)) {
    throw new TypeError('mountDocumentIoBar options must be a plain object');
  }
  const doc = resolveDocument(opts, host.ownerDocument ?? null);

  let currentState = opts.state !== undefined
    ? { ...opts.state }
    : {
        recentFiles: opts.recentFiles,
        externalChange: opts.externalChange,
        activePath: opts.activePath,
      };
  let currentOpts = {
    onOpen: opts.onOpen,
    onReload: opts.onReload,
    onOverwrite: opts.onOverwrite,
    document: doc,
  };

  // Validate and render upfront before mutating host DOM (fail-closed)
  let mounted = buildDocumentIoBar(currentState, currentOpts);
  let destroyed = false;

  host.replaceChildren(mounted.element);

  return {
    update(nextState, nextOpts) {
      if (destroyed) return;
      const mergedState = nextState ? { ...currentState, ...nextState } : currentState;
      const mergedOpts = nextOpts ? { ...currentOpts, ...nextOpts, document: doc } : currentOpts;
      const nextMounted = buildDocumentIoBar(mergedState, mergedOpts);
      mounted.cleanup();
      mounted = nextMounted;
      currentState = mergedState;
      currentOpts = mergedOpts;
      host.replaceChildren(mounted.element);
    },
    destroy() {
      if (destroyed) return;
      destroyed = true;
      mounted.cleanup();
      host.replaceChildren();
    },
  };
}
