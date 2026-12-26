// @ts-check
// AP-03: Browser-safe, zero-dependency Stage-1 genre selector UI component.
// Validates and renders the exact `service/genre_folder.py` (`STORE_SCHEMA_VERSION = 1`) contract:
// GenreCatalog, GenreEntry, DocumentGenreSelection, ResolvedDocumentGenre, and statuses
// `unassigned`, `ok`, `version_changed`, `missing_genre`.
//
// Invariants:
// - I3: never invents legend colours or silently substitutes another genre when the stored genre
//       is missing from the current catalog.
// - I8: recursively rejects aggregate/combined quality or score keys (case-insensitive) anywhere in
//       the payload tree.
// - I9: offline local-only; zero network calls, zero external dependencies, strictly DOM
//       `createElement`/`textContent` (no `innerHTML`/`outerHTML`/`insertAdjacentHTML`).
// - D-197: plain, descriptive, non-directive labels.
//
// Connections: unwired in the live app shell / editor/demo/ by design until AP-01 / demo wiring
// mounts it (matching `editor/src/debug-panel.js` and `editor/src/settings-panel.js`).
// Memory: O(catalog.length) per render; no retained corpus state.

export const GENRE_STORE_SCHEMA_VERSION = 1;
export const GENRE_RESOLUTION_STATUSES = Object.freeze([
  'unassigned',
  'ok',
  'version_changed',
  'missing_genre',
]);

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

const PATH_SEP_RE = /[/\\]/;

/** @param {unknown} value @returns {value is Record<string, any>} */
function isPlainObject(value) {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/**
 * Recursively reject forbidden I8 aggregate quality/score keys anywhere in a payload tree.
 * Never mutates the traversed object.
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
    const lower = key.toLowerCase();
    if (FORBIDDEN_AGGREGATE_KEYS.has(lower)) {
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

/** @param {unknown} value @param {string} field @returns {number} */
function requirePositiveVersion(value, field) {
  if (typeof value !== 'number' || !Number.isInteger(value)) {
    throw new TypeError(`${field} must be an integer >= 1`);
  }
  if (value < 1) {
    throw new RangeError(`${field} must be an integer >= 1, got ${String(value)}`);
  }
  return value;
}

/**
 * Validate a document key mirroring `service/genre_folder.py:_validate_doc_key`.
 * @param {unknown} docKey
 * @param {string} [field]
 * @returns {string}
 */
function validateDocKey(docKey, field = 'doc_key') {
  const str = requireNonEmptyString(docKey, field);
  if (str.includes('\0')) {
    throw new RangeError(`${field} must not contain NUL bytes`);
  }
  if (str.split(PATH_SEP_RE).some((part) => part === '..')) {
    throw new RangeError(`${field} must not contain path traversal segments ("..")`);
  }
  return str;
}

/**
 * Defensive clone of a validated genre catalog entry.
 * @param {{ genre_id: string, display_name: string, version: number, content_hash: string, moves?: string[] }} entry
 */
function cloneEntry(entry) {
  return entry.moves !== undefined
    ? {
        genre_id: entry.genre_id,
        display_name: entry.display_name,
        version: entry.version,
        content_hash: entry.content_hash,
        moves: [...entry.moves],
      }
    : {
        genre_id: entry.genre_id,
        display_name: entry.display_name,
        version: entry.version,
        content_hash: entry.content_hash,
      };
}

/**
 * Validate a single genre catalog entry `{ genre_id, display_name, version, content_hash, moves? }`.
 * Pure and non-mutating; returns a defensive copy.
 * @param {any} entry
 * @returns {{ genre_id: string, display_name: string, version: number, content_hash: string, moves?: string[] }}
 */
export function validateGenreCatalogEntry(entry) {
  if (!isPlainObject(entry)) {
    throw new TypeError('Genre catalog entry must be a plain object');
  }
  assertNoAggregateKeys(entry, 'entry', new WeakSet());

  const genre_id = requireNonEmptyString(entry.genre_id, 'entry.genre_id');
  const display_name = requireNonEmptyString(entry.display_name, 'entry.display_name');
  const version = requirePositiveVersion(entry.version, 'entry.version');
  const content_hash = requireNonEmptyString(entry.content_hash, 'entry.content_hash');

  if (entry.moves !== undefined) {
    if (!Array.isArray(entry.moves)) {
      throw new TypeError('entry.moves must be an array of non-empty strings');
    }
    /** @type {string[]} */
    const moves = [];
    for (let i = 0; i < entry.moves.length; i += 1) {
      moves.push(requireNonEmptyString(entry.moves[i], `entry.moves[${i}]`));
    }
    return { genre_id, display_name, version, content_hash, moves };
  }

  return { genre_id, display_name, version, content_hash };
}

/**
 * Validate a genre catalog array, preserving order and rejecting duplicate `genre_id`s.
 * Pure and non-mutating; returns a defensive copy.
 * @param {any} catalog
 * @returns {Array<{ genre_id: string, display_name: string, version: number, content_hash: string, moves?: string[] }>}
 */
export function validateGenreCatalog(catalog) {
  if (!Array.isArray(catalog)) {
    throw new TypeError('Genre catalog must be an array of entries');
  }
  assertNoAggregateKeys(catalog, 'catalog', new WeakSet());

  /** @type {Set<string>} */
  const seenIds = new Set();
  /** @type {Array<{ genre_id: string, display_name: string, version: number, content_hash: string, moves?: string[] }>} */
  const validated = [];

  for (let i = 0; i < catalog.length; i += 1) {
    const entry = validateGenreCatalogEntry(catalog[i]);
    if (seenIds.has(entry.genre_id)) {
      throw new RangeError(`Duplicate genre_id "${entry.genre_id}" in genre catalog`);
    }
    seenIds.add(entry.genre_id);
    validated.push(entry);
  }

  return validated;
}

/**
 * Validate a stored document genre selection `{ doc_key, genre_id, version, content_hash, selected_at }`.
 * Pure and non-mutating; returns a defensive copy.
 * @param {any} selection
 * @returns {{ doc_key: string, genre_id: string, version: number, content_hash: string, selected_at: string }}
 */
export function validateDocumentGenreSelection(selection) {
  if (!isPlainObject(selection)) {
    throw new TypeError('Document genre selection must be a plain object');
  }
  assertNoAggregateKeys(selection, 'selection', new WeakSet());

  const doc_key = validateDocKey(selection.doc_key, 'selection.doc_key');
  const genre_id = requireNonEmptyString(selection.genre_id, 'selection.genre_id');
  const version = requirePositiveVersion(selection.version, 'selection.version');
  const content_hash = requireNonEmptyString(selection.content_hash, 'selection.content_hash');
  const selected_at = requireNonEmptyString(selection.selected_at, 'selection.selected_at');

  return { doc_key, genre_id, version, content_hash, selected_at };
}

/**
 * Validate a resolved document genre `{ doc_key, status, selection, entry }` and enforce
 * exact status-to-fields consistency. Pure and non-mutating; returns a defensive copy.
 * @param {any} resolved
 * @returns {{
 *   doc_key: string,
 *   status: 'unassigned' | 'ok' | 'version_changed' | 'missing_genre',
 *   selection: { doc_key: string, genre_id: string, version: number, content_hash: string, selected_at: string } | null,
 *   entry: { genre_id: string, display_name: string, version: number, content_hash: string, moves?: string[] } | null,
 * }}
 */
export function validateResolvedDocumentGenre(resolved) {
  if (!isPlainObject(resolved)) {
    throw new TypeError('Resolved document genre must be a plain object');
  }
  assertNoAggregateKeys(resolved, 'resolved', new WeakSet());

  const doc_key = validateDocKey(resolved.doc_key, 'resolved.doc_key');
  if (typeof resolved.status !== 'string') {
    throw new TypeError(
      `resolved.status must be one of [${GENRE_RESOLUTION_STATUSES.join(', ')}]`,
    );
  }
  if (!GENRE_RESOLUTION_STATUSES.includes(resolved.status)) {
    throw new RangeError(
      `resolved.status must be one of [${GENRE_RESOLUTION_STATUSES.join(', ')}], got "${resolved.status}"`,
    );
  }
  const status = /** @type {'unassigned' | 'ok' | 'version_changed' | 'missing_genre'} */ (
    resolved.status
  );

  if (status === 'unassigned') {
    if (resolved.selection !== null || resolved.entry !== null) {
      throw new RangeError('Status "unassigned" requires selection === null and entry === null');
    }
    return { doc_key, status, selection: null, entry: null };
  }

  if (resolved.selection === null || resolved.selection === undefined) {
    throw new RangeError(`Status "${status}" requires a non-null selection`);
  }
  const selection = validateDocumentGenreSelection(resolved.selection);
  if (selection.doc_key !== doc_key) {
    throw new RangeError(
      `resolved.doc_key "${doc_key}" does not match selection.doc_key "${selection.doc_key}"`,
    );
  }

  if (status === 'missing_genre') {
    if (resolved.entry !== null) {
      throw new RangeError('Status "missing_genre" requires entry === null');
    }
    return { doc_key, status, selection, entry: null };
  }

  if (resolved.entry === null || resolved.entry === undefined) {
    throw new RangeError(`Status "${status}" requires a non-null entry`);
  }
  const entry = validateGenreCatalogEntry(resolved.entry);
  if (selection.genre_id !== entry.genre_id) {
    throw new RangeError(
      `Status "${status}" requires matching genre_id ("${selection.genre_id}" !== "${entry.genre_id}")`,
    );
  }

  const versionMatches =
    selection.version === entry.version && selection.content_hash === entry.content_hash;

  if (status === 'ok' && !versionMatches) {
    throw new RangeError(
      'Status "ok" requires selection and entry to have matching version and content_hash',
    );
  }
  if (status === 'version_changed' && versionMatches) {
    throw new RangeError(
      'Status "version_changed" requires selection and entry to differ in version or content_hash',
    );
  }

  return { doc_key, status, selection, entry };
}

/**
 * Pure JS mirror of `service.genre_folder.DocumentGenreStore.resolve(doc_key, catalog)`.
 * @param {string} docKey
 * @param {any} selection
 * @param {any} catalog
 */
export function resolveDocumentGenre(docKey, selection, catalog) {
  const key = validateDocKey(docKey, 'doc_key');
  const validatedCatalog = validateGenreCatalog(catalog);

  if (selection === null || selection === undefined) {
    return validateResolvedDocumentGenre({
      doc_key: key,
      status: 'unassigned',
      selection: null,
      entry: null,
    });
  }

  const validatedSelection = validateDocumentGenreSelection(selection);
  if (validatedSelection.doc_key !== key) {
    throw new RangeError(
      `doc_key "${key}" does not match selection.doc_key "${validatedSelection.doc_key}"`,
    );
  }

  const entry = validatedCatalog.find((item) => item.genre_id === validatedSelection.genre_id) ?? null;
  if (entry === null) {
    return validateResolvedDocumentGenre({
      doc_key: key,
      status: 'missing_genre',
      selection: validatedSelection,
      entry: null,
    });
  }

  const status =
    entry.version === validatedSelection.version &&
    entry.content_hash === validatedSelection.content_hash
      ? 'ok'
      : 'version_changed';

  return validateResolvedDocumentGenre({
    doc_key: key,
    status,
    selection: validatedSelection,
    entry,
  });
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
 * Build descriptive, non-directive D-197 status text for each resolution status.
 * @param {ReturnType<typeof validateResolvedDocumentGenre>} resolved
 * @returns {string}
 */
function formatStatusText(resolved) {
  switch (resolved.status) {
    case 'unassigned':
      return 'No genre assigned to this document.';
    case 'ok':
      return `Genre: ${resolved.entry?.display_name} (v${resolved.entry?.version}).`;
    case 'version_changed':
      return (
        `Genre definition changed: stored ${resolved.selection?.genre_id} ` +
        `(v${resolved.selection?.version}), current ${resolved.entry?.display_name} ` +
        `(v${resolved.entry?.version}).`
      );
    case 'missing_genre':
      return (
        `Stored genre "${resolved.selection?.genre_id}" ` +
        `(v${resolved.selection?.version}) is not in the current genre folder.`
      );
    default:
      return '';
  }
}

/**
 * Internal builder returning both the rendered element and a cleanup callback that removes
 * all attached DOM event listeners.
 * @param {{
 *   docKey: string,
 *   catalog: any,
 *   resolved: any,
 *   onSelect?: (genreId: string, entry: { genre_id: string, display_name: string, version: number, content_hash: string, moves?: string[] }) => void,
 *   onClear?: (docKey: string) => void,
 *   document?: Document,
 * }} opts
 * @returns {{ element: HTMLElement, cleanup: () => void }}
 */
function buildGenreSelector(opts) {
  if (!isPlainObject(opts)) {
    throw new TypeError('renderGenreSelector options must be a plain object');
  }
  const key = validateDocKey(opts.docKey, 'docKey');
  const catalog = validateGenreCatalog(opts.catalog);
  const resolved = validateResolvedDocumentGenre(opts.resolved);
  if (resolved.doc_key !== key) {
    throw new RangeError(
      `docKey "${key}" does not match resolved.doc_key "${resolved.doc_key}"`,
    );
  }
  const doc = resolveDocument(opts);

  const section = doc.createElement('section');
  section.className = 'genre-selector';
  section.setAttribute('aria-label', 'Document genre');

  const statusEl = doc.createElement('p');
  statusEl.className = 'genre-selector-status';
  statusEl.setAttribute('data-genre-status', resolved.status);
  statusEl.textContent = formatStatusText(resolved);
  section.appendChild(statusEl);

  const select = doc.createElement('select');
  select.className = 'genre-selector-select';
  select.setAttribute('aria-label', 'Genre');

  const unassignedOpt = doc.createElement('option');
  unassignedOpt.value = '';
  unassignedOpt.textContent = 'Unassigned';
  if (resolved.status === 'unassigned') {
    unassignedOpt.selected = true;
  }
  select.appendChild(unassignedOpt);

  if (resolved.status === 'missing_genre' && resolved.selection !== null) {
    const missingOpt = doc.createElement('option');
    missingOpt.value = resolved.selection.genre_id;
    missingOpt.textContent = `Missing genre: ${resolved.selection.genre_id} (v${resolved.selection.version})`;
    missingOpt.disabled = true;
    missingOpt.selected = true;
    missingOpt.setAttribute('data-missing-genre', 'true');
    select.appendChild(missingOpt);
  }

  /** @type {Map<string, typeof catalog[number]>} */
  const byId = new Map();
  for (const entry of catalog) {
    byId.set(entry.genre_id, entry);
    const opt = doc.createElement('option');
    opt.value = entry.genre_id;
    opt.textContent = `${entry.display_name} (v${entry.version})`;
    if (
      (resolved.status === 'ok' || resolved.status === 'version_changed') &&
      resolved.selection !== null &&
      entry.genre_id === resolved.selection.genre_id
    ) {
      opt.selected = true;
    }
    select.appendChild(opt);
  }

  if (resolved.status === 'unassigned') {
    select.value = '';
  }

  /** @type {Array<() => void>} */
  const cleanups = [];

  const handleSelectChange = () => {
    const val = select.value;
    if (val === '') {
      if (typeof opts.onClear === 'function') {
        opts.onClear(key);
      }
      return;
    }
    const chosen = byId.get(val);
    if (chosen && typeof opts.onSelect === 'function') {
      opts.onSelect(chosen.genre_id, cloneEntry(chosen));
    }
  };
  select.addEventListener('change', handleSelectChange);
  cleanups.push(() => select.removeEventListener('change', handleSelectChange));

  section.appendChild(select);

  if (resolved.selection !== null && typeof opts.onClear === 'function') {
    const clearBtn = doc.createElement('button');
    clearBtn.type = 'button';
    clearBtn.className = 'genre-selector-clear';
    clearBtn.textContent = 'Clear genre';
    const onClearCb = opts.onClear;
    const handleClearClick = () => {
      onClearCb(key);
    };
    clearBtn.addEventListener('click', handleClearClick);
    cleanups.push(() => clearBtn.removeEventListener('click', handleClearClick));
    section.appendChild(clearBtn);
  }

  return {
    element: section,
    cleanup() {
      for (const fn of cleanups) fn();
    },
  };
}

/**
 * Render a browser-safe `<section class="genre-selector" aria-label="Document genre">`
 * using strictly `createElement` and `textContent`.
 * @param {{
 *   docKey: string,
 *   catalog: any,
 *   resolved: any,
 *   onSelect?: (genreId: string, entry: { genre_id: string, display_name: string, version: number, content_hash: string, moves?: string[] }) => void,
 *   onClear?: (docKey: string) => void,
 *   document?: Document,
 * }} opts
 * @returns {HTMLElement}
 */
export function renderGenreSelector(opts) {
  return buildGenreSelector(opts).element;
}

/**
 * Mount the genre selector inside `host`, returning `{ update(nextOpts), destroy() }`.
 * Calling `update()` after `destroy()` is a safe no-op; `destroy()` removes listeners and
 * clears mounted content.
 * @param {HTMLElement} host
 * @param {{
 *   docKey: string,
 *   catalog: any,
 *   resolved: any,
 *   onSelect?: (genreId: string, entry: { genre_id: string, display_name: string, version: number, content_hash: string, moves?: string[] }) => void,
 *   onClear?: (docKey: string) => void,
 *   document?: Document,
 * }} opts
 * @returns {{
 *   update: (nextOpts: Partial<{
 *     docKey: string,
 *     catalog: any,
 *     resolved: any,
 *     onSelect?: (genreId: string, entry: any) => void,
 *     onClear?: (docKey: string) => void,
 *     document?: Document,
 *   }>) => void,
 *   destroy: () => void,
 * }}
 */
export function mountGenreSelector(host, opts) {
  if (!host || typeof host.replaceChildren !== 'function') {
    throw new TypeError('host must be a DOM element');
  }
  if (!isPlainObject(opts)) {
    throw new TypeError('mountGenreSelector options must be a plain object');
  }
  const doc = resolveDocument(opts, host.ownerDocument ?? null);
  let currentOpts = { ...opts, document: doc };

  // Validate and render upfront before mutating host DOM (fail-closed)
  let mounted = buildGenreSelector(currentOpts);
  let destroyed = false;

  host.replaceChildren(mounted.element);

  return {
    update(nextOpts) {
      if (destroyed) return;
      const merged = nextOpts ? { ...currentOpts, ...nextOpts, document: doc } : currentOpts;
      const nextMounted = buildGenreSelector(merged);
      mounted.cleanup();
      mounted = nextMounted;
      currentOpts = merged;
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
