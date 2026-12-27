// @ts-check
// UX-05: Browser-safe, zero-dependency, read-only local acceptance statistics UI component.
// Mirrors editlog/stats.py (`AcceptanceStats`, `GenreStats`, `acceptance_stats`, `format_stats`)
// byte-for-byte on counts, lexicographically sorted `by_genre`, and share formatting.
//
// Invariants:
// - I3: zero inline colour styles.
// - I5: strictly read-only; never mutates inputs or renders mutation/form controls.
// - I8 / D-197: rejects aggregate/quality score keys anywhere in inputs; displays raw counts
//   and per-action shares only, with strictly non-directive wording.
// - I9: zero network calls, zero external dependencies, strictly DOM createElement/textContent
//   (no innerHTML/outerHTML/insertAdjacentHTML).
//
// Connections: Unwired in editor/demo/app.js by design until UX-05 app-shell wiring is scheduled
// (after R313/A888 finishes app.js).
// Memory: O(distinct genres) in a single streaming pass over entries; no retained corpus state.

/** @typedef {'accept' | 'edit' | 'reject'} AcceptanceAction */
/**
 * @typedef {{
 *   readonly genre: string,
 *   readonly total: number,
 *   readonly accept: number,
 *   readonly edit: number,
 *   readonly reject: number,
 * }} GenreStats
 */
/**
 * @typedef {{
 *   readonly total: number,
 *   readonly accept: number,
 *   readonly edit: number,
 *   readonly reject: number,
 *   readonly by_genre: readonly GenreStats[],
 * }} AcceptanceStats
 */

/** Canonical proposal action kinds in editlog/stats.py order. */
export const ACTIONS = Object.freeze(/** @type {const} */ (['accept', 'edit', 'reject']));

const ACTION_SET = new Set(/** @type {readonly string[]} */ (ACTIONS));

/**
 * Forbidden aggregate/quality score keys (Invariant I8).
 * Checked case-insensitively across the entire input tree.
 */
const FORBIDDEN_AGGREGATE_KEYS = new Set([
  'quality_score',
  'overall_score',
  'combined_score',
  'aggregate_score',
  'acceptance_score',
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
 * Recursively reject forbidden I8 aggregate/quality score keys anywhere in an object tree.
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
    if (FORBIDDEN_AGGREGATE_KEYS.has(key.toLowerCase())) {
      throw new RangeError(
        `Invariant I8 violation at ${path}.${key}: forbidden aggregate/score key "${key}"`,
      );
    }
    assertNoAggregateKeys(/** @type {Record<string, unknown>} */ (value)[key], `${path}.${key}`, seen);
  }
}

/** @param {unknown} value @param {string} field */
function assertNonNegativeInt(value, field) {
  if (typeof value !== 'number') {
    throw new TypeError(`${field} must be a non-negative integer`);
  }
  if (!Number.isFinite(value) || !Number.isInteger(value) || value < 0) {
    throw new RangeError(`${field} must be a finite non-negative integer, got ${String(value)}`);
  }
}

/** @param {unknown} value @param {string} field */
function assertNonEmptyString(value, field) {
  if (typeof value !== 'string') {
    throw new TypeError(`${field} must be a non-empty string`);
  }
  if (value.trim().length === 0) {
    throw new RangeError(`${field} must be a non-empty string`);
  }
}

/**
 * Validate a stats object (overall + per-genre rows) without mutating it.
 * @param {unknown} stats
 * @returns {AcceptanceStats}
 */
function validateStats(stats) {
  if (!isPlainObject(stats)) {
    throw new TypeError('stats must be a plain object');
  }
  assertNoAggregateKeys(stats, 'stats', new WeakSet());
  assertNonNegativeInt(stats.total, 'stats.total');
  assertNonNegativeInt(stats.accept, 'stats.accept');
  assertNonNegativeInt(stats.edit, 'stats.edit');
  assertNonNegativeInt(stats.reject, 'stats.reject');
  if (stats.total !== stats.accept + stats.edit + stats.reject) {
    throw new RangeError(
      `stats.total (${stats.total}) must equal accept + edit + reject (${stats.accept + stats.edit + stats.reject})`,
    );
  }
  if (!Array.isArray(stats.by_genre)) {
    throw new TypeError('stats.by_genre must be an array');
  }
  for (let i = 0; i < stats.by_genre.length; i += 1) {
    const g = stats.by_genre[i];
    const p = `stats.by_genre[${i}]`;
    if (!isPlainObject(g)) {
      throw new TypeError(`${p} must be a plain object`);
    }
    assertNonEmptyString(g.genre, `${p}.genre`);
    assertNonNegativeInt(g.total, `${p}.total`);
    assertNonNegativeInt(g.accept, `${p}.accept`);
    assertNonNegativeInt(g.edit, `${p}.edit`);
    assertNonNegativeInt(g.reject, `${p}.reject`);
    if (g.total !== g.accept + g.edit + g.reject) {
      throw new RangeError(
        `${p}.total (${g.total}) must equal accept + edit + reject (${g.accept + g.edit + g.reject})`,
      );
    }
  }
  return /** @type {AcceptanceStats} */ (stats);
}

/**
 * Format a single action share matching editlog/stats.py byte-for-byte.
 * @param {number} count
 * @param {number} total
 * @returns {string}
 */
function formatShare(count, total) {
  return total === 0 ? 'n/a' : `${((100 * count) / total).toFixed(1)}%`;
}

/**
 * Format one summary line matching editlog/stats.py `_line()`.
 * @param {string} label
 * @param {{ readonly total: number, readonly accept: number, readonly edit: number, readonly reject: number }} row
 * @returns {string}
 */
function formatLine(label, row) {
  const parts = ACTIONS.map((action) => {
    const n = row[action];
    return `${action} ${n} (${formatShare(n, row.total)})`;
  });
  return `${label}: total ${row.total}, ${parts.join(', ')}`;
}

/**
 * Compute local acceptance statistics in a single streaming pass over an iterable of edit-log entries.
 * Memory is bounded by O(distinct genres). Never mutates inputs.
 * @param {Iterable<Record<string, unknown>>} entries
 * @returns {AcceptanceStats}
 */
export function computeAcceptanceStats(entries) {
  if (
    entries === null
    || entries === undefined
    || typeof entries === 'string'
    || typeof entries[Symbol.iterator] !== 'function'
  ) {
    throw new TypeError('entries must be an iterable of edit-log entry objects');
  }

  let accept = 0;
  let edit = 0;
  let reject = 0;
  /** @type {Map<string, { accept: number, edit: number, reject: number }>} */
  const genres = new Map();

  let idx = 0;
  for (const entry of entries) {
    const path = `entries[${idx}]`;
    idx += 1;
    if (!isPlainObject(entry)) {
      throw new TypeError(`${path} must be a plain object`);
    }
    assertNoAggregateKeys(entry, path, new WeakSet());
    assertNonEmptyString(entry.genre, `${path}.genre`);
    if (typeof entry.action !== 'string') {
      throw new TypeError(`${path}.action must be a string in ${ACTIONS.join(', ')}`);
    }
    if (!ACTION_SET.has(entry.action)) {
      throw new RangeError(`${path}.action must be one of ${ACTIONS.join(', ')}, got "${entry.action}"`);
    }
    const genre = /** @type {string} */ (entry.genre);
    const action = /** @type {AcceptanceAction} */ (entry.action);

    let counts = genres.get(genre);
    if (!counts) {
      counts = { accept: 0, edit: 0, reject: 0 };
      genres.set(genre, counts);
    }
    counts[action] += 1;
    if (action === 'accept') accept += 1;
    else if (action === 'edit') edit += 1;
    else reject += 1;
  }

  /** @type {GenreStats[]} */
  const byGenreList = [];
  for (const [genre, c] of genres.entries()) {
    byGenreList.push(Object.freeze({
      genre,
      total: c.accept + c.edit + c.reject,
      accept: c.accept,
      edit: c.edit,
      reject: c.reject,
    }));
  }
  byGenreList.sort((a, b) => (a.genre < b.genre ? -1 : a.genre > b.genre ? 1 : 0));

  return Object.freeze({
    total: accept + edit + reject,
    accept,
    edit,
    reject,
    by_genre: Object.freeze(byGenreList),
  });
}

/**
 * Format AcceptanceStats into plain-text lines matching `editlog.stats.format_stats` byte-for-byte.
 * @param {AcceptanceStats} stats
 * @returns {string}
 */
export function formatAcceptanceStats(stats) {
  const valid = validateStats(stats);
  const lines = [formatLine('all', valid)];
  for (const g of valid.by_genre) {
    lines.push(formatLine(`genre ${g.genre}`, g));
  }
  return lines.join('\n');
}

/**
 * Append a table row for one acceptance-stats summary record using textContent only.
 * @param {Document} doc
 * @param {HTMLElement} tbody
 * @param {string} label
 * @param {{ readonly total: number, readonly accept: number, readonly edit: number, readonly reject: number }} row
 * @param {boolean} isAll
 */
function appendStatsRow(doc, tbody, label, row, isAll) {
  const tr = doc.createElement('tr');
  tr.className = isAll ? 'acceptance-stats-row acceptance-stats-all' : 'acceptance-stats-row';
  tr.setAttribute('data-genre', label);

  const cells = [
    label,
    String(row.total),
    `${row.accept} (${formatShare(row.accept, row.total)})`,
    `${row.edit} (${formatShare(row.edit, row.total)})`,
    `${row.reject} (${formatShare(row.reject, row.total)})`,
  ];
  for (const text of cells) {
    const td = doc.createElement('td');
    td.textContent = text;
    tr.appendChild(td);
  }
  tbody.appendChild(tr);
}

/**
 * Render a read-only local acceptance statistics section using createElement/textContent only.
 * Enforces I3 (zero inline colour styles), I5 (read-only), I8/D-197 (non-directive, no aggregate
 * score keys), and I9 (zero network calls).
 * @param {Document} doc
 * @param {AcceptanceStats} stats
 * @returns {HTMLElement}
 */
export function renderAcceptanceStats(doc, stats) {
  if (!doc || typeof doc.createElement !== 'function') {
    throw new TypeError('doc must be a Document with createElement()');
  }
  const valid = validateStats(stats);

  const section = doc.createElement('section');
  section.className = 'acceptance-stats';
  section.setAttribute('aria-label', 'Local acceptance statistics');

  const heading = doc.createElement('h3');
  heading.textContent = 'Local acceptance statistics';
  section.appendChild(heading);

  if (valid.total === 0) {
    const empty = doc.createElement('p');
    empty.className = 'acceptance-stats-empty';
    empty.textContent = 'No local proposal actions recorded yet.';
    section.appendChild(empty);
  }

  const table = doc.createElement('table');
  table.className = 'acceptance-stats-table';

  const thead = doc.createElement('thead');
  const headRow = doc.createElement('tr');
  for (const col of ['Genre', 'Total', 'Accept', 'Edit', 'Reject']) {
    const th = doc.createElement('th');
    th.setAttribute('scope', 'col');
    th.textContent = col;
    headRow.appendChild(th);
  }
  thead.appendChild(headRow);
  table.appendChild(thead);

  const tbody = doc.createElement('tbody');
  appendStatsRow(doc, tbody, 'all', valid, true);
  for (const g of valid.by_genre) {
    appendStatsRow(doc, tbody, g.genre, g, false);
  }
  table.appendChild(tbody);
  section.appendChild(table);

  const caption = doc.createElement('p');
  caption.className = 'acceptance-stats-caption';
  caption.textContent = 'Local edit-log counts only, not a quality score.';
  section.appendChild(caption);

  return section;
}
