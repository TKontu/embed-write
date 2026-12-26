// @ts-check
// AP-05 / CE-03 / LY-08: Browser-safe, zero-dependency, read-only local debug panel UI component.
// Validates and renders the JSON payload produced by service/debug_panel.py (`panel_to_dict` / `panel_to_json`).
//
// Invariants:
// - I5: strictly read-only; never mutates the input payload or renders mutation controls.
// - I6: preserves gate statuses (`passed`, `not-passed`, `no-result`) and marks any flag with
//       `compliant === false` as a violation without offering toggles.
// - I8: rejects aggregate/combined quality or disagreement score keys anywhere in the payload and
//       never computes or displays a combined disagreement rate across signal kinds.
// - I9: zero network calls, zero external dependencies, strictly DOM textContent/createElement
//       (no innerHTML/outerHTML/insertAdjacentHTML).
// - D-197: strictly non-directive, descriptive labels.
//
// Connections: unwired in the live app shell by design until AP-01 / demo wiring mounts it.
// Memory: O(caches + latency + disagreement + gates + flags) per render; no retained corpus state.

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
    assertNoAggregateKeys(/** @type {Record<string, unknown>} */ (value)[key], `${path}.${key}`, seen);
  }
}

/** @param {unknown} value @param {string} field */
function assertNonEmptyString(value, field) {
  if (typeof value !== 'string' || value.trim().length === 0) {
    throw new TypeError(`${field} must be a non-empty string`);
  }
}

/** @param {unknown} value @param {string} field */
function assertString(value, field) {
  if (typeof value !== 'string') {
    throw new TypeError(`${field} must be a string`);
  }
}

/** @param {unknown} value @param {string} field */
function assertBoolean(value, field) {
  if (typeof value !== 'boolean') {
    throw new TypeError(`${field} must be a boolean`);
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
function assertPositiveInt(value, field) {
  if (typeof value !== 'number') {
    throw new TypeError(`${field} must be a positive integer`);
  }
  if (!Number.isFinite(value) || !Number.isInteger(value) || value < 1) {
    throw new RangeError(`${field} must be a finite integer >= 1, got ${String(value)}`);
  }
}

/** @param {unknown} value @param {string} field */
function assertNonNegativeFinite(value, field) {
  if (typeof value !== 'number') {
    throw new TypeError(`${field} must be a finite non-negative number`);
  }
  if (!Number.isFinite(value) || value < 0) {
    throw new RangeError(`${field} must be a finite non-negative number, got ${String(value)}`);
  }
}

/** @param {unknown} value @param {string} field */
function assertNullableUnitRate(value, field) {
  if (value === null) return;
  if (typeof value !== 'number') {
    throw new TypeError(`${field} must be a number in [0, 1] or null`);
  }
  if (!Number.isFinite(value) || value < 0 || value > 1) {
    throw new RangeError(`${field} must be a finite number in [0, 1] or null, got ${String(value)}`);
  }
}

/** @param {unknown} value @param {string} field */
function assertStringArray(value, field) {
  if (!Array.isArray(value)) {
    throw new TypeError(`${field} must be an array of strings`);
  }
  for (let i = 0; i < value.length; i += 1) {
    assertString(value[i], `${field}[${i}]`);
  }
}

/**
 * Validate a payload against the `service/debug_panel.py` `panel_to_dict()` schema.
 * Fail-closed: throws a descriptive TypeError or RangeError on malformed input or I8 violations.
 * Never mutates `payload` (Invariant I5).
 * @param {any} payload
 * @returns {any}
 */
export function validateDebugPanel(payload) {
  if (!isPlainObject(payload)) {
    throw new TypeError('Debug panel payload must be a plain object');
  }
  assertNoAggregateKeys(payload, 'payload', new WeakSet());

  if (!Array.isArray(payload.caches)) {
    throw new TypeError('payload.caches must be an array');
  }
  for (let i = 0; i < payload.caches.length; i += 1) {
    const c = payload.caches[i];
    const p = `payload.caches[${i}]`;
    if (!isPlainObject(c)) throw new TypeError(`${p} must be an object`);
    assertNonEmptyString(c.name, `${p}.name`);
    assertNonNegativeInt(c.hits, `${p}.hits`);
    assertNonNegativeInt(c.misses, `${p}.misses`);
    assertNonNegativeInt(c.evictions, `${p}.evictions`);
    assertNonNegativeInt(c.size, `${p}.size`);
    assertNonNegativeInt(c.lookups, `${p}.lookups`);
    assertNullableUnitRate(c.hit_rate, `${p}.hit_rate`);
  }

  if (!Array.isArray(payload.latency)) {
    throw new TypeError('payload.latency must be an array');
  }
  for (let i = 0; i < payload.latency.length; i += 1) {
    const s = payload.latency[i];
    const p = `payload.latency[${i}]`;
    if (!isPlainObject(s)) throw new TypeError(`${p} must be an object`);
    assertNonEmptyString(s.operation, `${p}.operation`);
    assertNonNegativeInt(s.count, `${p}.count`);
    assertNonNegativeInt(s.total_recorded, `${p}.total_recorded`);
    assertNonNegativeFinite(s.min_ms, `${p}.min_ms`);
    assertNonNegativeFinite(s.p50_ms, `${p}.p50_ms`);
    assertNonNegativeFinite(s.p95_ms, `${p}.p95_ms`);
    assertNonNegativeFinite(s.max_ms, `${p}.max_ms`);
    assertNonNegativeFinite(s.mean_ms, `${p}.mean_ms`);
    assertPositiveInt(s.window_size, `${p}.window_size`);
  }

  if (!Array.isArray(payload.disagreement)) {
    throw new TypeError('payload.disagreement must be an array');
  }
  for (let i = 0; i < payload.disagreement.length; i += 1) {
    const d = payload.disagreement[i];
    const p = `payload.disagreement[${i}]`;
    if (!isPlainObject(d)) throw new TypeError(`${p} must be an object`);
    assertNonEmptyString(d.kind, `${p}.kind`);
    assertNonNegativeInt(d.total, `${p}.total`);
    assertNonNegativeInt(d.disagreements, `${p}.disagreements`);
    if (d.disagreements > d.total) {
      throw new RangeError(`${p}.disagreements (${d.disagreements}) exceeds total (${d.total})`);
    }
    assertNullableUnitRate(d.rate, `${p}.rate`);
    assertPositiveInt(d.window_size, `${p}.window_size`);
  }

  const g = payload.gates;
  if (!isPlainObject(g)) {
    throw new TypeError('payload.gates must be an object');
  }
  assertNonNegativeInt(g.passed_count, 'payload.gates.passed_count');
  assertNonNegativeInt(g.total_gates, 'payload.gates.total_gates');
  if (g.passed_count > g.total_gates) {
    throw new RangeError(
      `payload.gates.passed_count (${g.passed_count}) exceeds total_gates (${g.total_gates})`,
    );
  }
  assertBoolean(g.results_dir_present, 'payload.gates.results_dir_present');
  assertString(g.note, 'payload.gates.note');
  assertStringArray(g.violations, 'payload.gates.violations');

  if (!Array.isArray(g.gates)) {
    throw new TypeError('payload.gates.gates must be an array');
  }
  for (let i = 0; i < g.gates.length; i += 1) {
    const entry = g.gates[i];
    const p = `payload.gates.gates[${i}]`;
    if (!isPlainObject(entry)) throw new TypeError(`${p} must be an object`);
    assertNonEmptyString(entry.gate, `${p}.gate`);
    assertBoolean(entry.result_exists, `${p}.result_exists`);
    assertBoolean(entry.passed, `${p}.passed`);
    if (entry.verdict !== null) {
      assertString(entry.verdict, `${p}.verdict`);
    }
    assertStringArray(entry.bound_signals, `${p}.bound_signals`);
    assertStringArray(entry.bound_flags, `${p}.bound_flags`);
  }

  if (!Array.isArray(g.flags)) {
    throw new TypeError('payload.gates.flags must be an array');
  }
  for (let i = 0; i < g.flags.length; i += 1) {
    const entry = g.flags[i];
    const p = `payload.gates.flags[${i}]`;
    if (!isPlainObject(entry)) throw new TypeError(`${p} must be an object`);
    assertNonEmptyString(entry.name, `${p}.name`);
    assertStringArray(entry.gates, `${p}.gates`);
    assertBoolean(entry.enabled, `${p}.enabled`);
    assertString(entry.source, `${p}.source`);
    assertString(entry.reason, `${p}.reason`);
    assertBoolean(entry.compliant, `${p}.compliant`);
  }

  return payload;
}

/** @param {number | null} rate @returns {string} */
function formatRate(rate) {
  return rate === null ? 'n/a' : `${(rate * 100).toFixed(1)}%`;
}

/** @param {number} value @returns {string} */
function formatMs(value) {
  return `${value.toFixed(2)} ms`;
}

/**
 * @param {Document} doc
 * @param {string} tag
 * @param {string} [text]
 * @param {string} [className]
 * @returns {HTMLElement}
 */
function makeEl(doc, tag, text, className) {
  const el = doc.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined) el.textContent = text;
  return el;
}

/**
 * @param {Document} doc
 * @param {string[]} headers
 * @returns {{ table: HTMLTableElement, tbody: HTMLTableSectionElement }}
 */
function makeTable(doc, headers) {
  const table = doc.createElement('table');
  table.className = 'debug-panel-table';
  const thead = doc.createElement('thead');
  const headRow = doc.createElement('tr');
  for (const label of headers) {
    const th = makeEl(doc, 'th', label);
    th.setAttribute('scope', 'col');
    headRow.appendChild(th);
  }
  thead.appendChild(headRow);
  const tbody = doc.createElement('tbody');
  table.appendChild(thead);
  table.appendChild(tbody);
  return { table, tbody };
}

/**
 * @param {Document} doc
 * @param {string[]} cells
 * @returns {HTMLTableRowElement}
 */
function makeRow(doc, cells) {
  const tr = doc.createElement('tr');
  for (const text of cells) {
    tr.appendChild(makeEl(doc, 'td', text));
  }
  return tr;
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
 * Build and return a semantic, read-only `<aside class="debug-panel" aria-label="Debug panel">`
 * element covering caches, latency, per-kind layer disagreement, and gate/flag statuses.
 * Uses strictly `createElement` and `textContent` (zero HTML string injection).
 * @param {any} payload
 * @param {{ document?: Document }} [options]
 * @returns {HTMLElement}
 */
export function renderDebugPanel(payload, options = {}) {
  validateDebugPanel(payload);
  const doc = resolveDocument(options);

  const aside = makeEl(doc, 'aside', undefined, 'debug-panel');
  aside.setAttribute('aria-label', 'Debug panel');

  // 1. Caches
  const cachesSec = makeEl(doc, 'section', undefined, 'debug-panel-section');
  cachesSec.setAttribute('data-debug-section', 'caches');
  cachesSec.appendChild(makeEl(doc, 'h3', 'Caches'));
  if (payload.caches.length === 0) {
    cachesSec.appendChild(makeEl(doc, 'p', 'No caches recorded.', 'debug-panel-empty'));
  } else {
    const { table, tbody } = makeTable(doc, [
      'Cache', 'Hits', 'Misses', 'Evictions', 'Size', 'Lookups', 'Hit rate',
    ]);
    for (const c of payload.caches) {
      const tr = makeRow(doc, [
        c.name,
        String(c.hits),
        String(c.misses),
        String(c.evictions),
        String(c.size),
        String(c.lookups),
        formatRate(c.hit_rate),
      ]);
      tr.setAttribute('data-cache-name', c.name);
      tbody.appendChild(tr);
    }
    cachesSec.appendChild(table);
  }
  aside.appendChild(cachesSec);

  // 2. Latency
  const latencySec = makeEl(doc, 'section', undefined, 'debug-panel-section');
  latencySec.setAttribute('data-debug-section', 'latency');
  latencySec.appendChild(makeEl(doc, 'h3', 'Latency'));
  if (payload.latency.length === 0) {
    latencySec.appendChild(makeEl(doc, 'p', 'No latency samples recorded.', 'debug-panel-empty'));
  } else {
    const { table, tbody } = makeTable(doc, [
      'Operation', 'Samples', 'Min', 'p50', 'p95', 'Max', 'Mean', 'Window',
    ]);
    for (const s of payload.latency) {
      const tr = makeRow(doc, [
        s.operation,
        `${s.count}/${s.total_recorded}`,
        formatMs(s.min_ms),
        formatMs(s.p50_ms),
        formatMs(s.p95_ms),
        formatMs(s.max_ms),
        formatMs(s.mean_ms),
        String(s.window_size),
      ]);
      tr.setAttribute('data-latency-operation', s.operation);
      tbody.appendChild(tr);
    }
    latencySec.appendChild(table);
  }
  aside.appendChild(latencySec);

  // 3. Layer disagreement (per-kind only; zero combined/aggregate score per I8)
  const disagreeSec = makeEl(doc, 'section', undefined, 'debug-panel-section');
  disagreeSec.setAttribute('data-debug-section', 'disagreement');
  disagreeSec.appendChild(makeEl(doc, 'h3', 'Layer disagreement'));
  if (payload.disagreement.length === 0) {
    disagreeSec.appendChild(
      makeEl(doc, 'p', 'No layer disagreement samples recorded.', 'debug-panel-empty'),
    );
  } else {
    const { table, tbody } = makeTable(doc, ['Kind', 'Disagreements', 'Rate', 'Window']);
    for (const d of payload.disagreement) {
      const tr = makeRow(doc, [
        d.kind,
        `${d.disagreements}/${d.total}`,
        formatRate(d.rate),
        String(d.window_size),
      ]);
      tr.setAttribute('data-disagreement-kind', d.kind);
      tbody.appendChild(tr);
    }
    disagreeSec.appendChild(table);
  }
  aside.appendChild(disagreeSec);

  // 4. Gate & flag statuses (CE-03)
  const gatesData = payload.gates;
  const gatesSec = makeEl(doc, 'section', undefined, 'debug-panel-section');
  gatesSec.setAttribute('data-debug-section', 'gates');
  gatesSec.appendChild(makeEl(doc, 'h3', 'Gate & flag statuses'));

  gatesSec.appendChild(
    makeEl(
      doc,
      'p',
      `${gatesData.passed_count}/${gatesData.total_gates} gates passed, `
        + `${gatesData.violations.length} violation(s)`,
      'debug-panel-summary',
    ),
  );
  gatesSec.appendChild(makeEl(doc, 'p', gatesData.note, 'debug-panel-note'));

  if (gatesData.violations.length > 0) {
    const ul = makeEl(doc, 'ul', undefined, 'debug-panel-violations');
    for (const v of gatesData.violations) {
      ul.appendChild(makeEl(doc, 'li', v));
    }
    gatesSec.appendChild(ul);
  }

  if (gatesData.gates.length === 0) {
    gatesSec.appendChild(makeEl(doc, 'p', 'No gates listed.', 'debug-panel-empty'));
  } else {
    const { table, tbody } = makeTable(doc, [
      'Gate', 'Status', 'Bound signals', 'Bound flags', 'Verdict',
    ]);
    for (const g of gatesData.gates) {
      const statusAttr = g.passed ? 'passed' : (g.result_exists ? 'not-passed' : 'no-result');
      const statusText = g.passed ? 'passed' : (g.result_exists ? 'not passed' : 'no result');
      const tr = makeRow(doc, [
        g.gate,
        statusText,
        g.bound_signals.length > 0 ? g.bound_signals.join(', ') : '-',
        g.bound_flags.length > 0 ? g.bound_flags.join(', ') : '-',
        g.verdict !== null ? g.verdict : '-',
      ]);
      tr.setAttribute('data-gate-id', g.gate);
      tr.setAttribute('data-gate-status', statusAttr);
      tbody.appendChild(tr);
    }
    gatesSec.appendChild(table);
  }

  if (gatesData.flags.length === 0) {
    gatesSec.appendChild(makeEl(doc, 'p', 'No flags listed.', 'debug-panel-empty'));
  } else {
    const { table, tbody } = makeTable(doc, [
      'Flag', 'Source', 'Gates', 'State', 'Compliance', 'Reason',
    ]);
    for (const f of gatesData.flags) {
      const tr = makeRow(doc, [
        f.name,
        f.source,
        f.gates.length > 0 ? f.gates.join(', ') : '-',
        f.enabled ? 'enabled' : 'disabled',
        f.compliant ? 'compliant' : 'violation',
        f.reason || '-',
      ]);
      tr.setAttribute('data-flag-name', f.name);
      tr.setAttribute('data-flag-compliant', String(f.compliant));
      tbody.appendChild(tr);
    }
    gatesSec.appendChild(table);
  }

  aside.appendChild(gatesSec);
  return aside;
}

let collapsibleCounter = 0;

/**
 * Mount a collapsible read-only debug panel inside `container` (collapsed by default so prose
 * keeps the space). Follows `mountCollapsibleMinimap` conventions.
 * @param {HTMLElement} container
 * @param {any} payload
 * @param {{ document?: Document, initialOpen?: boolean }} [options]
 * @returns {{ update: (nextPayload: any) => void, setOpen: (open: boolean) => void, isOpen: () => boolean, destroy: () => void }}
 */
export function mountCollapsibleDebugPanel(container, payload, options = {}) {
  if (!container || typeof container.replaceChildren !== 'function') {
    throw new TypeError('container must be a DOM element');
  }
  const doc = resolveDocument(options, container.ownerDocument ?? null);
  const initialOpen = Boolean(options.initialOpen ?? false);

  // Validate and render upfront before mutating container DOM (fail-closed)
  const initialPanel = renderDebugPanel(payload, { document: doc });

  collapsibleCounter += 1;
  const bodyId = container.id
    ? `${container.id}-debug-panel-body`
    : `debug-panel-body-${collapsibleCounter}`;

  const button = doc.createElement('button');
  button.type = 'button';
  button.className = 'debug-panel-toggle';
  button.setAttribute('aria-controls', bodyId);

  const body = doc.createElement('div');
  body.id = bodyId;
  body.className = 'debug-panel-body';
  body.appendChild(initialPanel);

  let open = initialOpen;
  let destroyed = false;

  const apply = () => {
    button.setAttribute('aria-expanded', String(open));
    button.textContent = open ? 'Hide debug panel' : 'Show debug panel';
    body.hidden = !open;
  };

  const onClick = () => {
    if (destroyed) return;
    open = !open;
    apply();
  };

  button.addEventListener('click', onClick);
  apply();
  container.replaceChildren(button, body);

  return {
    update(nextPayload) {
      if (destroyed) {
        throw new Error('Cannot update a destroyed debug panel');
      }
      const nextPanel = renderDebugPanel(nextPayload, { document: doc });
      body.replaceChildren(nextPanel);
      apply();
    },
    setOpen(nextOpen) {
      if (destroyed) return;
      open = Boolean(nextOpen);
      apply();
    },
    isOpen() {
      return open;
    },
    destroy() {
      if (destroyed) return;
      destroyed = true;
      button.removeEventListener('click', onClick);
      container.replaceChildren();
    },
  };
}
