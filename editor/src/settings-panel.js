// @ts-check
// AP-04: Browser-safe, zero-dependency Stage-1 settings panel UI component.
// Validates and renders the exact `service/settings.py` (`SCHEMA_VERSION = 1`) contract.
//
// Invariants:
// - I6: gated signals default off and cannot be enabled while any required gate has not passed;
//       unpassed-gate checkboxes render disabled with `data-gate-locked="true"`.
// - I8: recursively rejects aggregate/combined quality or score keys (case-insensitive) anywhere in
//       the payload tree and enforces exact keys at top level, `models`, and `overlay_defaults`.
// - I9: offline-first loopback-only endpoints unless `remote_model_opt_in` is explicitly enabled;
//       zero network calls, zero external dependencies, strictly DOM `createElement`/`textContent`
//       (no `innerHTML`/`outerHTML`/`insertAdjacentHTML`).
// - D-197: plain, descriptive, non-directive labels.
//
// Connections: wired into `editor/demo/app.js` (`#settings-panel-host`) behind opt-in
// `/api/settings` (`--settings-file <path>`), and ready for AP-01 app shell mounting.
// Memory: O(signals + remote_allowed_hosts) per render; no retained corpus state.

export const SETTINGS_SCHEMA_VERSION = 1;
export const VALID_THEMES = Object.freeze(['light', 'dark', 'system']);
export const VALID_PERFORMANCE_TIERS = Object.freeze(['fast', 'balanced', 'thorough']);
export const VALID_GRANULARITIES = Object.freeze(['sentence', 'paragraph', 'section']);

const TOP_LEVEL_KEYS = new Set([
  'schema_version',
  'models',
  'overlay_defaults',
  'theme',
  'performance_tier',
  'remote_model_opt_in',
  'remote_allowed_hosts',
]);

const MODEL_KEYS = new Set([
  'embedding_model',
  'fast_classifier',
  'slow_llm_model',
  'local_endpoint',
  'remote_endpoint',
]);

const OVERLAY_KEYS = new Set([
  'enabled',
  'granularity',
  'signals',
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

const LOOPBACK_HOSTS = new Set(['127.0.0.1', 'localhost', '::1']);
const HTTP_PROTOCOLS = new Set(['http:', 'https:']);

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

/**
 * Fail-closed exact key check.
 * @param {Record<string, unknown>} obj
 * @param {Set<string>} expected
 * @param {string} scope
 */
function assertExactKeys(obj, expected, scope) {
  const keys = Object.keys(obj);
  const unknown = keys.filter((k) => !expected.has(k)).sort();
  if (unknown.length > 0) {
    throw new RangeError(`${scope}: unknown key(s): ${unknown.join(', ')}`);
  }
  const keySet = new Set(keys);
  const missing = [...expected].filter((k) => !keySet.has(k)).sort();
  if (missing.length > 0) {
    throw new RangeError(`${scope}: missing required key(s): ${missing.join(', ')}`);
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

/** @param {unknown} value @param {string} field @returns {string | null} */
function requireOptionalNonEmptyString(value, field) {
  if (value === null) return null;
  return requireNonEmptyString(value, field);
}

/** @param {unknown} value @param {string} field @returns {boolean} */
function requireBoolean(value, field) {
  if (typeof value !== 'boolean') {
    throw new TypeError(`${field} must be a boolean`);
  }
  return value;
}

/** @param {unknown} value @param {readonly string[]} allowed @param {string} field @returns {string} */
function requireEnum(value, allowed, field) {
  if (typeof value !== 'string') {
    throw new TypeError(`${field} must be one of [${allowed.join(', ')}]`);
  }
  if (!allowed.includes(value)) {
    throw new RangeError(`${field} must be one of [${allowed.join(', ')}], got "${value}"`);
  }
  return value;
}

/**
 * Normalize a hostname string (lowercase, strip surrounding brackets and trailing dots).
 * @param {string} host
 * @returns {string}
 */
function normalizeHostname(host) {
  let h = host.trim().toLowerCase();
  if (h.startsWith('[') && h.endsWith(']')) {
    h = h.slice(1, -1);
  }
  return h.replace(/\.+$/, '');
}

/**
 * Validate and normalize a single `remote_allowed_hosts` entry.
 * @param {unknown} entry
 * @returns {string}
 */
function normalizeAllowedHost(entry) {
  if (typeof entry !== 'string') {
    throw new TypeError('remote_allowed_hosts entries must be non-empty strings');
  }
  const trimmed = entry.trim().toLowerCase();
  if (trimmed.length === 0) {
    throw new RangeError('remote_allowed_hosts entries must be non-empty strings');
  }
  if (/\s/.test(trimmed) || /[/@?#]/.test(trimmed)) {
    throw new RangeError(`remote_allowed_hosts: invalid host "${entry}"`);
  }
  const normalized = normalizeHostname(trimmed);
  if (normalized.length === 0) {
    throw new RangeError(`remote_allowed_hosts: invalid host "${entry}"`);
  }
  return normalized;
}

/**
 * Validate, normalize, and deduplicate `remote_allowed_hosts`.
 * @param {unknown} rawHosts
 * @returns {string[]}
 */
function validateRemoteAllowedHosts(rawHosts) {
  if (!Array.isArray(rawHosts)) {
    throw new TypeError('remote_allowed_hosts must be an array of host strings');
  }
  /** @type {Set<string>} */
  const seen = new Set();
  /** @type {string[]} */
  const normalized = [];
  for (let i = 0; i < rawHosts.length; i += 1) {
    const host = normalizeAllowedHost(rawHosts[i]);
    if (!seen.has(host)) {
      seen.add(host);
      normalized.push(host);
    }
  }
  return normalized;
}

/**
 * Parse and validate an HTTP/HTTPS URL and return its trimmed string and normalized hostname.
 * @param {unknown} rawUrl
 * @param {string} field
 * @returns {{ url: string, hostname: string }}
 */
function parseHttpEndpoint(rawUrl, field) {
  const str = requireNonEmptyString(rawUrl, field).trim();
  /** @type {URL} */
  let parsed;
  try {
    parsed = new URL(str);
  } catch {
    throw new RangeError(`${field}: unparsable URL "${str}"`);
  }
  if (!HTTP_PROTOCOLS.has(parsed.protocol)) {
    throw new RangeError(`${field}: scheme must be http: or https:, got "${parsed.protocol}"`);
  }
  const hostname = normalizeHostname(parsed.hostname);
  if (!hostname) {
    throw new RangeError(`${field}: missing hostname in URL "${str}"`);
  }
  return { url: str, hostname };
}

/**
 * Strict loopback check (Invariant I9): accepts only `127.0.0.1`, `localhost`, or `::1`.
 * Rejects IPv4-mapped IPv6 addresses such as `::ffff:127.0.0.1` / `::ffff:7f00:1`.
 * @param {string} normalizedHost
 * @returns {boolean}
 */
function isLoopbackHost(normalizedHost) {
  return LOOPBACK_HOSTS.has(normalizedHost);
}

/**
 * Compute unpassed required gates for a signal kind.
 * @param {string} kind
 * @param {Record<string, readonly string[]> | undefined} signalGates
 * @param {Set<string>} passedSet
 * @returns {string[]}
 */
function getUnpassedGates(kind, signalGates, passedSet) {
  if (!signalGates || !Object.prototype.hasOwnProperty.call(signalGates, kind)) {
    return [];
  }
  const required = signalGates[kind];
  if (!Array.isArray(required)) return [];
  return required.filter((gate) => !passedSet.has(gate));
}

/**
 * Defensive deep clone of a validated settings object.
 * @param {any} s
 * @returns {any}
 */
function cloneSettings(s) {
  return {
    schema_version: s.schema_version,
    models: {
      embedding_model: s.models.embedding_model,
      fast_classifier: s.models.fast_classifier,
      slow_llm_model: s.models.slow_llm_model,
      local_endpoint: s.models.local_endpoint,
      remote_endpoint: s.models.remote_endpoint,
    },
    overlay_defaults: {
      enabled: s.overlay_defaults.enabled,
      granularity: s.overlay_defaults.granularity,
      signals: { ...s.overlay_defaults.signals },
    },
    theme: s.theme,
    performance_tier: s.performance_tier,
    remote_model_opt_in: s.remote_model_opt_in,
    remote_allowed_hosts: [...s.remote_allowed_hosts],
  };
}

/**
 * Validate an `AppSettings` JSON object against the `service/settings.py` contract.
 * Pure and non-mutating; returns a normalized defensive copy.
 * @param {any} payload
 * @param {{
 *   signalGates?: Record<string, readonly string[]>,
 *   passedGates?: Iterable<string>,
 * }} [options]
 * @returns {any}
 */
export function validateSettings(payload, options = {}) {
  if (!isPlainObject(payload)) {
    throw new TypeError('Settings payload must be a plain object');
  }
  assertNoAggregateKeys(payload, 'settings', new WeakSet());
  assertExactKeys(payload, TOP_LEVEL_KEYS, 'settings');

  const schemaVersion = payload.schema_version;
  if (typeof schemaVersion !== 'number' || !Number.isInteger(schemaVersion)) {
    throw new TypeError(`schema_version must be integer ${SETTINGS_SCHEMA_VERSION}`);
  }
  if (schemaVersion !== SETTINGS_SCHEMA_VERSION) {
    throw new RangeError(
      `schema_version must be ${SETTINGS_SCHEMA_VERSION}, got ${String(schemaVersion)}`,
    );
  }

  const theme = requireEnum(payload.theme, VALID_THEMES, 'theme');
  const performanceTier = requireEnum(
    payload.performance_tier,
    VALID_PERFORMANCE_TIERS,
    'performance_tier',
  );
  const remoteModelOptIn = requireBoolean(payload.remote_model_opt_in, 'remote_model_opt_in');
  const remoteAllowedHosts = validateRemoteAllowedHosts(payload.remote_allowed_hosts);

  if (!isPlainObject(payload.models)) {
    throw new TypeError('models must be a plain object');
  }
  assertExactKeys(payload.models, MODEL_KEYS, 'models');

  const embeddingModel = requireNonEmptyString(
    payload.models.embedding_model,
    'models.embedding_model',
  );
  const fastClassifier = requireOptionalNonEmptyString(
    payload.models.fast_classifier,
    'models.fast_classifier',
  );
  const slowLlmModel = requireNonEmptyString(
    payload.models.slow_llm_model,
    'models.slow_llm_model',
  );

  const localParsed = parseHttpEndpoint(payload.models.local_endpoint, 'models.local_endpoint');
  if (!isLoopbackHost(localParsed.hostname)) {
    throw new RangeError(
      `models.local_endpoint: host "${localParsed.hostname}" is not loopback (invariant I9)`,
    );
  }

  const rawRemoteEndpoint = requireOptionalNonEmptyString(
    payload.models.remote_endpoint,
    'models.remote_endpoint',
  );
  /** @type {string | null} */
  let remoteEndpoint = null;

  if (!remoteModelOptIn) {
    if (rawRemoteEndpoint !== null) {
      throw new RangeError(
        'models.remote_endpoint must be null when remote_model_opt_in is false (invariant I9)',
      );
    }
    if (remoteAllowedHosts.length > 0) {
      throw new RangeError(
        'remote_allowed_hosts must be empty when remote_model_opt_in is false (invariant I9)',
      );
    }
  } else {
    if (remoteAllowedHosts.length === 0) {
      throw new RangeError(
        'remote_allowed_hosts must be non-empty when remote_model_opt_in is true (invariant I9)',
      );
    }
    if (rawRemoteEndpoint === null) {
      throw new RangeError(
        'models.remote_endpoint must be set when remote_model_opt_in is true (invariant I9)',
      );
    }
    const remoteParsed = parseHttpEndpoint(rawRemoteEndpoint, 'models.remote_endpoint');
    const allowedSet = new Set(remoteAllowedHosts);
    if (!isLoopbackHost(remoteParsed.hostname) && !allowedSet.has(remoteParsed.hostname)) {
      throw new RangeError(
        `models.remote_endpoint: host "${remoteParsed.hostname}" is not loopback or in remote_allowed_hosts (invariant I9)`,
      );
    }
    remoteEndpoint = remoteParsed.url;
  }

  if (!isPlainObject(payload.overlay_defaults)) {
    throw new TypeError('overlay_defaults must be a plain object');
  }
  assertExactKeys(payload.overlay_defaults, OVERLAY_KEYS, 'overlay_defaults');

  const overlayEnabled = requireBoolean(
    payload.overlay_defaults.enabled,
    'overlay_defaults.enabled',
  );
  const granularity = requireEnum(
    payload.overlay_defaults.granularity,
    VALID_GRANULARITIES,
    'overlay_defaults.granularity',
  );

  if (!isPlainObject(payload.overlay_defaults.signals)) {
    throw new TypeError('overlay_defaults.signals must be a plain object');
  }

  const signalGates = options?.signalGates;
  const passedSet = new Set(options?.passedGates ?? []);

  /** @type {Record<string, boolean>} */
  const normalizedSignals = {};
  for (const kind of Object.keys(payload.overlay_defaults.signals)) {
    const enabled = requireBoolean(
      payload.overlay_defaults.signals[kind],
      `overlay_defaults.signals.${kind}`,
    );
    if (enabled && signalGates) {
      const missingGates = getUnpassedGates(kind, signalGates, passedSet);
      if (missingGates.length > 0) {
        throw new RangeError(
          `Invariant I6 violation: signal "${kind}" cannot be enabled while required gate(s) have not passed: ${missingGates.join(', ')}`,
        );
      }
    }
    normalizedSignals[kind] = enabled;
  }

  return {
    schema_version: schemaVersion,
    models: {
      embedding_model: embeddingModel,
      fast_classifier: fastClassifier,
      slow_llm_model: slowLlmModel,
      local_endpoint: localParsed.url,
      remote_endpoint: remoteEndpoint,
    },
    overlay_defaults: {
      enabled: overlayEnabled,
      granularity,
      signals: normalizedSignals,
    },
    theme,
    performance_tier: performanceTier,
    remote_model_opt_in: remoteModelOptIn,
    remote_allowed_hosts: remoteAllowedHosts,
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
 * @param {string} labelText
 * @param {string} fieldName
 * @param {string} value
 * @param {boolean} disabled
 * @returns {{ row: HTMLElement, input: HTMLInputElement }}
 */
function makeTextField(doc, labelText, fieldName, value, disabled) {
  const row = makeEl(doc, 'label', undefined, 'settings-field');
  row.appendChild(makeEl(doc, 'span', labelText, 'settings-field-label'));
  const input = doc.createElement('input');
  input.type = 'text';
  input.name = fieldName;
  input.setAttribute('data-setting-field', fieldName);
  input.value = value;
  input.disabled = disabled;
  row.appendChild(input);
  return { row, input };
}

/**
 * @param {Document} doc
 * @param {string} labelText
 * @param {string} fieldName
 * @param {readonly string[]} choices
 * @param {string} selectedValue
 * @param {boolean} disabled
 * @returns {{ row: HTMLElement, select: HTMLSelectElement }}
 */
function makeSelectField(doc, labelText, fieldName, choices, selectedValue, disabled) {
  const row = makeEl(doc, 'label', undefined, 'settings-field');
  row.appendChild(makeEl(doc, 'span', labelText, 'settings-field-label'));
  const select = doc.createElement('select');
  select.name = fieldName;
  select.setAttribute('data-setting-field', fieldName);
  select.disabled = disabled;
  for (const choice of choices) {
    const opt = doc.createElement('option');
    opt.value = choice;
    opt.textContent = choice;
    if (choice === selectedValue) opt.selected = true;
    select.appendChild(opt);
  }
  select.value = selectedValue;
  row.appendChild(select);
  return { row, select };
}

/**
 * @param {Document} doc
 * @param {string} labelText
 * @param {string} fieldName
 * @param {boolean} checked
 * @param {boolean} disabled
 * @returns {{ row: HTMLElement, input: HTMLInputElement }}
 */
function makeCheckboxField(doc, labelText, fieldName, checked, disabled) {
  const row = makeEl(doc, 'label', undefined, 'settings-field settings-checkbox');
  const input = doc.createElement('input');
  input.type = 'checkbox';
  input.name = fieldName;
  input.setAttribute('data-setting-field', fieldName);
  input.checked = checked;
  input.disabled = disabled;
  row.appendChild(input);
  row.appendChild(makeEl(doc, 'span', labelText, 'settings-field-label'));
  return { row, input };
}

/**
 * Build and return a browser-safe `<section class="settings-panel" aria-label="Settings">`
 * element covering models/endpoints, overlay defaults, appearance/performance, and
 * network/remote opt-in. Uses strictly `createElement` and `textContent`.
 * @param {any} settings
 * @param {{
 *   document?: Document,
 *   signalGates?: Record<string, readonly string[]>,
 *   passedGates?: Iterable<string>,
 *   readOnly?: boolean,
 *   onChange?: (nextSettings: any) => void,
 * }} [options]
 * @returns {HTMLElement}
 */
export function renderSettingsPanel(settings, options = {}) {
  const validationOptions = {
    signalGates: options.signalGates,
    passedGates: options.passedGates,
  };
  let currentSettings = validateSettings(settings, validationOptions);
  const doc = resolveDocument(options);
  const readOnly = Boolean(options.readOnly);
  const passedSet = new Set(options.passedGates ?? []);

  const section = makeEl(doc, 'section', undefined, 'settings-panel');
  section.setAttribute('aria-label', 'Settings');

  const alertEl = makeEl(doc, 'div', '', 'settings-panel-error');
  alertEl.setAttribute('role', 'alert');
  alertEl.hidden = true;
  section.appendChild(alertEl);

  // 1. Models and endpoints
  const modelsGroup = makeEl(doc, 'fieldset', undefined, 'settings-group');
  modelsGroup.setAttribute('data-settings-group', 'models');
  modelsGroup.appendChild(makeEl(doc, 'legend', 'Models and endpoints'));

  const embedField = makeTextField(
    doc,
    'Embedding model',
    'models.embedding_model',
    currentSettings.models.embedding_model,
    readOnly,
  );
  const fastField = makeTextField(
    doc,
    'Fast classifier (optional)',
    'models.fast_classifier',
    currentSettings.models.fast_classifier ?? '',
    readOnly,
  );
  const slowField = makeTextField(
    doc,
    'Slow LLM model',
    'models.slow_llm_model',
    currentSettings.models.slow_llm_model,
    readOnly,
  );
  const localEndpointField = makeTextField(
    doc,
    'Local endpoint',
    'models.local_endpoint',
    currentSettings.models.local_endpoint,
    readOnly,
  );
  const remoteEndpointField = makeTextField(
    doc,
    'Remote endpoint',
    'models.remote_endpoint',
    currentSettings.models.remote_endpoint ?? '',
    readOnly || !currentSettings.remote_model_opt_in,
  );

  modelsGroup.appendChild(embedField.row);
  modelsGroup.appendChild(fastField.row);
  modelsGroup.appendChild(slowField.row);
  modelsGroup.appendChild(localEndpointField.row);
  modelsGroup.appendChild(remoteEndpointField.row);
  section.appendChild(modelsGroup);

  // 2. Overlay defaults
  const overlayGroup = makeEl(doc, 'fieldset', undefined, 'settings-group');
  overlayGroup.setAttribute('data-settings-group', 'overlay_defaults');
  overlayGroup.appendChild(makeEl(doc, 'legend', 'Overlay defaults'));

  const overlayEnabledField = makeCheckboxField(
    doc,
    'Show overlay by default',
    'overlay_defaults.enabled',
    currentSettings.overlay_defaults.enabled,
    readOnly,
  );
  const granularityField = makeSelectField(
    doc,
    'Granularity',
    'overlay_defaults.granularity',
    VALID_GRANULARITIES,
    currentSettings.overlay_defaults.granularity,
    readOnly,
  );
  overlayGroup.appendChild(overlayEnabledField.row);
  overlayGroup.appendChild(granularityField.row);

  const signalsContainer = makeEl(doc, 'div', undefined, 'settings-signals');
  signalsContainer.setAttribute('data-settings-signals', 'true');
  /** @type {Map<string, HTMLInputElement>} */
  const signalInputs = new Map();

  const sortedSignals = Object.keys(currentSettings.overlay_defaults.signals).sort();
  for (const kind of sortedSignals) {
    const unpassed = getUnpassedGates(kind, options.signalGates, passedSet);
    const gateLocked = unpassed.length > 0;
    const item = makeEl(doc, 'label', undefined, 'settings-signal-item');
    const cb = doc.createElement('input');
    cb.type = 'checkbox';
    cb.name = `overlay_defaults.signals.${kind}`;
    cb.setAttribute('data-setting-signal', kind);
    cb.setAttribute('data-gate-locked', gateLocked ? 'true' : 'false');
    cb.checked = currentSettings.overlay_defaults.signals[kind];
    cb.disabled = readOnly || gateLocked;
    item.appendChild(cb);
    item.appendChild(makeEl(doc, 'span', kind, 'settings-signal-name'));
    if (gateLocked) {
      item.appendChild(
        makeEl(
          doc,
          'span',
          ` (locked; gate(s) not passed: ${unpassed.join(', ')})`,
          'settings-signal-lock-note',
        ),
      );
    }
    signalsContainer.appendChild(item);
    signalInputs.set(kind, cb);
  }
  overlayGroup.appendChild(signalsContainer);
  section.appendChild(overlayGroup);

  // 3. Appearance and performance
  const appearanceGroup = makeEl(doc, 'fieldset', undefined, 'settings-group');
  appearanceGroup.setAttribute('data-settings-group', 'appearance');
  appearanceGroup.appendChild(makeEl(doc, 'legend', 'Appearance and performance'));

  const themeField = makeSelectField(
    doc,
    'Theme',
    'theme',
    VALID_THEMES,
    currentSettings.theme,
    readOnly,
  );
  const tierField = makeSelectField(
    doc,
    'Performance tier',
    'performance_tier',
    VALID_PERFORMANCE_TIERS,
    currentSettings.performance_tier,
    readOnly,
  );
  appearanceGroup.appendChild(themeField.row);
  appearanceGroup.appendChild(tierField.row);
  section.appendChild(appearanceGroup);

  // 4. Network and remote opt-in
  const networkGroup = makeEl(doc, 'fieldset', undefined, 'settings-group');
  networkGroup.setAttribute('data-settings-group', 'network');
  networkGroup.appendChild(makeEl(doc, 'legend', 'Network and remote opt-in'));

  const remoteOptInField = makeCheckboxField(
    doc,
    'Allow remote model endpoints',
    'remote_model_opt_in',
    currentSettings.remote_model_opt_in,
    readOnly,
  );
  const networkNote = makeEl(
    doc,
    'p',
    'Local loopback endpoints only by default. Enable remote model opt-in to allow listed remote hosts.',
    'settings-network-note',
  );
  const remoteHostsField = makeTextField(
    doc,
    'Allowed remote hosts (comma-separated)',
    'remote_allowed_hosts',
    currentSettings.remote_allowed_hosts.join(', '),
    readOnly || !currentSettings.remote_model_opt_in,
  );

  networkGroup.appendChild(remoteOptInField.row);
  networkGroup.appendChild(networkNote);
  networkGroup.appendChild(remoteHostsField.row);
  section.appendChild(networkGroup);

  if (!readOnly) {
    /** @param {Event} event */
    const handleControlChange = (event) => {
      if (event.target === remoteOptInField.input) {
        const optedIn = remoteOptInField.input.checked;
        remoteEndpointField.input.disabled = !optedIn;
        remoteHostsField.input.disabled = !optedIn;
        if (!optedIn) {
          remoteEndpointField.input.value = '';
          remoteHostsField.input.value = '';
        }
      }

      const optedIn = remoteOptInField.input.checked;
      const rawHostsText = remoteHostsField.input.value.trim();
      const candidateHosts = !optedIn || rawHostsText === ''
        ? []
        : rawHostsText.split(',').map((h) => h.trim());

      const fastRaw = fastField.input.value.trim();
      const remoteEpRaw = remoteEndpointField.input.value.trim();

      /** @type {Record<string, boolean>} */
      const candidateSignals = {};
      for (const [kind, cb] of signalInputs.entries()) {
        candidateSignals[kind] = cb.checked;
      }

      const candidate = {
        schema_version: currentSettings.schema_version,
        models: {
          embedding_model: embedField.input.value,
          fast_classifier: fastRaw === '' ? null : fastRaw,
          slow_llm_model: slowField.input.value,
          local_endpoint: localEndpointField.input.value,
          remote_endpoint: !optedIn || remoteEpRaw === '' ? null : remoteEpRaw,
        },
        overlay_defaults: {
          enabled: overlayEnabledField.input.checked,
          granularity: granularityField.select.value,
          signals: candidateSignals,
        },
        theme: themeField.select.value,
        performance_tier: tierField.select.value,
        remote_model_opt_in: optedIn,
        remote_allowed_hosts: candidateHosts,
      };

      try {
        const validatedNext = validateSettings(candidate, validationOptions);
        currentSettings = validatedNext;
        alertEl.textContent = '';
        alertEl.hidden = true;
        if (typeof options.onChange === 'function') {
          options.onChange(cloneSettings(validatedNext));
        }
      } catch (err) {
        alertEl.textContent = err instanceof Error ? err.message : String(err);
        alertEl.hidden = false;
      }
    };

    section.addEventListener('change', handleControlChange);
  }

  return section;
}

let collapsibleCounter = 0;

/**
 * Mount a collapsible settings panel inside `container` (collapsed by default unless
 * `options.initialOpen === true`).
 * @param {HTMLElement} container
 * @param {any} initialSettings
 * @param {{
 *   document?: Document,
 *   initialOpen?: boolean,
 *   signalGates?: Record<string, readonly string[]>,
 *   passedGates?: Iterable<string>,
 *   readOnly?: boolean,
 *   onChange?: (nextSettings: any) => void,
 * }} [options]
 * @returns {{
 *   element: HTMLElement,
 *   toggleButton: HTMLButtonElement,
 *   panelContainer: HTMLElement,
 *   isOpen: () => boolean,
 *   setOpen: (open: boolean) => void,
 *   update: (nextSettings: any, nextOptions?: Record<string, any>) => void,
 *   destroy: () => void,
 * }}
 */
export function mountCollapsibleSettingsPanel(container, initialSettings, options = {}) {
  if (!container || typeof container.replaceChildren !== 'function') {
    throw new TypeError('container must be a DOM element');
  }
  const doc = resolveDocument(options, container.ownerDocument ?? null);
  const initialOpen = Boolean(options.initialOpen ?? false);
  const renderOpts = {
    document: doc,
    signalGates: options.signalGates,
    passedGates: options.passedGates,
    readOnly: options.readOnly,
    onChange: options.onChange,
  };

  // Validate and render upfront before mutating container DOM (fail-closed)
  const initialPanel = renderSettingsPanel(initialSettings, renderOpts);

  collapsibleCounter += 1;
  const bodyId = container.id
    ? `${container.id}-settings-panel-body`
    : `settings-panel-body-${collapsibleCounter}`;

  const element = makeEl(doc, 'div', undefined, 'settings-panel-collapsible');

  const toggleButton = doc.createElement('button');
  toggleButton.type = 'button';
  toggleButton.className = 'settings-panel-toggle';
  toggleButton.setAttribute('aria-controls', bodyId);

  const panelContainer = doc.createElement('div');
  panelContainer.id = bodyId;
  panelContainer.className = 'settings-panel-body';
  panelContainer.appendChild(initialPanel);

  element.appendChild(toggleButton);
  element.appendChild(panelContainer);

  let open = initialOpen;
  let destroyed = false;

  const apply = () => {
    toggleButton.setAttribute('aria-expanded', String(open));
    toggleButton.textContent = open ? 'Hide settings' : 'Show settings';
    panelContainer.hidden = !open;
  };

  const onClick = () => {
    if (destroyed) return;
    open = !open;
    apply();
  };

  toggleButton.addEventListener('click', onClick);
  apply();
  container.replaceChildren(element);

  return {
    element,
    toggleButton,
    panelContainer,
    isOpen() {
      return open;
    },
    setOpen(nextOpen) {
      if (destroyed) return;
      open = Boolean(nextOpen);
      apply();
    },
    update(nextSettings, nextOptions) {
      if (destroyed) return;
      const mergedOpts = nextOptions ? { ...renderOpts, ...nextOptions, document: doc } : renderOpts;
      const nextPanel = renderSettingsPanel(nextSettings, mergedOpts);
      panelContainer.replaceChildren(nextPanel);
      apply();
    },
    destroy() {
      if (destroyed) return;
      destroyed = true;
      toggleButton.removeEventListener('click', onClick);
      container.replaceChildren();
    },
  };
}
