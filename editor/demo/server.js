#!/usr/bin/env node
// @ts-check
// DE-02/DE-03/DE-05: localhost-only demo server.
// - Serves the demo page, the editor modules and existing node_modules to the browser offline.
// - Saves Markdown through atomicWrite and never outside the configured sample folder.
// - Takes the sample folder from `--dir` or DEMO_DIR, or one report file from `--report`
//   (optionally `--labels`): the one-step swap for a real report (D-011).
// - DE-07 (D-050): with `--report`, `--placement <json>` serves that placement sidecar
//   (service/demo_placement.py build) at /api/placement/<name>; shown as machine suggestions.
//   The sidecar is served only while its `report_sha256` is the sha256 of the report file's bytes
//   (what the builder hashes): otherwise the start is refused, or the request answers 409.
// - CO-14 (D-015): with `--report`, `--sections <sections.json>` (intake output) serves that
//   document's inferred sections; the page shows them as provisional markers (demo/sections.js).
// No new dependency is used: the import map is generated from the installed module graph.
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { createServer, request as httpRequest } from 'node:http';
import { appendFile, chmod, lstat, mkdir, open as openFile, realpath, readFile, readdir, stat, writeFile } from 'node:fs/promises';
import { constants as fsConstants, createReadStream, existsSync } from 'node:fs';
import { basename, dirname, extname, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { openMarkdown, parseSidecar, serializeSidecar, sidecarPath } from 'docmodel';
import { atomicWrite } from '../src/autosave.js';
import { checkCorrections } from '../src/corrections.js';
import { SETTINGS_SCHEMA_VERSION, validateSettings } from '../src/settings-panel.js';
import {
  GENRE_STORE_SCHEMA_VERSION,
  resolveDocumentGenre,
  validateDocumentGenreSelection,
  validateGenreCatalog,
  validateGenreCatalogEntry,
} from '../src/genre-selector.js';
import {
  RECENT_FILES_SCHEMA_VERSION,
  validateRecentFiles,
} from '../src/document-io-bar.js';
import { checkSectionCorrection, splitLines } from './sections.js';

const HERE = dirname(fileURLToPath(import.meta.url));
export const EDITOR_DIR = resolve(HERE, '..');
export const REPO_DIR = resolve(EDITOR_DIR, '..');
export const DOCMODEL_DIR = join(REPO_DIR, 'docmodel');
export const DEFAULT_DIR = join(REPO_DIR, 'examples', 'demo');
const MAX_BODY = 5 * 1024 * 1024;
/** IN-05: expert corrections (private, gitignored `edit-log/`), never under examples/. */
export const DEFAULT_CORRECTIONS_DIR = join(REPO_DIR, 'edit-log', 'demo-corrections');
/** CO-14 (c): expert section corrections (private, gitignored), read by experiments/intake.py. */
export const DEFAULT_SECTION_CORRECTIONS_DIR = join(REPO_DIR, 'edit-log', 'section-corrections');
/** AP-04 / I6: default directory for gate verdict files (`experiments/results/G-*.md`). */
export const DEFAULT_RESULTS_DIR = join(REPO_DIR, 'experiments', 'results');
/** AP-04 / I6: registered signal kinds and their required gates (matches `analysis/signals.py`). */
export const REGISTERED_SIGNAL_GATES = Object.freeze({
  move: Object.freeze(['G-01', 'G-04']),
  sequence_fit: Object.freeze(['G-05']),
  register_fit: Object.freeze(['G-06']),
  support: Object.freeze(['G-07']),
  redundancy: Object.freeze(['G-04']),
  topic: Object.freeze(['G-11']),
});

/**
 * AP-04: Default Stage-1 local settings (I6 all signals off, I9 loopback-only and remote opt-in off).
 * Production caller: `GET /api/settings` when `settingsFile` does not exist yet.
 */
export function defaultStage1Settings() {
  /** @type {Record<string, boolean>} */
  const signals = {};
  for (const kind of Object.keys(REGISTERED_SIGNAL_GATES)) {
    signals[kind] = false;
  }
  return {
    schema_version: SETTINGS_SCHEMA_VERSION,
    models: {
      embedding_model: 'BAAI/bge-m3',
      fast_classifier: null,
      slow_llm_model: 'local-default',
      local_endpoint: 'http://127.0.0.1:8123',
      remote_endpoint: null,
    },
    overlay_defaults: {
      enabled: true,
      granularity: 'paragraph',
      signals,
    },
    theme: 'system',
    performance_tier: 'balanced',
    remote_model_opt_in: false,
    remote_allowed_hosts: [],
  };
}

/**
 * AP-04 / I6: true iff `filePath` is a regular file whose `## Verdict` section's first non-blank
 * line starts with `passed` (case-insensitive), matching `analysis/signal_gates.py:gate_passed`.
 * @param {string} filePath
 * @returns {Promise<boolean>}
 */
async function gatePassed(filePath) {
  let text;
  try {
    const info = await stat(filePath);
    if (!info.isFile()) return false;
    text = await readFile(filePath, 'utf8');
  } catch {
    return false;
  }
  let inVerdict = false;
  for (const line of text.split(/\r?\n/)) {
    const stripped = line.trim();
    if (stripped.startsWith('## ')) {
      if (inVerdict) return false;
      inVerdict = stripped.slice(3).trim().toLowerCase() === 'verdict';
      continue;
    }
    if (inVerdict && stripped) {
      return /^passed\b/i.test(stripped);
    }
  }
  return false;
}

/**
 * AP-04 / I6: scan `resultsDir` for `G-XX.md` files whose Verdict starts with `passed`.
 * Production caller: `GET`/`PUT /api/settings`.
 * @param {string} resultsDir
 * @returns {Promise<string[]>}
 */
export async function readPassedGates(resultsDir = DEFAULT_RESULTS_DIR) {
  let entries;
  try {
    entries = await readdir(resultsDir);
  } catch {
    return [];
  }
  /** @type {string[]} */
  const passed = [];
  for (const name of entries) {
    if (!/^G-\d{2,}\.md$/.test(name)) continue;
    if (await gatePassed(join(resultsDir, name))) {
      passed.push(name.slice(0, -3));
    }
  }
  return passed.sort();
}

/**
 * Validate a settings payload against `validateSettings`, enforcing registered signal kinds
 * (matching `service/settings.py`) and filling omitted registered signals as `false`.
 * @param {unknown} raw
 * @param {Record<string, readonly string[]>} signalGates
 * @param {readonly string[]} passedGates
 */
function validateServerSettings(raw, signalGates, passedGates) {
  const validated = validateSettings(raw, { signalGates, passedGates });
  const unknownSignals = Object.keys(validated.overlay_defaults.signals)
    .filter((k) => !Object.prototype.hasOwnProperty.call(signalGates, k))
    .sort();
  if (unknownSignals.length > 0) {
    throw new RangeError(`overlay_defaults.signals: unknown signal kind(s): ${unknownSignals.join(', ')}`);
  }
  /** @type {Record<string, boolean>} */
  const mergedSignals = {};
  for (const kind of Object.keys(signalGates)) {
    mergedSignals[kind] = Object.prototype.hasOwnProperty.call(validated.overlay_defaults.signals, kind)
      ? validated.overlay_defaults.signals[kind]
      : false;
  }
  validated.overlay_defaults.signals = mergedSignals;
  return validated;
}

/**
 * Clone `REGISTERED_SIGNAL_GATES` into a plain JSON-serializable object.
 * @returns {Record<string, string[]>}
 */
function plainSignalGates() {
  /** @type {Record<string, string[]>} */
  const out = {};
  for (const [kind, gates] of Object.entries(REGISTERED_SIGNAL_GATES)) {
    out[kind] = [...gates];
  }
  return out;
}

const GENRE_HEX_RE = /^#[0-9a-fA-F]{6}$/;
const GENRE_MAX_MOVES = 10;
const FORBIDDEN_GENRE_AGGREGATE_KEYS = new Set([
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
function isPlainObj(value) {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/**
 * AP-03 / I8: recursively reject forbidden aggregate/combined score keys (case-insensitive).
 * @param {unknown} value @param {string} path @param {WeakSet<object>} [seen]
 */
function assertNoGenreAggregateKeys(value, path, seen = new WeakSet()) {
  if (typeof value !== 'object' || value === null) return;
  if (seen.has(value)) return;
  seen.add(value);
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i += 1) {
      assertNoGenreAggregateKeys(value[i], `${path}[${i}]`, seen);
    }
    return;
  }
  for (const key of Object.keys(value)) {
    if (FORBIDDEN_GENRE_AGGREGATE_KEYS.has(key.toLowerCase())) {
      throw new RangeError(`Invariant I8 violation at ${path}.${key}: forbidden aggregate/score key "${key}"`);
    }
    assertNoGenreAggregateKeys(/** @type {Record<string, unknown>} */ (value)[key], `${path}.${key}`, seen);
  }
}

/**
 * Strip `_`-prefixed comment keys and sort all object keys deterministically (code-point order)
 * to mirror `service.genre._strip` + `json.dumps(..., sort_keys=True, separators=(",", ":"), ensure_ascii=False)`.
 * @param {unknown} value
 * @returns {unknown}
 */
function canonicalizeGenreValue(value) {
  if (Array.isArray(value)) return value.map(canonicalizeGenreValue);
  if (!isPlainObj(value)) return value;
  /** @type {Record<string, unknown>} */
  const out = {};
  const keys = Object.keys(value)
    .filter((k) => !k.startsWith('_'))
    .sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  for (const k of keys) {
    out[k] = canonicalizeGenreValue(value[k]);
  }
  return out;
}

/**
 * AP-03: SHA-256 content hash matching Python `service.genre.content_hash`.
 * @param {Record<string, any>} obj
 * @returns {string}
 */
function genreContentHash(obj) {
  const stripped = /** @type {Record<string, unknown>} */ (canonicalizeGenreValue(obj));
  /** @type {Record<string, unknown>} */
  const content = {};
  for (const k of Object.keys(stripped)) {
    if (k !== 'version') content[k] = stripped[k];
  }
  const blob = JSON.stringify(content);
  return createHash('sha256').update(blob, 'utf8').digest('hex');
}

/** @param {unknown} legend @param {string[]} moveIds */
function validateRawGenreLegend(legend, moveIds) {
  if (!isPlainObj(legend)) throw new Error('legend must be an object');
  if (!isPlainObj(legend.colors)) throw new Error('legend.colors must be an object');
  if (typeof legend.other !== 'string' || !GENRE_HEX_RE.test(legend.other)) {
    throw new Error('legend.other must be a hex colour');
  }
  const idSet = new Set(moveIds);
  for (const key of Object.keys(legend.colors)) {
    if (!key.startsWith('_') && !idSet.has(key)) throw new Error('legend.colors has unknown move');
  }
  for (const id of moveIds) {
    const color = legend.colors[id];
    if (typeof color !== 'string' || !GENRE_HEX_RE.test(color)) {
      throw new Error('legend.colors entry invalid or missing');
    }
  }
}

/**
 * Validate a parsed genre JSON file mirroring `service.genre.validate_genre`, returning a
 * `validateGenreCatalogEntry`-validated summary entry.
 * @param {unknown} obj
 */
function validateRawGenreFile(obj) {
  if (!isPlainObj(obj)) throw new Error('genre file root must be a JSON object');
  assertNoGenreAggregateKeys(obj, 'genre', new WeakSet());
  if (typeof obj.genre !== 'string' || !obj.genre.trim()) throw new Error('genre must be a non-empty string');
  if (obj.display_name !== undefined && (typeof obj.display_name !== 'string' || !obj.display_name.trim())) {
    throw new Error('display_name must be a non-empty string');
  }
  if (typeof obj.version !== 'number' || !Number.isInteger(obj.version) || obj.version < 1) {
    throw new Error('version must be an integer >= 1');
  }
  if (!Array.isArray(obj.moves) || obj.moves.length === 0 || obj.moves.length > GENRE_MAX_MOVES) {
    throw new Error('moves must be a non-empty list');
  }
  /** @type {string[]} */
  const moveIds = [];
  for (const move of obj.moves) {
    if (!isPlainObj(move)) throw new Error('move must be an object');
    for (const field of ['id', 'name', 'definition', 'near_miss']) {
      if (typeof move[field] !== 'string' || !move[field].trim()) {
        throw new Error(`move.${field} must be a non-empty string`);
      }
    }
    if (move.id === 'other' || moveIds.includes(move.id)) throw new Error('invalid or duplicate move id');
    if (
      !Array.isArray(move.positive_examples)
      || move.positive_examples.length < 2
      || !move.positive_examples.every((/** @type {unknown} */ e) => typeof e === 'string' && e.trim().length > 0)
    ) {
      throw new Error('move.positive_examples must have at least 2 non-empty strings');
    }
    moveIds.push(move.id);
  }
  validateRawGenreLegend(obj.legend, moveIds);
  if (obj.legend.dark !== undefined) validateRawGenreLegend(obj.legend.dark, moveIds);

  return validateGenreCatalogEntry({
    genre_id: obj.genre,
    display_name: obj.display_name || obj.genre,
    version: obj.version,
    content_hash: genreContentHash(obj),
    moves: moveIds,
  });
}

/**
 * AP-03 / D-211 M1b: Load immediate `*.json` genre files from `genresDir` (non-recursive,
 * refusing symlinks, non-regular files, invalid JSON, and duplicate `genre_id`s), sorted by
 * `genre_id`, returning both validated catalog entries and a map of `genre_id` -> raw JSON text.
 * @param {string} genresDir
 * @returns {Promise<{ folder: string, entries: ReturnType<typeof validateGenreCatalog>, rawById: Map<string, string> }>}
 */
async function loadGenreCatalogWithFiles(genresDir) {
  const folderInfo = await lstat(genresDir);
  if (folderInfo.isSymbolicLink() || !folderInfo.isDirectory()) {
    throw new Error('genre folder must be a non-symlink directory');
  }
  const resolvedFolder = await realpath(genresDir);
  const names = (await readdir(genresDir)).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  /** @type {ReturnType<typeof validateGenreCatalogEntry>[]} */
  const entries = [];
  /** @type {Map<string, string>} */
  const rawById = new Map();

  for (const name of names) {
    if (name.startsWith('.') || !name.endsWith('.json')) continue;
    const childPath = join(genresDir, name);
    const childInfo = await lstat(childPath);
    if (childInfo.isSymbolicLink()) throw new Error('refusing symlinked genre file');
    if (childInfo.isDirectory()) continue;
    if (!childInfo.isFile()) throw new Error('refusing non-regular genre file');
    const resolvedChild = await realpath(childPath);
    if (dirname(resolvedChild) !== resolvedFolder) throw new Error('refusing genre file outside folder');
    const rawText = await readFile(childPath, 'utf8');
    const parsed = JSON.parse(rawText);
    const entry = validateRawGenreFile(parsed);
    if (rawById.has(entry.genre_id)) throw new Error('duplicate genre id');
    rawById.set(entry.genre_id, rawText);
    entries.push(entry);
  }

  entries.sort((a, b) => (a.genre_id < b.genre_id ? -1 : a.genre_id > b.genre_id ? 1 : 0));
  return { folder: genresDir, entries: validateGenreCatalog(entries), rawById };
}

/**
 * AP-03: Load immediate `*.json` genre files from `genresDir` (non-recursive, refusing symlinks,
 * non-regular files, invalid JSON, and duplicate `genre_id`s), sorted by `genre_id`.
 * @param {string} genresDir
 * @returns {Promise<{ folder: string, entries: ReturnType<typeof validateGenreCatalog> }>}
 */
async function loadGenreCatalogFromDir(genresDir) {
  const { folder, entries } = await loadGenreCatalogWithFiles(genresDir);
  return { folder, entries };
}

/**
 * AP-03: Validate `?doc=<doc_key>` for `/api/genre-selection`.
 * Rejects empty strings, `/`, `\`, `..`, and ASCII control characters (0x00-0x1f, 0x7f).
 * @param {unknown} rawDoc
 * @returns {string}
 */
function validateGenreDocKey(rawDoc) {
  if (typeof rawDoc !== 'string' || !rawDoc.trim()) {
    throw Object.assign(new Error('doc query parameter must be a non-empty string'), { status: 400 });
  }
  if (/[/\\]/.test(rawDoc) || rawDoc.includes('..') || /[\x00-\x1f\x7f]/.test(rawDoc)) {
    throw Object.assign(new Error('invalid doc query parameter'), { status: 400 });
  }
  return rawDoc;
}

/**
 * AP-03: Read `STORE_SCHEMA_VERSION = 1` genre selection store compatible with `service/genre_folder.py`.
 * Refuses symlinks, non-regular files, and corrupt payloads.
 * @param {string} storeFile
 * @returns {Promise<Record<string, ReturnType<typeof validateDocumentGenreSelection>>>}
 */
async function readGenreStore(storeFile) {
  let info = null;
  try {
    info = await lstat(storeFile);
  } catch (err) {
    if (/** @type {any} */ (err).code !== 'ENOENT') throw err;
  }
  if (info === null) return {};
  if (info.isSymbolicLink() || !info.isFile()) {
    throw new Error('refusing symlink or non-regular genre selection store');
  }
  const parsed = JSON.parse(await readFile(storeFile, 'utf8'));
  if (!isPlainObj(parsed)) throw new Error('genre selection store root must be an object');
  if (parsed.schema_version !== GENRE_STORE_SCHEMA_VERSION) {
    throw new Error('unsupported genre selection store schema_version');
  }
  if (!isPlainObj(parsed.selections)) {
    throw new Error('genre selection store selections must be an object');
  }
  /** @type {Record<string, ReturnType<typeof validateDocumentGenreSelection>>} */
  const out = {};
  for (const [docKey, record] of Object.entries(parsed.selections)) {
    if (!isPlainObj(record)) throw new Error('genre selection entry must be an object');
    out[docKey] = validateDocumentGenreSelection({
      doc_key: docKey,
      genre_id: record.genre_id,
      version: record.version,
      content_hash: record.content_hash,
      selected_at: record.selected_at,
    });
  }
  return out;
}

/**
 * AP-03: Persist `STORE_SCHEMA_VERSION = 1` genre selection store atomically with `0o600` permissions,
 * matching `service/genre_folder.py:DocumentGenreStore._write_selections`.
 * @param {string} storeFile
 * @param {Record<string, ReturnType<typeof validateDocumentGenreSelection>>} selections
 */
async function writeGenreStore(storeFile, selections) {
  try {
    const existing = await lstat(storeFile);
    if (existing.isSymbolicLink() || !existing.isFile()) {
      throw new Error('refusing symlink or non-regular genre selection store');
    }
  } catch (err) {
    if (/** @type {any} */ (err).code !== 'ENOENT') throw err;
  }
  /** @type {Record<string, { genre_id: string, version: number, content_hash: string, selected_at: string }>} */
  const sortedSelections = {};
  for (const key of Object.keys(selections).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0))) {
    const sel = selections[key];
    sortedSelections[key] = {
      genre_id: sel.genre_id,
      version: sel.version,
      content_hash: sel.content_hash,
      selected_at: sel.selected_at,
    };
  }
  const payload = {
    schema_version: GENRE_STORE_SCHEMA_VERSION,
    selections: sortedSelections,
  };
  await mkdir(dirname(storeFile), { recursive: true });
  await atomicWrite(storeFile, JSON.stringify(payload, null, 2) + '\n');
  await chmod(storeFile, 0o600).catch(() => {});
}

/**
 * RD-03: Stream-read a `SuppressionStore` JSONL file (compatible byte-for-byte with
 * `analysis/redundancy_suppression.py:SuppressionStore.suppressed`) and return deduplicated,
 * deterministically sorted unordered `[first, second]` pairs for `docKey`.
 * Opens with `O_RDONLY | O_NOFOLLOW` and checks `handle.stat().isFile()` before streaming from the
 * handle, eliminating any `lstat`-to-open TOCTOU window.
 * Fails closed with line number on any truncated or malformed JSONL line (never leaking raw text).
 * @param {string} storePath
 * @param {string} docKey
 * @returns {Promise<Array<[string, string]>>}
 */
async function readSuppressionStore(storePath, docKey) {
  let fh;
  try {
    const flags = fsConstants.O_RDONLY | (fsConstants.O_NOFOLLOW ?? 0);
    fh = await openFile(storePath, flags);
  } catch (err) {
    const code = /** @type {any} */ (err)?.code;
    if (code === 'ENOENT') return [];
    if (code === 'ELOOP' || code === 'EISDIR') {
      throw new Error('refusing symlink or non-regular suppression store');
    }
    throw err;
  }

  let streamStarted = false;
  try {
    const info = await fh.stat();
    if (!info.isFile()) {
      throw new Error('refusing symlink or non-regular suppression store');
    }

    /** @type {Map<string, [string, string]>} */
    const pairsByKey = new Map();
    let remainder = '';
    let lineno = 0;

    /** @param {string} rawLine @param {number} num */
    const processLine = (rawLine, num) => {
      let record;
      try {
        record = JSON.parse(rawLine);
      } catch {
        throw new Error(`suppression store: line ${num}: malformed JSON record`);
      }
      if (!isPlainObj(record)) {
        throw new Error(`suppression store: line ${num}: malformed record: not a JSON object`);
      }
      const { document: recDoc, first, second } = record;
      if (typeof recDoc !== 'string' || !recDoc) {
        throw new Error(`suppression store: line ${num}: malformed record: document must be a non-empty string`);
      }
      if (typeof first !== 'string' || !first) {
        throw new Error(`suppression store: line ${num}: malformed record: first must be a non-empty string`);
      }
      if (typeof second !== 'string' || !second) {
        throw new Error(`suppression store: line ${num}: malformed record: second must be a non-empty string`);
      }
      if (first === second) {
        throw new Error(`suppression store: line ${num}: malformed record: first and second must differ`);
      }
      const hasAction = Object.prototype.hasOwnProperty.call(record, 'action');
      const action = hasAction ? record.action : 'mark';
      if (typeof action !== 'string' || (action !== 'mark' && action !== 'unmark')) {
        throw new Error(`suppression store: line ${num}: malformed record: action must be "mark" or "unmark"`);
      }
      if (recDoc === docKey) {
        /** @type {[string, string]} */
        const canon = first <= second ? [first, second] : [second, first];
        const key = `${canon[0]}\0${canon[1]}`;
        if (action === 'unmark') {
          pairsByKey.delete(key);
        } else {
          pairsByKey.set(key, canon);
        }
      }
    };

    await new Promise((resolveStream, rejectStream) => {
      const stream = fh.createReadStream({ encoding: 'utf8' });
      streamStarted = true;
      stream.on('data', (chunk) => {
        try {
          remainder += typeof chunk === 'string' ? chunk : chunk.toString('utf8');
          let idx = remainder.indexOf('\n');
          while (idx !== -1) {
            lineno += 1;
            const line = remainder.slice(0, idx);
            remainder = remainder.slice(idx + 1);
            processLine(line, lineno);
            idx = remainder.indexOf('\n');
          }
        } catch (err) {
          stream.destroy();
          rejectStream(err);
        }
      });
      stream.on('error', rejectStream);
      stream.on('end', () => {
        if (remainder.length > 0) {
          lineno += 1;
          rejectStream(new Error(`suppression store: line ${lineno}: malformed record: truncated (no newline)`));
          return;
        }
        resolveStream(undefined);
      });
    });

    return [...pairsByKey.values()].sort((a, b) => (
      (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0)
      || (a[1] < b[1] ? -1 : a[1] > b[1] ? 1 : 0)
    ));
  } finally {
    if (!streamStarted) {
      await fh.close().catch(() => {});
    }
  }
}

/**
 * RD-03: Append one exact `SuppressionStore` JSONL record (mark: 3-key backward-compatible;
 * unmark: adds `"action":"unmark"`, UTF-8, symlink-safe `O_NOFOLLOW`, `0o600`) and return the
 * deduplicated active pair count for `document`.
 * @param {string} storePath
 * @param {{ document: string, first: string, second: string, action?: 'mark' | 'unmark' }} entry
 * @returns {Promise<number>}
 */
async function appendSuppressionStore(storePath, { document, first, second, action = 'mark' }) {
  try {
    const existing = await lstat(storePath);
    if (existing.isSymbolicLink() || !existing.isFile()) {
      throw new Error('refusing symlink or non-regular suppression store');
    }
  } catch (err) {
    if (/** @type {any} */ (err).code !== 'ENOENT') throw err;
  }
  await mkdir(dirname(storePath), { recursive: true });
  const record = action === 'unmark'
    ? { document, first, second, action: 'unmark' }
    : { document, first, second };
  const line = JSON.stringify(record) + '\n';
  const flags = fsConstants.O_WRONLY | fsConstants.O_CREAT | fsConstants.O_APPEND | (fsConstants.O_NOFOLLOW ?? 0);
  const fh = await openFile(storePath, flags, 0o600);
  try {
    await fh.chmod(0o600);
    await fh.writeFile(line, 'utf8');
  } finally {
    await fh.close();
  }
  const pairs = await readSuppressionStore(storePath, document);
  return pairs.length;
}

const EDIT_LOG_SCHEMA_VERSION = 1;
const EDIT_LOG_ACTIONS = new Set(['accept', 'reject', 'edit']);
const EDIT_LOG_TEXT_FIELDS = /** @type {const} */ ([
  'genre',
  'section_type',
  'move',
  'original_text',
  'candidate',
  'final_text',
  'generation_run_id',
]);
const EDIT_LOG_UTC_ISO_RE = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.\d+)?(?:Z|[+-]00:00)$/;
const FORBIDDEN_EDIT_LOG_AGGREGATE_RE = /(aggregate|overall|combined|composite|total)_?score|score_?(sum|total|mean|avg)|weighted_(sum|score)/i;

/**
 * IA-05 / EL-01: strict UTC ISO-8601 timestamp check with explicit zero offset and valid calendar date.
 * @param {unknown} ts
 * @returns {boolean}
 */
function isValidEditLogTimestamp(ts) {
  if (typeof ts !== 'string') return false;
  const match = EDIT_LOG_UTC_ISO_RE.exec(ts);
  if (!match) return false;
  const ms = Date.parse(ts);
  if (Number.isNaN(ms)) return false;
  const d = new Date(ms);
  return (
    d.getUTCFullYear() === Number(match[1]) &&
    d.getUTCMonth() + 1 === Number(match[2]) &&
    d.getUTCDate() === Number(match[3]) &&
    d.getUTCHours() === Number(match[4]) &&
    d.getUTCMinutes() === Number(match[5]) &&
    d.getUTCSeconds() === Number(match[6])
  );
}

/**
 * IA-05 / EL-01 / I8: recursively validate `panel_values` contains only finite JSON-serializable
 * values with no cycles and no case-insensitive aggregate/combined score keys.
 * @param {unknown} value
 * @param {string} path
 * @param {Set<object>} ancestors
 */
function validateEditLogPanelValue(value, path, ancestors) {
  if (value === null) return;
  const t = typeof value;
  if (t === 'string' || t === 'boolean') return;
  if (t === 'number') {
    if (!Number.isFinite(value)) {
      throw new RangeError(`${path}: must contain only finite numbers`);
    }
    return;
  }
  if (t !== 'object') {
    throw new RangeError(`${path}: must be JSON-serializable`);
  }
  const obj = /** @type {object} */ (value);
  if (ancestors.has(obj)) {
    throw new RangeError(`${path}: cyclic reference is not allowed`);
  }
  if (Array.isArray(obj)) {
    ancestors.add(obj);
    try {
      for (let i = 0; i < obj.length; i += 1) {
        if (!Object.prototype.hasOwnProperty.call(obj, i)) {
          throw new RangeError(`${path}[${i}]: sparse array is not allowed`);
        }
        validateEditLogPanelValue(obj[i], `${path}[${i}]`, ancestors);
      }
    } finally {
      ancestors.delete(obj);
    }
    return;
  }
  const proto = Object.getPrototypeOf(obj);
  if (proto !== Object.prototype && proto !== null) {
    throw new RangeError(`${path}: must be a plain object`);
  }
  ancestors.add(obj);
  try {
    for (const key of Object.keys(obj)) {
      if (FORBIDDEN_GENRE_AGGREGATE_KEYS.has(key.toLowerCase()) || FORBIDDEN_EDIT_LOG_AGGREGATE_RE.test(key)) {
        throw new RangeError(`Invariant I8 violation at ${path}.${key}: forbidden aggregate/score key`);
      }
      validateEditLogPanelValue(/** @type {Record<string, unknown>} */ (obj)[key], `${path}.${key}`, ancestors);
    }
  } finally {
    ancestors.delete(obj);
  }
}

/**
 * IA-05 / EL-01: validate a raw JSON object against the 10-field EL-01 contract and return
 * the canonical 10-field entry. Never echoes raw document text in error messages.
 * @param {unknown} raw
 */
function validateEditLogEntry(raw) {
  if (!isPlainObj(raw)) {
    throw new RangeError('body must be a JSON object');
  }
  for (const field of EDIT_LOG_TEXT_FIELDS) {
    if (typeof raw[field] !== 'string') {
      throw new RangeError(`${field}: must be a string`);
    }
  }
  if (typeof raw.action !== 'string' || !EDIT_LOG_ACTIONS.has(raw.action)) {
    throw new RangeError('action: must be one of accept, edit, reject');
  }
  if (!isPlainObj(raw.panel_values)) {
    throw new RangeError('panel_values: must be a plain object');
  }
  validateEditLogPanelValue(raw.panel_values, 'panel_values', new Set());
  if (!isValidEditLogTimestamp(raw.timestamp)) {
    throw new RangeError('timestamp: must be a valid UTC ISO-8601 string with Z or +/-00:00 offset');
  }
  return {
    genre: raw.genre,
    section_type: raw.section_type,
    move: raw.move,
    original_text: raw.original_text,
    candidate: raw.candidate,
    final_text: raw.final_text,
    action: raw.action,
    panel_values: raw.panel_values,
    generation_run_id: raw.generation_run_id,
    timestamp: raw.timestamp,
  };
}

/**
 * IA-05: Stream-read an append-only EL-01 JSONL edit-log store. Refuses symlinks, non-regular
 * files, truncated lines, malformed JSON, and invalid EL-01 records fail-closed without leaking
 * raw file contents.
 * @param {string} storePath
 * @returns {Promise<Array<ReturnType<typeof validateEditLogEntry>>>}
 */
async function readEditLogStore(storePath) {
  let info = null;
  try {
    info = await lstat(storePath);
  } catch (err) {
    if (/** @type {any} */ (err).code !== 'ENOENT') throw err;
  }
  if (info === null) return [];
  if (info.isSymbolicLink() || !info.isFile()) {
    throw new Error('refusing symlink or non-regular edit log store');
  }
  /** @type {Array<ReturnType<typeof validateEditLogEntry>>} */
  const entries = [];
  let remainder = '';
  let lineno = 0;

  /** @param {string} rawLine @param {number} num */
  const processLine = (rawLine, num) => {
    let record;
    try {
      record = JSON.parse(rawLine);
    } catch {
      throw new Error(`edit log store: line ${num}: malformed JSON record`);
    }
    try {
      entries.push(validateEditLogEntry(record));
    } catch {
      throw new Error(`edit log store: line ${num}: invalid EL-01 record`);
    }
  };

  await new Promise((resolveStream, rejectStream) => {
    const stream = createReadStream(storePath, { encoding: 'utf8' });
    stream.on('data', (chunk) => {
      try {
        remainder += typeof chunk === 'string' ? chunk : chunk.toString('utf8');
        let idx = remainder.indexOf('\n');
        while (idx !== -1) {
          lineno += 1;
          const line = remainder.slice(0, idx);
          remainder = remainder.slice(idx + 1);
          processLine(line, lineno);
          idx = remainder.indexOf('\n');
        }
      } catch (err) {
        stream.destroy();
        rejectStream(err);
      }
    });
    stream.on('error', rejectStream);
    stream.on('end', () => {
      if (remainder.length > 0) {
        lineno += 1;
        rejectStream(new Error(`edit log store: line ${lineno}: truncated record`));
        return;
      }
      resolveStream(undefined);
    });
  });

  return entries;
}

/**
 * IA-05: Append one canonical 10-field EL-01 JSONL record with `0o600` permissions after
 * validating existing store integrity fail-closed.
 * @param {string} storePath
 * @param {ReturnType<typeof validateEditLogEntry>} entry
 * @returns {Promise<{ id: number, count: number }>}
 */
async function appendEditLogStore(storePath, entry) {
  const existing = await readEditLogStore(storePath);
  await mkdir(dirname(storePath), { recursive: true });
  const line = JSON.stringify(entry) + '\n';
  await appendFile(storePath, line, { encoding: 'utf8', mode: 0o600 });
  await chmod(storePath, 0o600).catch(() => {});
  const count = existing.length + 1;
  return { id: count, count };
}

/**
 * IN-05 -> DS-01: Stream-read an existing candidate-labels JSONL store and return the set of
 * deduplication keys for `(node_id, label, source, timestamp)`. Refuses symlinks, non-regular
 * files, truncated lines, malformed JSON, and non-object lines fail-closed without leaking raw text.
 * @param {string} storePath
 * @returns {Promise<Set<string>>}
 */
async function readCandidateLabelKeys(storePath) {
  let info = null;
  try {
    info = await lstat(storePath);
  } catch (err) {
    if (/** @type {any} */ (err).code !== 'ENOENT') throw err;
  }
  if (info === null) return new Set();
  if (info.isSymbolicLink() || !info.isFile()) {
    throw new Error('refusing symlink or non-regular candidate labels store');
  }
  /** @type {Set<string>} */
  const keys = new Set();
  let remainder = '';
  let lineno = 0;

  /** @param {string} rawLine @param {number} num */
  const processLine = (rawLine, num) => {
    let record;
    try {
      record = JSON.parse(rawLine);
    } catch {
      throw new Error(`candidate labels store: line ${num}: malformed JSON record`);
    }
    if (!isPlainObj(record)) {
      throw new Error(`candidate labels store: line ${num}: malformed record: not a JSON object`);
    }
    if (
      typeof record.node_id === 'string'
      && typeof record.label === 'string'
      && typeof record.source === 'string'
      && typeof record.timestamp === 'number'
      && Number.isFinite(record.timestamp)
    ) {
      keys.add(JSON.stringify([record.node_id, record.label, record.source, record.timestamp]));
    }
  };

  await new Promise((resolveStream, rejectStream) => {
    const stream = createReadStream(storePath, { encoding: 'utf8' });
    stream.on('data', (chunk) => {
      try {
        remainder += typeof chunk === 'string' ? chunk : chunk.toString('utf8');
        let idx = remainder.indexOf('\n');
        while (idx !== -1) {
          lineno += 1;
          const line = remainder.slice(0, idx);
          remainder = remainder.slice(idx + 1);
          processLine(line, lineno);
          idx = remainder.indexOf('\n');
        }
      } catch (err) {
        stream.destroy();
        rejectStream(err);
      }
    });
    stream.on('error', rejectStream);
    stream.on('end', () => {
      if (remainder.length > 0) {
        lineno += 1;
        rejectStream(new Error(`candidate labels store: line ${lineno}: truncated record`));
        return;
      }
      resolveStream(undefined);
    });
  });

  return keys;
}

/**
 * IN-05 -> DS-01: Deduplicate against existing `(node_id, label, source, timestamp)` entries in
 * `storePath` and append only new expert corrections as canonical DS-01 JSONL lines with `0o600`
 * permissions. Refuses symlinks and corrupt stores fail-closed.
 * @param {string} storePath
 * @param {string} stem
 * @param {Array<{ block: number, label: string, source: 'expert', timestamp: number }>} list
 * @returns {Promise<number>}
 */
async function appendCandidateExpertCorrections(storePath, stem, list) {
  const seen = await readCandidateLabelKeys(storePath);
  /** @type {string[]} */
  const newLines = [];
  for (const entry of list) {
    const node_id = `${stem}#block-${entry.block}`;
    const key = JSON.stringify([node_id, entry.label, 'expert', entry.timestamp]);
    if (seen.has(key)) continue;
    seen.add(key);
    newLines.push(JSON.stringify({
      node_id,
      label: entry.label,
      source: 'expert',
      timestamp: entry.timestamp,
    }) + '\n');
  }
  if (newLines.length > 0) {
    await mkdir(dirname(storePath), { recursive: true });
    await appendFile(storePath, newLines.join(''), { encoding: 'utf8', mode: 0o600 });
    await chmod(storePath, 0o600).catch(() => {});
  }
  return newLines.length;
}

/**
 * The correction file of a sections.json document key (relative POSIX path under CONVERTED):
 * DIR/<key>.json. Python's intake reads the same path.
 * @param {string} dir @param {string} document
 */
export function sectionCorrectionFile(dir, document) {
  const parts = document.split('/');
  if (!document || document.startsWith('/') || parts.some((p) => p === '' || p === '.' || p === '..' || p.includes('\\'))) {
    throw Object.assign(new Error(`bad document key: ${document}`), { status: 400 });
  }
  return join(dir, ...parts) + '.json';
}

/**
 * The document's saved expert correction, or null when none is stored.
 * @param {string} dir @param {string} document
 * @returns {Promise<any[] | null>}
 */
export async function readSectionCorrection(dir, document) {
  const file = sectionCorrectionFile(dir, document);
  if (!existsSync(file)) return null;
  const data = JSON.parse(await readFile(file, 'utf8'));
  if (!data || data.schema !== 1 || data.document !== document || !Array.isArray(data.sections)) {
    throw new Error(`not a section correction for ${document}: ${file}`);
  }
  return data.sections;
}

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.md': 'text/markdown; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
};

/** @param {string} name @returns {string} */
export function sidecarName(name) {
  return name.replace(/\.md$/, '') + '.moves.json';
}

/** DE-19: the zone-order sidecar's file name. Production caller: handle()'s /api/order/. @param {string} name */
export function orderName(name) {
  return name.replace(/\.md$/, '') + '.order.json';
}

/** A single safe file name in the sample folder. @param {unknown} name @returns {string} */
export function checkSampleName(name) {
  if (typeof name !== 'string' || !/^[A-Za-z0-9][A-Za-z0-9._-]*\.md$/.test(name)) {
    throw Object.assign(new Error(`invalid sample name: ${name}`), { status: 400 });
  }
  return name;
}

/** @param {string} dir @returns {Promise<string[]>} */
export async function listSamples(dir) {
  const names = await readdir(dir);
  return names.filter((name) => name.endsWith('.md')).sort();
}

/** @param {string} dir @param {string} name @returns {Promise<string>} */
export async function readSampleText(dir, name) {
  checkSampleName(name);
  return readFile(join(dir, name), 'utf8');
}

/** @param {string} dir @param {string} name @param {string} text */
export async function writeSampleText(dir, name, text) {
  checkSampleName(name);
  if (typeof text !== 'string') throw Object.assign(new Error('body must be text'), { status: 400 });
  await atomicWrite(join(dir, name), text);
}

/** @param {string} text @returns {string | null} why openMarkdown would not open it editable */
function notEditable(text) {
  try {
    const opened = openMarkdown(text);
    return opened.readOnly ? opened.warnings.join('; ') || 'opens read-only' : null;
  } catch (err) {
    return `cannot be opened: ${err instanceof Error ? err.message : String(err)}`;
  }
}

/**
 * AP-09: the server's own check before a text save, whatever the page believes. A body that would
 * open read-only or be refused is not saved; nor is any body over a file that itself opens read-only
 * (the page never saves such a file). A missing file has nothing to protect.
 * @param {string} file @param {string} text @returns {Promise<string | null>} reason to refuse
 */
async function saveRefusal(file, text) {
  const body = notEditable(text);
  if (body) return `not saved, the text does not round-trip: ${body}`;
  let current;
  try { current = await readFile(file, 'utf8'); } catch (err) {
    if (/** @type {any} */ (err).code === 'ENOENT') return null;
    throw err;
  }
  const own = notEditable(current);
  return own ? `not saved, the file on disk opens read-only: ${own}` : null;
}

/** AP-11: strong version of file bytes, a quoted sha-256 hex. @param {string | Buffer} bytes */
function versionOf(bytes) {
  return `"${sha256Hex(bytes)}"`;
}

/** AP-02: lowercase 64-hex SHA-256 of UTF-8 string or Buffer bytes. @param {string | Buffer} bytes */
function sha256Hex(bytes) {
  return createHash('sha256').update(typeof bytes === 'string' ? Buffer.from(bytes, 'utf8') : bytes).digest('hex');
}

const SHA256_64_RE = /^[0-9a-fA-F]{64}$/;
const DEFAULT_RECENT_FILES_MAX = 10;

/**
 * AP-02: Read `RECENT_FILES_SCHEMA_VERSION = 1` recent-files store compatible with
 * `service.document_io.RecentFilesStore`. Refuses symlinks, non-regular files, and corrupt payloads.
 * @param {string} storeFile
 * @returns {Promise<{ schema_version: 1, entries: Array<{ path: string, opened_at: string, content_sha256: string | null }> }>}
 */
async function readRecentFilesStore(storeFile) {
  let info = null;
  try {
    info = await lstat(storeFile);
  } catch (err) {
    if (/** @type {any} */ (err).code !== 'ENOENT') throw err;
  }
  if (info === null) return { schema_version: RECENT_FILES_SCHEMA_VERSION, entries: [] };
  if (info.isSymbolicLink() || !info.isFile()) {
    throw new Error('refusing symlink or non-regular recent-files store');
  }
  const parsed = JSON.parse(await readFile(storeFile, 'utf8'));
  return validateRecentFiles(parsed);
}

/**
 * AP-02: Persist recent-files store atomically with `0o600` permissions, matching
 * `service.document_io.RecentFilesStore._write_entries`.
 * @param {string} storeFile
 * @param {Array<{ path: string, opened_at: string, content_sha256: string | null }>} entries
 * @param {number} maxEntries
 */
async function writeRecentFilesStore(storeFile, entries, maxEntries) {
  try {
    const existing = await lstat(storeFile);
    if (existing.isSymbolicLink() || !existing.isFile()) {
      throw new Error('refusing symlink or non-regular recent-files store');
    }
  } catch (err) {
    if (/** @type {any} */ (err).code !== 'ENOENT') throw err;
  }
  const payload = {
    entries: entries.slice(0, maxEntries).map((e) => ({
      content_sha256: e.content_sha256 ?? null,
      opened_at: e.opened_at,
      path: e.path,
    })),
    schema_version: RECENT_FILES_SCHEMA_VERSION,
  };
  await mkdir(dirname(storeFile), { recursive: true });
  await atomicWrite(storeFile, JSON.stringify(payload, null, 2) + '\n');
  await chmod(storeFile, 0o600).catch(() => {});
}

/**
 * AP-02: Record an opened or saved document in the recent-files store (newest-first, deduped, capped).
 * Best-effort wrapper for GET/PUT /api/sample so a corrupt store never breaks document save/open,
 * while never following symlinks.
 * @param {{ recentFilesFile: string | null, recentFilesMaxEntries: number, serializeRecentFilesWrite: (fn: () => Promise<void>) => Promise<void> }} ctx
 * @param {string} docFile
 * @param {string} digest
 */
async function recordRecentFile(ctx, docFile, digest) {
  if (!ctx.recentFilesFile) return;
  const resolvedPath = await realpath(docFile).catch(() => resolve(docFile));
  const opened_at = new Date().toISOString().replace(/\.\d{3}Z$/, 'Z');
  try {
    await ctx.serializeRecentFilesWrite(async () => {
      const store = await readRecentFilesStore(ctx.recentFilesFile);
      const next = [
        { path: resolvedPath, opened_at, content_sha256: digest },
        ...store.entries.filter((e) => e.path !== resolvedPath),
      ].slice(0, ctx.recentFilesMaxEntries);
      await writeRecentFilesStore(ctx.recentFilesFile, next, ctx.recentFilesMaxEntries);
    });
  } catch {
    // Do not break document open/save if the recent-files store is corrupt; GET /api/recent-files fails closed.
  }
}

/**
 * AP-02: Inspect a regular file's SHA-256 and mtime_ns on disk without mutating it.
 * @param {string} file
 * @returns {Promise<{ exists: boolean, sha256: string | null, mtime_ns: number | null }>}
 */
async function inspectDiskFile(file) {
  let info;
  try {
    info = await lstat(file, { bigint: true });
  } catch (err) {
    if (/** @type {any} */ (err).code === 'ENOENT') {
      return { exists: false, sha256: null, mtime_ns: null };
    }
    throw err;
  }
  if (info.isSymbolicLink() || !info.isFile()) {
    throw Object.assign(new Error('refusing symlink or non-regular file'), { status: 400 });
  }
  const bytes = await readFile(file);
  return {
    exists: true,
    sha256: sha256Hex(bytes),
    mtime_ns: Number(info.mtimeNs),
  };
}

/**
 * AP-02 / AP-11: Check conflict guard on PUT /api/sample/<name> from either `?expected_sha256=<64-hex>`
 * or `If-Match` header. Returns null if allowed, or `{ status, body }` to send as error.
 * @param {import('node:http').IncomingMessage} req
 * @param {URL} url
 * @param {string} file
 * @param {{ recentFilesFile: string | null }} ctx
 * @returns {Promise<{ status: number, body: Record<string, unknown> } | null>}
 */
async function checkPutConflict(req, url, file, ctx) {
  const querySha = url.searchParams.get('expected_sha256');
  const ifMatch = req.headers['if-match'];
  if (querySha === null && ifMatch === undefined) return null;

  /** @type {string | null} */
  let expectedSha = null;
  let wildcard = false;

  if (querySha !== null) {
    if (!SHA256_64_RE.test(querySha)) {
      return { status: 400, body: { error: 'invalid expected_sha256: must be 64 hex characters' } };
    }
    expectedSha = querySha.toLowerCase();
  }

  let disk;
  try {
    disk = await inspectDiskFile(file);
  } catch (err) {
    return { status: /** @type {any} */ (err).status ?? 500, body: { error: err instanceof Error ? err.message : String(err) } };
  }

  if (expectedSha !== null) {
    if (disk.exists && disk.sha256 === expectedSha) return null;
    return {
      status: 409,
      body: {
        error: 'external_change',
        expected_sha256: expectedSha,
        current_sha256: disk.sha256,
        mtime_ns: disk.mtime_ns,
      },
    };
  }

  // If-Match header path
  const rawTokens = String(ifMatch).split(',').map((v) => v.trim()).filter(Boolean);
  let matched = false;
  let firstParsedSha = null;
  for (const token of rawTokens) {
    if (token === '*') {
      wildcard = true;
      if (disk.exists) matched = true;
      continue;
    }
    const unquoted = token.startsWith('"') && token.endsWith('"') ? token.slice(1, -1) : token;
    if (firstParsedSha === null && SHA256_64_RE.test(unquoted)) {
      firstParsedSha = unquoted.toLowerCase();
    }
    if (disk.exists && disk.sha256 !== null && (token === `"${disk.sha256}"` || unquoted.toLowerCase() === disk.sha256)) {
      matched = true;
    }
  }
  if (matched) return null;

  const expectedOut = firstParsedSha ?? (wildcard ? '*' : String(ifMatch).trim());
  if (ctx.recentFilesFile) {
    return {
      status: 409,
      body: {
        error: 'external_change',
        expected_sha256: expectedOut,
        current_sha256: disk.sha256,
        mtime_ns: disk.mtime_ns,
      },
    };
  }
  return {
    status: 409,
    body: {
      error: `not saved: ${basename(file)} changed on disk after this page opened it; reload it to see that change (your text is kept in the page)`,
      code: 'external_change',
      expected_sha256: expectedOut,
      current_sha256: disk.sha256,
      mtime_ns: disk.mtime_ns,
    },
  };
}

/**
 * AP-07: keep a copy of a sidecar that cannot be read before it is replaced: `<sidecar>.bad-N`,
 * never over an earlier copy. Null when there is no file or it is valid. A file that cannot be read
 * at all, or a copy that cannot be written, throws, so the caller does not replace it.
 * @param {string} file @returns {Promise<string | null>} the copy's base name
 */
async function keepBadSidecar(file) {
  let bytes;
  try { bytes = await readFile(file); } catch (err) {
    if (/** @type {any} */ (err).code === 'ENOENT') return null;
    throw err;
  }
  try { parseSidecar(bytes.toString('utf8')); return null; } catch { /* keep it */ }
  for (let n = 1; ; n += 1) {
    const copy = `${file}.bad-${n}`;
    try {
      await writeFile(copy, bytes, { flag: 'wx' });
      return basename(copy);
    } catch (err) {
      if (/** @type {any} */ (err).code !== 'EEXIST') throw err;
    }
  }
}

/**
 * AP-07: GET/PUT the id sidecar beside Markdown file `doc` (docmodel sidecarPath; not the
 * `.moves.json` labels). The caller has checked `name`. Production caller: demo/app.js load and save.
 * @param {import('node:http').IncomingMessage} req @param {import('node:http').ServerResponse} res
 * @param {string} doc @param {string} name
 */
async function handleSidecar(req, res, doc, name) {
  const file = sidecarPath(doc);
  if (req.method === 'GET') {
    try {
      return send(res, 200, MIME['.json'], await readFile(file));
    } catch (err) {
      if (/** @type {any} */ (err).code !== 'ENOENT') throw err;
      // No sidecar yet is the normal first open, so not an error (a browser logs every 404).
      return existsSync(doc) ? send(res, 204, MIME['.json'], '') : sendError(res, 404, `${name} not found`);
    }
  }
  if (req.method !== 'PUT') return sendError(res, 405, 'method not allowed');
  const body = await readBody(req);
  let text;
  try { text = serializeSidecar(parseSidecar(body)); } catch (err) {
    return sendError(res, 400, /** @type {Error} */ (err).message);
  }
  if (!existsSync(doc)) return sendError(res, 404, `${name} not found`);
  const kept = await keepBadSidecar(file);
  await atomicWrite(file, text);
  return send(res, 200, MIME['.json'], JSON.stringify({ saved: basename(file), kept }));
}

/**
 * Single-report mode: exactly one Markdown file, addressed by its own base name (any characters).
 * Labels come from `labels`, else `<report>.moves.json` beside it, else none.
 * @param {string} reportPath @param {string} [labelsPath]
 * @returns {Promise<{ file: string, name: string, labels: string | null, placement?: string | null }>}
 */
export async function resolveReport(reportPath, labelsPath) {
  const file = resolve(reportPath);
  if (!file.endsWith('.md')) throw new Error(`report must be a .md file: ${file}`);
  if (!(await stat(file)).isFile()) throw new Error(`report is not a file: ${file}`);
  let labels = null;
  if (labelsPath !== undefined) {
    labels = resolve(labelsPath);
    if (!(await stat(labels)).isFile()) throw new Error(`labels is not a file: ${labels}`);
  } else {
    const beside = join(dirname(file), sidecarName(basename(file)));
    if (existsSync(beside)) labels = beside;
  }
  return { file, name: basename(file), labels };
}

/**
 * DE-07: the placement sidecar file (service/demo_placement.py build output).
 * @param {string} placementPath @returns {Promise<string>}
 */
export async function resolvePlacementFile(placementPath) {
  const file = resolve(placementPath);
  if (!(await stat(file)).isFile()) throw new Error(`placement is not a file: ${file}`);
  return file;
}

export const PLACEMENT_MISMATCH = 'the placement file was built for a different text of this report';
/** DE-20: the order sidecar's answer, as the placement file's (409 on the server, exit 2 in build-static.js). */
export const ORDER_MISMATCH = 'the order file was built for a different text of this report';

/**
 * DE-07: the sidecar's text, or null when its `report_sha256` is absent or is not the sha256 of the
 * report file's bytes as they are now (another report, or the report changed after the build).
 * @param {string} reportFile @param {string} placementFile @returns {Promise<string | null>}
 */
export async function matchingPlacement(reportFile, placementFile) {
  const text = await readFile(placementFile, 'utf8');
  let want;
  try { want = JSON.parse(text)?.report_sha256; } catch { return null; }
  const have = createHash('sha256').update(await readFile(reportFile)).digest('hex');
  return typeof want === 'string' && want === have ? text : null;
}

/** @param {{ name: string }} report @param {unknown} name */
function checkReportName(report, name) {
  if (name !== report.name) {
    throw Object.assign(new Error(`only ${report.name} is served in single-report mode`), { status: 404 });
  }
}

/**
 * CO-14: the report's entry in an intake sections.json ({schema: 1, documents: {rel: {status,
 * sections}}}). The entry is the key the report path ends with (longest wins); none -> [].
 * @param {string} sectionsPath @param {string} reportFile
 * @returns {Promise<{ file: string, document: string | null, sections: any[] }>}
 */
export async function resolveSections(sectionsPath, reportFile) {
  const file = resolve(sectionsPath);
  const data = JSON.parse(await readFile(file, 'utf8'));
  if (!data || data.schema !== 1 || typeof data.documents !== 'object' || !data.documents) {
    throw new Error(`not an intake sections.json (schema 1): ${file}`);
  }
  const report = reportFile.split(sep).join('/');
  const keys = Object.keys(data.documents)
    .filter((k) => report === k || report.endsWith('/' + k))
    .sort((a, b) => b.length - a.length);
  const document = keys[0] ?? null;
  const entry = document ? data.documents[document] : null;
  const sections = entry && Array.isArray(entry.sections) ? entry.sections.filter((s) => s && s.inferred === true) : [];
  return { file, document, sections };
}

export const SYNTHETIC_LEGEND = 'Provisional labels: synthetic';
export const REPORT_LEGEND = 'Provisional labels: unreviewed placeholders';

/** @param {string} root @param {string} rel @returns {string} */
function safeJoin(root, rel) {
  const clean = decodeURIComponent(rel);
  if (clean.split('/').some((part) => part === '..')) {
    throw Object.assign(new Error('path traversal refused'), { status: 400 });
  }
  const full = resolve(root, clean);
  if (full !== root && !full.startsWith(root + sep)) {
    throw Object.assign(new Error('path outside the allowed folder refused'), { status: 400 });
  }
  return full;
}

/** @param {string} nmDir @returns {Promise<{ logical: string, real: string }[]>} */
export async function packageEntries(nmDir) {
  /** @type {{ logical: string, real: string }[]} */
  const out = [];
  for (const entry of await readdir(nmDir, { withFileTypes: true })) {
    if (entry.name.startsWith('.')) continue;
    if (entry.name.startsWith('@')) {
      for (const sub of await readdir(join(nmDir, entry.name))) {
        const logical = `${entry.name}/${sub}`;
        try {
          out.push({ logical, real: await realpath(join(nmDir, logical)) });
        } catch { /* dangling link */ }
      }
    } else {
      try {
        out.push({ logical: entry.name, real: await realpath(join(nmDir, entry.name)) });
      } catch { /* dangling link */ }
    }
  }
  return out;
}

/**
 * Map an absolute module file to a URL the server can serve. Package files may resolve through
 * symlinks, so match against the real path of each installed package entry.
 * @param {string} file
 * @param {{ logical: string, real: string }[]} packages
 * @param {string} editorReal
 * @param {string} docmodelReal
 * @returns {string | null}
 */
function fileToUrl(file, packages, editorReal, docmodelReal) {
  for (const pkg of packages) {
    if (file === pkg.real || file.startsWith(pkg.real + sep)) {
      return '/@nm/e/' + pkg.logical + '/' + relative(pkg.real, file).split(sep).join('/');
    }
  }
  if (file === docmodelReal || file.startsWith(docmodelReal + sep)) {
    return '/@docmodel/' + relative(docmodelReal, file).split(sep).join('/');
  }
  if (file === editorReal || file.startsWith(editorReal + sep)) {
    return '/@app/' + relative(editorReal, file).split(sep).join('/');
  }
  return null;
}

const SPEC_RE = /\b(?:import|export)\s+(?:[^'"]*?\bfrom\s*)?['"]([^'"]+)['"]|\bimport\s*\(\s*['"]([^'"]+)['"]\s*\)/g;
export const EMPTY_URL = '/@empty.js';

/** @param {string} source @returns {string[]} */
export function specifiers(source) {
  // Drop comments first: JSDoc `import('mdast')` type references are not real browser imports.
  const clean = source.replace(/\/\*[\s\S]*?\*\//g, '').replace(/^\s*\/\/.*$/gm, '');
  /** @type {string[]} */
  const out = [];
  for (const match of clean.matchAll(SPEC_RE)) out.push(match[1] ?? match[2]);
  return out;
}

/** @param {string} spec @returns {{ name: string, subpath: string }} */
function parseSpecifier(spec) {
  const parts = spec.split('/');
  const name = spec.startsWith('@') ? parts.slice(0, 2).join('/') : parts[0];
  const rest = parts.slice(spec.startsWith('@') ? 2 : 1);
  return { name, subpath: '.' + (rest.length ? '/' + rest.join('/') : '') };
}

/** @param {any} entry @returns {string | null} */
function resolveConditions(entry) {
  if (typeof entry === 'string') return entry;
  if (Array.isArray(entry)) {
    for (const item of entry) {
      const result = resolveConditions(item);
      if (result) return result;
    }
    return null;
  }
  if (!entry || typeof entry !== 'object') return null;
  // Browser first: never take Node's `node` condition for a page module.
  for (const condition of ['browser', 'import', 'default', 'module']) {
    if (Object.hasOwn(entry, condition)) {
      const result = resolveConditions(entry[condition]);
      if (result) return result;
    }
  }
  return null;
}

/** @param {Record<string, any>} map @param {string} key @returns {string | null} */
function resolveMap(map, key) {
  if (Object.hasOwn(map, key)) return resolveConditions(map[key]);
  for (const pattern of Object.keys(map)) {
    if (!pattern.includes('*')) continue;
    const [prefix, suffix] = pattern.split('*');
    if (!key.startsWith(prefix) || !key.endsWith(suffix)) continue;
    const replacement = key.slice(prefix.length, key.length - suffix.length);
    const target = resolveConditions(map[pattern]);
    if (target) return target.replace(/\*/g, replacement);
  }
  return null;
}

/** @param {any} exportsField @param {string} subpath @returns {string | null} */
function resolveExportsTarget(exportsField, subpath) {
  if (exportsField === undefined || exportsField === null) return null;
  if (typeof exportsField === 'string' || Array.isArray(exportsField)) {
    return subpath === '.' ? resolveConditions(exportsField) : null;
  }
  if (typeof exportsField !== 'object') return null;
  const keys = Object.keys(exportsField);
  if (!keys.some((key) => key.startsWith('.'))) {
    return subpath === '.' ? resolveConditions(exportsField) : null;
  }
  return resolveMap(exportsField, subpath);
}

/** Nearest package.json above an installed module (for `#subpath` imports). @param {string} file */
async function nearestPackage(file) {
  let dir = dirname(file);
  while (true) {
    const candidate = join(dir, 'package.json');
    if (existsSync(candidate)) {
      return { dir, pkg: JSON.parse(await readFile(candidate, 'utf8')) };
    }
    const up = dirname(dir);
    if (up === dir) throw new Error(`no package.json above ${file}`);
    dir = up;
  }
}

/** First existing file among a candidate path and its usual extensions. @param {string} candidate */
function resolveExistingFile(candidate) {
  const candidates = [candidate, `${candidate}.js`, `${candidate}.mjs`, join(candidate, 'index.js')];
  for (const file of candidates) if (existsSync(file)) return file;
  return candidate;
}

/**
 * Resolve a bare specifier the way a browser would: `exports` with browser/import/default
 * conditions first, then the legacy `browser` field, then module/main. Node's resolver cannot be
 * used here because it selects `node` conditions (e.g. @noble/hashes/crypto -> cryptoNode.js).
 * `#subpath` imports use the importing package's `imports` map with the same conditions.
 * @param {string} spec
 * @param {Map<string, string>} packageByName
 * @param {string} importerFile
 * @returns {Promise<string>}
 */
export async function resolveBrowserSpecifier(spec, packageByName, importerFile) {
  if (spec === 'docmodel') return join(await realpath(DOCMODEL_DIR), 'src', 'index.js');
  if (spec.startsWith('#')) {
    const { dir, pkg } = await nearestPackage(importerFile);
    const target = pkg.imports ? resolveMap(pkg.imports, spec) : null;
    if (!target) throw new Error(`package ${dir} has no imports mapping for ${spec}`);
    return target.startsWith('.')
      ? resolveExistingFile(join(dir, target))
      : resolveBrowserSpecifier(target, packageByName, importerFile);
  }
  const { name, subpath } = parseSpecifier(spec);
  const pkgDir = packageByName.get(name);
  if (!pkgDir) throw new Error(`package ${name} (needed by ${spec}) is not installed`);
  const pkg = JSON.parse(await readFile(join(pkgDir, 'package.json'), 'utf8'));
  // Modern packages describe the browser build with an `exports` condition; legacy packages use
  // the `browser` field. Prefer `exports` (browser/import/default) so an ESM file wins over a
  // legacy CJS redirect such as @noble/hashes `./crypto` -> `./crypto.js`.
  const fromExports = resolveExportsTarget(pkg.exports, subpath);
  if (fromExports) return resolveExistingFile(join(pkgDir, fromExports));
  const browser = pkg.browser;
  if (browser && typeof browser === 'object') {
    for (const key of [spec, subpath]) {
      if (!Object.hasOwn(browser, key)) continue;
      const target = browser[key];
      if (target === false) return EMPTY_URL;
      if (typeof target === 'string') {
        return target.startsWith('.')
          ? resolveExistingFile(join(pkgDir, target))
          : resolveBrowserSpecifier(target, packageByName, importerFile);
      }
    }
  }
  if (typeof browser === 'string' && subpath === '.') return resolveExistingFile(join(pkgDir, browser));
  if (subpath !== '.') return resolveExistingFile(join(pkgDir, subpath));
  return resolveExistingFile(join(pkgDir, pkg.module ?? pkg.main ?? 'index.js'));
}

let importMapCache = null;

/**
 * Walk the modules reachable from the demo page and build a browser import map from the existing
 * node_modules. `docmodel` is pinned to this checkout's source, not a stale installed copy.
 * @returns {Promise<{ imports: Record<string, string> }>}
 */
export async function buildImportMap() {
  if (importMapCache) return importMapCache;
  const editorReal = await realpath(EDITOR_DIR);
  const docmodelReal = await realpath(DOCMODEL_DIR);
  const packages = await packageEntries(join(EDITOR_DIR, 'node_modules'));
  packages.sort((a, b) => b.real.length - a.real.length);
  const packageByName = new Map(packages.map((pkg) => [pkg.logical, pkg.real]));

  /** @type {Map<string, string>} */
  const imports = new Map();
  const seen = new Set();
  /** @type {string[]} */
  const queue = [join(EDITOR_DIR, 'demo', 'app.js'), join(EDITOR_DIR, 'src', 'index.js')];
  while (queue.length) {
    const file = /** @type {string} */ (queue.pop());
    if (seen.has(file)) continue;
    seen.add(file);
    if (!/\.(m?js)$/.test(file)) continue;
    const source = await readFile(file, 'utf8');
    for (const spec of specifiers(source)) {
      if (spec.startsWith('node:') || spec.startsWith('http:') || spec.startsWith('https:') || spec.startsWith('data:')) {
        throw new Error(`module ${file} imports ${spec}, which a browser cannot load`);
      }
      if (spec.startsWith('.') || spec.startsWith('/')) {
        queue.push(fileURLToPath(new URL(spec, pathToFileURL(file))));
        continue;
      }
      let resolved;
      try {
        resolved = await resolveBrowserSpecifier(spec, packageByName, file);
      } catch (err) {
        throw new Error(`cannot resolve browser import ${spec} from ${file}: ${err instanceof Error ? err.message : err}`);
      }
      if (resolved === EMPTY_URL) {
        imports.set(spec, EMPTY_URL);
        continue;
      }
      const url = fileToUrl(resolved, packages, editorReal, docmodelReal);
      if (!url) throw new Error(`resolved ${spec} to ${resolved}, which is outside the served folders`);
      const prior = imports.get(spec);
      if (prior && prior !== url) throw new Error(`import ${spec} resolves to two files: ${prior} and ${url}`);
      imports.set(spec, url);
      if (process.env.DEMO_DEBUG_IMPORT) console.error(`import ${spec} <- ${file} => ${url}`);
      queue.push(resolved);
    }
  }
  importMapCache = { imports: Object.fromEntries([...imports].sort(([a], [b]) => a.localeCompare(b))) };
  return importMapCache;
}

/**
 * A single-file CommonJS module with no requires cannot be loaded by a browser. Wrap it in a
 * module scope and export its default. This is deliberately narrow: anything with require() or
 * Node globals is left alone so a broken load is visible rather than silently wrong.
 * @param {string} file @param {string} source @returns {Promise<string | null>}
 */
export async function wrapCommonJs(file, source) {
  if (!/\.(?:c?js|mjs)$/.test(file)) return null;
  if (!/\bmodule\.exports\b|\bexports\.[A-Za-z_$]/.test(source)) return null;
  if (/\brequire\s*\(|^\s*(?:import|export)\b/m.test(source)) return null;
  if (/\b__dirname\b|\b__filename\b|\bprocess\.|\bBuffer\./.test(source)) return null;
  const { pkg } = await nearestPackage(file);
  if (pkg.type === 'module') return null;
  return `const module = { exports: {} }; const exports = module.exports;\n${source}\n;export default module.exports;\n`;
}

/** @param {import('node:http').IncomingMessage} req @returns {Promise<string>} */
function readBody(req) {
  return new Promise((resolveBody, reject) => {
    /** @type {Buffer[]} */
    const chunks = [];
    let size = 0;
    req.on('data', (chunk) => {
      size += chunk.length;
      if (size > MAX_BODY) {
        reject(Object.assign(new Error('body too large'), { status: 413 }));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => resolveBody(Buffer.concat(chunks).toString('utf8')));
    req.on('error', reject);
  });
}

/** @param {import('node:http').ServerResponse} res @param {number} status @param {string} type @param {string|Buffer} body @param {Record<string, string>} [headers] */
function send(res, status, type, body, headers = {}) {
  res.writeHead(status, { 'content-type': type, 'cache-control': 'no-store', ...headers });
  res.end(body);
}

/** A saved text: its name, size and (AP-11) its new version, also as ETag.
 * When `meta` is supplied (AP-02), includes `x-content-sha256`/`x-mtime-ns` headers and, when
 * `includeMetaInBody` is true, `sha256` and `mtime_ns` in the JSON payload.
 * @param {import('node:http').ServerResponse} res
 * @param {string} name
 * @param {string} text
 * @param {{ sha256: string, mtime_ns: number, includeMetaInBody?: boolean }} [meta]
 */
function sendSaved(res, name, text, meta) {
  const digest = meta?.sha256 ?? sha256Hex(text);
  const version = `"${digest}"`;
  /** @type {Record<string, unknown>} */
  const payload = { saved: name, bytes: Buffer.byteLength(text), version };
  /** @type {Record<string, string>} */
  const headers = { etag: version, 'x-content-sha256': digest };
  if (meta !== undefined) {
    headers['x-mtime-ns'] = String(meta.mtime_ns);
    if (meta.includeMetaInBody) {
      payload.sha256 = digest;
      payload.mtime_ns = meta.mtime_ns;
    }
  }
  send(res, 200, 'application/json; charset=utf-8', JSON.stringify(payload), headers);
}

/** @param {import('node:http').ServerResponse} res @param {number} status @param {string} message */
function sendError(res, status, message) {
  send(res, status, 'application/json; charset=utf-8', JSON.stringify({ error: message }));
}

const LOOPBACK_BIND_HOSTS = new Set(['127.0.0.1', 'localhost', '::1']);
const BARE_HOSTNAME_RE = /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*$/;

/**
 * D-215: validate a single bare hostname for `--allow-lan-host`.
 * Refuses empty strings, whitespace, schemes (`http://`/`https://`), paths (`/`),
 * wildcards (`*`), ports (`:port`), and non-hostname characters.
 * @param {unknown} rawHost
 * @returns {string}
 */
export function validateLanHost(rawHost) {
  if (typeof rawHost !== 'string' || rawHost.length === 0) {
    throw Object.assign(
      new Error('invalid --allow-lan-host: must be a non-empty bare hostname (D-215)'),
      { code: 'INVALID_LAN_HOST' },
    );
  }
  if (/\s/.test(rawHost)) {
    throw Object.assign(
      new Error(`invalid --allow-lan-host (${rawHost}): whitespace is not allowed in a bare hostname (D-215)`),
      { code: 'INVALID_LAN_HOST' },
    );
  }
  if (rawHost.includes('://')) {
    throw Object.assign(
      new Error(`invalid --allow-lan-host (${rawHost}): scheme is not allowed; pass a bare hostname (D-215)`),
      { code: 'INVALID_LAN_HOST' },
    );
  }
  if (rawHost.includes('*')) {
    throw Object.assign(
      new Error(`invalid --allow-lan-host (${rawHost}): wildcards are not allowed; pass an exact bare hostname (D-215)`),
      { code: 'INVALID_LAN_HOST' },
    );
  }
  if (rawHost.includes('/')) {
    throw Object.assign(
      new Error(`invalid --allow-lan-host (${rawHost}): path '/' is not allowed; pass a bare hostname (D-215)`),
      { code: 'INVALID_LAN_HOST' },
    );
  }
  if (rawHost.includes(':')) {
    throw Object.assign(
      new Error(`invalid --allow-lan-host (${rawHost}): port ':' is not allowed; pass a bare hostname (D-215)`),
      { code: 'INVALID_LAN_HOST' },
    );
  }
  const normalized = rawHost.toLowerCase();
  if (normalized.length > 253 || !BARE_HOSTNAME_RE.test(normalized)) {
    throw Object.assign(
      new Error(`invalid --allow-lan-host (${rawHost}): must be a valid bare hostname (D-215)`),
      { code: 'INVALID_LAN_HOST' },
    );
  }
  return normalized;
}

/**
 * Normalize and validate an optional list of `--allow-lan-host` entries.
 * @param {unknown} rawHosts
 * @returns {string[]}
 */
function normalizeAllowLanHosts(rawHosts) {
  if (rawHosts === undefined || rawHosts === null) return [];
  if (!Array.isArray(rawHosts)) {
    throw Object.assign(
      new Error('invalid allowLanHosts: expected an array of bare hostnames (D-215)'),
      { code: 'INVALID_LAN_HOST' },
    );
  }
  /** @type {string[]} */
  const out = [];
  const seen = new Set();
  for (const entry of rawHosts) {
    const normalized = validateLanHost(entry);
    if (!seen.has(normalized)) {
      seen.add(normalized);
      out.push(normalized);
    }
  }
  return out;
}

/**
 * Check whether a lowercased host[:port] value matches one of the configured exact LAN hostnames.
 * @param {string} hostValue
 * @param {readonly string[]} lanHosts
 * @returns {boolean}
 */
function matchesLanHostValue(hostValue, lanHosts) {
  if (!lanHosts.length || !hostValue) return false;
  let name = hostValue;
  const colonIdx = hostValue.indexOf(':');
  if (colonIdx !== -1) {
    name = hostValue.slice(0, colonIdx);
    const portStr = hostValue.slice(colonIdx + 1);
    if (!/^\d+$/.test(portStr)) return false;
    const portNum = Number(portStr);
    if (!Number.isInteger(portNum) || portNum < 1 || portNum > 65535) return false;
  }
  return lanHosts.includes(name);
}

/**
 * Check whether a lowercased Origin matches `http://<host>[:<port>]` or `https://<host>[:<port>]`
 * for one of the configured exact LAN hostnames.
 * @param {string} originLower
 * @param {readonly string[]} lanHosts
 * @returns {boolean}
 */
function matchesLanOrigin(originLower, lanHosts) {
  if (!lanHosts.length || !originLower) return false;
  let rest = '';
  if (originLower.startsWith('https://')) rest = originLower.slice('https://'.length);
  else if (originLower.startsWith('http://')) rest = originLower.slice('http://'.length);
  else return false;
  if (rest.includes('/') || rest.includes('?') || rest.includes('#') || rest.includes('@')) return false;
  return matchesLanHostValue(rest, lanHosts);
}

/**
 * DNS-rebinding guard: Host must be a loopback name at the listening port (or, when explicitly
 * opted in via D-215 `--allow-lan-host`, an exact configured LAN hostname with optional `:port`),
 * and a state-changing request carrying Origin must come from one of those same origins.
 * Absent Origin is allowed (same-origin fetch PUTs and non-browser clients may omit it).
 * @param {import('node:http').IncomingMessage} req
 * @param {number} port
 * @param {readonly string[]} [allowLanHosts]
 * @returns {string | null}
 */
export function refusalReason(req, port, allowLanHosts = []) {
  const allowed = [`127.0.0.1:${port}`, `localhost:${port}`, `[::1]:${port}`];
  const lanHosts = allowLanHosts && allowLanHosts.length ? normalizeAllowLanHosts(allowLanHosts) : [];
  const host = (req.headers.host ?? '').toLowerCase();
  const hostAllowed = allowed.includes(host) || matchesLanHostValue(host, lanHosts);
  if (!hostAllowed) return 'forbidden host';
  const origin = req.headers.origin;
  if (req.method !== 'GET' && req.method !== 'HEAD' && origin !== undefined) {
    const originLower = origin.toLowerCase();
    const originAllowed = allowed.some((h) => originLower === `http://${h}`) || matchesLanOrigin(originLower, lanHosts);
    if (!originAllowed) return 'forbidden origin';
  }
  return null;
}

const DEFAULT_ANALYSIS_TIMEOUT_MS = 10_000;
const LOOPBACK_HOSTS = new Set(['127.0.0.1', 'localhost', '[::1]']);

/**
 * LY-01 / I9: validate an opt-in loopback analysis service URL.
 * Accepts only `http:` to `127.0.0.1`, `localhost`, or `[::1]` with a valid port,
 * no credentials, no query/fragment, and no non-root path. Returns normalized origin without trailing slash.
 * @param {unknown} rawUrl
 * @returns {string}
 */
export function validateAnalysisUrl(rawUrl) {
  if (typeof rawUrl !== 'string' || !rawUrl.trim()) {
    throw Object.assign(new Error('invalid --analysis-url: must be a non-empty http:// loopback URL'), { code: 'INVALID_ANALYSIS_URL' });
  }
  const trimmed = rawUrl.trim();
  if (trimmed.includes('?') || trimmed.includes('#')) {
    throw Object.assign(new Error(`invalid --analysis-url (${trimmed}): query and fragment are not allowed`), { code: 'INVALID_ANALYSIS_URL' });
  }
  if (trimmed.includes('@')) {
    throw Object.assign(new Error(`invalid --analysis-url (${trimmed}): credentials are not allowed`), { code: 'INVALID_ANALYSIS_URL' });
  }
  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw Object.assign(new Error(`invalid --analysis-url (${trimmed}): malformed URL`), { code: 'INVALID_ANALYSIS_URL' });
  }
  if (parsed.protocol !== 'http:') {
    throw Object.assign(new Error(`invalid --analysis-url (${trimmed}): only http: scheme is allowed`), { code: 'INVALID_ANALYSIS_URL' });
  }
  if (parsed.username || parsed.password) {
    throw Object.assign(new Error(`invalid --analysis-url (${trimmed}): credentials are not allowed`), { code: 'INVALID_ANALYSIS_URL' });
  }
  if (parsed.search || parsed.hash) {
    throw Object.assign(new Error(`invalid --analysis-url (${trimmed}): query and fragment are not allowed`), { code: 'INVALID_ANALYSIS_URL' });
  }
  if (parsed.pathname !== '' && parsed.pathname !== '/') {
    throw Object.assign(new Error(`invalid --analysis-url (${trimmed}): path must be empty or '/'`), { code: 'INVALID_ANALYSIS_URL' });
  }
  const host = parsed.hostname.toLowerCase();
  if (!LOOPBACK_HOSTS.has(host)) {
    throw Object.assign(new Error(`invalid --analysis-url (${trimmed}): host must be loopback (127.0.0.1, localhost, or [::1])`), { code: 'INVALID_ANALYSIS_URL' });
  }
  if (parsed.port !== '') {
    const portNum = Number(parsed.port);
    if (!/^\d+$/.test(parsed.port) || !Number.isInteger(portNum) || portNum < 1 || portNum > 65535) {
      throw Object.assign(new Error(`invalid --analysis-url (${trimmed}): port must be between 1 and 65535`), { code: 'INVALID_ANALYSIS_URL' });
    }
  }
  return parsed.origin;
}

/**
 * Proxy a JSON batch payload to `${analysisUrl}/v1/batch` over loopback HTTP using Node built-ins only.
 * @param {string} analysisUrl
 * @param {string} body
 * @param {number} timeoutMs
 * @returns {Promise<{ status: number, body: string }>}
 */
function proxyAnalysisBatch(analysisUrl, body, timeoutMs) {
  return new Promise((resolveProxy, rejectProxy) => {
    const target = new URL('/v1/batch', analysisUrl);
    const hostname = target.hostname.startsWith('[') && target.hostname.endsWith(']')
      ? target.hostname.slice(1, -1)
      : target.hostname;
    const port = target.port ? Number(target.port) : 80;
    const payloadBytes = Buffer.from(body, 'utf8');
    let settled = false;
    /** @param {Error} err */
    const fail = (err) => {
      if (settled) return;
      settled = true;
      rejectProxy(err);
    };
    const req = httpRequest(
      {
        hostname,
        port,
        path: '/v1/batch',
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          'content-length': String(payloadBytes.length),
        },
        timeout: timeoutMs,
      },
      (res) => {
        /** @type {Buffer[]} */
        const chunks = [];
        let size = 0;
        res.on('data', (chunk) => {
          size += chunk.length;
          if (size > MAX_BODY) {
            req.destroy();
            fail(new Error('upstream analysis response too large'));
            return;
          }
          chunks.push(chunk);
        });
        res.on('end', () => {
          if (settled) return;
          settled = true;
          resolveProxy({
            status: res.statusCode ?? 502,
            body: Buffer.concat(chunks).toString('utf8'),
          });
        });
        res.on('error', fail);
      },
    );
    req.on('timeout', () => {
      req.destroy(new Error(`analysis service timed out after ${timeoutMs} ms`));
    });
    req.on('error', fail);
    req.end(payloadBytes);
  });
}

/**
 * Proxy POST /v1/export-context to `${analysisUrl}/v1/export-context` over loopback HTTP using Node built-ins only.
 * @param {string} analysisUrl
 * @param {string} body
 * @param {number} timeoutMs
 * @returns {Promise<{ status: number, body: string }>}
 */
function proxyAnalysisExportContext(analysisUrl, body, timeoutMs) {
  return new Promise((resolveProxy, rejectProxy) => {
    const target = new URL('/v1/export-context', analysisUrl);
    const hostname = target.hostname.startsWith('[') && target.hostname.endsWith(']')
      ? target.hostname.slice(1, -1)
      : target.hostname;
    const port = target.port ? Number(target.port) : 80;
    const payloadBytes = Buffer.from(body, 'utf8');
    let settled = false;
    /** @param {Error} err */
    const fail = (err) => {
      if (settled) return;
      settled = true;
      rejectProxy(err);
    };
    const req = httpRequest(
      {
        hostname,
        port,
        path: '/v1/export-context',
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          'content-length': String(payloadBytes.length),
        },
        timeout: timeoutMs,
      },
      (res) => {
        /** @type {Buffer[]} */
        const chunks = [];
        let size = 0;
        res.on('data', (chunk) => {
          size += chunk.length;
          if (size > MAX_BODY) {
            req.destroy();
            fail(new Error('upstream export-context response too large'));
            return;
          }
          chunks.push(chunk);
        });
        res.on('end', () => {
          if (settled) return;
          settled = true;
          resolveProxy({
            status: res.statusCode ?? 502,
            body: Buffer.concat(chunks).toString('utf8'),
          });
        });
        res.on('error', fail);
      },
    );
    req.on('timeout', () => {
      req.destroy(new Error(`analysis export-context service timed out after ${timeoutMs} ms`));
    });
    req.on('error', fail);
    req.end(payloadBytes);
  });
}

/**
 * Proxy a read-only GET /v1/debug request to `${analysisUrl}/v1/debug` over loopback HTTP using Node built-ins only.
 * @param {string} analysisUrl
 * @param {number} timeoutMs
 * @returns {Promise<{ status: number, body: string }>}
 */
function proxyAnalysisDebug(analysisUrl, timeoutMs) {
  return new Promise((resolveProxy, rejectProxy) => {
    const target = new URL('/v1/debug', analysisUrl);
    const hostname = target.hostname.startsWith('[') && target.hostname.endsWith(']')
      ? target.hostname.slice(1, -1)
      : target.hostname;
    const port = target.port ? Number(target.port) : 80;
    let settled = false;
    /** @param {Error} err */
    const fail = (err) => {
      if (settled) return;
      settled = true;
      rejectProxy(err);
    };
    const req = httpRequest(
      {
        hostname,
        port,
        path: '/v1/debug',
        method: 'GET',
        headers: {
          accept: 'application/json',
        },
        timeout: timeoutMs,
      },
      (res) => {
        /** @type {Buffer[]} */
        const chunks = [];
        let size = 0;
        res.on('data', (chunk) => {
          size += chunk.length;
          if (size > MAX_BODY) {
            req.destroy();
            fail(new Error('upstream analysis debug response too large'));
            return;
          }
          chunks.push(chunk);
        });
        res.on('end', () => {
          if (settled) return;
          settled = true;
          resolveProxy({
            status: res.statusCode ?? 502,
            body: Buffer.concat(chunks).toString('utf8'),
          });
        });
        res.on('error', fail);
      },
    );
    req.on('timeout', () => {
      req.destroy(new Error(`analysis debug service timed out after ${timeoutMs} ms`));
    });
    req.on('error', fail);
    req.end();
  });
}

/**
 * @param {import('node:http').IncomingMessage} req
 * @param {import('node:http').ServerResponse} res
 * @param {{ dir: string, correctionsDir: string, sectionCorrectionsDir: string, genreFallback?: string | null, report: { file: string, name: string, labels: string | null, placement?: string | null } | null, sections?: { file: string, document: string | null, sections: any[] } | null, analysisUrl: string | null, analysisTimeoutMs: number, importMap: { imports: Record<string, string> } }} ctx
 */
/**
 * The genre file: the sample folder's own genre.json, else the fallback (the demo's by default;
 * `startServer({ genreFallback: null })` disables it). Null when neither exists.
 * @param {{ dir: string, genreFallback?: string | null }} ctx
 * @returns {string | null}
 */
function genrePath(ctx) {
  const own = join(ctx.dir, 'genre.json');
  if (existsSync(own)) return own;
  const fallback = ctx.genreFallback;
  return fallback && existsSync(fallback) ? fallback : null;
}

/**
 * UX-01 / VF-07 / I9: resolve local Python interpreter for `service.word_diff` and
 * `service.verify_panel` (works under both default `PYTHON_BIN` and `env -u PYTHON_BIN`).
 * @returns {string}
 */
function resolveProposalPythonBin() {
  const fromEnv = typeof process.env.PYTHON_BIN === 'string' ? process.env.PYTHON_BIN.trim() : '';
  if (fromEnv) return fromEnv;
  const localVenv = join(REPO_DIR, '.venv', 'bin', 'python');
  if (existsSync(localVenv)) return localVenv;
  const sharedVenv = '/work/embed-write/.venv/bin/python';
  if (existsSync(sharedVenv)) return sharedVenv;
  return 'python3';
}

const VALID_DIFF_KINDS = new Set(['equal', 'delete', 'insert', 'replace']);
const VALID_PANEL_AXES = [
  'Move preserved',
  'Meaning preserved',
  'Support preserved',
  'Register fit',
  'Grammar',
  'Length delta',
];
const VALID_PANEL_STATUSES = new Set(['ok', 'not_available']);
const PROPOSAL_PY_TIMEOUT_MS = 15_000;
const DEFAULT_PROPOSAL_CANDIDATES = 2;
const DEFAULT_PROPOSAL_TIMEOUT_MS = 45_000;
const DEFAULT_PROPOSAL_EXEMPLAR_LIMIT = 3;
const MAX_PROPOSAL_EXEMPLAR_LIMIT = 10;
const MAX_PROPOSAL_NEIGHBOURS = 5;
const MAX_PROPOSAL_SIGNALS_CONTEXT_BYTES = 64 * 1024;
const VALID_PROPOSAL_PROMPT_FORMATS = new Set(['legacy_json', 'structured_text']);
const PROPOSAL_BRIDGE_MAX_STDOUT_BYTES = 4 * 1024 * 1024;
const PROPOSAL_BRIDGE_MAX_STDERR_BYTES = 64 * 1024;
const PROPOSAL_CANCEL_SIGKILL_MS = 1_500;
const FORBIDDEN_I8_NOTE_RE = new RegExp(
  `\\b(?:${[...FORBIDDEN_GENRE_AGGREGATE_KEYS, 'weighted_sum', 'score_mean'].join('|')})\\b`,
  'i',
);

const PROPOSAL_ANALYSIS_PY = [
  'import json, sys',
  'from service.word_diff import word_diff',
  'from service.verify_panel import build_panel',
  'data = json.load(sys.stdin)',
  'original, candidate = data["original"], data["candidate"]',
  'ops = [{"kind": op.kind, "original_text": op.original_text, "candidate_text": op.candidate_text} for op in word_diff(original, candidate)]',
  'panel = build_panel(original, candidate).to_dict()',
  'json.dump({"ops": ops, "panel": panel}, sys.stdout, ensure_ascii=False)',
].join('\n');

/**
 * UX-01: validate DiffOp rows returned by Python `service.word_diff` or an injected handler.
 * @param {unknown} rawOps
 * @returns {Array<{ kind: string, original_text: string, candidate_text: string }>}
 */
function validateProposalDiffOps(rawOps) {
  if (!Array.isArray(rawOps)) throw new RangeError('ops must be an array');
  /** @type {Array<{ kind: string, original_text: string, candidate_text: string }>} */
  const out = [];
  for (const op of rawOps) {
    if (!isPlainObj(op)) throw new RangeError('each diff op must be an object');
    if (typeof op.kind !== 'string' || !VALID_DIFF_KINDS.has(op.kind)) {
      throw new RangeError(`invalid diff op kind: ${String(op.kind)}`);
    }
    if (typeof op.original_text !== 'string' || typeof op.candidate_text !== 'string') {
      throw new RangeError('diff op texts must be strings');
    }
    out.push({
      kind: op.kind,
      original_text: op.original_text,
      candidate_text: op.candidate_text,
    });
  }
  return out;
}

/**
 * VF-07 / VF-10 / VF-11: validate the 6-axis verification panel returned by Python
 * `service.verify_panel.build_panel` fail-closed.
 * @param {unknown} rawPanel
 * @returns {{ axes: Array<{ axis: string, status: string, value: Record<string, unknown> | null, confidence: string | null, method_link: string, implementation: string | null, note: string }>, methods: string[] }}
 */
function validateProposalPanel(rawPanel) {
  if (!isPlainObj(rawPanel)) throw new RangeError('panel must be an object');
  if (!Array.isArray(rawPanel.axes) || rawPanel.axes.length !== VALID_PANEL_AXES.length) {
    throw new RangeError(`panel.axes must have exactly ${VALID_PANEL_AXES.length} entries`);
  }
  /** @type {Array<{ axis: string, status: string, value: Record<string, unknown> | null, confidence: string | null, method_link: string, implementation: string | null, note: string }>} */
  const axes = [];
  for (let i = 0; i < VALID_PANEL_AXES.length; i += 1) {
    const entry = rawPanel.axes[i];
    if (!isPlainObj(entry)) throw new RangeError(`panel.axes[${i}] must be an object`);
    if (entry.axis !== VALID_PANEL_AXES[i]) {
      throw new RangeError(`panel.axes[${i}].axis expected ${VALID_PANEL_AXES[i]}, got ${String(entry.axis)}`);
    }
    if (typeof entry.status !== 'string' || !VALID_PANEL_STATUSES.has(entry.status)) {
      throw new RangeError(`panel.axes[${i}].status invalid: ${String(entry.status)}`);
    }
    if (entry.value !== null && !isPlainObj(entry.value)) {
      throw new RangeError(`panel.axes[${i}].value must be null or an object`);
    }
    if (entry.confidence !== null && (typeof entry.confidence !== 'string' || !entry.confidence.trim())) {
      throw new RangeError(`panel.axes[${i}].confidence must be null or a non-empty string`);
    }
    if (typeof entry.method_link !== 'string' || !entry.method_link.trim()) {
      throw new RangeError(`panel.axes[${i}].method_link must be a non-empty string`);
    }
    if (entry.implementation !== null && typeof entry.implementation !== 'string') {
      throw new RangeError(`panel.axes[${i}].implementation must be null or a string`);
    }
    if (typeof entry.note !== 'string') {
      throw new RangeError(`panel.axes[${i}].note must be a string`);
    }
    axes.push({
      axis: entry.axis,
      status: entry.status,
      value: entry.value,
      confidence: entry.confidence,
      method_link: entry.method_link,
      implementation: entry.implementation,
      note: entry.note,
    });
  }
  if (!Array.isArray(rawPanel.methods) || rawPanel.methods.length === 0) {
    throw new RangeError('panel.methods must be a non-empty array');
  }
  /** @type {string[]} */
  const methods = [];
  for (const m of rawPanel.methods) {
    if (typeof m !== 'string' || !m.trim()) {
      throw new RangeError('panel.methods entries must be non-empty strings');
    }
    methods.push(m);
  }
  return { axes, methods };
}

/**
 * VF-08 / VF-09 / I8: validate multi-candidate proposal array fail-closed.
 * @param {unknown} rawCandidates
 * @returns {Array<{
 *   text: string,
 *   ops: Array<{ kind: string, original_text: string, candidate_text: string }>,
 *   panel: ReturnType<typeof validateProposalPanel>,
 *   hidden: boolean,
 *   filterReason: string | null,
 *   index: number,
 * }>}
 */
function validateProposalCandidates(rawCandidates) {
  if (!Array.isArray(rawCandidates) || rawCandidates.length === 0) {
    throw new RangeError('candidates must be a non-empty array');
  }
  /** @type {Array<{ text: string, ops: Array<{ kind: string, original_text: string, candidate_text: string }>, panel: ReturnType<typeof validateProposalPanel>, hidden: boolean, filterReason: string | null, index: number }>} */
  const out = [];
  for (let i = 0; i < rawCandidates.length; i += 1) {
    const entry = rawCandidates[i];
    if (!isPlainObj(entry)) throw new RangeError(`candidates[${i}] must be an object`);
    assertNoGenreAggregateKeys(entry, `candidates[${i}]`, new WeakSet());
    if (typeof entry.text !== 'string' || !entry.text.trim()) {
      throw new RangeError(`candidates[${i}].text must be a non-empty string`);
    }
    const ops = validateProposalDiffOps(entry.ops);
    const panel = validateProposalPanel(entry.panel);
    assertNoGenreAggregateKeys(panel, `candidates[${i}].panel`, new WeakSet());
    if (typeof entry.hidden !== 'boolean') {
      throw new RangeError(`candidates[${i}].hidden must be a boolean`);
    }
    if (entry.filterReason !== undefined && entry.filterReason !== null && typeof entry.filterReason !== 'string') {
      throw new RangeError(`candidates[${i}].filterReason must be a string or null`);
    }
    if (entry.index !== undefined && (!Number.isInteger(entry.index) || entry.index < 0)) {
      throw new RangeError(`candidates[${i}].index must be a non-negative integer`);
    }
    out.push({
      text: entry.text,
      ops,
      panel,
      hidden: entry.hidden,
      filterReason: entry.filterReason ?? null,
      index: entry.index !== undefined ? entry.index : i,
    });
  }
  return out;
}

/**
 * VF-08: validate hidden_count as a non-negative integer.
 * @param {unknown} rawHiddenCount
 * @returns {number}
 */
function validateProposalHiddenCount(rawHiddenCount) {
  if (!Number.isInteger(rawHiddenCount) || /** @type {number} */ (rawHiddenCount) < 0) {
    throw new RangeError('hidden_count must be a non-negative integer');
  }
  return /** @type {number} */ (rawHiddenCount);
}

/**
 * VF-09 / I8 / D-197: validate ordering_note as a string with zero banned I8 aggregate keys.
 * @param {unknown} rawOrderingNote
 * @returns {string}
 */
function validateProposalOrderingNote(rawOrderingNote) {
  if (typeof rawOrderingNote !== 'string') {
    throw new RangeError('ordering_note must be a string');
  }
  if (FORBIDDEN_I8_NOTE_RE.test(rawOrderingNote)) {
    throw new RangeError('Invariant I8 violation in ordering_note: contains forbidden aggregate key');
  }
  return rawOrderingNote;
}

/**
 * GE-02: validate additive exemplar_ids array fail-closed.
 * @param {unknown} rawExemplarIds
 * @returns {string[]}
 */
function validateProposalExemplarIds(rawExemplarIds) {
  if (!Array.isArray(rawExemplarIds)) {
    throw new RangeError('exemplar_ids must be an array of non-empty strings');
  }
  /** @type {string[]} */
  const out = [];
  for (let i = 0; i < rawExemplarIds.length; i += 1) {
    const item = rawExemplarIds[i];
    if (typeof item !== 'string' || !item.trim()) {
      throw new RangeError(`exemplar_ids[${i}] must be a non-empty string`);
    }
    out.push(item);
  }
  return out;
}

/**
 * GE-01: validate optional neighbours_before / neighbours_after array from POST /api/proposals.
 * @param {unknown} rawNeighbours
 * @param {string} name
 * @returns {string[]}
 */
function validateProposalNeighbours(rawNeighbours, name) {
  if (rawNeighbours === undefined) return [];
  if (!Array.isArray(rawNeighbours) || rawNeighbours.length > MAX_PROPOSAL_NEIGHBOURS) {
    throw new RangeError(`${name} must be an array of at most ${MAX_PROPOSAL_NEIGHBOURS} non-empty strings`);
  }
  /** @type {string[]} */
  const out = [];
  for (let i = 0; i < rawNeighbours.length; i += 1) {
    const item = rawNeighbours[i];
    if (typeof item !== 'string' || !item.trim()) {
      throw new RangeError(`${name}[${i}] must be a non-empty string`);
    }
    out.push(item);
  }
  return out;
}

/**
 * D211-M4b / I8: validate optional `signals_context` (bounded <= 64 KiB plain object,
 * finite JSON-serializable values, zero forbidden I8 aggregate keys).
 * @param {unknown} rawSignals
 * @returns {Record<string, unknown> | null}
 */
function validateProposalSignalsContext(rawSignals) {
  if (rawSignals === undefined || rawSignals === null) return null;
  if (!isPlainObj(rawSignals)) {
    throw new RangeError('signals_context must be a plain JSON object');
  }
  assertNoGenreAggregateKeys(rawSignals, 'signals_context', new WeakSet());
  validateEditLogPanelValue(rawSignals, 'signals_context', new Set());
  const encodedBytes = Buffer.byteLength(JSON.stringify(rawSignals), 'utf8');
  if (encodedBytes > MAX_PROPOSAL_SIGNALS_CONTEXT_BYTES) {
    throw new RangeError(`signals_context exceeds size limit (${MAX_PROPOSAL_SIGNALS_CONTEXT_BYTES} bytes)`);
  }
  return rawSignals;
}

/**
 * D211-M4b: validate POST /api/proposals and POST /api/proposals/stream request body fail-closed.
 * @param {unknown} parsedBody
 * @param {{ defaultPromptFormat?: string, defaultPreferSupportPreserved?: boolean }} [defaults]
 */
function validateProposalRequestBody(parsedBody, defaults = {}) {
  if (!isPlainObj(parsedBody)) {
    throw new RangeError('body must be a JSON object');
  }
  const { from, to, text } = parsedBody;
  if (typeof text !== 'string' || !text.trim()) {
    throw new RangeError('text must be a non-empty string');
  }
  if (!Number.isInteger(from) || !Number.isInteger(to) || from < 0 || to <= from) {
    throw new RangeError('from and to must be integers with 0 <= from < to');
  }
  let documentId = typeof parsedBody.sample === 'string' && parsedBody.sample.trim()
    ? parsedBody.sample.trim()
    : 'demo-doc';
  if (parsedBody.document_id !== undefined) {
    if (typeof parsedBody.document_id !== 'string' || !parsedBody.document_id.trim()) {
      throw new RangeError('document_id must be a non-empty string');
    }
    documentId = parsedBody.document_id.trim();
  }
  let sectionType = 'body';
  if (parsedBody.section_type !== undefined) {
    if (typeof parsedBody.section_type !== 'string' || !parsedBody.section_type.trim()) {
      throw new RangeError('section_type must be a non-empty string');
    }
    sectionType = parsedBody.section_type.trim();
  }
  let move = 'context';
  if (parsedBody.move !== undefined) {
    if (typeof parsedBody.move !== 'string' || !parsedBody.move.trim()) {
      throw new RangeError('move must be a non-empty string');
    }
    move = parsedBody.move.trim();
  }
  const neighboursBefore = validateProposalNeighbours(parsedBody.neighbours_before, 'neighbours_before');
  const neighboursAfter = validateProposalNeighbours(parsedBody.neighbours_after, 'neighbours_after');
  const signalsContext = validateProposalSignalsContext(parsedBody.signals_context);

  /** @type {string | undefined} */
  let promptFormat = defaults.defaultPromptFormat;
  if (parsedBody.prompt_format !== undefined) {
    if (typeof parsedBody.prompt_format !== 'string' || !VALID_PROPOSAL_PROMPT_FORMATS.has(parsedBody.prompt_format)) {
      throw new RangeError('prompt_format must be "legacy_json" or "structured_text"');
    }
    promptFormat = parsedBody.prompt_format;
  }

  /** @type {boolean | undefined} */
  let preferSupportPreserved = defaults.defaultPreferSupportPreserved;
  if (parsedBody.prefer_support_preserved !== undefined) {
    if (typeof parsedBody.prefer_support_preserved !== 'boolean') {
      throw new RangeError('prefer_support_preserved must be a boolean');
    }
    preferSupportPreserved = parsedBody.prefer_support_preserved;
  }

  /** @type {number | undefined} */
  let dedupCutoff;
  if (parsedBody.dedup_cutoff !== undefined) {
    if (
      typeof parsedBody.dedup_cutoff !== 'number'
      || !Number.isFinite(parsedBody.dedup_cutoff)
      || parsedBody.dedup_cutoff <= 0
      || parsedBody.dedup_cutoff > 1
    ) {
      throw new RangeError('dedup_cutoff must be a finite number in (0, 1]');
    }
    dedupCutoff = parsedBody.dedup_cutoff;
  }

  return {
    from,
    to,
    text,
    sample: typeof parsedBody.sample === 'string' ? parsedBody.sample : null,
    documentId,
    sectionType,
    move,
    neighboursBefore,
    neighboursAfter,
    signalsContext,
    promptFormat,
    preferSupportPreserved,
    dedupCutoff,
  };
}

/**
 * D211-M4b: return a bounded, sanitized error message for SSE error frames (never echoes secrets or raw LLM bodies).
 * @param {unknown} err
 * @returns {string}
 */
function sanitizeProposalStreamError(err) {
  const raw = err instanceof Error ? err.message : String(err ?? 'proposal stream failed');
  const firstLine = raw.split(/\r?\n/)[0].slice(0, 200);
  return firstLine.replace(/Bearer\s+\S+/gi, 'Bearer [redacted]') || 'proposal stream failed';
}

/**
 * GE-02 / GE-03 / VF-07 / VF-08 / VF-09: validate raw JSON output from `service.proposal_bridge`.
 * @param {unknown} parsed
 */
function validateProposalBridgeResponse(parsed) {
  if (!isPlainObj(parsed)) throw new RangeError('proposal bridge returned a non-object');
  if (typeof parsed.candidate !== 'string' || !parsed.candidate.trim()) {
    throw new RangeError('proposal bridge returned an empty candidate');
  }
  if (typeof parsed.generation_run_id !== 'string' || !parsed.generation_run_id.trim()) {
    throw new RangeError('proposal bridge returned an invalid generation_run_id');
  }
  if (!Number.isInteger(parsed.candidates_count) || parsed.candidates_count < 1) {
    throw new RangeError('proposal bridge returned an invalid candidates_count');
  }
  if (!Number.isInteger(parsed.dropped_count) || parsed.dropped_count < 0) {
    throw new RangeError('proposal bridge returned an invalid dropped_count');
  }
  if (typeof parsed.model !== 'string' || !parsed.model.trim()) {
    throw new RangeError('proposal bridge returned an invalid model');
  }
  const candidates = parsed.candidates !== undefined
    ? validateProposalCandidates(parsed.candidates)
    : null;
  const hiddenCount = parsed.hidden_count !== undefined
    ? validateProposalHiddenCount(parsed.hidden_count)
    : null;
  const orderingNote = parsed.ordering_note !== undefined
    ? validateProposalOrderingNote(parsed.ordering_note)
    : null;
  const exemplarIds = parsed.exemplar_ids !== undefined
    ? validateProposalExemplarIds(parsed.exemplar_ids)
    : null;
  return {
    candidate: parsed.candidate,
    ops: validateProposalDiffOps(parsed.ops),
    panel: validateProposalPanel(parsed.panel),
    ...(candidates !== null ? { candidates } : {}),
    ...(hiddenCount !== null ? { hidden_count: hiddenCount } : {}),
    ...(orderingNote !== null ? { ordering_note: orderingNote } : {}),
    ...(exemplarIds !== null ? { exemplar_ids: exemplarIds } : {}),
    generation_run_id: parsed.generation_run_id.trim(),
    candidates_count: parsed.candidates_count,
    dropped_count: parsed.dropped_count,
    model: parsed.model.trim(),
  };
}

/**
 * UX-01 / VF-07 / I9: compute word-level diff ops (`service.word_diff.word_diff`) and the
 * 6-axis verification panel (`service.verify_panel.build_panel`) via one local Python call.
 * Never re-implements VF-03/VF-06/VF-07 in JS and never makes any network call.
 * @param {string} original
 * @param {string} candidate
 * @param {number} [timeoutMs]
 * @returns {Promise<{ ops: Array<{ kind: string, original_text: string, candidate_text: string }>, panel: ReturnType<typeof validateProposalPanel> }>}
 */
function computePythonProposalAnalysis(original, candidate, timeoutMs = PROPOSAL_PY_TIMEOUT_MS) {
  return new Promise((resolveOut, rejectOut) => {
    const pyBin = resolveProposalPythonBin();
    const env = { ...process.env };
    env.PYTHONPATH = env.PYTHONPATH ? `${REPO_DIR}:${env.PYTHONPATH}` : REPO_DIR;
    const child = spawn(pyBin, ['-c', PROPOSAL_ANALYSIS_PY], {
      cwd: REPO_DIR,
      env,
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    const stdoutChunks = [];
    const stderrChunks = [];
    let settled = false;
    const finish = (err, value) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (err) rejectOut(err);
      else resolveOut(value);
    };
    const timer = setTimeout(() => {
      try { child.kill('SIGTERM'); } catch { /* already exited */ }
      finish(new Error(`proposal python helper timed out after ${timeoutMs} ms`));
    }, timeoutMs);
    timer.unref?.();
    child.stdout.on('data', (chunk) => stdoutChunks.push(chunk));
    child.stderr.on('data', (chunk) => stderrChunks.push(chunk));
    child.stdin.on('error', () => { /* guard EPIPE on early child exit */ });
    child.on('error', (err) => finish(err));
    child.on('close', (code) => {
      if (code !== 0) {
        const stderr = Buffer.concat(stderrChunks).toString('utf8').trim();
        finish(new Error(`proposal python helper exited with code ${code}${stderr ? `: ${stderr}` : ''}`));
        return;
      }
      try {
        const parsed = JSON.parse(Buffer.concat(stdoutChunks).toString('utf8'));
        if (!isPlainObj(parsed)) throw new RangeError('proposal python helper returned a non-object');
        finish(null, {
          ops: validateProposalDiffOps(parsed.ops),
          panel: validateProposalPanel(parsed.panel),
        });
      } catch (err) {
        finish(err);
      }
    });
    child.stdin.end(JSON.stringify({ original, candidate }), 'utf8');
  });
}

/**
 * GE-01 / GE-02 / GE-03 / GE-04 / I9: invoke `python3 -m service.proposal_bridge` with bounded
 * stdin/stdout and timeout. Maps I9 URL policy refusals (`disallowed_url:`) to an error with `status = 403`.
 * @param {{
 *   text: string,
 *   baseUrl: string,
 *   model: string,
 *   allowLan: boolean,
 *   nCandidates: number,
 *   timeoutMs: number,
 *   documentId?: string,
 *   sectionType?: string,
 *   move?: string,
 *   neighboursBefore?: string[],
 *   neighboursAfter?: string[],
 *   exemplarsPath?: string | null,
 *   exemplarLimit?: number,
 * }} params
 * @returns {Promise<{
 *   candidate: string,
 *   ops: Array<{ kind: string, original_text: string, candidate_text: string }>,
 *   panel: ReturnType<typeof validateProposalPanel>,
 *   generation_run_id: string,
 *   exemplar_ids?: string[],
 *   candidates_count: number,
 *   dropped_count: number,
 *   model: string,
 *   candidates?: Array<{
 *     index: number,
 *     text: string,
 *     ops: Array<{ kind: string, original_text: string, candidate_text: string }>,
 *     panel: ReturnType<typeof validateProposalPanel> | null,
 *     hidden: boolean,
 *     filterReason: string | null,
 *   }>,
 *   hidden_count?: number,
 *   ordering_note?: string,
 * }>}
 */
function invokePythonProposalBridge(params) {
  return new Promise((resolveOut, rejectOut) => {
    const pyBin = resolveProposalPythonBin();
    const env = { ...process.env };
    env.PYTHONPATH = env.PYTHONPATH ? `${REPO_DIR}:${env.PYTHONPATH}` : REPO_DIR;
    const child = spawn(pyBin, ['-m', 'service.proposal_bridge'], {
      cwd: REPO_DIR,
      env,
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    const stdoutChunks = [];
    const stderrChunks = [];
    let stdoutBytes = 0;
    let stderrBytes = 0;
    let settled = false;
    const finish = (err, value) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (err) rejectOut(err);
      else resolveOut(value);
    };
    const timer = setTimeout(() => {
      try { child.kill('SIGTERM'); } catch { /* already exited */ }
      finish(new Error(`proposal bridge timed out after ${params.timeoutMs} ms`));
    }, params.timeoutMs);
    timer.unref?.();
    child.stdout.on('data', (chunk) => {
      stdoutBytes += chunk.length;
      if (stdoutBytes > PROPOSAL_BRIDGE_MAX_STDOUT_BYTES) {
        try { child.kill('SIGTERM'); } catch { /* already exited */ }
        finish(new Error('proposal bridge output exceeded size limit'));
        return;
      }
      stdoutChunks.push(chunk);
    });
    child.stderr.on('data', (chunk) => {
      if (stderrBytes >= PROPOSAL_BRIDGE_MAX_STDERR_BYTES) return;
      const remaining = PROPOSAL_BRIDGE_MAX_STDERR_BYTES - stderrBytes;
      const slice = chunk.length > remaining ? chunk.subarray(0, remaining) : chunk;
      stderrChunks.push(slice);
      stderrBytes += slice.length;
    });
    child.stdin.on('error', () => { /* guard EPIPE on early child exit */ });
    child.on('error', (err) => finish(err));
    child.on('close', (code) => {
      if (code !== 0) {
        const stderr = Buffer.concat(stderrChunks).toString('utf8').trim();
        const err = new Error(`proposal bridge exited with code ${code}${stderr ? `: ${stderr}` : ''}`);
        if (stderr.startsWith('disallowed_url:')) {
          /** @type {any} */ (err).status = 403;
        }
        finish(err);
        return;
      }
      try {
        const parsed = JSON.parse(Buffer.concat(stdoutChunks).toString('utf8'));
        finish(null, validateProposalBridgeResponse(parsed));
      } catch (err) {
        finish(err);
      }
    });
    const reqPayload = {
      text: params.text,
      base_url: params.baseUrl,
      model: params.model,
      allow_lan: params.allowLan,
      n_candidates: params.nCandidates,
      timeout_s: Math.max(1, params.timeoutMs / 1000),
      document_id: params.documentId || 'demo-doc',
      section_type: params.sectionType || 'body',
      move: params.move || 'context',
      ...(params.neighboursBefore && params.neighboursBefore.length > 0
        ? { neighbours_before: params.neighboursBefore }
        : {}),
      ...(params.neighboursAfter && params.neighboursAfter.length > 0
        ? { neighbours_after: params.neighboursAfter }
        : {}),
      ...(params.exemplarsPath
        ? { exemplars_path: params.exemplarsPath, exemplar_limit: params.exemplarLimit ?? 0 }
        : {}),
      ...(params.signalsContext ? { signals_context: params.signalsContext } : {}),
      ...(params.promptFormat !== undefined ? { prompt_format: params.promptFormat } : {}),
      ...(params.preferSupportPreserved !== undefined
        ? { prefer_support_preserved: params.preferSupportPreserved }
        : {}),
      ...(params.dedupCutoff !== undefined ? { dedup_cutoff: params.dedupCutoff } : {}),
    };
    child.stdin.end(JSON.stringify(reqPayload), 'utf8');
  });
}

/**
 * D211-M4b / GE-05 / I9: spawn `python3 -m service.proposal_bridge --stream-ndjson`,
 * parse NDJSON token/result lines incrementally, and support immediate SIGTERM (+ SIGKILL fallback)
 * cancellation on client disconnect so zero orphaned child PIDs survive.
 * @param {{
 *   text: string,
 *   baseUrl: string,
 *   model: string,
 *   allowLan: boolean,
 *   nCandidates: number,
 *   timeoutMs: number,
 *   documentId?: string,
 *   sectionType?: string,
 *   move?: string,
 *   neighboursBefore?: string[],
 *   neighboursAfter?: string[],
 *   exemplarsPath?: string | null,
 *   exemplarLimit?: number,
 *   signalsContext?: Record<string, unknown> | null,
 *   promptFormat?: string,
 *   preferSupportPreserved?: boolean,
 *   dedupCutoff?: number,
 * }} params
 * @param {{ onToken: (tok: { candidate_index: number, delta: string }) => void }} hooks
 * @returns {{ promise: Promise<ReturnType<typeof validateProposalBridgeResponse>>, cancel: () => void }}
 */
function streamPythonProposalBridge(params, hooks) {
  const pyBin = resolveProposalPythonBin();
  const env = { ...process.env };
  env.PYTHONPATH = env.PYTHONPATH ? `${REPO_DIR}:${env.PYTHONPATH}` : REPO_DIR;
  const child = spawn(pyBin, ['-m', 'service.proposal_bridge', '--stream-ndjson'], {
    cwd: REPO_DIR,
    env,
    stdio: ['pipe', 'pipe', 'pipe'],
  });

  let settled = false;
  let cancelled = false;
  let exited = false;
  let stdoutBytes = 0;
  let stderrBytes = 0;
  let remainder = '';
  /** @type {Buffer[]} */
  const stderrChunks = [];
  /** @type {ReturnType<typeof validateProposalBridgeResponse> | null} */
  let finalResult = null;
  /** @type {ReturnType<typeof setTimeout> | null} */
  let killTimer = null;

  const terminateChild = () => {
    if (exited) return;
    try { child.kill('SIGTERM'); } catch { /* already exited */ }
    if (!killTimer) {
      killTimer = setTimeout(() => {
        if (!exited) {
          try { child.kill('SIGKILL'); } catch { /* already exited */ }
        }
      }, PROPOSAL_CANCEL_SIGKILL_MS);
      killTimer.unref?.();
    }
  };

  /** @type {(value: ReturnType<typeof validateProposalBridgeResponse>) => void} */
  let resolveOut;
  /** @type {(err: Error) => void} */
  let rejectOut;
  const promise = new Promise((resFn, rejFn) => {
    resolveOut = resFn;
    rejectOut = rejFn;
  });

  const finish = (err, value) => {
    if (settled) return;
    settled = true;
    clearTimeout(timer);
    if (killTimer) {
      clearTimeout(killTimer);
      killTimer = null;
    }
    if (err) rejectOut(err);
    else resolveOut(value);
  };

  const timer = setTimeout(() => {
    terminateChild();
    finish(new Error(`proposal bridge timed out after ${params.timeoutMs} ms`));
  }, params.timeoutMs);
  timer.unref?.();

  /** @param {string} rawLine */
  const processLine = (rawLine) => {
    const trimmed = rawLine.trim();
    if (!trimmed) return;
    let parsed;
    try {
      parsed = JSON.parse(trimmed);
    } catch {
      terminateChild();
      finish(new Error('proposal bridge emitted malformed NDJSON'));
      return;
    }
    if (!isPlainObj(parsed) || typeof parsed.type !== 'string') {
      terminateChild();
      finish(new Error('proposal bridge emitted invalid NDJSON frame'));
      return;
    }
    if (parsed.type === 'token') {
      const idx = Number.isInteger(parsed.candidate_index) && parsed.candidate_index >= 0
        ? parsed.candidate_index
        : 0;
      const delta = typeof parsed.delta === 'string' ? parsed.delta : '';
      if (delta.length > 0 && !cancelled && !settled) {
        hooks.onToken({ candidate_index: idx, delta });
      }
      return;
    }
    if (parsed.type === 'result') {
      try {
        finalResult = validateProposalBridgeResponse(parsed.result);
      } catch (err) {
        terminateChild();
        finish(err instanceof Error ? err : new Error(String(err)));
      }
    }
  };

  child.stdout.on('data', (chunk) => {
    if (settled || cancelled) return;
    stdoutBytes += chunk.length;
    if (stdoutBytes > PROPOSAL_BRIDGE_MAX_STDOUT_BYTES) {
      terminateChild();
      finish(new Error('proposal bridge output exceeded size limit'));
      return;
    }
    remainder += chunk.toString('utf8');
    let nlIdx = remainder.indexOf('\n');
    while (nlIdx !== -1 && !settled && !cancelled) {
      const line = remainder.slice(0, nlIdx);
      remainder = remainder.slice(nlIdx + 1);
      processLine(line);
      nlIdx = remainder.indexOf('\n');
    }
  });

  child.stderr.on('data', (chunk) => {
    if (stderrBytes >= PROPOSAL_BRIDGE_MAX_STDERR_BYTES) return;
    const remaining = PROPOSAL_BRIDGE_MAX_STDERR_BYTES - stderrBytes;
    const slice = chunk.length > remaining ? chunk.subarray(0, remaining) : chunk;
    stderrChunks.push(slice);
    stderrBytes += slice.length;
  });

  child.stdin.on('error', () => { /* guard EPIPE on early child exit */ });
  child.on('error', (err) => {
    exited = true;
    finish(err);
  });
  child.on('close', (code) => {
    exited = true;
    if (killTimer) {
      clearTimeout(killTimer);
      killTimer = null;
    }
    if (cancelled) {
      const cancelErr = new Error('proposal stream cancelled by client');
      /** @type {any} */ (cancelErr).cancelled = true;
      finish(cancelErr);
      return;
    }
    if (remainder.trim() && !settled) {
      processLine(remainder);
      remainder = '';
    }
    if (settled) return;
    if (code !== 0) {
      const stderr = Buffer.concat(stderrChunks).toString('utf8').trim();
      const err = new Error(`proposal bridge exited with code ${code}${stderr ? `: ${stderr}` : ''}`);
      if (stderr.startsWith('disallowed_url:')) {
        /** @type {any} */ (err).status = 403;
      }
      finish(err);
      return;
    }
    if (!finalResult) {
      finish(new Error('proposal bridge closed without emitting a result event'));
      return;
    }
    finish(null, finalResult);
  });

  const reqPayload = {
    text: params.text,
    base_url: params.baseUrl,
    model: params.model,
    allow_lan: params.allowLan,
    n_candidates: params.nCandidates,
    timeout_s: Math.max(1, params.timeoutMs / 1000),
    document_id: params.documentId || 'demo-doc',
    section_type: params.sectionType || 'body',
    move: params.move || 'context',
    ...(params.neighboursBefore && params.neighboursBefore.length > 0
      ? { neighbours_before: params.neighboursBefore }
      : {}),
    ...(params.neighboursAfter && params.neighboursAfter.length > 0
      ? { neighbours_after: params.neighboursAfter }
      : {}),
    ...(params.exemplarsPath
      ? { exemplars_path: params.exemplarsPath, exemplar_limit: params.exemplarLimit ?? 0 }
      : {}),
    ...(params.signalsContext ? { signals_context: params.signalsContext } : {}),
    ...(params.promptFormat !== undefined ? { prompt_format: params.promptFormat } : {}),
    ...(params.preferSupportPreserved !== undefined
      ? { prefer_support_preserved: params.preferSupportPreserved }
      : {}),
    ...(params.dedupCutoff !== undefined ? { dedup_cutoff: params.dedupCutoff } : {}),
  };
  child.stdin.end(JSON.stringify(reqPayload), 'utf8');

  return {
    promise,
    cancel: () => {
      if (cancelled) return;
      cancelled = true;
      terminateChild();
    },
  };
}

/**
 * UX-01 / I9: deterministic offline synthetic candidate generator for Stage-1 local proposals
 * when no `proposalHandler` is injected. Never makes network calls and emits zero I8 words.
 * @param {string} original
 * @returns {string}
 */
function deterministicOfflineCandidate(original) {
  /** @type {Array<[RegExp, string]>} */
  const replacements = [
    [/\bInitial\b/, 'Revised'],
    [/\bsynthetic\b/, 'updated'],
    [/\bparagraph\b/, 'passage'],
    [/\bin order to\b/i, 'to'],
    [/\bvery\s+/i, ''],
  ];
  for (const [re, rep] of replacements) {
    if (re.test(original)) {
      const next = original.replace(re, rep);
      if (next !== original) return next;
    }
  }
  const wordMatch = /[A-Za-z]{2,}/.exec(original);
  if (wordMatch) {
    const w = wordMatch[0];
    const replacement = w.toLowerCase() === 'revised' ? 'updated' : 'revised';
    return original.slice(0, wordMatch.index) + replacement + original.slice(wordMatch.index + w.length);
  }
  return `${original} (revised)`;
}

async function handle(req, res, ctx) {
  const url = new URL(req.url ?? '/', 'http://127.0.0.1');
  const pathname = url.pathname;

  if (pathname === '/' || pathname === '/index.html') {
    const html = await readFile(join(EDITOR_DIR, 'demo', 'index.html'), 'utf8');
    const map = JSON.stringify(ctx.importMap).replace(/</g, '\\u003c');
    const page = ctx.report || ctx.dir !== DEFAULT_DIR ? html.replace(SYNTHETIC_LEGEND, REPORT_LEGEND) : html;
    return send(res, 200, MIME['.html'], page.replace('<!--IMPORTMAP-->', `<script type="importmap">${map}</script>`));
  }
  if (pathname === '/favicon.ico') return send(res, 204, MIME['.ico'], '');
  if (pathname === EMPTY_URL) return send(res, 200, MIME['.js'], 'export {};\n');

  if (pathname === '/api/edit-log') {
    if (req.method !== 'GET' && req.method !== 'POST') {
      return sendError(res, 405, 'method not allowed');
    }
    if (!ctx.editLogFile) {
      return send(res, 503, MIME['.json'], JSON.stringify({ enabled: false, error: 'edit log not configured' }));
    }
    if (req.method === 'GET') {
      try {
        const entries = await readEditLogStore(ctx.editLogFile);
        return send(res, 200, MIME['.json'], JSON.stringify({
          schema_version: EDIT_LOG_SCHEMA_VERSION,
          count: entries.length,
          entries,
        }));
      } catch {
        return sendError(res, 500, 'edit log store is invalid or unreadable');
      }
    }
    // POST /api/edit-log (append-only I7)
    const rawBody = await readBody(req);
    let parsed;
    try {
      parsed = JSON.parse(rawBody);
    } catch {
      return sendError(res, 400, 'body must be valid JSON');
    }
    let entry;
    try {
      entry = validateEditLogEntry(parsed);
    } catch (err) {
      return sendError(res, 400, err instanceof Error ? err.message : 'invalid EL-01 entry');
    }
    try {
      let result = { id: 0, count: 0 };
      await ctx.serializeEditLogWrite(async () => {
        result = await appendEditLogStore(ctx.editLogFile, entry);
      });
      return send(res, 201, MIME['.json'], JSON.stringify(result));
    } catch {
      return sendError(res, 500, 'failed to persist edit log entry');
    }
  }

  if (pathname === '/api/recent-files') {
    if (req.method !== 'GET') return sendError(res, 405, 'method not allowed');
    if (!ctx.recentFilesFile) {
      return send(res, 503, MIME['.json'], JSON.stringify({ enabled: false, error: 'recent files store not configured' }));
    }
    try {
      const store = await readRecentFilesStore(ctx.recentFilesFile);
      return send(res, 200, MIME['.json'], JSON.stringify(store));
    } catch {
      return sendError(res, 500, 'recent files store is invalid or unreadable');
    }
  }

  if (pathname === '/api/external-change') {
    if (req.method !== 'GET') return sendError(res, 405, 'method not allowed');
    const nameParam = url.searchParams.get('name');
    const shaParam = url.searchParams.get('sha256');
    if (typeof nameParam !== 'string' || !nameParam.trim()) {
      return sendError(res, 400, 'missing or invalid name query parameter');
    }
    if (typeof shaParam !== 'string' || !SHA256_64_RE.test(shaParam)) {
      return sendError(res, 400, 'invalid sha256 query parameter: must be 64 hex characters');
    }
    const expected_sha256 = shaParam.toLowerCase();
    /** @type {string} */
    let targetFile;
    if (ctx.report) {
      if (nameParam !== ctx.report.name) {
        return sendError(res, 400, `invalid report name: ${nameParam}`);
      }
      targetFile = ctx.report.file;
    } else {
      try {
        checkSampleName(nameParam);
      } catch (err) {
        return sendError(res, 400, err instanceof Error ? err.message : 'invalid sample name');
      }
      targetFile = join(ctx.dir, nameParam);
    }
    try {
      const disk = await inspectDiskFile(targetFile);
      if (!disk.exists) {
        return send(res, 200, MIME['.json'], JSON.stringify({
          name: nameParam,
          status: 'missing',
          expected_sha256,
          current_sha256: null,
          mtime_ns: null,
        }));
      }
      const status = disk.sha256 === expected_sha256 ? 'unchanged' : 'changed';
      return send(res, 200, MIME['.json'], JSON.stringify({
        name: nameParam,
        status,
        expected_sha256,
        current_sha256: disk.sha256,
        mtime_ns: disk.mtime_ns,
      }));
    } catch (err) {
      return sendError(res, /** @type {any} */ (err).status ?? 500, 'failed to inspect file');
    }
  }

  if (pathname === '/api/suppressions') {
    if (!ctx.suppressionStorePath) {
      return sendError(res, 404, 'suppression store not configured');
    }
    if (req.method !== 'GET' && req.method !== 'POST' && req.method !== 'DELETE') {
      return sendError(res, 405, 'method not allowed');
    }
    if (req.method === 'GET') {
      let docKey;
      try {
        docKey = validateGenreDocKey(url.searchParams.get('doc'));
      } catch (err) {
        return sendError(res, 400, err instanceof Error ? err.message : 'invalid doc parameter');
      }
      try {
        const pairs = await readSuppressionStore(ctx.suppressionStorePath, docKey);
        return send(res, 200, MIME['.json'], JSON.stringify({ document: docKey, pairs }));
      } catch (err) {
        return sendError(res, 500, err instanceof Error ? err.message : 'failed to read suppression store');
      }
    }
    // POST /api/suppressions (mark) and DELETE /api/suppressions (unmark)
    const rawBody = await readBody(req);
    let parsed;
    try {
      parsed = JSON.parse(rawBody);
    } catch {
      return sendError(res, 400, 'body must be valid JSON');
    }
    if (!isPlainObj(parsed)) {
      return sendError(res, 400, 'body must be a JSON object');
    }
    let docKey;
    try {
      docKey = validateGenreDocKey(parsed.document);
    } catch (err) {
      return sendError(res, 400, err instanceof Error ? err.message : 'invalid document field');
    }
    const { first, second } = parsed;
    if (typeof first !== 'string' || !first.trim()) {
      return sendError(res, 400, 'first must be a non-empty string');
    }
    if (typeof second !== 'string' || !second.trim()) {
      return sendError(res, 400, 'second must be a non-empty string');
    }
    if (first === second) {
      return sendError(res, 400, 'first and second must differ');
    }
    if (req.method === 'DELETE') {
      try {
        await ctx.serializeSuppressionWrite(async () => {
          await appendSuppressionStore(ctx.suppressionStorePath, {
            document: docKey,
            first,
            second,
            action: 'unmark',
          });
        });
        return send(
          res,
          200,
          MIME['.json'],
          JSON.stringify({ ok: true, document: docKey, first, second, action: 'unmark' }),
        );
      } catch (err) {
        return sendError(res, 500, err instanceof Error ? err.message : 'failed to unmark suppression');
      }
    }
    try {
      let count = 0;
      await ctx.serializeSuppressionWrite(async () => {
        count = await appendSuppressionStore(ctx.suppressionStorePath, { document: docKey, first, second });
      });
      return send(res, 201, MIME['.json'], JSON.stringify({ ok: true, document: docKey, first, second, count }));
    } catch (err) {
      return sendError(res, 500, err instanceof Error ? err.message : 'failed to persist suppression');
    }
  }

  if (pathname === '/api/genres') {
    if (req.method !== 'GET') return sendError(res, 405, 'method not allowed');
    if (!ctx.genresDir) {
      return send(res, 503, MIME['.json'], JSON.stringify({ enabled: false, error: 'genre catalog not configured' }));
    }
    try {
      const catalog = await loadGenreCatalogFromDir(ctx.genresDir);
      return send(res, 200, MIME['.json'], JSON.stringify({ enabled: true, catalog }));
    } catch {
      return sendError(res, 500, 'failed to load genre catalog');
    }
  }

  if (pathname === '/api/genre-selection') {
    if (req.method !== 'GET' && req.method !== 'PUT' && req.method !== 'DELETE') {
      return sendError(res, 405, 'method not allowed');
    }
    if (!ctx.genresDir || !ctx.genreStoreFile) {
      return send(res, 503, MIME['.json'], JSON.stringify({ enabled: false, error: 'genre selection store not configured' }));
    }
    let docKey;
    try {
      docKey = validateGenreDocKey(url.searchParams.get('doc'));
    } catch (err) {
      return sendError(res, 400, err instanceof Error ? err.message : 'invalid doc parameter');
    }
    let catalog;
    try {
      catalog = await loadGenreCatalogFromDir(ctx.genresDir);
    } catch {
      return sendError(res, 500, 'failed to load genre catalog');
    }

    if (req.method === 'GET') {
      let selections;
      try {
        selections = await readGenreStore(ctx.genreStoreFile);
      } catch {
        return sendError(res, 500, 'stored genre selection file is invalid or unreadable');
      }
      const selection = Object.prototype.hasOwnProperty.call(selections, docKey) ? selections[docKey] : null;
      const resolved = resolveDocumentGenre(docKey, selection, catalog.entries);
      return send(res, 200, MIME['.json'], JSON.stringify({
        enabled: true,
        doc_key: docKey,
        catalog,
        selection,
        resolved,
      }));
    }

    if (req.method === 'PUT') {
      const rawBody = await readBody(req);
      let parsed;
      try {
        parsed = JSON.parse(rawBody);
      } catch {
        return sendError(res, 400, 'body must be valid JSON');
      }
      if (!isPlainObj(parsed)) {
        return sendError(res, 400, 'body must be a JSON object');
      }
      try {
        assertNoGenreAggregateKeys(parsed, 'body', new WeakSet());
      } catch (err) {
        return sendError(res, 400, err instanceof Error ? err.message : 'forbidden aggregate key');
      }
      const genreId = parsed.genre_id;
      if (typeof genreId !== 'string' || !genreId.trim()) {
        return sendError(res, 400, 'genre_id must be a non-empty string');
      }
      const entry = catalog.entries.find((e) => e.genre_id === genreId);
      if (!entry) {
        return sendError(res, 400, `unknown genre_id: ${genreId}`);
      }
      const selection = validateDocumentGenreSelection({
        doc_key: docKey,
        genre_id: entry.genre_id,
        version: entry.version,
        content_hash: entry.content_hash,
        selected_at: new Date().toISOString().replace(/\.\d{3}Z$/, 'Z'),
      });
      try {
        await ctx.serializeGenreStoreWrite(async () => {
          const selections = await readGenreStore(ctx.genreStoreFile);
          selections[docKey] = selection;
          await writeGenreStore(ctx.genreStoreFile, selections);
        });
      } catch {
        return sendError(res, 500, 'failed to persist genre selection store');
      }
      const resolved = resolveDocumentGenre(docKey, selection, catalog.entries);
      return send(res, 200, MIME['.json'], JSON.stringify({
        enabled: true,
        doc_key: docKey,
        catalog,
        selection,
        resolved,
      }));
    }

    // DELETE /api/genre-selection
    try {
      await ctx.serializeGenreStoreWrite(async () => {
        const selections = await readGenreStore(ctx.genreStoreFile);
        if (Object.prototype.hasOwnProperty.call(selections, docKey)) {
          delete selections[docKey];
          await writeGenreStore(ctx.genreStoreFile, selections);
        }
      });
    } catch {
      return sendError(res, 500, 'failed to update genre selection store');
    }
    const resolved = resolveDocumentGenre(docKey, null, catalog.entries);
    return send(res, 200, MIME['.json'], JSON.stringify({
      enabled: true,
      doc_key: docKey,
      catalog,
      selection: null,
      resolved,
    }));
  }

  if (pathname === '/api/settings') {
    if (req.method !== 'GET' && req.method !== 'PUT') return sendError(res, 405, 'method not allowed');
    if (!ctx.settingsFile) {
      return send(res, 503, MIME['.json'], JSON.stringify({ enabled: false, error: 'settings endpoint not configured' }));
    }
    const signalGates = plainSignalGates();
    const passedGates = await readPassedGates(ctx.resultsDir);
    if (req.method === 'GET') {
      let fileInfo = null;
      try {
        fileInfo = await lstat(ctx.settingsFile);
      } catch (err) {
        if (/** @type {any} */ (err).code !== 'ENOENT') {
          return sendError(res, 500, 'failed to inspect settings file');
        }
      }
      if (fileInfo === null) {
        return send(res, 200, MIME['.json'], JSON.stringify({
          enabled: true,
          settings: defaultStage1Settings(),
          signal_gates: signalGates,
          passed_gates: passedGates,
        }));
      }
      if (fileInfo.isSymbolicLink() || !fileInfo.isFile()) {
        return sendError(res, 500, 'refusing to read settings from symbolic link or non-regular file');
      }
      try {
        const rawText = await readFile(ctx.settingsFile, 'utf8');
        const parsed = JSON.parse(rawText);
        const validated = validateServerSettings(parsed, signalGates, passedGates);
        return send(res, 200, MIME['.json'], JSON.stringify({
          enabled: true,
          settings: validated,
          signal_gates: signalGates,
          passed_gates: passedGates,
        }));
      } catch {
        return sendError(res, 500, 'stored settings file is invalid or unreadable');
      }
    }
    // PUT /api/settings
    const rawBody = await readBody(req);
    let parsed;
    try {
      parsed = JSON.parse(rawBody);
    } catch {
      return sendError(res, 400, 'body must be valid JSON');
    }
    let validated;
    try {
      validated = validateServerSettings(parsed, signalGates, passedGates);
    } catch (err) {
      return sendError(res, 400, err instanceof Error ? err.message : String(err));
    }
    try {
      const existing = await lstat(ctx.settingsFile);
      if (existing.isSymbolicLink() || !existing.isFile()) {
        return sendError(res, 400, 'refusing to write settings through a symbolic link or non-regular file');
      }
    } catch (err) {
      if (/** @type {any} */ (err).code !== 'ENOENT') {
        return sendError(res, 500, 'failed to inspect settings target');
      }
    }
    await ctx.serializeSettingsWrite(async () => {
      await mkdir(dirname(ctx.settingsFile), { recursive: true });
      await atomicWrite(ctx.settingsFile, JSON.stringify(validated, null, 2) + '\n');
      await chmod(ctx.settingsFile, 0o600).catch(() => {});
    });
    return send(res, 200, MIME['.json'], JSON.stringify({
      enabled: true,
      settings: validated,
      signal_gates: signalGates,
      passed_gates: passedGates,
    }));
  }

  if (pathname === '/api/proposals/status') {
    if (req.method !== 'GET') return sendError(res, 405, 'method not allowed');
    const enabled = Boolean(ctx.enableProposals);
    const mode = enabled ? (ctx.proposalLlmUrl ? 'local-llm' : 'offline-stub') : 'disabled';
    return send(res, 200, MIME['.json'], JSON.stringify({ enabled, mode, streaming: enabled }));
  }
  if (pathname === '/api/proposals/stream') {
    if (req.method !== 'POST') return sendError(res, 405, 'method not allowed');
    if (!ctx.enableProposals) {
      return send(
        res,
        403,
        MIME['.json'],
        JSON.stringify({ enabled: false, error: 'proposals are disabled (gated behind G-02; pass --enable-proposals)' }),
      );
    }
    const rawBody = await readBody(req);
    let parsedBody;
    try {
      parsedBody = JSON.parse(rawBody);
    } catch {
      return sendError(res, 400, 'body must be valid JSON');
    }
    let validatedReq;
    try {
      validatedReq = validateProposalRequestBody(parsedBody, {
        defaultPromptFormat: 'structured_text',
        defaultPreferSupportPreserved: true,
      });
    } catch (err) {
      return sendError(res, 400, err instanceof Error ? err.message : String(err));
    }
    if (!ctx.proposalHandler && ctx.proposalLlmUrl && !ctx.proposalLlmModel) {
      return sendError(res, 500, 'proposal LLM model is required when --proposal-llm-url is set');
    }

    res.writeHead(200, {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-cache',
      'X-Accel-Buffering': 'no',
    });

    let clientClosed = false;
    /** @type {(() => void) | null} */
    let cancelBridge = null;
    const abortController = new AbortController();
    const onClientDisconnect = () => {
      if (clientClosed || res.writableEnded) return;
      clientClosed = true;
      abortController.abort();
      try { cancelBridge?.(); } catch { /* already exited */ }
    };
    res.on('close', onClientDisconnect);
    req.on('aborted', onClientDisconnect);

    /** @param {string} eventName @param {unknown} payload */
    const writeSse = (eventName, payload) => {
      if (clientClosed || res.writableEnded) return;
      res.write(`event: ${eventName}\ndata: ${JSON.stringify(payload)}\n\n`);
    };

    const {
      from,
      to,
      text,
      sample,
      documentId,
      sectionType,
      move,
      neighboursBefore,
      neighboursAfter,
      signalsContext,
      promptFormat,
      preferSupportPreserved,
      dedupCutoff,
    } = validatedReq;

    try {
      /** @type {string} */
      let candidate;
      /** @type {Array<{ kind: string, original_text: string, candidate_text: string }> | null} */
      let ops = null;
      /** @type {ReturnType<typeof validateProposalPanel> | null} */
      let panel = null;
      /** @type {ReturnType<typeof validateProposalCandidates> | null} */
      let candidates = null;
      /** @type {number | null} */
      let hiddenCount = null;
      /** @type {string | null} */
      let orderingNote = null;
      /** @type {string | null} */
      let generationRunId = null;
      /** @type {string[] | null} */
      let exemplarIds = null;
      /** @type {number | null} */
      let candidatesCount = null;
      /** @type {number | null} */
      let droppedCount = null;
      /** @type {string | null} */
      let proposalModel = null;

      if (ctx.proposalHandler) {
        const result = await ctx.proposalHandler({
          from,
          to,
          text,
          sample,
          signals_context: signalsContext,
          prompt_format: promptFormat,
          prefer_support_preserved: preferSupportPreserved,
          dedup_cutoff: dedupCutoff,
          signal: abortController.signal,
        });
        if (clientClosed) return;
        if (typeof result === 'string') {
          candidate = result;
        } else if (isPlainObj(result) && typeof result.candidate === 'string') {
          candidate = result.candidate;
          if (result.ops !== undefined) ops = validateProposalDiffOps(result.ops);
          if (result.panel !== undefined) panel = validateProposalPanel(result.panel);
          if (result.candidates !== undefined) candidates = validateProposalCandidates(result.candidates);
          if (result.hidden_count !== undefined) hiddenCount = validateProposalHiddenCount(result.hidden_count);
          if (result.ordering_note !== undefined) orderingNote = validateProposalOrderingNote(result.ordering_note);
          if (result.exemplar_ids !== undefined) exemplarIds = validateProposalExemplarIds(result.exemplar_ids);
          if (typeof result.generation_run_id === 'string' && result.generation_run_id.trim()) {
            generationRunId = result.generation_run_id.trim();
          }
        } else {
          throw new Error('proposal handler returned an invalid payload');
        }
        const chunkSize = Math.max(8, Math.ceil(candidate.length / 3));
        for (let i = 0; i < candidate.length; i += chunkSize) {
          writeSse('token', { candidate_index: 0, delta: candidate.slice(i, i + chunkSize) });
        }
      } else if (ctx.proposalLlmUrl) {
        const bridgeParams = {
          text,
          baseUrl: ctx.proposalLlmUrl,
          model: /** @type {string} */ (ctx.proposalLlmModel),
          allowLan: Boolean(ctx.proposalAllowLan),
          nCandidates: ctx.proposalCandidates ?? DEFAULT_PROPOSAL_CANDIDATES,
          timeoutMs: ctx.proposalTimeoutMs ?? DEFAULT_PROPOSAL_TIMEOUT_MS,
          documentId,
          sectionType,
          move,
          neighboursBefore,
          neighboursAfter,
          exemplarsPath: ctx.proposalExemplarsPath ?? null,
          exemplarLimit: ctx.proposalExemplarLimit ?? 0,
          signalsContext,
          promptFormat,
          preferSupportPreserved,
          dedupCutoff,
        };
        let emittedTokens = 0;
        const streamHandle = streamPythonProposalBridge(
          bridgeParams,
          {
            onToken: (tok) => {
              emittedTokens += 1;
              writeSse('token', tok);
            },
          },
        );
        cancelBridge = streamHandle.cancel;
        let bridged;
        try {
          bridged = await streamHandle.promise;
        } catch (streamErr) {
          const msg = streamErr instanceof Error ? streamErr.message : String(streamErr);
          const canFallback = !clientClosed
            && !(/** @type {any} */ (streamErr)?.cancelled)
            && /** @type {any} */ (streamErr)?.status !== 403
            && emittedTokens === 0
            && /LLM stream ended without \[DONE\]|empty LLM proposal candidate/i.test(msg);
          if (!canFallback) throw streamErr;
          bridged = await invokePythonProposalBridge(bridgeParams);
          if (clientClosed) return;
          const chunkSize = Math.max(8, Math.ceil(bridged.candidate.length / 3));
          for (let i = 0; i < bridged.candidate.length; i += chunkSize) {
            writeSse('token', { candidate_index: 0, delta: bridged.candidate.slice(i, i + chunkSize) });
          }
        }
        if (clientClosed) return;
        candidate = bridged.candidate;
        ops = bridged.ops;
        panel = bridged.panel;
        if (bridged.candidates !== undefined) candidates = bridged.candidates;
        if (bridged.hidden_count !== undefined) hiddenCount = bridged.hidden_count;
        if (bridged.ordering_note !== undefined) orderingNote = bridged.ordering_note;
        if (bridged.exemplar_ids !== undefined) exemplarIds = bridged.exemplar_ids;
        generationRunId = bridged.generation_run_id;
        candidatesCount = bridged.candidates_count;
        droppedCount = bridged.dropped_count;
        proposalModel = bridged.model;
      } else {
        candidate = deterministicOfflineCandidate(text);
        const chunkSize = Math.max(8, Math.ceil(candidate.length / 3));
        for (let i = 0; i < candidate.length; i += chunkSize) {
          writeSse('token', { candidate_index: 0, delta: candidate.slice(i, i + chunkSize) });
        }
      }

      if (clientClosed) return;
      if (ops === null || panel === null) {
        const computed = await computePythonProposalAnalysis(text, candidate);
        if (clientClosed) return;
        if (ops === null) ops = computed.ops;
        if (panel === null) panel = computed.panel;
      }

      const responsePayload = {
        from,
        to,
        original: text,
        candidate,
        ops,
        panel,
        ...(candidates !== null ? { candidates } : {}),
        ...(hiddenCount !== null ? { hidden_count: hiddenCount } : {}),
        ...(orderingNote !== null ? { ordering_note: orderingNote } : {}),
        ...(generationRunId ? { generation_run_id: generationRunId } : {}),
        ...(exemplarIds !== null ? { exemplar_ids: exemplarIds } : {}),
        ...(candidatesCount !== null ? { candidates_count: candidatesCount } : {}),
        ...(droppedCount !== null ? { dropped_count: droppedCount } : {}),
        ...(proposalModel ? { model: proposalModel } : {}),
      };
      assertNoGenreAggregateKeys(responsePayload, 'proposal_response', new WeakSet());
      writeSse('result', responsePayload);
    } catch (err) {
      if (!clientClosed && !(/** @type {any} */ (err)?.cancelled)) {
        writeSse('error', { error: sanitizeProposalStreamError(err) });
      }
    } finally {
      res.off('close', onClientDisconnect);
      req.off('aborted', onClientDisconnect);
      if (!res.writableEnded) res.end();
    }
    return;
  }
  if (pathname === '/api/proposals') {
    if (req.method !== 'POST') return sendError(res, 405, 'method not allowed');
    if (!ctx.enableProposals) {
      return send(
        res,
        403,
        MIME['.json'],
        JSON.stringify({ enabled: false, error: 'proposals are disabled (gated behind G-02; pass --enable-proposals)' }),
      );
    }
    const rawBody = await readBody(req);
    let parsedBody;
    try {
      parsedBody = JSON.parse(rawBody);
    } catch {
      return sendError(res, 400, 'body must be valid JSON');
    }
    let validatedReq;
    try {
      validatedReq = validateProposalRequestBody(parsedBody);
    } catch (err) {
      return sendError(res, 400, err instanceof Error ? err.message : String(err));
    }
    const {
      from,
      to,
      text,
      sample,
      documentId,
      sectionType,
      move,
      neighboursBefore,
      neighboursAfter,
      signalsContext,
      promptFormat,
      preferSupportPreserved,
      dedupCutoff,
    } = validatedReq;
    /** @type {string} */
    let candidate;
    /** @type {Array<{ kind: string, original_text: string, candidate_text: string }> | null} */
    let ops = null;
    /** @type {ReturnType<typeof validateProposalPanel> | null} */
    let panel = null;
    /** @type {ReturnType<typeof validateProposalCandidates> | null} */
    let candidates = null;
    /** @type {number | null} */
    let hiddenCount = null;
    /** @type {string | null} */
    let orderingNote = null;
    /** @type {string | null} */
    let generationRunId = null;
    /** @type {string[] | null} */
    let exemplarIds = null;
    /** @type {number | null} */
    let candidatesCount = null;
    /** @type {number | null} */
    let droppedCount = null;
    /** @type {string | null} */
    let proposalModel = null;
    try {
      if (ctx.proposalHandler) {
        const result = await ctx.proposalHandler({
          from,
          to,
          text,
          sample,
          ...(signalsContext !== null ? { signals_context: signalsContext } : {}),
          ...(promptFormat !== undefined ? { prompt_format: promptFormat } : {}),
          ...(preferSupportPreserved !== undefined ? { prefer_support_preserved: preferSupportPreserved } : {}),
          ...(dedupCutoff !== undefined ? { dedup_cutoff: dedupCutoff } : {}),
        });
        if (typeof result === 'string') {
          candidate = result;
        } else if (isPlainObj(result) && typeof result.candidate === 'string') {
          candidate = result.candidate;
          if (result.ops !== undefined) ops = validateProposalDiffOps(result.ops);
          if (result.panel !== undefined) panel = validateProposalPanel(result.panel);
          if (result.candidates !== undefined) candidates = validateProposalCandidates(result.candidates);
          if (result.hidden_count !== undefined) hiddenCount = validateProposalHiddenCount(result.hidden_count);
          if (result.ordering_note !== undefined) orderingNote = validateProposalOrderingNote(result.ordering_note);
          if (result.exemplar_ids !== undefined) exemplarIds = validateProposalExemplarIds(result.exemplar_ids);
          if (typeof result.generation_run_id === 'string' && result.generation_run_id.trim()) {
            generationRunId = result.generation_run_id.trim();
          }
        } else {
          return sendError(res, 500, 'proposal handler returned an invalid payload');
        }
      } else if (ctx.proposalLlmUrl) {
        if (!ctx.proposalLlmModel) {
          return sendError(res, 500, 'proposal LLM model is required when --proposal-llm-url is set');
        }
        const bridged = await invokePythonProposalBridge({
          text,
          baseUrl: ctx.proposalLlmUrl,
          model: ctx.proposalLlmModel,
          allowLan: Boolean(ctx.proposalAllowLan),
          nCandidates: ctx.proposalCandidates ?? DEFAULT_PROPOSAL_CANDIDATES,
          timeoutMs: ctx.proposalTimeoutMs ?? DEFAULT_PROPOSAL_TIMEOUT_MS,
          documentId,
          sectionType,
          move,
          neighboursBefore,
          neighboursAfter,
          exemplarsPath: ctx.proposalExemplarsPath ?? null,
          exemplarLimit: ctx.proposalExemplarLimit ?? 0,
          signalsContext,
          promptFormat,
          preferSupportPreserved,
          dedupCutoff,
        });
        candidate = bridged.candidate;
        ops = bridged.ops;
        panel = bridged.panel;
        if (bridged.candidates !== undefined) candidates = bridged.candidates;
        if (bridged.hidden_count !== undefined) hiddenCount = bridged.hidden_count;
        if (bridged.ordering_note !== undefined) orderingNote = bridged.ordering_note;
        if (bridged.exemplar_ids !== undefined) exemplarIds = bridged.exemplar_ids;
        generationRunId = bridged.generation_run_id;
        candidatesCount = bridged.candidates_count;
        droppedCount = bridged.dropped_count;
        proposalModel = bridged.model;
      } else {
        candidate = deterministicOfflineCandidate(text);
      }
      if (ops === null || panel === null) {
        const computed = await computePythonProposalAnalysis(text, candidate);
        if (ops === null) ops = computed.ops;
        if (panel === null) panel = computed.panel;
      }
    } catch (err) {
      const status = typeof (/** @type {any} */ (err)?.status) === 'number' ? /** @type {any} */ (err).status : 500;
      return sendError(res, status, `proposal generation failed: ${err instanceof Error ? err.message : String(err)}`);
    }
    const responsePayload = {
      from,
      to,
      original: text,
      candidate,
      ops,
      panel,
      ...(candidates !== null ? { candidates } : {}),
      ...(hiddenCount !== null ? { hidden_count: hiddenCount } : {}),
      ...(orderingNote !== null ? { ordering_note: orderingNote } : {}),
      ...(generationRunId ? { generation_run_id: generationRunId } : {}),
      ...(exemplarIds !== null ? { exemplar_ids: exemplarIds } : {}),
      ...(candidatesCount !== null ? { candidates_count: candidatesCount } : {}),
      ...(droppedCount !== null ? { dropped_count: droppedCount } : {}),
      ...(proposalModel ? { model: proposalModel } : {}),
    };
    try {
      assertNoGenreAggregateKeys(responsePayload, 'proposal_response', new WeakSet());
    } catch (err) {
      return sendError(res, 500, err instanceof Error ? err.message : String(err));
    }
    return send(res, 200, MIME['.json'], JSON.stringify(responsePayload));
  }

  if (pathname === '/api/analysis/status') {
    if (req.method !== 'GET') return sendError(res, 405, 'method not allowed');
    /** @type {Record<string, unknown>} */
    const statusPayload = { enabled: Boolean(ctx.analysisUrl), url: ctx.analysisUrl };
    if (ctx.activeFlags !== null) statusPayload.active_flags = ctx.activeFlags;
    if (ctx.sourcesAttached === true) statusPayload.sources_attached = true;
    return send(res, 200, MIME['.json'], JSON.stringify(statusPayload));
  }
  if (pathname === '/api/analysis/export-context') {
    if (req.method !== 'POST') return sendError(res, 405, 'method not allowed');
    if (!ctx.analysisUrl) {
      return sendError(res, 503, 'live analysis service is not configured (--analysis-url)');
    }
    const rawBody = await readBody(req);
    let parsedBody;
    try {
      parsedBody = JSON.parse(rawBody);
    } catch {
      return sendError(res, 400, 'body must be valid JSON');
    }
    if (
      !isPlainObj(parsedBody)
      || !Array.isArray(parsedBody.signals)
      || !parsedBody.signals.every((x) => isPlainObj(x))
    ) {
      return sendError(res, 400, 'body must be a JSON object with a signals array of objects');
    }
    try {
      const upstream = await proxyAnalysisExportContext(
        ctx.analysisUrl,
        JSON.stringify({ signals: parsedBody.signals }),
        ctx.analysisTimeoutMs,
      );
      if (upstream.status === 200 || upstream.status === 400 || upstream.status === 413) {
        return send(res, upstream.status, MIME['.json'], upstream.body);
      }
      return sendError(res, 502, `analysis export-context service returned HTTP ${upstream.status}`);
    } catch (err) {
      return sendError(res, 502, `analysis export-context service unreachable: ${err instanceof Error ? err.message : String(err)}`);
    }
  }
  if (pathname === '/api/analysis/debug') {
    if (req.method !== 'GET') return sendError(res, 405, 'method not allowed');
    if (!ctx.analysisUrl) {
      return sendError(res, 503, 'live analysis service is not configured (--analysis-url)');
    }
    try {
      const upstream = await proxyAnalysisDebug(ctx.analysisUrl, ctx.analysisTimeoutMs);
      if (upstream.status === 200) {
        return send(res, 200, MIME['.json'], upstream.body);
      }
      return sendError(res, 502, `analysis debug service returned HTTP ${upstream.status}`);
    } catch (err) {
      return sendError(res, 502, `analysis debug service unreachable: ${err instanceof Error ? err.message : String(err)}`);
    }
  }
  if (pathname === '/api/analysis/batch') {
    if (req.method !== 'POST') return sendError(res, 405, 'method not allowed');
    if (!ctx.analysisUrl) {
      return sendError(res, 503, 'live analysis service is not configured (--analysis-url)');
    }
    const rawBody = await readBody(req);
    let parsedBody;
    try {
      parsedBody = JSON.parse(rawBody);
    } catch {
      return sendError(res, 400, 'body must be valid JSON');
    }
    /** @type {unknown} */
    let rawItems;
    /** @type {string[]} */
    const dedupedDeleted = [];
    if (Array.isArray(parsedBody)) {
      rawItems = parsedBody;
    } else if (isPlainObj(parsedBody)) {
      rawItems = parsedBody.items;
      if (parsedBody.deleted_sections !== undefined) {
        if (!Array.isArray(parsedBody.deleted_sections)) {
          return sendError(res, 400, 'deleted_sections must be an array of non-empty strings');
        }
        /** @type {Set<string>} */
        const seenDeleted = new Set();
        for (const secId of parsedBody.deleted_sections) {
          if (typeof secId !== 'string' || !secId.trim()) {
            return sendError(res, 400, 'deleted_sections entries must be non-empty strings');
          }
          if (!seenDeleted.has(secId)) {
            seenDeleted.add(secId);
            dedupedDeleted.push(secId);
          }
        }
      }
    } else {
      return sendError(res, 400, 'body must be a JSON array of objects or an object with items');
    }
    if (!Array.isArray(rawItems) || !rawItems.every((x) => isPlainObj(x))) {
      return sendError(res, 400, 'items must be a JSON array of objects');
    }
    if (rawItems.length === 0 && dedupedDeleted.length === 0) {
      return sendError(res, 400, 'body must include non-empty items or non-empty deleted_sections');
    }
    const upstreamItems = rawItems.map((item) => {
      const mapped = { ...item };
      if (mapped.id === undefined && typeof mapped.node_id === 'string') mapped.id = mapped.node_id;
      if (mapped.hash === undefined && typeof mapped.content_hash === 'string') mapped.hash = mapped.content_hash;
      return mapped;
    });
    /** @type {{ items: Record<string, any>[], deleted_sections?: string[] }} */
    const upstreamPayload = dedupedDeleted.length > 0
      ? { items: upstreamItems, deleted_sections: dedupedDeleted }
      : { items: upstreamItems };
    try {
      const upstream = await proxyAnalysisBatch(
        ctx.analysisUrl,
        JSON.stringify(upstreamPayload),
        ctx.analysisTimeoutMs,
      );
      if (upstream.status === 200 || upstream.status === 400 || upstream.status === 413) {
        return send(res, upstream.status, MIME['.json'], upstream.body);
      }
      return sendError(res, 502, `analysis service returned HTTP ${upstream.status}`);
    } catch (err) {
      return sendError(res, 502, `analysis service unreachable: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  if (ctx.report && pathname === '/api/samples') {
    return send(res, 200, MIME['.json'], JSON.stringify({ mode: 'report', samples: [ctx.report.name] }));
  }
  if (ctx.report && pathname.startsWith('/api/sample/')) {
    const name = decodeURIComponent(pathname.slice('/api/sample/'.length));
    checkReportName(ctx.report, name);
    if (req.method === 'GET') {
      const bytes = await readFile(ctx.report.file);
      const st = await stat(ctx.report.file, { bigint: true });
      const digest = sha256Hex(bytes);
      const mtime_ns = Number(st.mtimeNs);
      await recordRecentFile(ctx, ctx.report.file, digest);
      const docDir = dirname(resolve(ctx.report.file));
      /** @type {Record<string, string>} */
      const headers = {
        etag: `"${digest}"`,
        'x-content-sha256': digest,
        'x-mtime-ns': String(mtime_ns),
      };
      if (docDir.startsWith('/')) headers['X-Doc-Dir'] = encodeURIComponent(docDir);
      return send(res, 200, MIME['.md'], bytes, headers);
    }
    if (req.method === 'PUT') {
      const text = await readBody(req);
      const conflict = await checkPutConflict(req, url, ctx.report.file, ctx);
      if (conflict) return send(res, conflict.status, MIME['.json'], JSON.stringify(conflict.body));
      const refused = await saveRefusal(ctx.report.file, text);
      if (refused) return sendError(res, 409, refused);
      await atomicWrite(ctx.report.file, text);
      const st = await stat(ctx.report.file, { bigint: true });
      const digest = sha256Hex(text);
      const mtime_ns = Number(st.mtimeNs);
      await recordRecentFile(ctx, ctx.report.file, digest);
      return sendSaved(res, name, text, {
        sha256: digest,
        mtime_ns,
        includeMetaInBody: Boolean(ctx.recentFilesFile || url.searchParams.has('expected_sha256')),
      });
    }
    return sendError(res, 405, 'method not allowed');
  }
  if (ctx.report && pathname.startsWith('/api/sidecar/')) {
    const name = decodeURIComponent(pathname.slice('/api/sidecar/'.length));
    checkReportName(ctx.report, name);
    return handleSidecar(req, res, ctx.report.file, name);
  }
  if (ctx.report && pathname.startsWith('/api/order/')) {
    // DE-19: the zone-order sidecar `<report>.order.json` beside the report (experiments/demo_order.py).
    const name = decodeURIComponent(pathname.slice('/api/order/'.length));
    checkReportName(ctx.report, name);
    const file = join(dirname(ctx.report.file), orderName(basename(ctx.report.file)));
    if (!existsSync(file)) return sendError(res, 404, `no zone order for ${name}`);
    // DE-20: served only while its report_sha256 is the report's (DE-07's rule); samples stay exempt.
    const text = await matchingPlacement(ctx.report.file, file);
    if (text === null) return sendError(res, 409, ORDER_MISMATCH);
    return send(res, 200, MIME['.json'], text);
  }
  if (ctx.report && pathname.startsWith('/api/moves/')) {
    const name = decodeURIComponent(pathname.slice('/api/moves/'.length));
    checkReportName(ctx.report, name);
    if (!ctx.report.labels) return sendError(res, 404, `no labels for ${name}`);
    return send(res, 200, MIME['.json'], await readFile(ctx.report.labels, 'utf8'));
  }
  if (ctx.report && pathname.startsWith('/api/placement/')) {
    const name = decodeURIComponent(pathname.slice('/api/placement/'.length));
    checkReportName(ctx.report, name);
    if (!ctx.report.placement) return sendError(res, 404, `no placement for ${name}`);
    const text = await matchingPlacement(ctx.report.file, ctx.report.placement);
    if (text === null) return sendError(res, 409, PLACEMENT_MISMATCH);
    return send(res, 200, MIME['.json'], text);
  }
  if (ctx.report && pathname.startsWith('/api/sections/')) {
    const name = decodeURIComponent(pathname.slice('/api/sections/'.length));
    checkReportName(ctx.report, name);
    if (!ctx.sections) return sendError(res, 404, `no sections for ${name}`);
    // CO-14 (c): a saved expert correction replaces the inferred set.
    const corrected = ctx.sections.document
      ? await readSectionCorrection(ctx.sectionCorrectionsDir, ctx.sections.document) : null;
    return send(res, 200, MIME['.json'], JSON.stringify(corrected ?? ctx.sections.sections));
  }
  if (ctx.report && pathname.startsWith('/api/section-corrections/')) {
    const name = decodeURIComponent(pathname.slice('/api/section-corrections/'.length));
    checkReportName(ctx.report, name);
    if (!ctx.sections) return sendError(res, 404, `no sections for ${name}`);
    if (!ctx.sections.document) return sendError(res, 409, `${name} is not in the sections file`);
    if (req.method !== 'PUT') return sendError(res, 405, 'method not allowed');
    let body;
    try { body = JSON.parse(await readBody(req)); } catch { return sendError(res, 400, 'body must be JSON'); }
    let sections;
    try {
      sections = checkSectionCorrection(body, splitLines(await readFile(ctx.report.file, 'utf8')).length);
    } catch (err) {
      return sendError(res, 400, /** @type {Error} */ (err).message);
    }
    const file = sectionCorrectionFile(ctx.sectionCorrectionsDir, ctx.sections.document);
    const text = JSON.stringify({ schema: 1, document: ctx.sections.document, sections }, null, 2) + '\n';
    await mkdir(dirname(file), { recursive: true });
    await atomicWrite(file, text);
    return send(res, 200, MIME['.json'], JSON.stringify({ saved: name, sections: sections.length }));
  }
  if (pathname === '/api/samples') {
    return send(res, 200, MIME['.json'], JSON.stringify({ dir: ctx.dir, samples: await listSamples(ctx.dir) }));
  }
  if (pathname === '/api/legend') {
    const own = join(ctx.dir, 'legend.json');
    const fallback = join(DEFAULT_DIR, 'legend.json');
    const file = existsSync(own) ? own : (existsSync(fallback) ? fallback : null);
    if (!file) return sendError(res, 404, 'legend.json not found');
    return send(res, 200, MIME['.json'], await readFile(file, 'utf8'));
  }
  if (pathname === '/api/genre') {
    if (req.method !== 'GET') return sendError(res, 405, 'method not allowed');
    // DE-06 / D-211 M1b: genre resolution order:
    // 1. ?genre=<id> from ctx.genresDir (400 invalid/traversal, 404 unknown)
    // 2. ?doc=<doc> assigned genre in ctx.genreStoreFile resolved from ctx.genresDir
    // 3. sample folder's own join(ctx.dir, 'genre.json')
    // 4. ctx.genresDir catalog default (prefer 'd161-academic', else first valid entry)
    // 5. ctx.genreFallback (404 if null or missing)
    const rawGenreId = url.searchParams.get('genre');
    const rawDoc = url.searchParams.get('doc');
    if (rawGenreId !== null) {
      if (!rawGenreId.trim() || /[/\\]/.test(rawGenreId) || rawGenreId.includes('..') || /[\x00-\x1f\x7f]/.test(rawGenreId)) {
        return sendError(res, 400, 'invalid genre query parameter');
      }
      if (ctx.genresDir) {
        let catalog;
        try {
          catalog = await loadGenreCatalogWithFiles(ctx.genresDir);
        } catch {
          return sendError(res, 500, 'failed to load genre catalog');
        }
        const rawText = catalog.rawById.get(rawGenreId);
        if (!rawText) return sendError(res, 404, `genre not found: ${rawGenreId}`);
        return send(res, 200, MIME['.json'], rawText);
      }
    } else if (rawDoc !== null && ctx.genresDir && ctx.genreStoreFile) {
      let docKey;
      try {
        docKey = validateGenreDocKey(rawDoc);
      } catch (err) {
        return sendError(res, 400, err instanceof Error ? err.message : 'invalid doc parameter');
      }
      try {
        const [catalog, selections] = await Promise.all([
          loadGenreCatalogWithFiles(ctx.genresDir),
          readGenreStore(ctx.genreStoreFile),
        ]);
        const assigned = Object.prototype.hasOwnProperty.call(selections, docKey) ? selections[docKey] : null;
        if (assigned && catalog.rawById.has(assigned.genre_id)) {
          return send(res, 200, MIME['.json'], /** @type {string} */ (catalog.rawById.get(assigned.genre_id)));
        }
      } catch {
        return sendError(res, 500, 'failed to resolve document genre');
      }
    }
    const own = join(ctx.dir, 'genre.json');
    if (existsSync(own)) {
      return send(res, 200, MIME['.json'], await readFile(own, 'utf8'));
    }
    if (ctx.genresDir) {
      try {
        const catalog = await loadGenreCatalogWithFiles(ctx.genresDir);
        if (catalog.entries.length > 0) {
          const preferredId = catalog.rawById.has('d161-academic')
            ? 'd161-academic'
            : catalog.entries[0].genre_id;
          return send(res, 200, MIME['.json'], /** @type {string} */ (catalog.rawById.get(preferredId)));
        }
      } catch {
        return sendError(res, 500, 'failed to load genre catalog');
      }
    }
    const fallback = ctx.genreFallback;
    if (!fallback || !existsSync(fallback)) return sendError(res, 404, 'genre.json not found');
    return send(res, 200, MIME['.json'], await readFile(fallback, 'utf8'));
  }
  if (pathname.startsWith('/api/sample/')) {
    const name = decodeURIComponent(pathname.slice('/api/sample/'.length));
    if (req.method === 'GET') {
      try {
        const file = join(ctx.dir, checkSampleName(name));
        const bytes = await readFile(file);
        const st = await stat(file, { bigint: true });
        const digest = sha256Hex(bytes);
        const mtime_ns = Number(st.mtimeNs);
        await recordRecentFile(ctx, file, digest);
        const docDir = dirname(resolve(file));
        /** @type {Record<string, string>} */
        const headers = {
          etag: `"${digest}"`,
          'x-content-sha256': digest,
          'x-mtime-ns': String(mtime_ns),
        };
        if (docDir.startsWith('/')) headers['X-Doc-Dir'] = encodeURIComponent(docDir);
        return send(res, 200, MIME['.md'], bytes, headers);
      } catch (err) {
        if (/** @type {any} */ (err).code === 'ENOENT') return sendError(res, 404, `${name} not found`);
        throw err;
      }
    }
    if (req.method === 'PUT') {
      const text = await readBody(req);
      const file = join(ctx.dir, checkSampleName(name));
      const conflict = await checkPutConflict(req, url, file, ctx);
      if (conflict) return send(res, conflict.status, MIME['.json'], JSON.stringify(conflict.body));
      const refused = await saveRefusal(file, text);
      if (refused) return sendError(res, 409, refused);
      await writeSampleText(ctx.dir, name, text);
      const st = await stat(file, { bigint: true });
      const digest = sha256Hex(text);
      const mtime_ns = Number(st.mtimeNs);
      await recordRecentFile(ctx, file, digest);
      return sendSaved(res, name, text, {
        sha256: digest,
        mtime_ns,
        includeMetaInBody: Boolean(ctx.recentFilesFile || url.searchParams.has('expected_sha256')),
      });
    }
    return sendError(res, 405, 'method not allowed');
  }
  if (pathname.startsWith('/api/sidecar/')) {
    const name = checkSampleName(decodeURIComponent(pathname.slice('/api/sidecar/'.length)));
    return handleSidecar(req, res, join(ctx.dir, name), name);
  }
  if (pathname.startsWith('/api/moves/')) {
    const name = decodeURIComponent(pathname.slice('/api/moves/'.length));
    checkSampleName(name);
    const file = join(ctx.dir, sidecarName(name));
    if (!existsSync(file)) return sendError(res, 404, `${sidecarName(name)} not found`);
    return send(res, 200, MIME['.json'], await readFile(file, 'utf8'));
  }

  if (!ctx.report && pathname.startsWith('/api/order/')) {
    // DE-19: the zone-order sidecar `<sample>.order.json` (experiments/demo_order.py).
    const name = checkSampleName(decodeURIComponent(pathname.slice('/api/order/'.length)));
    const file = join(ctx.dir, orderName(name));
    if (!existsSync(file)) return sendError(res, 404, 'no zone order');
    return send(res, 200, MIME['.json'], await readFile(file, 'utf8'));
  }

  if (!ctx.report && pathname.startsWith('/api/support/')) {
    // IN-03 (D-009 slice): synthetic, LLM-built support flags, `<sample>.support.json`.
    const name = checkSampleName(decodeURIComponent(pathname.slice('/api/support/'.length)));
    const file = join(ctx.dir, name.replace(/\.md$/, '') + '.support.json');
    if (!existsSync(file)) return sendError(res, 404, 'no support flags');
    return send(res, 200, MIME['.json'], await readFile(file, 'utf8'));
  }

  if (!ctx.report && pathname.startsWith('/api/register/')) {
    // IN-04 (D-009 slice): synthetic, LLM-built register flags, `<sample>.register.json`.
    const name = checkSampleName(decodeURIComponent(pathname.slice('/api/register/'.length)));
    const file = join(ctx.dir, name.replace(/\.md$/, '') + '.register.json');
    if (!existsSync(file)) return sendError(res, 404, 'no register flags');
    return send(res, 200, MIME['.json'], await readFile(file, 'utf8'));
  }

  if (!ctx.report && pathname.startsWith('/api/corrections/')) {
    // IN-05 (D-009 slice): expert move-label corrections, one whole-file JSON per sample.
    const name = checkSampleName(decodeURIComponent(pathname.slice('/api/corrections/'.length)));
    const file = join(ctx.correctionsDir, name.replace(/\.md$/, '') + '.corrections.json');
    if (req.method === 'GET') {
      if (!existsSync(file)) return send(res, 200, MIME['.json'], '[]');
      return send(res, 200, MIME['.json'], await readFile(file, 'utf8'));
    }
    if (req.method === 'PUT') {
      const text = await readBody(req);
      let list;
      try { list = JSON.parse(text); } catch { return sendError(res, 400, 'body must be JSON'); }
      // IN-05 residual: a missing or malformed genre.json is a clear JSON error, not a crash.
      const genreFile = genrePath(ctx);
      if (!genreFile) return sendError(res, 404, 'genre.json not found');
      let genre;
      try { genre = JSON.parse(await readFile(genreFile, 'utf8')); } catch {
        return sendError(res, 400, 'genre.json is not valid JSON');
      }
      const ids = new Set((Array.isArray(genre.moves) ? genre.moves : []).map((/** @type {any} */ m) => m && m.id));
      try { checkCorrections(list, ids); } catch (err) {
        return sendError(res, 400, /** @type {Error} */ (err).message);
      }
      const body = JSON.stringify(list, null, 2) + '\n';
      await mkdir(ctx.correctionsDir, { recursive: true });
      await atomicWrite(file, body);
      if (ctx.candidateLabelsFile) {
        const stem = name.replace(/\.md$/, '');
        let appended = 0;
        try {
          await ctx.serializeCandidateLabelsWrite(async () => {
            appended = await appendCandidateExpertCorrections(ctx.candidateLabelsFile, stem, list);
          });
        } catch {
          return sendError(res, 500, 'candidate labels store is invalid or unreadable');
        }
        return send(res, 200, MIME['.json'], JSON.stringify({
          saved: name,
          corrections: list.length,
          candidate_labels_appended: appended,
        }));
      }
      return send(res, 200, MIME['.json'], JSON.stringify({ saved: name, corrections: list.length }));
    }
    return sendError(res, 405, 'method not allowed');
  }

  const mounts = [
    ['/@app/', EDITOR_DIR],
    ['/@docmodel/', DOCMODEL_DIR],
    ['/@nm/e/', join(EDITOR_DIR, 'node_modules')],
    ['/@nm/d/', join(DOCMODEL_DIR, 'node_modules')],
  ];
  for (const [prefix, root] of mounts) {
    if (!pathname.startsWith(prefix)) continue;
    let full;
    try {
      full = safeJoin(root, pathname.slice(prefix.length));
    } catch (err) {
      return sendError(res, /** @type {any} */ (err).status ?? 400, /** @type {Error} */ (err).message);
    }
    try {
      const info = await stat(full);
      if (!info.isFile()) return sendError(res, 404, 'not a file');
      const body = await readFile(full);
      let out = body;
      if (/\.[cm]?js$/.test(full)) {
        const wrapped = await wrapCommonJs(full, body.toString('utf8'));
        if (wrapped) out = wrapped;
      }
      return send(res, 200, MIME[/** @type {keyof MIME} */ (extname(full))] ?? 'application/octet-stream', out);
    } catch (err) {
      if (/** @type {any} */ (err).code === 'ENOENT') return sendError(res, 404, 'not found');
      throw err;
    }
  }
  return sendError(res, 404, 'not found');
}

/**
 * Normalize optional `--active-flags` CSV/array into `string[]` when provided, or `null` when omitted.
 * @param {string | readonly string[] | null | undefined} raw
 * @returns {string[] | null}
 */
function normalizeActiveFlags(raw) {
  if (raw === undefined || raw === null) return null;
  if (Array.isArray(raw)) {
    return raw.map((item) => String(item).trim()).filter(Boolean);
  }
  if (typeof raw === 'string') {
    return raw.split(',').map((item) => item.trim()).filter(Boolean);
  }
  return null;
}

/**
 * @param {{ dir?: string, report?: string, labels?: string, sections?: string, placement?: string, analysisUrl?: string | null, analysisTimeoutMs?: number, activeFlags?: string | readonly string[] | null, settingsFile?: string | null, resultsDir?: string, suppressionStorePath?: string | null | false, genresDir?: string | null, genreStoreFile?: string | null, recentFilesFile?: string | null, recentFilesMaxEntries?: number, editLogFile?: string | null, candidateLabelsFile?: string | null, enableProposals?: boolean, proposalLlmUrl?: string | null, proposalLlmModel?: string | null, proposalAllowLan?: boolean, proposalCandidates?: number, proposalTimeoutMs?: number, proposalExemplarsPath?: string | null, proposalExemplarLimit?: number, proposalHandler?: ((req: { from: number, to: number, text: string, sample: string | null }) => unknown) | null, port?: number, host?: string, correctionsDir?: string, sectionCorrectionsDir?: string, genreFallback?: string | null }} [opts]
 * @returns {Promise<{ server: import('node:http').Server, url: string, port: number, dir: string, report: { file: string, name: string, labels: string | null, placement?: string | null } | null, sections: { file: string, document: string | null, sections: any[] } | null, analysisUrl: string | null, activeFlags: string[] | null, settingsFile: string | null, suppressionStorePath: string | null, genresDir: string | null, genreStoreFile: string | null, recentFilesFile: string | null, editLogFile: string | null, candidateLabelsFile: string | null, enableProposals: boolean, proposalLlmUrl: string | null, proposalLlmModel: string | null, proposalAllowLan: boolean, proposalCandidates: number, proposalTimeoutMs: number, proposalExemplarsPath: string | null, proposalExemplarLimit: number, importMap: { imports: Record<string, string> }, close: () => Promise<void> }>}
 */
export async function startServer(opts = {}) {
  const report = opts.report !== undefined ? await resolveReport(opts.report, opts.labels) : null;
  if (!report && opts.labels !== undefined) throw new Error('--labels needs --report');
  if (!report && opts.sections !== undefined) throw new Error('--sections needs --report');
  if (!report && opts.placement !== undefined) throw new Error('--placement needs --report');
  if (report) report.placement = opts.placement !== undefined ? await resolvePlacementFile(opts.placement) : null;
  if (report?.placement && (await matchingPlacement(report.file, report.placement)) === null) {
    throw Object.assign(new Error(`${PLACEMENT_MISMATCH}: ${report.placement}`), { code: 'PLACEMENT_MISMATCH' });
  }
  const rawAnalysisUrl = opts.analysisUrl !== undefined ? opts.analysisUrl : process.env.DEMO_ANALYSIS_URL;
  const analysisUrl = rawAnalysisUrl === undefined || rawAnalysisUrl === null ? null : validateAnalysisUrl(rawAnalysisUrl);
  const analysisTimeoutMs = opts.analysisTimeoutMs ?? DEFAULT_ANALYSIS_TIMEOUT_MS;
  const activeFlags = normalizeActiveFlags(opts.activeFlags);
  const sourcesAttached = opts.sourcesAttached === true;
  const rawSettingsFile = opts.settingsFile !== undefined ? opts.settingsFile : null;
  const settingsFile = typeof rawSettingsFile === 'string' && rawSettingsFile.trim() ? resolve(rawSettingsFile.trim()) : null;
  const hasExplicitResultsDir = typeof opts.resultsDir === 'string' && opts.resultsDir.trim().length > 0;
  const resultsDir = resolve(opts.resultsDir ?? DEFAULT_RESULTS_DIR);
  /** @type {string | null} */
  let suppressionStorePath = null;
  if (typeof opts.suppressionStorePath === 'string' && opts.suppressionStorePath.trim()) {
    suppressionStorePath = resolve(opts.suppressionStorePath.trim());
  } else if (opts.suppressionStorePath === undefined && hasExplicitResultsDir) {
    suppressionStorePath = join(resultsDir, 'suppressions.jsonl');
  }
  const rawGenresDir = opts.genresDir !== undefined ? opts.genresDir : null;
  const genresDir = typeof rawGenresDir === 'string' && rawGenresDir.trim() ? resolve(rawGenresDir.trim()) : null;
  const rawGenreStoreFile = opts.genreStoreFile !== undefined ? opts.genreStoreFile : null;
  const genreStoreFile = typeof rawGenreStoreFile === 'string' && rawGenreStoreFile.trim() ? resolve(rawGenreStoreFile.trim()) : null;
  const rawRecentFilesFile = opts.recentFilesFile !== undefined ? opts.recentFilesFile : null;
  const recentFilesFile = typeof rawRecentFilesFile === 'string' && rawRecentFilesFile.trim() ? resolve(rawRecentFilesFile.trim()) : null;
  const rawEditLogFile = opts.editLogFile !== undefined ? opts.editLogFile : null;
  const editLogFile = typeof rawEditLogFile === 'string' && rawEditLogFile.trim() ? resolve(rawEditLogFile.trim()) : null;
  const rawCandidateLabelsFile = opts.candidateLabelsFile !== undefined ? opts.candidateLabelsFile : null;
  const candidateLabelsFile = typeof rawCandidateLabelsFile === 'string' && rawCandidateLabelsFile.trim()
    ? resolve(rawCandidateLabelsFile.trim())
    : null;
  const enableProposals = opts.enableProposals === true;
  const rawProposalLlmUrl = opts.proposalLlmUrl !== undefined ? opts.proposalLlmUrl : null;
  const proposalLlmUrl = typeof rawProposalLlmUrl === 'string' && rawProposalLlmUrl.trim() ? rawProposalLlmUrl.trim() : null;
  const rawProposalLlmModel = opts.proposalLlmModel !== undefined ? opts.proposalLlmModel : null;
  const proposalLlmModel = typeof rawProposalLlmModel === 'string' && rawProposalLlmModel.trim() ? rawProposalLlmModel.trim() : null;
  const proposalAllowLan = opts.proposalAllowLan === true;
  const proposalCandidates = opts.proposalCandidates === undefined ? DEFAULT_PROPOSAL_CANDIDATES : Number(opts.proposalCandidates);
  if (!Number.isInteger(proposalCandidates) || proposalCandidates < 1 || proposalCandidates > 4) {
    throw new RangeError('proposalCandidates must be an integer between 1 and 4');
  }
  const proposalTimeoutMs = opts.proposalTimeoutMs === undefined ? DEFAULT_PROPOSAL_TIMEOUT_MS : Number(opts.proposalTimeoutMs);
  if (!Number.isInteger(proposalTimeoutMs) || proposalTimeoutMs < 1000) {
    throw new RangeError('proposalTimeoutMs must be an integer >= 1000');
  }
  const rawProposalExemplarsPath = opts.proposalExemplarsPath !== undefined ? opts.proposalExemplarsPath : null;
  const proposalExemplarsPath = typeof rawProposalExemplarsPath === 'string' && rawProposalExemplarsPath.trim()
    ? resolve(rawProposalExemplarsPath.trim())
    : null;
  const proposalExemplarLimit = opts.proposalExemplarLimit === undefined
    ? (proposalExemplarsPath ? DEFAULT_PROPOSAL_EXEMPLAR_LIMIT : 0)
    : Number(opts.proposalExemplarLimit);
  if (!Number.isInteger(proposalExemplarLimit) || proposalExemplarLimit < 0 || proposalExemplarLimit > MAX_PROPOSAL_EXEMPLAR_LIMIT) {
    throw new RangeError(`proposalExemplarLimit must be an integer between 0 and ${MAX_PROPOSAL_EXEMPLAR_LIMIT}`);
  }
  const proposalHandler = typeof opts.proposalHandler === 'function' ? opts.proposalHandler : null;
  const recentFilesMaxEntries = typeof opts.recentFilesMaxEntries === 'number' && Number.isInteger(opts.recentFilesMaxEntries) && opts.recentFilesMaxEntries >= 1
    ? opts.recentFilesMaxEntries
    : DEFAULT_RECENT_FILES_MAX;
  const sections = report && opts.sections !== undefined ? await resolveSections(opts.sections, report.file) : null;
  // In single-report mode the legend/genre lookup uses the report's folder (legend.json/genre.json there, else the demo's).
  const dir = report ? dirname(report.file) : resolve(opts.dir ?? DEFAULT_DIR);
  const info = await stat(dir);
  if (!info.isDirectory()) throw new Error(`sample folder is not a directory: ${dir}`);
  const correctionsDir = resolve(opts.correctionsDir ?? process.env.DEMO_CORRECTIONS_DIR ?? DEFAULT_CORRECTIONS_DIR);
  const sectionCorrectionsDir = resolve(opts.sectionCorrectionsDir ?? process.env.SECTION_CORRECTIONS_DIR ?? DEFAULT_SECTION_CORRECTIONS_DIR);
  const genreFallback = opts.genreFallback === undefined ? join(DEFAULT_DIR, 'genre.json') : opts.genreFallback;
  const port = opts.port ?? 0;
  const allowLanHosts = normalizeAllowLanHosts(opts.allowLanHosts);
  const rawUiHost = opts.uiHost !== undefined && opts.uiHost !== null
    ? opts.uiHost
    : (opts.host !== undefined && opts.host !== null ? opts.host : '127.0.0.1');
  if (typeof rawUiHost !== 'string' || !rawUiHost.trim() || /\s/.test(rawUiHost.trim())) {
    throw Object.assign(
      new Error(`I9/D-215 violation: invalid --ui-host (${String(rawUiHost)})`),
      { code: 'INVALID_UI_HOST' },
    );
  }
  const host = rawUiHost.trim();
  if (!LOOPBACK_BIND_HOSTS.has(host)) {
    if (host === '0.0.0.0') {
      if (allowLanHosts.length === 0) {
        throw Object.assign(
          new Error('I9/D-215 violation: --ui-host 0.0.0.0 requires at least one valid --allow-lan-host'),
          { code: 'INVALID_UI_HOST' },
        );
      }
    } else {
      throw Object.assign(
        new Error(`I9/D-215 violation: non-loopback --ui-host (${host}) refused; allowed: 127.0.0.1, localhost, ::1, or 0.0.0.0 with --allow-lan-host`),
        { code: 'INVALID_UI_HOST' },
      );
    }
  }
  const importMap = await buildImportMap();
  let listenPort = 0;
  let settingsWriteChain = Promise.resolve();
  /** @param {() => Promise<void>} fn */
  const serializeSettingsWrite = (fn) => {
    const next = settingsWriteChain.then(fn, fn);
    settingsWriteChain = next.catch(() => {});
    return next;
  };
  let genreStoreWriteChain = Promise.resolve();
  /** @param {() => Promise<void>} fn */
  const serializeGenreStoreWrite = (fn) => {
    const next = genreStoreWriteChain.then(fn, fn);
    genreStoreWriteChain = next.catch(() => {});
    return next;
  };
  let suppressionWriteChain = Promise.resolve();
  /** @param {() => Promise<void>} fn */
  const serializeSuppressionWrite = (fn) => {
    const next = suppressionWriteChain.then(fn, fn);
    suppressionWriteChain = next.catch(() => {});
    return next;
  };
  let recentFilesWriteChain = Promise.resolve();
  /** @param {() => Promise<void>} fn */
  const serializeRecentFilesWrite = (fn) => {
    const next = recentFilesWriteChain.then(fn, fn);
    recentFilesWriteChain = next.catch(() => {});
    return next;
  };
  let editLogWriteChain = Promise.resolve();
  /** @param {() => Promise<void>} fn */
  const serializeEditLogWrite = (fn) => {
    const next = editLogWriteChain.then(fn, fn);
    editLogWriteChain = next.catch(() => {});
    return next;
  };
  let candidateLabelsWriteChain = Promise.resolve();
  /** @param {() => Promise<void>} fn */
  const serializeCandidateLabelsWrite = (fn) => {
    const next = candidateLabelsWriteChain.then(fn, fn);
    candidateLabelsWriteChain = next.catch(() => {});
    return next;
  };
  const server = createServer((req, res) => {
    const refused = refusalReason(req, listenPort, allowLanHosts);
    if (refused) {
      res.writeHead(403, { 'content-type': 'text/plain; charset=utf-8', 'cache-control': 'no-store' });
      res.end(`${refused}\n`);
      req.resume();
      return;
    }
    handle(req, res, { dir, correctionsDir, sectionCorrectionsDir, genreFallback, report, sections, analysisUrl, analysisTimeoutMs, activeFlags, sourcesAttached, settingsFile, resultsDir, suppressionStorePath, serializeSuppressionWrite, serializeSettingsWrite, genresDir, genreStoreFile, serializeGenreStoreWrite, recentFilesFile, recentFilesMaxEntries, serializeRecentFilesWrite, editLogFile, serializeEditLogWrite, candidateLabelsFile, serializeCandidateLabelsWrite, enableProposals, proposalLlmUrl, proposalLlmModel, proposalAllowLan, proposalCandidates, proposalTimeoutMs, proposalExemplarsPath, proposalExemplarLimit, proposalHandler, importMap }).catch((err) => {
      if (!res.headersSent) sendError(res, /** @type {any} */ (err).status ?? 500, err instanceof Error ? err.message : String(err));
      else res.end();
    });
  });
  await new Promise((resolveListen, reject) => {
    server.once('error', reject);
    server.listen(port, host, () => {
      server.off('error', reject);
      resolveListen(undefined);
    });
  });
  const address = server.address();
  const actualPort = typeof address === 'object' && address ? address.port : port;
  listenPort = actualPort;
  return {
    server,
    url: `http://${host}:${actualPort}/`,
    host,
    allowLanHosts,
    port: actualPort,
    dir,
    report,
    sections,
    analysisUrl,
    activeFlags,
    sourcesAttached,
    settingsFile,
    suppressionStorePath,
    genresDir,
    genreStoreFile,
    recentFilesFile,
    editLogFile,
    candidateLabelsFile,
    enableProposals,
    proposalLlmUrl,
    proposalLlmModel,
    proposalAllowLan,
    proposalCandidates,
    proposalTimeoutMs,
    proposalExemplarsPath,
    proposalExemplarLimit,
    importMap,
    close: () => new Promise((done) => server.close(() => done(undefined))),
  };
}

/** Aliases for `startServer` used by demo tests and AP-02/AP-04 callers. */
export { startServer as createDemoServer, startServer as startDemoServer };

/** @param {string} flag @returns {string | undefined} */
function argValue(flag) {
  const index = process.argv.indexOf(flag);
  return index >= 0 ? process.argv[index + 1] : undefined;
}

/**
 * Collect all values for a repeatable CLI flag (e.g. `--allow-lan-host`).
 * Returns `{ values, missingValue }` so missing values can be reported as CLI usage errors.
 * @param {string} flag
 * @returns {{ values: string[], missingValue: boolean }}
 */
function argValues(flag) {
  /** @type {string[]} */
  const values = [];
  let missingValue = false;
  for (let i = 2; i < process.argv.length; i += 1) {
    if (process.argv[i] === flag) {
      const next = process.argv[i + 1];
      if (next === undefined || next.startsWith('--')) {
        missingValue = true;
      } else {
        values.push(next);
        i += 1;
      }
    }
  }
  return { values, missingValue };
}

const isMain = process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  if (argValue('--report') === undefined && argValue('--labels') !== undefined) {
    console.error('usage error: --labels needs --report (e.g. npm run demo -- --report <file.md> --labels <labels.json>)');
    process.exit(2);
  }
  if (argValue('--report') === undefined && argValue('--placement') !== undefined) {
    console.error('usage error: --placement needs --report (e.g. npm run demo -- --report <file.md> --placement <placement.json>)');
    process.exit(2);
  }
  if (argValue('--report') === undefined && argValue('--sections') !== undefined) {
    console.error('usage error: --sections needs --report (e.g. npm run demo -- --report <file.md> --sections <sections.json>)');
    process.exit(2);
  }
  if (process.argv.includes('--analysis-url') && argValue('--analysis-url') === undefined) {
    console.error('usage error: --analysis-url requires a loopback http:// URL (e.g. --analysis-url http://127.0.0.1:8765)');
    process.exit(2);
  }
  if (process.argv.includes('--active-flags') && argValue('--active-flags') === undefined) {
    console.error('usage error: --active-flags requires a comma-separated list of flag names (or "" for none)');
    process.exit(2);
  }
  if (process.argv.includes('--settings-file') && argValue('--settings-file') === undefined) {
    console.error('usage error: --settings-file requires a path (e.g. --settings-file /tmp/settings.json)');
    process.exit(2);
  }
  if (process.argv.includes('--genres-dir') && argValue('--genres-dir') === undefined) {
    console.error('usage error: --genres-dir requires a directory path (e.g. --genres-dir /tmp/genres)');
    process.exit(2);
  }
  if (process.argv.includes('--genre-store') && argValue('--genre-store') === undefined) {
    console.error('usage error: --genre-store requires a file path (e.g. --genre-store /tmp/genre-store.json)');
    process.exit(2);
  }
  if (process.argv.includes('--suppression-store') && argValue('--suppression-store') === undefined) {
    console.error('usage error: --suppression-store requires a file path (e.g. --suppression-store /tmp/suppressions.jsonl)');
    process.exit(2);
  }
  if (process.argv.includes('--recent-files') && argValue('--recent-files') === undefined) {
    console.error('usage error: --recent-files requires a file path (e.g. --recent-files /tmp/recent-files.json)');
    process.exit(2);
  }
  if (process.argv.includes('--edit-log') && argValue('--edit-log') === undefined) {
    console.error('usage error: --edit-log requires a file path (e.g. --edit-log /tmp/edit-log.jsonl)');
    process.exit(2);
  }
  if (process.argv.includes('--candidate-labels') && argValue('--candidate-labels') === undefined) {
    console.error('usage error: --candidate-labels requires a file path (e.g. --candidate-labels /tmp/candidate-labels.jsonl)');
    process.exit(2);
  }
  if (process.argv.includes('--proposal-llm-url') && argValue('--proposal-llm-url') === undefined) {
    console.error('usage error: --proposal-llm-url requires a local OpenAI-compatible URL (e.g. --proposal-llm-url http://127.0.0.1:9292/v1)');
    process.exit(2);
  }
  if (process.argv.includes('--proposal-llm-model') && argValue('--proposal-llm-model') === undefined) {
    console.error('usage error: --proposal-llm-model requires a model identifier');
    process.exit(2);
  }
  if (process.argv.includes('--proposal-candidates') && argValue('--proposal-candidates') === undefined) {
    console.error('usage error: --proposal-candidates requires an integer 1..4');
    process.exit(2);
  }
  if (process.argv.includes('--proposal-timeout-ms') && argValue('--proposal-timeout-ms') === undefined) {
    console.error('usage error: --proposal-timeout-ms requires a timeout in milliseconds');
    process.exit(2);
  }
  if (process.argv.includes('--proposal-exemplars') && argValue('--proposal-exemplars') === undefined) {
    console.error('usage error: --proposal-exemplars requires a path to a JSONL exemplars file');
    process.exit(2);
  }
  if (process.argv.includes('--proposal-exemplar-limit') && argValue('--proposal-exemplar-limit') === undefined) {
    console.error('usage error: --proposal-exemplar-limit requires an integer 0..10');
    process.exit(2);
  }
  if (process.argv.includes('--ui-host') && (argValue('--ui-host') === undefined || argValue('--ui-host')?.startsWith('--'))) {
    console.error('usage error: --ui-host requires a bind host (127.0.0.1, localhost, ::1, or 0.0.0.0 with --allow-lan-host)');
    process.exit(2);
  }
  const allowLanHostArg = argValues('--allow-lan-host');
  if (allowLanHostArg.missingValue) {
    console.error('usage error: --allow-lan-host requires a bare hostname (e.g. embed-write-v1.review.lan.tuomovendelin.fi)');
    process.exit(2);
  }
  const uiHost = argValue('--ui-host');
  const allowLanHosts = allowLanHostArg.values;
  const reportArg = argValue('--report');
  const labels = argValue('--labels');
  const sectionsArg = argValue('--sections');
  const placementArg = argValue('--placement');
  const analysisUrl = argValue('--analysis-url') ?? process.env.DEMO_ANALYSIS_URL;
  const activeFlags = argValue('--active-flags');
  const sourcesAttached = process.argv.includes('--sources-attached');
  const settingsFile = argValue('--settings-file');
  const suppressionStorePath = argValue('--suppression-store');
  const genresDir = argValue('--genres-dir');
  const genreStoreFile = argValue('--genre-store');
  const recentFilesFile = argValue('--recent-files');
  const editLogFile = argValue('--edit-log');
  const candidateLabelsFile = argValue('--candidate-labels');
  const enableProposals = process.argv.includes('--enable-proposals');
  const proposalLlmUrl = argValue('--proposal-llm-url') ?? null;
  const proposalLlmModel = argValue('--proposal-llm-model') ?? null;
  const proposalAllowLan = process.argv.includes('--proposal-allow-lan');
  const proposalCandidates = argValue('--proposal-candidates') !== undefined ? Number(argValue('--proposal-candidates')) : undefined;
  const proposalTimeoutMs = argValue('--proposal-timeout-ms') !== undefined ? Number(argValue('--proposal-timeout-ms')) : undefined;
  const proposalExemplarsPath = argValue('--proposal-exemplars') ?? null;
  const proposalExemplarLimit = argValue('--proposal-exemplar-limit') !== undefined ? Number(argValue('--proposal-exemplar-limit')) : undefined;
  const dir = resolve(argValue('--dir') ?? process.env.DEMO_DIR ?? DEFAULT_DIR);
  const port = Number(argValue('--port') ?? process.env.PORT ?? 0);
  const run = await startServer(reportArg !== undefined
    ? { report: reportArg, labels, sections: sectionsArg, placement: placementArg, analysisUrl, activeFlags, sourcesAttached, settingsFile, suppressionStorePath, genresDir, genreStoreFile, recentFilesFile, editLogFile, candidateLabelsFile, enableProposals, proposalLlmUrl, proposalLlmModel, proposalAllowLan, proposalCandidates, proposalTimeoutMs, proposalExemplarsPath, proposalExemplarLimit, uiHost, allowLanHosts, port }
    : { dir, labels, analysisUrl, activeFlags, sourcesAttached, settingsFile, suppressionStorePath, genresDir, genreStoreFile, recentFilesFile, editLogFile, candidateLabelsFile, enableProposals, proposalLlmUrl, proposalLlmModel, proposalAllowLan, proposalCandidates, proposalTimeoutMs, proposalExemplarsPath, proposalExemplarLimit, uiHost, allowLanHosts, port })
    .catch((err) => {
      if (err?.code === 'INVALID_ANALYSIS_URL' || err?.code === 'INVALID_UI_HOST' || err?.code === 'INVALID_LAN_HOST') {
        console.error(`usage error: ${err.message}`);
        process.exit(2);
      }
      if (err?.code !== 'PLACEMENT_MISMATCH') throw err;
      console.error(`not started: ${err.message} (build the placement file again for this report, or leave --placement out)`);
      process.exit(2);
    });
  if (run.report) {
    console.log(`Demo report: ${run.report.file}`);
    console.log(`Demo labels: ${run.report.labels ?? '(none)'}`);
    if (run.report.placement) console.log(`Demo placement: ${run.report.placement}`);
    if (run.sections) console.log(`Demo inferred sections: ${run.sections.sections.length} (${run.sections.document ?? 'document not in sections file'})`);
  } else console.log(`Demo samples: ${run.dir}`);
  if (run.analysisUrl) console.log(`Demo analysis URL: ${run.analysisUrl}`);
  if (run.settingsFile) console.log(`Demo settings file: ${run.settingsFile}`);
  if (run.suppressionStorePath) console.log(`Demo suppression store: ${run.suppressionStorePath}`);
  if (run.genresDir) console.log(`Demo genres dir: ${run.genresDir}`);
  if (run.genreStoreFile) console.log(`Demo genre store: ${run.genreStoreFile}`);
  if (run.recentFilesFile) console.log(`Demo recent files: ${run.recentFilesFile}`);
  if (run.editLogFile) console.log(`Demo edit log: ${run.editLogFile}`);
  if (run.candidateLabelsFile) console.log(`Demo candidate labels: ${run.candidateLabelsFile}`);
  if (run.enableProposals) console.log('Demo proposals: enabled (opt-in)');
  console.log(`Demo URL: ${run.url}`);
  const stop = async () => { await run.close(); process.exit(0); };
  process.on('SIGINT', stop);
  process.on('SIGTERM', stop);
}
