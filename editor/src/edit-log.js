// @ts-check
// IA-05: Edit-log hook (invariant I7). Observes docmodel provenance changes and subsequent manual
// edits of machine-derived text, emitting EL-01-shaped entries without blocking typing (IA-03).
// Zero combined quality score (I8), zero network/remote calls (I9).
// Unwired by design until AP-01 / app shell installs provenancePlugin and wires onEntry to the
// edit-log store.
import { Plugin, PluginKey } from '@milkdown/prose/state';
import { currentProvenance, provenanceChanges, provenanceKey } from 'docmodel';

/** @typedef {import('prosemirror-model').Node} PMNode */
/** @typedef {import('prosemirror-state').EditorState} EditorState */
/** @typedef {'accept' | 'reject' | 'edit'} EditLogAction */
/** @typedef {'human' | 'machine' | 'machine-edited'} ProvenanceKind */
/** @typedef {{ node: string, from: ProvenanceKind | null, to: ProvenanceKind | null, run: string | null, cause: 'accept' | 'reject' | 'edit' | 'insert' }} ProvenanceChange */
/** @typedef {{ text: string, candidate: string, originalText: string, run: string, kind: 'machine' | 'machine-edited' }} NodeSnapshot */
/** @typedef {{ genre?: string, section_type?: string, move?: string, original_text?: string, candidate?: string, panel_values?: Record<string, unknown> }} EditLogContext */
/** @typedef {{
 *   genre: string,
 *   section_type: string,
 *   move: string,
 *   original_text: string,
 *   candidate: string,
 *   final_text: string,
 *   action: EditLogAction,
 *   panel_values: Record<string, unknown>,
 *   generation_run_id: string,
 *   timestamp: string,
 *   node_id: string,
 *   from_kind: ProvenanceKind | null,
 *   to_kind: ProvenanceKind | null,
 *   cause: EditLogAction,
 * }} EditLogHookEntry */

/** @type {PluginKey<Map<string, NodeSnapshot>>} */
export const editLogHookKey = new PluginKey('editLogHook');

/** @type {readonly ['accept', 'reject', 'edit']} */
export const EDIT_LOG_ACTIONS = Object.freeze(/** @type {const} */ (['accept', 'reject', 'edit']));

const ACTION_SET = new Set(/** @type {readonly string[]} */ (EDIT_LOG_ACTIONS));
const EL01_TEXT_FIELDS = /** @type {const} */ ([
  'genre',
  'section_type',
  'move',
  'original_text',
  'candidate',
  'final_text',
  'generation_run_id',
]);
const UTC_ISO_8601_RE = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.\d+)?(?:Z|[+-]00:00)$/;

/** @param {PMNode} node */
const idOf = (node) => (node.type.spec.attrs && 'id' in node.type.spec.attrs ? node.attrs.id ?? null : null);
/** @param {PMNode} node */
const textOf = (node) => node.textBetween(0, node.content.size, '\n', '\uFFFC');

/**
 * Collect text of all id-bearing nodes in one pass over `doc`.
 * Bounded by one document in memory; never holds the corpus.
 * @param {PMNode} doc
 * @returns {Map<string, string>}
 */
function collectNodeTexts(doc) {
  /** @type {Map<string, string[]>} */
  const parts = new Map();
  doc.descendants((node) => {
    const id = idOf(node);
    if (id != null) {
      const list = parts.get(id);
      if (list) list.push(textOf(node));
      else parts.set(id, [textOf(node)]);
    }
    return true;
  });
  /** @type {Map<string, string>} */
  const out = new Map();
  for (const [id, chunks] of parts) out.set(id, chunks.join(''));
  return out;
}

/** @param {unknown} raw @returns {Record<string, unknown>} */
function normalizePanelValues(raw) {
  if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
    return { .../** @type {Record<string, unknown>} */ (raw) };
  }
  return {};
}

/** @param {unknown} value @returns {string | undefined} */
const optStr = (value) => (typeof value === 'string' ? value : undefined);

/** @param {unknown} ts @returns {boolean} */
function isValidUtcIso8601(ts) {
  if (typeof ts !== 'string') return false;
  const match = UTC_ISO_8601_RE.exec(ts);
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
 * Recursively validate that `value` contains only finite JSON-serializable values
 * (matching Python `editlog/schema.py` `json.dumps(panel_values, allow_nan=False)`)
 * and contains no cyclic references.
 * @param {unknown} value
 * @param {Set<object>} ancestors
 * @returns {boolean}
 */
function isFiniteJsonValue(value, ancestors) {
  if (value === null) return true;
  const t = typeof value;
  if (t === 'string' || t === 'boolean') return true;
  if (t === 'number') return Number.isFinite(value);
  if (t !== 'object') return false;
  const obj = /** @type {object} */ (value);
  if (ancestors.has(obj)) return false;
  if (Array.isArray(obj)) {
    ancestors.add(obj);
    try {
      for (let i = 0; i < obj.length; i += 1) {
        if (!Object.prototype.hasOwnProperty.call(obj, i)) return false;
        if (!isFiniteJsonValue(obj[i], ancestors)) return false;
      }
      return true;
    } finally {
      ancestors.delete(obj);
    }
  }
  const proto = Object.getPrototypeOf(obj);
  if (proto !== Object.prototype && proto !== null) return false;
  ancestors.add(obj);
  try {
    for (const key of Object.keys(obj)) {
      if (!isFiniteJsonValue(/** @type {Record<string, unknown>} */ (obj)[key], ancestors)) {
        return false;
      }
    }
    return true;
  } finally {
    ancestors.delete(obj);
  }
}

/** @param {unknown} entry @returns {boolean} */
function isValidEl01Entry(entry) {
  if (!entry || typeof entry !== 'object') return false;
  const obj = /** @type {Record<string, unknown>} */ (entry);
  if (typeof obj.action !== 'string' || !ACTION_SET.has(obj.action)) return false;
  for (const field of EL01_TEXT_FIELDS) {
    if (typeof obj[field] !== 'string') return false;
  }
  if (!obj.panel_values || typeof obj.panel_values !== 'object' || Array.isArray(obj.panel_values)) {
    return false;
  }
  if (!isFiniteJsonValue(obj.panel_values, new Set())) return false;
  if (!isValidUtcIso8601(obj.timestamp)) return false;
  return true;
}

/**
 * ProseMirror plugin installed AFTER `provenancePlugin`. Observes provenance transitions and
 * subsequent manual edits of `'machine-edited'` nodes, emitting EL-01-shaped entries to `onEntry`
 * without blocking typing (IA-03) or mutating the document.
 *
 * @param {{
 *   onEntry: (entry: EditLogHookEntry) => void | PromiseLike<unknown>,
 *   getContext?: (nodeId: string, state: EditorState) => EditLogContext | null | undefined,
 *   onError?: (error: unknown) => void,
 *   now?: () => string,
 * }} opts
 * @returns {Plugin}
 */
export function editLogHookPlugin(opts) {
  if (!opts || typeof opts !== 'object' || typeof opts.onEntry !== 'function') {
    throw new Error('editLogHookPlugin: onEntry must be a function');
  }
  const { onEntry, getContext, onError, now = () => new Date().toISOString() } = opts;
  if (getContext !== undefined && typeof getContext !== 'function') {
    throw new Error('editLogHookPlugin: getContext must be a function when provided');
  }
  if (onError !== undefined && typeof onError !== 'function') {
    throw new Error('editLogHookPlugin: onError must be a function when provided');
  }
  if (typeof now !== 'function') {
    throw new Error('editLogHookPlugin: now must be a function when provided');
  }

  /** @param {unknown} error */
  const reportError = (error) => {
    if (onError) {
      try { onError(error); } catch { /* never propagate into ProseMirror dispatch */ }
    }
  };

  /** @param {EditLogHookEntry} entry */
  const emitEntry = (entry) => {
    try {
      const result = /** @type {any} */ (onEntry(entry));
      if (result && typeof result.then === 'function') {
        try { result.then(undefined, reportError); } catch (error) { reportError(error); }
      }
    } catch (error) {
      reportError(error);
    }
  };

  /** @param {string} nodeId @param {EditorState} state @returns {EditLogContext} */
  const readContext = (nodeId, state) => {
    if (!getContext) return {};
    try {
      const ctx = getContext(nodeId, state);
      return ctx && typeof ctx === 'object' ? ctx : {};
    } catch (error) {
      reportError(error);
      return {};
    }
  };

  /** @returns {string | null} */
  const readTimestamp = () => {
    let ts;
    try {
      ts = now();
    } catch (error) {
      reportError(error);
      return null;
    }
    if (!isValidUtcIso8601(ts)) {
      reportError(new Error('editLogHookPlugin: now() returned an invalid UTC ISO-8601 timestamp'));
      return null;
    }
    return /** @type {string} */ (ts);
  };

  /**
   * @param {EditLogAction} action
   * @param {string} nodeId
   * @param {ProvenanceKind | null} fromKind
   * @param {ProvenanceKind | null} toKind
   * @param {string} runId
   * @param {string} finalText
   * @param {NodeSnapshot | undefined} snap
   * @param {EditLogContext} ctx
   * @param {string} defaultCandidate
   * @returns {{ entry: EditLogHookEntry | null, candidate: string, original_text: string }}
   */
  const buildEntry = (action, nodeId, fromKind, toKind, runId, finalText, snap, ctx, defaultCandidate) => {
    const original_text = optStr(ctx.original_text) ?? snap?.originalText ?? '';
    const candidate = optStr(ctx.candidate) ?? snap?.candidate ?? defaultCandidate;
    const ts = readTimestamp();
    /** @type {EditLogHookEntry | null} */
    const entry = ts === null ? null : {
      genre: optStr(ctx.genre) ?? '',
      section_type: optStr(ctx.section_type) ?? '',
      move: optStr(ctx.move) ?? '',
      original_text,
      candidate,
      final_text: finalText,
      action,
      panel_values: normalizePanelValues(ctx.panel_values),
      generation_run_id: runId,
      timestamp: ts,
      node_id: nodeId,
      from_kind: fromKind,
      to_kind: toKind,
      cause: action,
    };
    return { entry, candidate, original_text };
  };

  return new Plugin({
    key: editLogHookKey,
    state: {
      init(_config, state) {
        /** @type {Map<string, NodeSnapshot>} */
        const snapshots = new Map();
        const prov = currentProvenance(state);
        if (!prov.length) return snapshots;
        const texts = collectNodeTexts(state.doc);
        for (const item of prov) {
          const text = texts.get(item.node) ?? '';
          const ctx = readContext(item.node, state);
          snapshots.set(item.node, {
            text,
            candidate: optStr(ctx.candidate) ?? text,
            originalText: optStr(ctx.original_text) ?? '',
            run: item.run,
            kind: item.kind,
          });
        }
        return snapshots;
      },
      apply(tr, prev, _oldState, newState) {
        const changes = /** @type {ProvenanceChange[]} */ (provenanceChanges(newState));
        const meta = tr.getMeta(provenanceKey);
        const hasRestore = Boolean(meta && meta.restore);

        // Fast path: no provenance changes, no restore, and either no doc change or nothing tracked.
        if (!changes.length && !hasRestore && (!tr.docChanged || prev.size === 0)) {
          return prev;
        }

        /** @type {Map<string, NodeSnapshot>} */
        const next = new Map(prev);
        const texts = collectNodeTexts(newState.doc);

        if (hasRestore) {
          const restored = new Map(currentProvenance(newState).map((e) => [e.node, e]));
          for (const id of [...next.keys()]) {
            if (!restored.has(id)) next.delete(id);
          }
          for (const [id, item] of restored) {
            const existing = next.get(id);
            const text = texts.get(id) ?? '';
            const ctx = readContext(id, newState);
            next.set(id, {
              text,
              candidate: optStr(ctx.candidate) ?? existing?.candidate ?? text,
              originalText: optStr(ctx.original_text) ?? existing?.originalText ?? '',
              run: item.run,
              kind: item.kind,
            });
          }
        }

        /** @type {Set<string>} */
        const emittedNodes = new Set();

        for (const change of changes) {
          if (change.cause === 'insert') {
            const text = texts.get(change.node) ?? '';
            const ctx = readContext(change.node, newState);
            const kind = change.to === 'machine-edited' ? 'machine-edited' : 'machine';
            next.set(change.node, {
              text,
              candidate: optStr(ctx.candidate) ?? text,
              originalText: optStr(ctx.original_text) ?? '',
              run: change.run ?? '',
              kind,
            });
            continue;
          }

          if (change.cause === 'accept') {
            const finalText = change.to === null ? '' : (texts.get(change.node) ?? '');
            const snap = next.get(change.node);
            const ctx = readContext(change.node, newState);
            const runId = change.run ?? snap?.run ?? '';
            const built = buildEntry('accept', change.node, change.from, change.to, runId, finalText, snap, ctx, finalText);
            if (change.to === 'machine' || change.to === 'machine-edited') {
              next.set(change.node, {
                text: finalText,
                candidate: built.candidate,
                originalText: built.original_text,
                run: runId,
                kind: change.to,
              });
            } else {
              next.delete(change.node);
            }
            if (built.entry) emitEntry(built.entry);
            emittedNodes.add(change.node);
            continue;
          }

          if (change.cause === 'reject') {
            const finalText = change.to === null ? '' : (texts.get(change.node) ?? '');
            const snap = next.get(change.node);
            const ctx = readContext(change.node, newState);
            const runId = change.run ?? snap?.run ?? '';
            const built = buildEntry('reject', change.node, change.from, change.to, runId, finalText, snap, ctx, '');
            next.delete(change.node);
            if (built.entry) emitEntry(built.entry);
            emittedNodes.add(change.node);
            continue;
          }

          if (change.cause === 'edit') {
            const finalText = change.to === null ? '' : (texts.get(change.node) ?? '');
            const snap = next.get(change.node);
            const ctx = readContext(change.node, newState);
            const runId = change.run ?? snap?.run ?? '';
            const built = buildEntry('edit', change.node, change.from, change.to, runId, finalText, snap, ctx, '');
            if (change.to === 'machine' || change.to === 'machine-edited') {
              next.set(change.node, {
                text: finalText,
                candidate: built.candidate,
                originalText: built.original_text,
                run: runId,
                kind: change.to,
              });
            } else {
              next.delete(change.node);
            }
            if (built.entry) emitEntry(built.entry);
            emittedNodes.add(change.node);
          }
        }

        // Subsequent manual edits of already 'machine-edited' text (invariant I7):
        // docmodel's provenancePlugin keeps 'machine-edited' unchanged without emitting a second
        // Change, so we detect text mutations directly against tracked snapshots.
        if (tr.docChanged) {
          for (const [nodeId, snap] of [...next.entries()]) {
            if (emittedNodes.has(nodeId)) continue;
            const currentText = texts.get(nodeId);
            if (currentText === undefined) {
              next.delete(nodeId);
              continue;
            }
            if (currentText !== snap.text) {
              if (snap.kind === 'machine-edited') {
                const ctx = readContext(nodeId, newState);
                const built = buildEntry(
                  'edit',
                  nodeId,
                  'machine-edited',
                  'machine-edited',
                  snap.run,
                  currentText,
                  snap,
                  ctx,
                  snap.candidate,
                );
                next.set(nodeId, {
                  ...snap,
                  text: currentText,
                  candidate: built.candidate,
                  originalText: built.original_text,
                });
                if (built.entry) emitEntry(built.entry);
              } else {
                // Structural split kept this node as 'machine'; refresh its snapshot text.
                next.set(nodeId, { ...snap, text: currentText });
              }
            }
          }
        }

        return next;
      },
    },
  });
}

/**
 * Invariant I7 verification helper (IA-05 check): verifies that every actionable provenance change
 * (`'accept' | 'reject' | 'edit'`, excluding `'insert'`) has a matching valid EL-01-shaped entry
 * in `entries`. Throws a descriptive Error naming the unlogged node and cause otherwise.
 *
 * @param {ProvenanceChange[]} changes
 * @param {EditLogHookEntry[]} entries
 */
export function assertProvenanceChangesLogged(changes, entries) {
  if (!Array.isArray(changes)) {
    throw new Error('assertProvenanceChangesLogged: changes must be an array');
  }
  if (!Array.isArray(entries)) {
    throw new Error('assertProvenanceChangesLogged: entries must be an array');
  }
  /** @type {Set<number>} */
  const used = new Set();
  for (const change of changes) {
    if (!change || !ACTION_SET.has(change.cause)) continue;
    const expectedRun = change.run ?? '';
    let matchedIndex = -1;
    for (let i = 0; i < entries.length; i += 1) {
      if (used.has(i)) continue;
      const entry = entries[i];
      if (!isValidEl01Entry(entry)) continue;
      if (
        entry.node_id === change.node &&
        entry.action === change.cause &&
        entry.generation_run_id === expectedRun &&
        entry.from_kind === change.from &&
        entry.to_kind === change.to
      ) {
        matchedIndex = i;
        break;
      }
    }
    if (matchedIndex === -1) {
      throw new Error(
        `Unlogged provenance change for node "${change.node}" (cause: ${change.cause}, run: ${expectedRun}, ${change.from} -> ${change.to})`,
      );
    }
    used.add(matchedIndex);
  }
}
