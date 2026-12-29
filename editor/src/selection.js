// @ts-check
// IA-04: Selection hook — observes selection changes and signal updates affecting the current
// selection, computes whether "propose rewrite" should be enabled, and collects signals for the
// selected passage without mutating the document or blocking typing (IA-03, UX-03, I8, I9).
// Unwired by design until AP-01 / app shell connects onSelectionChange to the propose-rewrite
// action and signal inspector.
import { Plugin, PluginKey } from '@milkdown/prose/state';
import { signalOverlayKey } from './decorations.js';

/** @typedef {import('prosemirror-state').EditorState} EditorState */
/** @typedef {import('./decorations.js').Signal & { from?: number, to?: number }} SelectionSignal */
/**
 * @typedef {{
 *   readonly empty: boolean,
 *   readonly from: number,
 *   readonly to: number,
 *   readonly text: string,
 *   readonly nodeIds: readonly string[],
 *   readonly signals: readonly SelectionSignal[],
 *   readonly canProposeRewrite: boolean,
 * }} SelectionSnapshot
 */
/**
 * @typedef {{
 *   getSignals?: (state: EditorState) => unknown,
 *   isReadOnly?: (state: EditorState) => boolean,
 *   isSourceView?: () => boolean,
 * }} SelectionSnapshotOptions
 */
/**
 * @typedef {{
 *   onSelectionChange: (snapshot: SelectionSnapshot) => void | PromiseLike<unknown>,
 *   getSignals?: (state: EditorState) => unknown,
 *   isReadOnly?: (state: EditorState) => boolean,
 *   isSourceView?: () => boolean,
 *   onError?: (error: unknown) => void,
 * }} SelectionHookOptions
 */

/** @type {PluginKey<SelectionSnapshot>} */
export const selectionHookKey = new PluginKey('selectionHook');

/**
 * @param {number} aFrom
 * @param {number} aTo
 * @param {number} bFrom
 * @param {number} bTo
 * @returns {boolean}
 */
function rangesOverlap(aFrom, aTo, bFrom, bTo) {
  if (aFrom === aTo) return bFrom <= aFrom && aFrom <= bTo;
  return aFrom < bTo && aTo > bFrom;
}

/**
 * @param {SelectionSignal} signal
 * @param {{ pos: number, nodeSize: number, contentSize: number } | undefined} range
 * @param {number} selFrom
 * @param {number} selTo
 * @returns {boolean}
 */
function signalOverlapsSelection(signal, range, selFrom, selTo) {
  if (!Number.isInteger(signal.from) || !Number.isInteger(signal.to)) return true;
  const rawFrom = /** @type {number} */ (signal.from);
  const rawTo = /** @type {number} */ (signal.to);
  const spanFrom = Math.min(rawFrom, rawTo);
  const spanTo = Math.max(rawFrom, rawTo);

  if (range) {
    const contentStart = range.pos + 1;
    const contentEnd = range.pos + range.nodeSize - 1;
    if (spanFrom >= contentStart && spanTo <= contentEnd) {
      return rangesOverlap(spanFrom, spanTo, selFrom, selTo);
    }
    if (spanFrom >= 0 && spanTo <= range.contentSize) {
      return rangesOverlap(contentStart + spanFrom, contentStart + spanTo, selFrom, selTo);
    }
  }
  return rangesOverlap(spanFrom, spanTo, selFrom, selTo);
}

/**
 * Deep value equality for plain signal values (objects, arrays, primitives).
 * @param {unknown} a
 * @param {unknown} b
 * @returns {boolean}
 */
function valuesEqual(a, b) {
  if (Object.is(a, b)) return true;
  if (!a || !b || typeof a !== 'object' || typeof b !== 'object') return false;
  if (Array.isArray(a) || Array.isArray(b)) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
    for (let i = 0; i < a.length; i += 1) {
      if (!valuesEqual(a[i], b[i])) return false;
    }
    return true;
  }
  const objA = /** @type {Record<string, unknown>} */ (a);
  const objB = /** @type {Record<string, unknown>} */ (b);
  const keysA = Object.keys(objA);
  const keysB = Object.keys(objB);
  if (keysA.length !== keysB.length) return false;
  for (const key of keysA) {
    if (!Object.prototype.hasOwnProperty.call(objB, key)) return false;
    if (!valuesEqual(objA[key], objB[key])) return false;
  }
  return true;
}

/**
 * @param {SelectionSnapshot} a
 * @param {SelectionSnapshot} b
 * @returns {boolean}
 */
function snapshotsEqual(a, b) {
  if (a === b) return true;
  if (
    a.empty !== b.empty ||
    a.from !== b.from ||
    a.to !== b.to ||
    a.text !== b.text ||
    a.canProposeRewrite !== b.canProposeRewrite ||
    a.nodeIds.length !== b.nodeIds.length ||
    a.signals.length !== b.signals.length
  ) {
    return false;
  }
  for (let i = 0; i < a.nodeIds.length; i += 1) {
    if (a.nodeIds[i] !== b.nodeIds[i]) return false;
  }
  for (let i = 0; i < a.signals.length; i += 1) {
    if (!valuesEqual(a.signals[i], b.signals[i])) return false;
  }
  return true;
}

/**
 * Compute a frozen selection snapshot for `state`: selection bounds, text, enclosing/spanned
 * block `nodeIds`, matching signals (in source order), and whether "propose rewrite" is enabled.
 * Never mutates the document, computes no combined quality score (I8), and makes zero network
 * calls (I9).
 *
 * @param {EditorState} state
 * @param {SelectionSnapshotOptions} [opts]
 * @returns {SelectionSnapshot}
 */
export function selectionSnapshot(state, opts = {}) {
  const { getSignals, isReadOnly, isSourceView } = opts;
  const { empty, from, to, $from } = state.selection;
  const text = empty ? '' : state.doc.textBetween(from, to, '\n');
  const readOnly = Boolean(isReadOnly ? isReadOnly(state) : false);
  const inSourceView = Boolean(isSourceView ? isSourceView() : false);
  const canProposeRewrite = !empty && text.trim().length > 0 && !readOnly && !inSourceView;

  /** @type {string[]} */
  const nodeIds = [];
  /** @type {Set<string>} */
  const seenIds = new Set();
  /** @type {Map<string, { pos: number, nodeSize: number, contentSize: number }>} */
  const nodeRanges = new Map();

  if (empty) {
    for (let d = $from.depth; d >= 0; d -= 1) {
      const node = $from.node(d);
      const id = node.attrs?.id;
      if (node.isBlock && typeof id === 'string' && id.length > 0) {
        nodeIds.push(id);
        seenIds.add(id);
        break;
      }
    }
  } else {
    state.doc.nodesBetween(from, to, (node, pos) => {
      const id = node.attrs?.id;
      if (node.isBlock && typeof id === 'string' && id.length > 0 && !seenIds.has(id)) {
        seenIds.add(id);
        nodeIds.push(id);
        nodeRanges.set(id, { pos, nodeSize: node.nodeSize, contentSize: node.content.size });
      }
      return undefined;
    });
  }

  /** @type {unknown} */
  let candidateSignals;
  if (typeof getSignals === 'function') {
    const raw = getSignals(state);
    candidateSignals = Array.isArray(raw) ? raw : [];
  } else {
    const overlayState = signalOverlayKey.getState(state);
    if (Array.isArray(overlayState?.signals)) {
      candidateSignals = overlayState.signals;
    } else if (Array.isArray(overlayState?.cachedGetSignals)) {
      candidateSignals = overlayState.cachedGetSignals;
    } else {
      candidateSignals = [];
    }
  }

  /** @type {SelectionSignal[]} */
  const signals = [];
  if (seenIds.size > 0) {
    for (const item of /** @type {SelectionSignal[]} */ (candidateSignals)) {
      if (!item || typeof item !== 'object') continue;
      if (typeof item.node_id !== 'string') continue;
      const rawId = item.node_id.trim();
      const baseId = rawId.replace(/::s\d+$/, '');
      const matchedId = seenIds.has(rawId) ? rawId : (baseId && seenIds.has(baseId) ? baseId : '');
      if (!matchedId) continue;
      if (empty || signalOverlapsSelection(item, nodeRanges.get(matchedId), from, to)) {
        signals.push(item);
      }
    }
  }

  return Object.freeze({
    empty: Boolean(empty),
    from,
    to,
    text,
    nodeIds: Object.freeze(nodeIds),
    signals: Object.freeze(signals),
    canProposeRewrite,
  });
}

/**
 * ProseMirror plugin observing selection changes and signal updates affecting the current
 * selection. Calls `onSelectionChange(snapshot)` only when the snapshot meaningfully changes.
 * Never mutates the document, never auto-requests proposals (UX-03), and never blocks typing
 * or selection dispatch (IA-03).
 *
 * @param {SelectionHookOptions} opts
 * @returns {Plugin<SelectionSnapshot>}
 */
export function selectionHookPlugin(opts) {
  if (!opts || typeof opts !== 'object' || typeof opts.onSelectionChange !== 'function') {
    throw new Error('selectionHookPlugin: onSelectionChange must be a function');
  }
  const { onSelectionChange, getSignals, isReadOnly, isSourceView, onError } = opts;
  if (getSignals !== undefined && typeof getSignals !== 'function') {
    throw new Error('selectionHookPlugin: getSignals must be a function when provided');
  }
  if (isReadOnly !== undefined && typeof isReadOnly !== 'function') {
    throw new Error('selectionHookPlugin: isReadOnly must be a function when provided');
  }
  if (isSourceView !== undefined && typeof isSourceView !== 'function') {
    throw new Error('selectionHookPlugin: isSourceView must be a function when provided');
  }
  if (onError !== undefined && typeof onError !== 'function') {
    throw new Error('selectionHookPlugin: onError must be a function when provided');
  }

  /** @param {unknown} error */
  const reportError = (error) => {
    if (onError) {
      try { onError(error); } catch { /* never propagate into ProseMirror dispatch */ }
    }
  };

  /** @param {SelectionSnapshot} snapshot */
  const emitChange = (snapshot) => {
    try {
      const result = /** @type {any} */ (onSelectionChange(snapshot));
      if (result && typeof result.then === 'function') {
        try { result.then(undefined, reportError); } catch (error) { reportError(error); }
      }
    } catch (error) {
      reportError(error);
    }
  };

  /** @type {SelectionSnapshotOptions} */
  const safeOpts = {
    ...(getSignals
      ? {
          getSignals: (state) => {
            try { return getSignals(state); } catch (error) { reportError(error); return []; }
          },
        }
      : {}),
    ...(isReadOnly
      ? {
          isReadOnly: (state) => {
            try { return Boolean(isReadOnly(state)); } catch (error) { reportError(error); return false; }
          },
        }
      : {}),
    ...(isSourceView
      ? {
          isSourceView: () => {
            try { return Boolean(isSourceView()); } catch (error) { reportError(error); return false; }
          },
        }
      : {}),
  };

  return new Plugin({
    key: selectionHookKey,
    state: {
      init(_config, state) {
        return selectionSnapshot(state, safeOpts);
      },
      apply(tr, prev, oldState, newState) {
        const overlayMeta = tr.getMeta(signalOverlayKey);
        const overlayChanged = Boolean(overlayMeta)
          || signalOverlayKey.getState(oldState) !== signalOverlayKey.getState(newState);

        if (!tr.selectionSet && !tr.docChanged && !overlayChanged && !getSignals && !isReadOnly && !isSourceView) {
          return prev;
        }

        let snapshotOpts = safeOpts;
        if (!getSignals && overlayMeta && Array.isArray(overlayMeta.signals)) {
          const currentOverlay = signalOverlayKey.getState(newState);
          if (currentOverlay?.signals !== overlayMeta.signals) {
            snapshotOpts = { ...safeOpts, getSignals: () => overlayMeta.signals };
          }
        }

        const next = selectionSnapshot(newState, snapshotOpts);
        if (snapshotsEqual(prev, next)) return prev;
        emitChange(next);
        return next;
      },
    },
  });
}
