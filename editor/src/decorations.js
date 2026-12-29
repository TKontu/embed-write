// @ts-check
// RE-01: decorations built from analysis signals through a ProseMirror DecorationSet.
// Only data attributes and classes are emitted; no colours or styles (colour comes from the fixed
// genre legend, LG-01/LG-02, never computed here). Unwired by design until the overlay selector
// (RE-10) / app shell provides signals; createEditor does not install the plugin.
import { Decoration, DecorationSet } from '@milkdown/prose/view';
import { Plugin, PluginKey } from '@milkdown/prose/state';
import { keydownHandler } from '@milkdown/prose/keymap';

const LAYERS = new Set(['provisional', 'confirmed']);
// RE-08: confidence below this renders weak (a weaker mark via signals.css, the text unchanged). Rendering words only (I8).
export const DEFAULT_WEAK_BELOW = 0.5;
// RE-10: overlay selector; one overlay at a time. A signal without `overlay` belongs to 'moves'.
export const OVERLAYS = Object.freeze(['moves', 'register', 'support', 'redundancy', 'topic']);
export const DEFAULT_OVERLAY = 'moves';
// RE-09: granularity toggle; one level at a time. A signal without `level` is 'paragraph'.
export const GRANULARITIES = Object.freeze(['section', 'paragraph', 'sentence']);
export const DEFAULT_GRANULARITY = 'paragraph';
// RE-05: how a passage does not fit the pattern; a pattern fit, never a fault (I8). Shown by the underline's
// shape (signals.css). Unwired by design: no producer sets `fit` until the placement, register and support layers do.
export const FITS = Object.freeze(['out-of-place', 'off-register', 'unsupported']);
/**
 * RE-03: section-level margin-ribbon move-sequence markers (`missing`, `misplaced`, `foreign`).
 * Unwired from any live producer by design until G-05 structure-model sequence markers are unparked (D-195).
 */
export const SECTION_MARKERS = Object.freeze(['missing', 'misplaced', 'foreign']);
// RE-02: default document-position margin around the visible viewport window.
// Unwired by design until AP-01 / app shell binds scroll viewport coordinates to setSignalViewport.
export const DEFAULT_VIEWPORT_MARGIN = 2000;
/**
 * @typedef {{ from: number, to: number, margin?: number }} ViewportInput
 * @typedef {{ from: number, to: number, margin: number }} Viewport
 */
/** @param {unknown} viewport @param {boolean} [allowNull] @returns {Viewport | null} */
const checkViewport = (viewport, allowNull = false) => {
  if (viewport === null) {
    if (allowNull) return null;
    throw new Error('viewport must be an object { from, to, margin? }: null');
  }
  if (!viewport || typeof viewport !== 'object' || Array.isArray(viewport)) {
    throw new Error(`viewport must be an object { from, to, margin? }: ${viewport}`);
  }
  const v = /** @type {Record<string, unknown>} */ (viewport);
  if (typeof v.from !== 'number' || !Number.isInteger(v.from) || v.from < 0) {
    throw new Error(`viewport.from must be a non-negative integer: ${v.from}`);
  }
  if (typeof v.to !== 'number' || !Number.isInteger(v.to) || v.to < 0) {
    throw new Error(`viewport.to must be a non-negative integer: ${v.to}`);
  }
  if (v.from > v.to) {
    throw new Error(`viewport.from (${v.from}) must be <= viewport.to (${v.to})`);
  }
  const margin = v.margin === undefined ? DEFAULT_VIEWPORT_MARGIN : v.margin;
  if (typeof margin !== 'number' || !Number.isInteger(margin) || margin < 0) {
    throw new Error(`viewport.margin must be a non-negative integer: ${margin}`);
  }
  return { from: v.from, to: v.to, margin };
};

/**
 * RE-02: validate `{ from, to, margin? }`, expand `[from - margin, to + margin]`, and clamp cleanly
 * to `[0, doc.content.size]`. Unwired by design until AP-01 / app shell binds scroll viewport coordinates.
 * @param {import('prosemirror-model').Node} doc
 * @param {ViewportInput} viewport
 * @returns {Viewport}
 */
export function normalizeViewport(doc, viewport) {
  const { from, to, margin } = /** @type {Viewport} */ (checkViewport(viewport, false));
  const size = doc.content.size;
  const winFrom = Math.max(0, Math.min(size, from - margin));
  const winTo = Math.max(winFrom, Math.min(size, to + margin));
  return { from: winFrom, to: winTo, margin };
}
/** @param {unknown} name @param {string} what @returns {string} */
const checkGranularity = (name, what) => {
  if (typeof name !== 'string' || !GRANULARITIES.includes(name)) throw new Error(`${what} must be one of ${GRANULARITIES.join(', ')}: ${name}`);
  return name;
};
/** @param {unknown} name @param {string} what @returns {string} */
const checkOverlay = (name, what) => {
  if (typeof name !== 'string' || !OVERLAYS.includes(name)) throw new Error(`${what} must be one of ${OVERLAYS.join(', ')}: ${name}`);
  return name;
};
/** @param {unknown} fit @returns {string | undefined} undefined when the signal carries no fit */
const checkFit = (fit) => {
  if (fit !== undefined && (typeof fit !== 'string' || !FITS.includes(fit))) throw new Error(`signal fit must be one of ${FITS.join(', ')}: ${fit}`);
  return fit;
};
/** @param {unknown} marker @returns {string | undefined} undefined when the signal carries no marker */
const checkMarker = (marker) => {
  if (marker !== undefined && (typeof marker !== 'string' || !SECTION_MARKERS.includes(marker))) {
    throw new RangeError(`signal marker must be one of ${SECTION_MARKERS.join(', ')}: ${marker}`);
  }
  return marker;
};

/** @param {{ layer: unknown, confidence: unknown }} s */
const checkSignalValues = (s) => {
  if (!LAYERS.has(/** @type {string} */ (s.layer))) throw new Error(`signal layer must be provisional or confirmed: ${s.layer}`);
  const c = s.confidence;
  if (typeof c !== 'number' || !Number.isFinite(c) || c < 0 || c > 1) {
    throw new Error(`signal confidence must be a finite number in [0,1]: ${c}`);
  }
};

/** @param {Signal[]} signals @returns {Map<string, Signal[]>} */
const stripSentenceSuffix = (id) => (typeof id === 'string' ? id.trim().replace(/::s\d+$/, '') : '');

const indexSignals = (signals) => {
  if (!Array.isArray(signals)) throw new Error('signals must be an array');
  /** @type {Map<string, Signal[]>} */
  const byNodeId = new Map();
  for (const s of signals) {
    checkSignalValues(s);
    checkFit(s.fit);
    checkMarker(s.marker);
    checkOverlay(s.overlay === undefined ? DEFAULT_OVERLAY : s.overlay, 'signal overlay');
    checkGranularity(s.level === undefined ? DEFAULT_GRANULARITY : s.level, 'signal level');
    let list = byNodeId.get(s.node_id);
    if (!list) { list = []; byNodeId.set(s.node_id, list); }
    list.push(s);
    const baseId = stripSentenceSuffix(s.node_id);
    if (baseId && baseId !== s.node_id) {
      let baseList = byNodeId.get(baseId);
      if (!baseList) { baseList = []; byNodeId.set(baseId, baseList); }
      baseList.push(s);
    }
  }
  return byNodeId;
};

/**
 * @param {number} pos
 * @param {number} size
 * @param {Signal} s
 * @param {number} weakBelow
 * @param {string} overlay
 * @param {string} level
 * @param {string | undefined} fit
 * @param {string | undefined} marker
 */
const makeDecoration = (pos, size, s, weakBelow, overlay, level, fit, marker) => {
  const strength = s.confidence < weakBelow ? 'weak' : 'strong';
  return Decoration.node(pos, pos + size, {
    'data-signal-kind': String(s.kind),
    'data-signal-layer': s.layer,
    'data-signal-confidence': String(s.confidence),
    'data-signal-strength': strength,
    'data-signal-overlay': overlay,
    'data-signal-level': level,
    ...(fit === undefined ? {} : { 'data-signal-fit': fit }),
    ...(marker === undefined ? {} : { 'data-signal-marker': marker }),
    class: `signal signal-${s.layer} signal-${strength}`,
  });
};

/**
 * @typedef {{ node_id: string, kind: string, confidence: number, layer: string, overlay?: string, level?: string, fit?: string, marker?: 'missing' | 'misplaced' | 'foreign' }} Signal
 * @param {import('prosemirror-model').Node} doc
 * @param {Signal[]} signals
 * @param {{ weakBelow?: number, overlay?: string, granularity?: string, viewport?: ViewportInput | null, signalIndex?: Map<string, Signal[]> | null }} [opts]
 *   overlay / granularity: decorate only that overlay's / level's signals (all when absent).
 *   viewport: RE-02 visible range `{ from, to, margin? }`; when provided, traverses only `[winFrom, winTo]`
 *   via `doc.nodesBetween` in O(visible nodes). Whole-document behavior is preserved when omitted or null.
 * @returns {DecorationSet}
 */
export function signalDecorations(doc, signals, opts = {}) {
  const weakBelow = opts.weakBelow === undefined ? DEFAULT_WEAK_BELOW : opts.weakBelow;
  if (typeof weakBelow !== 'number' || !Number.isFinite(weakBelow) || weakBelow < 0 || weakBelow > 1) {
    throw new Error(`weakBelow must be a finite number in [0,1]: ${weakBelow}`);
  }
  const only = opts.overlay === undefined ? undefined : checkOverlay(opts.overlay, 'overlay');
  const onlyLevel = opts.granularity === undefined ? undefined : checkGranularity(opts.granularity, 'granularity');
  if (opts.signalIndex !== undefined && opts.signalIndex !== null && !(opts.signalIndex instanceof Map)) {
    throw new TypeError(`signalIndex must be a Map: ${opts.signalIndex}`);
  }
  if (opts.viewport !== undefined && opts.viewport !== null) {
    const { from: winFrom, to: winTo } = normalizeViewport(doc, opts.viewport);
    const index = opts.signalIndex !== undefined && opts.signalIndex !== null
      ? opts.signalIndex
      : indexSignals(signals);
    /** @type {Decoration[]} */
    const decos = [];
    /** @type {Set<string>} */
    const seenIds = new Set();
    doc.nodesBetween(winFrom, winTo, (node, pos) => {
      const id = node.attrs.id;
      if (typeof id === 'string' && !seenIds.has(id)) {
        seenIds.add(id);
        const list = index.get(id);
        if (list) {
          for (const s of list) {
            checkSignalValues(s);
            const fit = checkFit(s.fit);
            const marker = checkMarker(s.marker);
            const overlay = checkOverlay(s.overlay === undefined ? DEFAULT_OVERLAY : s.overlay, 'signal overlay');
            if (only !== undefined && overlay !== only) continue;
            const level = checkGranularity(s.level === undefined ? DEFAULT_GRANULARITY : s.level, 'signal level');
            if (onlyLevel !== undefined && level !== onlyLevel) continue;
            decos.push(makeDecoration(pos, node.nodeSize, s, weakBelow, overlay, level, fit, marker));
          }
        }
      }
      if (node.isTextblock) return false;
      return undefined;
    });
    return DecorationSet.create(doc, decos);
  }
  /** @type {Map<string, { pos: number, size: number }>} */
  const byId = new Map();
  doc.descendants((node, pos) => {
    const id = node.attrs.id;
    if (typeof id === 'string' && !byId.has(id)) byId.set(id, { pos, size: node.nodeSize });
  });
  const decos = [];
  for (const s of signals) {
    checkSignalValues(s);
    const fit = checkFit(s.fit);
    const marker = checkMarker(s.marker);
    const overlay = checkOverlay(s.overlay === undefined ? DEFAULT_OVERLAY : s.overlay, 'signal overlay');
    if (only !== undefined && overlay !== only) continue;
    const level = checkGranularity(s.level === undefined ? DEFAULT_GRANULARITY : s.level, 'signal level');
    if (onlyLevel !== undefined && level !== onlyLevel) continue;
    const hit = byId.get(s.node_id) ?? byId.get(stripSentenceSuffix(s.node_id));
    if (!hit) continue;
    decos.push(makeDecoration(hit.pos, hit.size, s, weakBelow, overlay, level, fit, marker));
  }
  return DecorationSet.create(doc, decos);
}

// RE-11: overlay off is a first-class plugin state, toggled by one shortcut. Unwired by design until
// RE-10 / the app shell installs signalDecorationsPlugin.
export const DEFAULT_OFF_SHORTCUT = 'Mod-Shift-o';
const RESERVED = new Set(['mod-shift-p']); // UX-03 proposal request (request.js)
/** @type {PluginKey<{ on: boolean, overlay: string, granularity: string, viewport: Viewport | null, signals?: Signal[], signalIndex?: Map<string, Signal[]>, cachedGetSignals?: Signal[], decorations?: DecorationSet }>} */
export const signalOverlayKey = new PluginKey('signalOverlay');

/** @param {import('prosemirror-state').EditorState} state @returns {boolean} */
export function isSignalOverlayOn(state) {
  const s = signalOverlayKey.getState(state);
  return !!(s && s.on);
}

/** @param {import('prosemirror-state').EditorState} state @returns {string | undefined} */
export function selectedSignalOverlay(state) {
  const s = signalOverlayKey.getState(state);
  return s ? s.overlay : undefined;
}

/**
 * RE-10: build a ProseMirror command selecting overlay `name` (throws on an unknown name).
 * @param {string} name
 * @returns {(state: import('prosemirror-state').EditorState, dispatch?: (tr: import('prosemirror-state').Transaction) => void) => boolean}
 */
export function setSignalOverlay(name) {
  return updateSignalOverlay({ overlay: name });
}

/** @param {import('prosemirror-state').EditorState} state @returns {string | undefined} */
export function selectedSignalGranularity(state) {
  const s = signalOverlayKey.getState(state);
  return s ? s.granularity : undefined;
}

/**
 * RE-09: build a ProseMirror command selecting granularity `name` (throws on an unknown name).
 * Preserves on/off and the selected overlay.
 * @param {string} name
 * @returns {(state: import('prosemirror-state').EditorState, dispatch?: (tr: import('prosemirror-state').Transaction) => void) => boolean}
 */
export function setSignalGranularity(name) {
  return updateSignalOverlay({ granularity: name });
}

/**
 * ProseMirror command: flip the overlay on/off.
 * @param {import('prosemirror-state').EditorState} state
 * @param {(tr: import('prosemirror-state').Transaction) => void} [dispatch]
 * @returns {boolean}
 */
export function toggleSignalOverlay(state, dispatch) {
  const s = signalOverlayKey.getState(state);
  if (!s) return false;
  return updateSignalOverlay({ on: !s.on })(state, dispatch);
}

/**
 * IA-02: build a ProseMirror command storing analysis results `signals` in the signalOverlayKey plugin
 * state. The transaction carries only plugin meta (no steps), so the document is never changed;
 * on/off, overlay and granularity are preserved. Signals are validated (layer, confidence, fit,
 * overlay, level) here, before any dispatch; the array is copied. Once set, decorations come from the stored
 * signals instead of the plugin's getSignals. Unwired by design until IA-01 (request results) and
 * RE-10 / the app shell install the plugin.
 * @param {Signal[]} signals
 * @returns {(state: import('prosemirror-state').EditorState, dispatch?: (tr: import('prosemirror-state').Transaction) => void) => boolean}
 */
export function setSignals(signals) {
  return updateSignalOverlay({ signals });
}

/**
 * RE-02: return the active viewport `{ from, to, margin }`, `null` when whole-doc, or `undefined`
 * when the plugin is not installed. Unwired by design until AP-01 / app shell binds scroll viewport
 * coordinates to `setSignalViewport`.
 * @param {import('prosemirror-state').EditorState} state
 * @returns {Viewport | null | undefined}
 */
export function selectedSignalViewport(state) {
  const s = signalOverlayKey.getState(state);
  return s ? s.viewport : undefined;
}

/**
 * RE-02: build a ProseMirror command updating the visible viewport `{ from, to, margin? }` (or
 * `null` to restore whole-document decorations). Rebuilds in O(visible nodes) using the plugin's
 * cached `signalIndex`. Unwired by design until AP-01 / app shell binds scroll viewport coordinates
 * to `setSignalViewport`.
 * @param {ViewportInput | null} viewport
 * @returns {(state: import('prosemirror-state').EditorState, dispatch?: (tr: import('prosemirror-state').Transaction) => void) => boolean}
 */
export function setSignalViewport(viewport) {
  const clean = checkViewport(viewport, true);
  return updateSignalOverlay({ viewport: clean });
}

/** @param {unknown} signals @returns {Signal[]} validated copy */
const checkSignals = (signals) => {
  if (!Array.isArray(signals)) throw new Error('signals must be an array');
  for (const s of signals) {
    checkSignalValues(s);
    checkFit(s.fit);
    checkMarker(s.marker);
    checkOverlay(s.overlay === undefined ? DEFAULT_OVERLAY : s.overlay, 'signal overlay');
    checkGranularity(s.level === undefined ? DEFAULT_GRANULARITY : s.level, 'signal level');
  }
  return signals.slice();
};

const PATCH_KEYS = new Set(['on', 'overlay', 'granularity', 'signals', 'viewport']);

/**
 * FP-01 / RE-02: build a ProseMirror command applying several overlay settings in exactly one transaction
 * (one meta, so one DecorationSet rebuild). `patch` may hold any of on (boolean), overlay,
 * granularity, signals, and viewport (`{ from, to, margin? } | null`), validated like the single-setting
 * commands; unknown keys or invalid values throw here, before any dispatch. Settings absent from the patch
 * are preserved. Unwired by design until the app shell (AP-01 / RE-10) installs signalDecorationsPlugin.
 * @param {{ on?: boolean, overlay?: string, granularity?: string, signals?: Signal[], viewport?: ViewportInput | null }} patch
 * @returns {(state: import('prosemirror-state').EditorState, dispatch?: (tr: import('prosemirror-state').Transaction) => void) => boolean}
 */
export function updateSignalOverlay(patch) {
  if (!patch || typeof patch !== 'object' || Array.isArray(patch)) throw new Error('patch must be an object');
  for (const k of Object.keys(patch)) if (!PATCH_KEYS.has(k)) throw new Error(`unknown overlay setting: ${k}`);
  /** @type {{ on?: boolean, overlay?: string, granularity?: string, signals?: Signal[], viewport?: Viewport | null }} */
  const clean = {};
  if (patch.on !== undefined) {
    if (typeof patch.on !== 'boolean') throw new Error(`on must be a boolean: ${patch.on}`);
    clean.on = patch.on;
  }
  if (patch.overlay !== undefined) clean.overlay = checkOverlay(patch.overlay, 'overlay');
  if (patch.granularity !== undefined) clean.granularity = checkGranularity(patch.granularity, 'granularity');
  if (patch.signals !== undefined) clean.signals = checkSignals(patch.signals);
  if (patch.viewport !== undefined) clean.viewport = checkViewport(patch.viewport, true);
  const keys = Object.keys(clean);
  const viewportOnly = keys.length === 1 && keys[0] === 'viewport';
  return (state, dispatch) => {
    const s = signalOverlayKey.getState(state);
    if (!s) return false;
    if (dispatch) dispatch(state.tr.setMeta(signalOverlayKey, { ...s, ...clean, _viewportOnly: viewportOnly }));
    return true;
  };
}

/**
 * FP-01 / RE-02: the DecorationSet and signalIndex are kept in plugin state. Decorations are rebuilt
 * only on init and when a signalOverlayKey meta arrives; any other transaction maps decorations and
 * stored viewport bounds through `tr.mapping`, so a keystroke costs O(decorations) and never re-reads
 * signals. When a viewport is active, `setSignalViewport` rebuilds in O(visible nodes) using the cached
 * `signalIndex`. props.decorations returns the stored set.
 * @param {() => Signal[]} getSignals used while no signals were stored by setSignals; read only at a
 *   rebuild (init or non-viewport overlay meta), not per view update or viewport scroll
 * @param {{ weakBelow?: number, initiallyOn?: boolean, offShortcut?: string, initialOverlay?: string, initialGranularity?: string, initialViewport?: ViewportInput | null }} [opts]
 * @returns {Plugin}
 */
export function signalDecorationsPlugin(getSignals, opts = {}) {
  const initiallyOn = opts.initiallyOn === undefined ? true : opts.initiallyOn;
  if (typeof initiallyOn !== 'boolean') throw new Error(`initiallyOn must be a boolean: ${initiallyOn}`);
  const shortcut = opts.offShortcut === undefined ? DEFAULT_OFF_SHORTCUT : opts.offShortcut;
  if (typeof shortcut !== 'string' || !shortcut || RESERVED.has(shortcut.toLowerCase())) {
    throw new Error(`offShortcut must be a non-empty string other than Mod-Shift-p: ${shortcut}`);
  }
  const initialOverlay = checkOverlay(opts.initialOverlay === undefined ? DEFAULT_OVERLAY : opts.initialOverlay, 'initialOverlay');
  const initialGranularity = checkGranularity(
    opts.initialGranularity === undefined ? DEFAULT_GRANULARITY : opts.initialGranularity, 'initialGranularity');
  const initialViewport = opts.initialViewport === undefined ? null : checkViewport(opts.initialViewport, true);
  const { weakBelow } = opts;
  /**
   * @param {import('prosemirror-model').Node} doc
   * @param {{ on: boolean, overlay: string, granularity: string, viewport: Viewport | null, signals?: Signal[], signalIndex?: Map<string, Signal[]>, cachedGetSignals?: Signal[], decorations?: DecorationSet, _viewportOnly?: boolean }} v
   * @param {{ on: boolean, overlay: string, granularity: string, viewport: Viewport | null, signals?: Signal[], signalIndex?: Map<string, Signal[]>, cachedGetSignals?: Signal[], decorations?: DecorationSet } | null} prev
   */
  const build = (doc, v, prev) => {
    const { decorations: _old, signalIndex: _oldIdx, cachedGetSignals: _oldGet, _viewportOnly, ...rest } = v;
    if (!rest.on) {
      let signalIndex = prev ? prev.signalIndex : undefined;
      if (rest.signals !== undefined && (!prev || rest.signals !== prev.signals)) {
        signalIndex = indexSignals(rest.signals);
      }
      return {
        ...rest,
        signalIndex,
        cachedGetSignals: rest.signals === undefined ? (prev ? prev.cachedGetSignals : undefined) : undefined,
        decorations: DecorationSet.empty,
      };
    }
    /** @type {Signal[]} */
    let activeSignals;
    /** @type {Map<string, Signal[]>} */
    let signalIndex;
    if (rest.signals !== undefined) {
      activeSignals = rest.signals;
      signalIndex = prev && prev.signals === rest.signals && prev.signalIndex
        ? prev.signalIndex
        : indexSignals(rest.signals);
    } else if (_viewportOnly && prev && prev.signalIndex) {
      signalIndex = prev.signalIndex;
      activeSignals = prev.cachedGetSignals ?? [];
    } else {
      activeSignals = getSignals();
      signalIndex = indexSignals(activeSignals);
    }
    const decorations = signalDecorations(doc, activeSignals, {
      weakBelow,
      overlay: rest.overlay,
      granularity: rest.granularity,
      viewport: rest.viewport,
      signalIndex,
    });
    return {
      ...rest,
      signalIndex,
      cachedGetSignals: rest.signals === undefined ? activeSignals : undefined,
      decorations,
    };
  };
  return new Plugin({
    key: signalOverlayKey,
    state: {
      init: (_config, state) => build(state.doc, {
        on: initiallyOn,
        overlay: initialOverlay,
        granularity: initialGranularity,
        viewport: initialViewport,
      }, null),
      apply: (tr, prev) => {
        const meta = tr.getMeta(signalOverlayKey);
        if (meta) return build(tr.doc, meta, prev);
        if (!tr.docChanged) return prev;
        let viewport = prev.viewport;
        if (viewport !== null) {
          const maxPos = tr.doc.content.size;
          const mappedFrom = Math.max(0, Math.min(maxPos, tr.mapping.map(viewport.from, -1)));
          const mappedTo = Math.max(mappedFrom, Math.min(maxPos, tr.mapping.map(viewport.to, 1)));
          viewport = { from: mappedFrom, to: mappedTo, margin: viewport.margin };
        }
        const decorations = prev.decorations ? prev.decorations.map(tr.mapping, tr.doc) : prev.decorations;
        return { ...prev, viewport, decorations };
      },
    },
    props: {
      decorations: (state) => signalOverlayKey.getState(state)?.decorations ?? DecorationSet.empty,
      handleKeyDown: keydownHandler({ [shortcut]: toggleSignalOverlay }),
    },
  });
}
