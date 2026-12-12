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

/** @param {{ layer: unknown, confidence: unknown }} s */
const checkSignalValues = (s) => {
  if (!LAYERS.has(/** @type {string} */ (s.layer))) throw new Error(`signal layer must be provisional or confirmed: ${s.layer}`);
  const c = s.confidence;
  if (typeof c !== 'number' || !Number.isFinite(c) || c < 0 || c > 1) {
    throw new Error(`signal confidence must be a finite number in [0,1]: ${c}`);
  }
};

/**
 * @typedef {{ node_id: string, kind: string, confidence: number, layer: string, overlay?: string, level?: string, fit?: string }} Signal
 * @param {import('prosemirror-model').Node} doc
 * @param {Signal[]} signals
 * @param {{ weakBelow?: number, overlay?: string, granularity?: string }} [opts] overlay / granularity: decorate only
 *   that overlay's / level's signals (all when absent)
 * @returns {DecorationSet}
 */
export function signalDecorations(doc, signals, opts = {}) {
  const weakBelow = opts.weakBelow === undefined ? DEFAULT_WEAK_BELOW : opts.weakBelow;
  if (typeof weakBelow !== 'number' || !Number.isFinite(weakBelow) || weakBelow < 0 || weakBelow > 1) {
    throw new Error(`weakBelow must be a finite number in [0,1]: ${weakBelow}`);
  }
  const only = opts.overlay === undefined ? undefined : checkOverlay(opts.overlay, 'overlay');
  const onlyLevel = opts.granularity === undefined ? undefined : checkGranularity(opts.granularity, 'granularity');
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
    const c = s.confidence;
    const overlay = checkOverlay(s.overlay === undefined ? DEFAULT_OVERLAY : s.overlay, 'signal overlay');
    if (only !== undefined && overlay !== only) continue;
    const level = checkGranularity(s.level === undefined ? DEFAULT_GRANULARITY : s.level, 'signal level');
    if (onlyLevel !== undefined && level !== onlyLevel) continue;
    const hit = byId.get(s.node_id);
    if (!hit) continue;
    const strength = c < weakBelow ? 'weak' : 'strong';
    decos.push(Decoration.node(hit.pos, hit.pos + hit.size, {
      'data-signal-kind': String(s.kind),
      'data-signal-layer': s.layer,
      'data-signal-confidence': String(c),
      'data-signal-strength': strength,
      'data-signal-overlay': overlay,
      'data-signal-level': level,
      ...(fit === undefined ? {} : { 'data-signal-fit': fit }),
      class: `signal signal-${s.layer} signal-${strength}`,
    }));
  }
  return DecorationSet.create(doc, decos);
}

// RE-11: overlay off is a first-class plugin state, toggled by one shortcut. Unwired by design until
// RE-10 / the app shell installs signalDecorationsPlugin.
export const DEFAULT_OFF_SHORTCUT = 'Mod-Shift-o';
const RESERVED = new Set(['mod-shift-p']); // UX-03 proposal request (request.js)
/** @type {PluginKey<{ on: boolean, overlay: string, granularity: string, signals?: Signal[], decorations?: DecorationSet }>} */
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

/** @param {unknown} signals @returns {Signal[]} validated copy */
const checkSignals = (signals) => {
  if (!Array.isArray(signals)) throw new Error('signals must be an array');
  for (const s of signals) {
    checkSignalValues(s);
    checkFit(s.fit);
    checkOverlay(s.overlay === undefined ? DEFAULT_OVERLAY : s.overlay, 'signal overlay');
    checkGranularity(s.level === undefined ? DEFAULT_GRANULARITY : s.level, 'signal level');
  }
  return signals.slice();
};

const PATCH_KEYS = new Set(['on', 'overlay', 'granularity', 'signals']);

/**
 * FP-01: build a ProseMirror command applying several overlay settings in exactly one transaction
 * (one meta, so one DecorationSet rebuild). `patch` may hold any of on (boolean), overlay,
 * granularity and signals, validated like the single-setting commands; unknown keys or invalid
 * values throw here, before any dispatch. Settings absent from the patch are preserved.
 * Unwired by design until the app shell (AP-01 / RE-10) installs signalDecorationsPlugin.
 * @param {{ on?: boolean, overlay?: string, granularity?: string, signals?: Signal[] }} patch
 * @returns {(state: import('prosemirror-state').EditorState, dispatch?: (tr: import('prosemirror-state').Transaction) => void) => boolean}
 */
export function updateSignalOverlay(patch) {
  if (!patch || typeof patch !== 'object' || Array.isArray(patch)) throw new Error('patch must be an object');
  for (const k of Object.keys(patch)) if (!PATCH_KEYS.has(k)) throw new Error(`unknown overlay setting: ${k}`);
  /** @type {{ on?: boolean, overlay?: string, granularity?: string, signals?: Signal[] }} */
  const clean = {};
  if (patch.on !== undefined) {
    if (typeof patch.on !== 'boolean') throw new Error(`on must be a boolean: ${patch.on}`);
    clean.on = patch.on;
  }
  if (patch.overlay !== undefined) clean.overlay = checkOverlay(patch.overlay, 'overlay');
  if (patch.granularity !== undefined) clean.granularity = checkGranularity(patch.granularity, 'granularity');
  if (patch.signals !== undefined) clean.signals = checkSignals(patch.signals);
  return (state, dispatch) => {
    const s = signalOverlayKey.getState(state);
    if (!s) return false;
    if (dispatch) dispatch(state.tr.setMeta(signalOverlayKey, { ...s, ...clean }));
    return true;
  };
}

/**
 * FP-01: the DecorationSet is kept in plugin state (`decorations`). It is rebuilt only on init and
 * when a signalOverlayKey meta arrives; any other transaction maps it through `tr.mapping`, so a
 * keystroke costs O(decorations) and never re-reads signals. props.decorations returns the stored set.
 * @param {() => Signal[]} getSignals used while no signals were stored by setSignals; read only at a
 *   rebuild (init or overlay meta), not per view update — a changed getSignals result shows only
 *   after the next overlay meta
 * @param {{ weakBelow?: number, initiallyOn?: boolean, offShortcut?: string, initialOverlay?: string, initialGranularity?: string }} [opts]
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
  const { weakBelow } = opts;
  /** @param {import('prosemirror-model').Node} doc @param {{ on: boolean, overlay: string, granularity: string, signals?: Signal[], decorations?: DecorationSet }} v */
  const build = (doc, v) => {
    const { decorations: _old, ...rest } = v;
    const decorations = rest.on
      ? signalDecorations(doc, rest.signals ?? getSignals(), { weakBelow, overlay: rest.overlay, granularity: rest.granularity })
      : DecorationSet.empty;
    return { ...rest, decorations };
  };
  return new Plugin({
    key: signalOverlayKey,
    state: {
      init: (_config, state) => build(state.doc, { on: initiallyOn, overlay: initialOverlay, granularity: initialGranularity }),
      apply: (tr, prev) => {
        const meta = tr.getMeta(signalOverlayKey);
        if (meta) return build(tr.doc, meta);
        if (!tr.docChanged || !prev.decorations) return prev;
        return { ...prev, decorations: prev.decorations.map(tr.mapping, tr.doc) };
      },
    },
    props: {
      decorations: (state) => signalOverlayKey.getState(state)?.decorations ?? DecorationSet.empty,
      handleKeyDown: keydownHandler({ [shortcut]: toggleSignalOverlay }),
    },
  });
}
