// @ts-check
// RE-12: on demand, which blocks a machine wrote and which of those were edited since, from docmodel's
// provenance (SL-03). Only an attribute is emitted; the look is provenance-marks.css. The marks say who wrote
// the text, never how good or right it is (I8). Unwired by design: createEditor does not install the plugin; the
// app shell does (AP-01), once a producer of machine text exists (AD-06).
import { Decoration, DecorationSet } from '@milkdown/prose/view';
import { Plugin, PluginKey } from '@milkdown/prose/state';
import { keydownHandler } from '@milkdown/prose/keymap';
import { currentProvenance, provenanceKey } from 'docmodel';

/** @typedef {import('prosemirror-state').EditorState} EditorState */
/** @typedef {{ on: boolean, decorations: DecorationSet }} Marks */

/** Provisional. */
export const DEFAULT_PROVENANCE_SHORTCUT = 'Mod-Shift-h';
/** With Mod-Shift: overlay off (decorations.js), proposal request (request.js), the demo's source view. */
const TAKEN = new Set(['o', 'p', 'm']);
/** @type {PluginKey<Marks>} */
export const provenanceMarksKey = new PluginKey('provenanceMarks');

/** Whether a shortcut is one of the taken ones, in any spelling the keymap reads as it. @param {string} shortcut */
function isTaken(shortcut) {
  const parts = shortcut.split('-');
  const key = parts.pop() ?? '';
  const mods = new Set(parts.map((m) => m.toLowerCase()));
  const shift = mods.delete('shift') || mods.delete('s') || key !== key.toLowerCase();
  const alt = mods.has('alt') || mods.has('a');
  return shift && !alt && mods.size > 0 && TAKEN.has(key.toLowerCase());
}

/**
 * One node decoration per textblock that has a machine entry of its own. An entry on a container (list, quote,
 * table) is not drawn and not passed down: provenance is per node. One pass over the document.
 * @param {EditorState} state @returns {DecorationSet}
 */
export function provenanceDecorations(state) {
  const kinds = new Map(currentProvenance(state).map((e) => [e.node, e.kind]));
  if (!kinds.size) return DecorationSet.empty;
  /** @type {Decoration[]} */
  const decos = [];
  state.doc.descendants((node, pos) => {
    if (!node.isTextblock) return true;
    const kind = kinds.get(node.attrs.id);
    if (kind) decos.push(Decoration.node(pos, pos + node.nodeSize, { 'data-provenance': kind }));
    return false;
  });
  return DecorationSet.create(state.doc, decos);
}

/** @param {EditorState} state @returns {boolean} */
export function areProvenanceMarksOn(state) {
  return provenanceMarksKey.getState(state)?.on === true;
}

/**
 * ProseMirror command: turn the marks on or off. The transaction carries plugin meta only, no step.
 * @param {EditorState} state @param {(tr: import('prosemirror-state').Transaction) => void} [dispatch]
 * @returns {boolean} false when the plugin is not installed
 */
export function toggleProvenanceMarks(state, dispatch) {
  const marks = provenanceMarksKey.getState(state);
  if (!marks) return false;
  if (dispatch) dispatch(state.tr.setMeta(provenanceMarksKey, { on: !marks.on }));
  return true;
}

/**
 * Goes after provenancePlugin in the plugin list, so that it reads the provenance of the same transaction;
 * without that plugin it shows nothing. On, the decorations are built anew at each document change and each
 * provenance transaction; off, nothing is built.
 * @param {{ initiallyOn?: boolean, shortcut?: string }} [opts]
 * @returns {Plugin}
 */
export function provenanceMarksPlugin(opts = {}) {
  const { initiallyOn = false, shortcut = DEFAULT_PROVENANCE_SHORTCUT } = opts;
  if (typeof initiallyOn !== 'boolean') throw new Error(`initiallyOn must be a boolean: ${initiallyOn}`);
  if (typeof shortcut !== 'string' || !shortcut || isTaken(shortcut)) {
    throw new Error(`shortcut must be a non-empty string other than Mod-Shift-o, -p and -m: ${shortcut}`);
  }
  const marks = (/** @type {boolean} */ on, /** @type {EditorState} */ state) => ({ on, decorations: on ? provenanceDecorations(state) : DecorationSet.empty });
  return new Plugin({
    key: provenanceMarksKey,
    state: {
      init: (_config, state) => marks(initiallyOn, state),
      apply: (tr, prev, _old, state) => {
        const meta = tr.getMeta(provenanceMarksKey);
        if (meta) return marks(meta.on, state);
        return prev.on && (tr.docChanged || tr.getMeta(provenanceKey)) ? marks(true, state) : prev;
      },
    },
    props: {
      decorations: (state) => provenanceMarksKey.getState(state)?.decorations,
      handleKeyDown: keydownHandler({ [shortcut]: toggleProvenanceMarks }),
    },
  });
}
