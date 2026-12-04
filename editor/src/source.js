// @ts-check
// ED-04: source view toggle. The textarea holds raw Markdown; docmodel's parseMarkdown and
// serializeMarkdown stay the only conversion (architecture I1). Production caller: createEditor.
import { buildSidecar, parseMarkdown, reattachIds, serializeMarkdown } from 'docmodel';
import { closeHistory } from '@milkdown/prose/history';

/** @typedef {import('prosemirror-model').Node} PMNode */

/**
 * AP-07: parse `text` and carry over the block ids of `prev`, the document it was made from; a
 * block with no match gets a fresh id. Throws when `text` cannot be parsed. Callers: source view
 * below and createEditor's snapshot.
 * @param {string} text @param {PMNode} prev @returns {PMNode}
 */
export function parseKeepingIds(text, prev) {
  return reattachIds(parseMarkdown(text), buildSidecar(prev)).doc;
}

/**
 * @param {HTMLElement} root
 * @param {() => import('prosemirror-view').EditorView} getView
 * @param {{ readOnlyText?: string | null, parsed?: boolean }} [opts] AP-08: `readOnlyText` is the
 *   source of a read-only document, shown as it is and never read back; with `parsed` false there
 *   is no rich view to go back to.
 */
export function sourceView(root, getView, { readOnlyText = null, parsed = true } = {}) {
  /** @type {HTMLTextAreaElement | null} */
  let ta = null;
  let on = false;
  /** The last text read in this source view, so a save and showRich give its blocks the same ids.
   * @type {{ text: string, doc: PMNode } | null} */
  let last = null;
  /** @param {string} text @returns {PMNode} */
  const read = (text) => {
    if (last?.text !== text) last = { text, doc: parseKeepingIds(text, last?.doc ?? getView().state.doc) };
    return last.doc;
  };
  return {
    isSourceView: () => on,
    /** @returns {string | null} textarea text while in source view */
    text: () => (on && ta ? ta.value : null),
    read,
    showSource() {
      if (on) return;
      const view = getView();
      if (!ta) {
        ta = root.ownerDocument.createElement('textarea');
        ta.className = 'md-source';
        ta.readOnly = readOnlyText !== null;
        root.appendChild(ta);
      }
      ta.value = readOnlyText ?? serializeMarkdown(view.state.doc);
      last = null;
      ta.hidden = false;
      view.dom.hidden = true;
      on = true;
    },
    showRich() {
      if (!on || !ta || !parsed) return;
      const view = getView();
      const text = ta.value;
      if (readOnlyText === null && text !== serializeMarkdown(view.state.doc)) {
        const doc = read(text); // throws: stay in source view, text kept
        const { state } = view;
        view.dispatch(closeHistory(state.tr.replaceWith(0, state.doc.content.size, doc.content)));
      }
      ta.hidden = true;
      view.dom.hidden = false;
      on = false;
    },
    remove() { ta?.remove(); ta = null; on = false; },
  };
}
