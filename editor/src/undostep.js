// @ts-check
// BH-07 (A174): a block command's transaction is one undo step of its own, and text typed right
// after it starts a new step. closeHistory on the command stops it joining what came before; the
// command's range is adjacent to the next typing, so the history would join that typing to it.
// undoStepPlugin closes the history again on the first document change after a marked command,
// once the command's appended transactions (e.g. block ids) have joined its step.
// Production callers: format.js headingKeymap, figure.js, footnote.js, table.js, xref.js;
// undoStepPlugin is registered by createEditor.
import { Plugin, PluginKey } from '@milkdown/prose/state';
import { closeHistory } from '@milkdown/prose/history';

const key = new PluginKey('bh07-undo-step');

/**
 * Mark `tr` as a block command: its own undo step, and the next edit starts a new one.
 * @param {import('prosemirror-state').Transaction} tr
 * @returns {import('prosemirror-state').Transaction}
 */
export const ownUndoStep = (tr) => closeHistory(tr).setMeta(key, true);

/** @returns {import('prosemirror-state').Plugin<boolean>} */
export function undoStepPlugin() {
  // Armed by the view once a marked command's whole dispatch (with its appended transactions) is
  // applied; filterTransaction cannot tell an appended transaction (its meta is set after filtering).
  let armed = false;
  return new Plugin({
    key,
    state: {
      init: () => false,
      // Pending from a marked command until the next edit that is not an appended transaction.
      apply: (tr, pending) => (tr.getMeta(key) ? true
        : pending && tr.docChanged && !tr.getMeta('appendedTransaction') ? false : pending),
    },
    view: () => ({ update: (view) => { armed = !!key.getState(view.state); } }),
    // The history reads the closeHistory meta when it applies this same transaction.
    filterTransaction: (tr) => {
      if (armed && tr.docChanged && !tr.getMeta(key)) { armed = false; closeHistory(tr); }
      return true;
    },
  });
}
