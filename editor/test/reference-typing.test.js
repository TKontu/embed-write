// DM-09: createEditor installs docmodel's referencePlugin, so text typed or pasted inside a footnote
// reference, or between two that an edit joined, is in the saved Markdown; undo restores the document.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setupDom } from './dom.js';

setupDom();
const { createEditor, undo } = await import('../src/index.js');
const { Fragment, Slice } = await import('@milkdown/prose/model');
const { TextSelection } = await import('@milkdown/prose/state');
const { closeHistory } = await import('@milkdown/prose/history');
const { schema } = await import('docmodel');

const D = '\n\n[^1]: One.\n\n[^12]: Twelve.\n';
const select = (view, from, to = from) => view.dispatch(closeHistory(view.state.tr.setSelection(TextSelection.create(view.state.doc, from, to))));
const type = (pos, text) => (view) => { select(view, pos); view.dispatch(view.state.tr.insertText(text)); };
const pasted = (data) => (view) => {
  const ev = { clipboardData: { getData: (t) => data[t] ?? '', types: Object.keys(data) }, preventDefault() {} };
  assert.ok(view.someProp('handlePaste', (f) => f(view, /** @type {any} */ (ev), Slice.empty)));
};

for (const [name, src, edits, want] of [
  ['type where two references were joined', `[^1]x[^1]${D}`,
    [(v) => { select(v, 2, 3); v.dispatch(v.state.tr.deleteSelection()); }, type(2, 'Y')], `[^1]Y[^1]${D}`],
  ['type inside a label', `A[^12]B${D}`, [type(3, 'X')], `A[^12]XB${D}`],
  ['paste a reference inside a label', `A[^12]B${D}`, [(v) => {
    select(v, 3);
    const one = schema.text('1', [schema.marks.footnote_reference.create({ label: '1' })]);
    v.dispatch(v.state.tr.replaceSelection(new Slice(Fragment.from(one), 0, 0)).setMeta('uiEvent', 'paste'));
  }], `A[^12][^1]B${D}`],
  ['paste text inside a label', `A[^12]B${D}`, [(v) => { select(v, 3); pasted({ 'text/plain': 'two words' })(v); }], `A[^12]two wordsB${D}`],
  ['press Enter inside a label', `A[^12]B${D}`, [(v) => { select(v, 3); v.dispatch(v.state.tr.split(3)); }], `A[^12]\n\nB${D}`],
]) {
  test(name, async () => {
    const ed = await createEditor({ root: document.body.appendChild(document.createElement('div')), markdown: src });
    try {
      assert.equal(ed.readOnly, false);
      const docs = [];
      for (const edit of edits) { docs.push(ed.view.state.doc.toJSON()); edit(ed.view); }
      assert.equal(ed.getMarkdown(), want);
      assert.equal(ed.snapshot().sidecarError, null);
      for (const doc of docs.reverse()) {
        assert.ok(undo(ed));
        assert.deepEqual(ed.view.state.doc.toJSON(), doc);
      }
      assert.equal(ed.getMarkdown(), src);
    } finally { await ed.destroy(); }
  });
}
