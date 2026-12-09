// BH-04 (A189): footnoteLabelAt(state), the footnote at the caret: a reference at either edge of the
// caret or under it, else the enclosing definition, else null. The rule goToFootnote uses.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setupDom } from './dom.js';

setupDom();
const { createEditor, footnoteLabelAt, footnoteReferencesFor, footnoteDefinitionFor, goToFootnote } = await import('../src/index.js');
const { TextSelection } = await import('@milkdown/prose/state');

async function withEd(src, fn) {
  const ed = await createEditor({ root: document.body.appendChild(document.createElement('div')), markdown: src });
  try { await fn(ed); } finally { await ed.destroy(); }
}
const at = (ed, pos) => { ed.view.dispatch(ed.view.state.tr.setSelection(TextSelection.create(ed.view.state.doc, pos))); return footnoteLabelAt(ed.view.state); };

test('footnoteLabelAt is exported from src/index.js', () => assert.equal(typeof footnoteLabelAt, 'function'));

test('a reference at either edge or under the caret gives its label', () => withEd('Alpha[^note] beta.\n\n[^note]: Text.\n', (ed) => {
  const r = footnoteReferencesFor(ed.view.state, 'note')[0];
  assert.equal(at(ed, r.from), 'note');
  assert.equal(at(ed, r.to), 'note');
  assert.equal(at(ed, r.from + 1), 'note');
}));

test('a caret inside a definition gives its label; ordinary text gives null', () => withEd('Alpha[^1] beta gamma.\n\n[^1]: Text here.\n', (ed) => {
  const d = footnoteDefinitionFor(ed.view.state, '1');
  assert.equal(at(ed, d.from + 3), '1');
  assert.equal(at(ed, 2), null);
}));

test('goToFootnote applies exactly where footnoteLabelAt has a label with a target', () => withEd('A[^x] b c.\n\n[^x]: Xdef.\n', (ed) => {
  for (let p = 1; p < ed.view.state.doc.content.size; p += 1) {
    let ok = true;
    try { ed.view.dispatch(ed.view.state.tr.setSelection(TextSelection.create(ed.view.state.doc, p))); } catch { ok = false; }
    if (!ok || !ed.view.state.selection.$head.parent.inlineContent) continue;
    assert.equal(goToFootnote(ed.view.state), footnoteLabelAt(ed.view.state) !== null, `pos ${p}`);
  }
}));
