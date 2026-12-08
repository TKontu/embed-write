// BH-03 (figures half): figure cross-references. A figure's name is its image alt `fig:<name>`;
// a reference is a link whose href is `#fig:<name>`. Numbers are resolved, never stored.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setupDom } from './dom.js';

setupDom();
const { createEditor, undo, insertFigure, figureNumbers, insertFigureRef, setFigureName, figureRefs } = await import('../src/index.js');
const { TextSelection } = await import('@milkdown/prose/state');
const { parseMarkdown, serializeMarkdown } = await import('docmodel');

const mount = () => document.body.appendChild(document.createElement('div'));
function find(ed, s) {
  let r = null;
  ed.view.state.doc.descendants((n, pos) => {
    if (r || !n.isText) return !r;
    const i = n.text.indexOf(s);
    if (i >= 0) r = { from: pos + i, to: pos + i + s.length };
    return false;
  });
  assert.ok(r, s);
  return r;
}
const caret = (ed, pos) => ed.view.dispatch(ed.view.state.tr.setSelection(TextSelection.create(ed.view.state.doc, pos)));
const run = (ed, cmd) => cmd(ed.view.state, ed.view.dispatch);
const md = (ed) => serializeMarkdown(ed.view.state.doc);
const refs = (doc) => figureRefs(doc).map((r) => [r.name, r.number]);
async function withEd(markdown, fn) {
  const ed = await createEditor({ root: mount(), markdown });
  try { await fn(ed); } finally { await ed.destroy(); }
}
const DOC = 'See [Figure](#fig:b) here.\n\n![fig:a](a.png "A")\n\n![fig:b](b.png "B")\n\nEnd.\n';

test('renumbering: insert before and delete; the resolved number follows', () => withEd(DOC, (ed) => {
  assert.deepEqual(refs(ed.view.state.doc), [['b', 2]]);
  caret(ed, find(ed, 'here').to);
  assert.equal(run(ed, insertFigure('z.png', 'Z')), true);
  assert.deepEqual(refs(ed.view.state.doc), [['b', 3]]);
  for (const src of ['z.png', 'a.png']) {
    const f = figureNumbers(ed.view.state.doc).find((x) => x.src === src);
    ed.view.dispatch(ed.view.state.tr.delete(f.pos, f.pos + ed.view.state.doc.nodeAt(f.pos).nodeSize));
  }
  assert.deepEqual(refs(ed.view.state.doc), [['b', 1]]);
  assert.match(md(ed), /\[Figure\]\(#fig:b\)/, 'no number stored in text');
}));

test('dangling reference is reported, not thrown', () => withEd(DOC, (ed) => {
  const f = figureNumbers(ed.view.state.doc).find((x) => x.src === 'b.png');
  ed.view.dispatch(ed.view.state.tr.delete(f.pos, f.pos + ed.view.state.doc.nodeAt(f.pos).nodeSize));
  const r = figureRefs(ed.view.state.doc);
  assert.equal(r.length, 1);
  assert.equal(r[0].number, null);
  assert.equal(r[0].dangling, true);
}));

test('insertFigureRef: one undo step; Markdown re-parses to the same references', () => withEd(DOC, (ed) => {
  const before = ed.view.state.doc;
  caret(ed, find(ed, 'End').from);
  assert.equal(run(ed, insertFigureRef('a')), true);
  assert.deepEqual(refs(ed.view.state.doc), [['b', 2], ['a', 1]]);
  const out = md(ed);
  assert.match(out, /\[Figure\]\(#fig:a\)End\./);
  assert.deepEqual(refs(parseMarkdown(out)), refs(ed.view.state.doc));
  undo(ed);
  assert.ok(ed.view.state.doc.eq(before), 'one undo step');
}));

test('insertFigureRef refuses an unknown or invalid name', () => withEd(DOC, (ed) => {
  caret(ed, find(ed, 'End').from);
  assert.equal(run(ed, insertFigureRef('nope')), false);
  assert.equal(run(ed, insertFigureRef('a b')), false);
}));

test('setFigureName: names the figure at the cursor; one undo step; round-trips', () => withEd('![](a.png "A")\n\nText.\n', (ed) => {
  const before = ed.view.state.doc;
  caret(ed, 1);
  assert.equal(run(ed, setFigureName('arch')), true);
  assert.equal(md(ed), '![fig:arch](a.png "A")\n\nText.\n');
  undo(ed);
  assert.ok(ed.view.state.doc.eq(before));
  caret(ed, find(ed, 'Text').from);
  assert.equal(run(ed, setFigureName('arch')), false, 'not in a figure');
}));

test('existing document round-trips byte-identical without edit', () => withEd(DOC, (ed) => {
  assert.equal(md(ed), DOC);
}));

test('refused inside code', () => withEd('![fig:a](a.png)\n\nUse `code` here.\n\n```\nblock\n```\n', (ed) => {
  caret(ed, find(ed, 'code').from + 2);
  assert.equal(run(ed, insertFigureRef('a')), false);
  caret(ed, find(ed, 'block').from + 1);
  assert.equal(run(ed, insertFigureRef('a')), false);
}));
