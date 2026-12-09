// BH-03 (A177): deleting a named table or heading leaves its references dangling; no other target
// inherits the name. Detached and duplicate names are reported, never thrown.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setupDom } from './dom.js';

setupDom();
const ix = await import('../src/index.js');
const { createEditor, undo, tableNumbers, sectionNumbers, tableRefs, sectionRefs, figureRefs } = ix;
const { TextSelection } = await import('@milkdown/prose/state');
const { parseMarkdown, serializeMarkdown } = await import('docmodel');

const mount = () => document.body.appendChild(document.createElement('div'));
const md = (ed) => serializeMarkdown(ed.view.state.doc);
const pairs = (list) => list.map((r) => [r.name, r.number]);
async function withEd(markdown, fn) {
  const ed = await createEditor({ root: mount(), markdown });
  try { await fn(ed); } finally { await ed.destroy(); }
}
const delNode = (ed, pos) => ed.view.dispatch(ed.view.state.tr.delete(pos, pos + ed.view.state.doc.nodeAt(pos).nodeSize));
const TBL = '| h |\n| --- |\n| c |\n';
const T2 = TBL.replace('c', 'd');
const TDOC = `See [Table](#tbl:a) here.\n\n<!-- tbl:a -->\n\n${TBL}\n${T2}\nEnd.\n`;

test('premise: deleting a named table leaves its reference dangling, not re-pointed', () => withEd(TDOC, (ed) => {
  assert.deepEqual(pairs(tableRefs(ed.view.state.doc)), [['a', 1]]);
  const before = ed.view.state.doc;
  delNode(ed, tableNumbers(ed.view.state.doc)[0].pos);
  const r = tableRefs(ed.view.state.doc);
  assert.deepEqual([r[0].number, r[0].dangling], [null, true]);
  assert.equal(md(ed), `See [Table](#tbl:a) here.\n\n${T2}\nEnd.\n`, 'no orphan name comment stored');
  undo(ed);
  assert.ok(ed.view.state.doc.eq(before), 'one undo restores table, name and reference');
  assert.deepEqual(pairs(tableRefs(ed.view.state.doc)), [['a', 1]]);
}));

test('deleting a named table by selection delete (range over it) also drops its name', () => withEd(TDOC, (ed) => {
  const t = tableNumbers(ed.view.state.doc)[0];
  const end = t.pos + ed.view.state.doc.nodeAt(t.pos).nodeSize;
  const { state } = ed.view;
  ed.view.dispatch(state.tr.setSelection(TextSelection.create(state.doc, t.pos + 4, end + 4)).deleteSelection());
  assert.equal(tableRefs(ed.view.state.doc)[0].dangling, true);
  assert.doesNotMatch(md(ed), /<!-- tbl:a -->/);
}));

const SDOC = 'See [Section](#sec:m) here.\n\n# One\n\n<!-- sec:m -->\n\n# Mid\n\n# Two\n';

test('deleting a named heading leaves its reference dangling; undo is one step', () => withEd(SDOC, (ed) => {
  const before = ed.view.state.doc;
  assert.deepEqual(pairs(sectionRefs(before)), [['m', '2']]);
  delNode(ed, sectionNumbers(ed.view.state.doc).find((s) => s.text === 'Mid').pos);
  assert.equal(sectionRefs(ed.view.state.doc)[0].dangling, true);
  assert.equal(md(ed), 'See [Section](#sec:m) here.\n\n# One\n\n# Two\n');
  undo(ed);
  assert.ok(ed.view.state.doc.eq(before));
  assert.deepEqual(pairs(sectionRefs(ed.view.state.doc)), [['m', '2']]);
}));

test('a detached or orphan name in a loaded file: unchanged on load and save, reported', async () => {
  const doc = `[Table](#tbl:x) [Section](#sec:y)\n\n<!-- tbl:x -->\n\nGap.\n\n${TBL}\n<!-- sec:y -->\n\nPara.\n\n<!-- tbl:z -->\n`;
  await withEd(doc, (ed) => {
    assert.equal(md(ed), doc);
    const d = ix.detachedNames(ed.view.state.doc);
    assert.deepEqual(d.map((x) => [x.kind, x.name]), [['tbl', 'x'], ['sec', 'y'], ['tbl', 'z']]);
    assert.equal(tableRefs(ed.view.state.doc)[0].dangling, true);
    // an unrelated edit does not touch them
    ed.view.dispatch(ed.view.state.tr.insertText('Q', 1));
    assert.equal(md(ed), 'Q' + doc);
  });
});

test('duplicate names are reported; the first target keeps the name', () => {
  const doc = parseMarkdown(`[Table](#tbl:a)\n\n<!-- tbl:a -->\n\n${TBL}\n<!-- tbl:a -->\n\n${T2}\n<!-- sec:s -->\n\n# A\n\n<!-- sec:s -->\n\n# B\n`);
  assert.deepEqual(pairs(tableRefs(doc)), [['a', 1]]);
  const d = ix.duplicateNames(doc);
  assert.deepEqual(d.map((x) => [x.kind, x.name]), [['tbl', 'a'], ['sec', 's']]);
  assert.deepEqual(ix.detachedNames(doc), []);
});

test('figure refs unaffected by a table delete', () => withEd(`![fig:f](a.png "C")\n\n[Figure](#fig:f)\n\n<!-- tbl:a -->\n\n${TBL}`, (ed) => {
  delNode(ed, tableNumbers(ed.view.state.doc)[0].pos);
  assert.deepEqual(pairs(figureRefs(ed.view.state.doc)), [['f', 1]]);
}));

test('residuals pinned: skipped level reads 1.0.1; ## first reads 0.1', () => {
  const n = (s) => sectionNumbers(parseMarkdown(s)).map((x) => x.number);
  assert.deepEqual(n('# A\n\n### B\n'), ['1', '1.0.1']);
  assert.deepEqual(n('## A\n\n# B\n'), ['0.1', '1']);
});
