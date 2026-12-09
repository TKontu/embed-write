// BH-03 (A179): cutting a named table or top-level heading and pasting it in the same editor keeps
// its name, so references follow it; copy then paste never duplicates a name. The clipboard round
// trip is the real one: ProseMirror's cut/copy handler fills a fake clipboardData, paste.js reads it.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setupDom } from './dom.js';

setupDom();
const ix = await import('../src/index.js');
const { createEditor, undo, tableNumbers, sectionNumbers, tableRefs, sectionRefs, figureRefs, duplicateNames } = ix;
const { NodeSelection, TextSelection } = await import('@milkdown/prose/state');
const { serializeMarkdown } = await import('docmodel');

const mount = () => document.body.appendChild(document.createElement('div'));
const md = (ed) => serializeMarkdown(ed.view.state.doc);
const pairs = (list) => list.map((r) => [r.name, r.number]);
async function withEd(markdown, fn) {
  const ed = await createEditor({ root: mount(), markdown });
  try { await fn(ed); } finally { await ed.destroy(); }
}
/** Fire a clipboard event on the editor with a shared fake clipboard store. */
function clip(ed, type, store) {
  const ev = new window.Event(type, { bubbles: true, cancelable: true });
  Object.defineProperty(ev, 'clipboardData', { value: {
    getData: (t) => store[t] ?? '', setData: (t, v) => { store[t] = v; },
    clearData: () => { for (const k of Object.keys(store)) delete store[k]; },
    get types() { return Object.keys(store); }, files: [] } });
  ed.view.dom.dispatchEvent(ev);
}
const sel = (ed, s) => ed.view.dispatch(ed.view.state.tr.setSelection(s));
const selNode = (ed, pos) => sel(ed, NodeSelection.create(ed.view.state.doc, pos));
/** Cursor at the end of the last paragraph whose text is `text`. */
function cursorAfter(ed, text) {
  let at = -1;
  ed.view.state.doc.descendants((n, pos) => { if (n.type.name === 'paragraph' && n.textContent === text) at = pos + n.nodeSize - 1; });
  sel(ed, TextSelection.create(ed.view.state.doc, at));
}
const count = (s, re) => (s.match(re) ?? []).length;

const TBL = '| h |\n| --- |\n| c |\n';
const T2 = TBL.replace('c', 'd');
const TDOC = `See [Table](#tbl:a) here.\n\n<!-- tbl:a -->\n\n${TBL}\n${T2}\nEnd.\n`;
const MOVED_T = `See [Table](#tbl:a) here.\n\n${T2}\nEnd.\n\n<!-- tbl:a -->\n\n${TBL}`;

test('(a) cut then paste of a named table keeps its name; its reference follows to the new number', () => withEd(TDOC, (ed) => {
  assert.deepEqual(pairs(tableRefs(ed.view.state.doc)), [['a', 1]]);
  const store = {};
  selNode(ed, tableNumbers(ed.view.state.doc)[0].pos);
  clip(ed, 'cut', store);
  assert.equal(tableRefs(ed.view.state.doc)[0].dangling, true, 'between cut and paste the reference dangles');
  cursorAfter(ed, 'End.');
  clip(ed, 'paste', store);
  assert.equal(md(ed), MOVED_T);
  assert.deepEqual(pairs(tableRefs(ed.view.state.doc)), [['a', 2]]);
  assert.deepEqual(ix.detachedNames(ed.view.state.doc), []);
}));

const SDOC = 'See [Section](#sec:m) here.\n\n# One\n\n<!-- sec:m -->\n\n# Mid\n\n# Two\n\nEnd.\n';

test('(a) cut then paste of a named top-level heading keeps its name', () => withEd(SDOC, (ed) => {
  assert.deepEqual(pairs(sectionRefs(ed.view.state.doc)), [['m', '2']]);
  const store = {};
  selNode(ed, sectionNumbers(ed.view.state.doc).find((s) => s.text === 'Mid').pos);
  clip(ed, 'cut', store);
  cursorAfter(ed, 'End.');
  clip(ed, 'paste', store);
  assert.equal(md(ed), 'See [Section](#sec:m) here.\n\n# One\n\n# Two\n\nEnd.\n\n<!-- sec:m -->\n\n# Mid\n');
  assert.deepEqual(pairs(sectionRefs(ed.view.state.doc)), [['m', '3']]);
}));

test('(b) a cut selection that includes the name block gives exactly one name block', () => withEd(TDOC, (ed) => {
  const t = tableNumbers(ed.view.state.doc)[0];
  const doc = ed.view.state.doc;
  const block = t.pos - doc.resolve(t.pos).nodeBefore.nodeSize;
  sel(ed, new TextSelection(doc.resolve(block), doc.resolve(t.pos + doc.nodeAt(t.pos).nodeSize)));
  const store = {};
  clip(ed, 'cut', store);
  cursorAfter(ed, 'End.');
  clip(ed, 'paste', store);
  assert.equal(count(md(ed), /<!-- tbl:a -->/g), 1);
  assert.equal(md(ed), MOVED_T);
  assert.deepEqual(pairs(tableRefs(ed.view.state.doc)), [['a', 2]]);
}));

test('(c) copy then paste: the original keeps its name, the copy gets none', () => withEd(TDOC, (ed) => {
  const store = {};
  selNode(ed, tableNumbers(ed.view.state.doc)[0].pos);
  clip(ed, 'copy', store);
  cursorAfter(ed, 'End.');
  clip(ed, 'paste', store);
  assert.equal(md(ed), `${TDOC}\n${TBL}`);
  assert.deepEqual(pairs(tableRefs(ed.view.state.doc)), [['a', 1]]);
  assert.deepEqual(duplicateNames(ed.view.state.doc), []);
}));

test('(c) copy of a selection including the name block does not duplicate the name', () => withEd(SDOC, (ed) => {
  const h = sectionNumbers(ed.view.state.doc).find((s) => s.text === 'Mid');
  const doc = ed.view.state.doc;
  const block = h.pos - doc.resolve(h.pos).nodeBefore.nodeSize;
  sel(ed, new TextSelection(doc.resolve(block), doc.resolve(h.pos + doc.nodeAt(h.pos).nodeSize - 1)));
  const store = {};
  clip(ed, 'copy', store);
  cursorAfter(ed, 'End.');
  clip(ed, 'paste', store);
  assert.equal(count(md(ed), /<!-- sec:m -->/g), 1);
  assert.deepEqual(pairs(sectionRefs(ed.view.state.doc)), [['m', '2']]);
  assert.deepEqual(duplicateNames(ed.view.state.doc), []);
}));

test('(c) cut, then paste twice: only the first paste carries the name', () => withEd(TDOC, (ed) => {
  const store = {};
  selNode(ed, tableNumbers(ed.view.state.doc)[0].pos);
  clip(ed, 'cut', store);
  cursorAfter(ed, 'End.');
  clip(ed, 'paste', store);
  cursorAfter(ed, 'End.');
  clip(ed, 'paste', store);
  assert.equal(count(md(ed), /<!-- tbl:a -->/g), 1);
  assert.deepEqual(duplicateNames(ed.view.state.doc), []);
}));

test('(d) cut and paste are one undo step each; undo restores the document exactly', () => withEd(TDOC, (ed) => {
  const orig = ed.view.state.doc;
  const store = {};
  selNode(ed, tableNumbers(orig)[0].pos);
  clip(ed, 'cut', store);
  const afterCut = ed.view.state.doc;
  cursorAfter(ed, 'End.');
  clip(ed, 'paste', store);
  undo(ed);
  assert.ok(ed.view.state.doc.eq(afterCut), 'one undo removes the pasted table and its name');
  undo(ed);
  assert.ok(ed.view.state.doc.eq(orig), 'a second undo restores the cut table and its name');
  assert.equal(md(ed), TDOC);
}));

test('(d) heading cut/paste undo restores exactly', () => withEd(SDOC, (ed) => {
  const store = {};
  selNode(ed, sectionNumbers(ed.view.state.doc).find((s) => s.text === 'Mid').pos);
  clip(ed, 'cut', store);
  cursorAfter(ed, 'End.');
  clip(ed, 'paste', store);
  undo(ed); undo(ed);
  assert.equal(md(ed), SDOC);
}));

test('(e) a plain selection delete still leaves the reference dangling and the name gone', () => withEd(TDOC, (ed) => {
  selNode(ed, tableNumbers(ed.view.state.doc)[0].pos);
  ed.view.dispatch(ed.view.state.tr.deleteSelection());
  assert.equal(tableRefs(ed.view.state.doc)[0].dangling, true);
  assert.doesNotMatch(md(ed), /<!-- tbl:a -->/);
}));

test('a nested heading (in a quote) is not a target: cut/paste adds no name', () => withEd(`<!-- sec:q -->\n\n> # Q\n\nEnd.\n`, (ed) => {
  let hp = -1;
  ed.view.state.doc.descendants((n, pos) => { if (n.type.name === 'heading') hp = pos; });
  const store = {};
  selNode(ed, hp);
  clip(ed, 'cut', store);
  cursorAfter(ed, 'End.');
  clip(ed, 'paste', store);
  assert.equal(count(md(ed), /<!-- sec:q -->/g), 1, 'the detached block stays, nothing new');
}));

test('figure names travel in the image alt already', () => withEd(`![fig:f](a.png "C")\n\n[Figure](#fig:f)\n\n![b](b.png)\n\nEnd.\n`, (ed) => {
  const store = {};
  selNode(ed, 0);
  clip(ed, 'cut', store);
  // paste into an empty last paragraph (a paste at a paragraph's end joins the image inline)
  const { state } = ed.view;
  const end = state.doc.content.size;
  ed.view.dispatch(state.tr.insert(end, state.schema.nodes.paragraph.create()));
  sel(ed, TextSelection.create(ed.view.state.doc, end + 1));
  clip(ed, 'paste', store);
  assert.deepEqual(pairs(figureRefs(ed.view.state.doc)), [['f', 2]]);
  assert.match(md(ed), /End\.\n\n!\[fig:f\]\(a\.png "C"\)\n$/);
}));

test('an untouched document stays byte-identical', () => withEd(TDOC + '\n' + SDOC, (ed) => {
  assert.equal(md(ed), TDOC + '\n' + SDOC);
}));
