// BH-01 (A187): a paste whose selection lies inside one table cell enters as inline content of that
// cell only; the table keeps its shape and round-trips. A selection across cells, or with one end
// outside the table, refuses the paste (event consumed, document unchanged).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setupDom } from './dom.js';

setupDom();
const { createEditor, undo } = await import('../src/index.js');
const { parseMarkdown } = await import('docmodel');
const { TextSelection } = await import('@milkdown/prose/state');

// jsdom has no ClipboardEvent; view.pasteHTML/pasteText only construct one to pass to handlers.
if (!globalThis.ClipboardEvent) globalThis.ClipboardEvent = class extends window.Event { constructor(t) { super(t); this.clipboardData = null; } };

const mount = () => document.body.appendChild(document.createElement('div'));
const T22 = 'Intro.\n\n| a | b |\n| :-- | --: |\n| c | d |\n';

const rowsOf = (doc) => {
  let t = null;
  doc.descendants((n) => { if (!t && n.type.name === 'table') t = n; return !t; });
  const rows = [];
  t.forEach((r) => { const cs = []; r.forEach((c) => cs.push(c.textContent)); rows.push(cs); });
  return rows;
};
const cellPos = (ed, s) => {
  let p = null;
  ed.view.state.doc.descendants((n, pos) => {
    if (p !== null) return false;
    if (n.type.name === 'table_cell' && n.textContent === s) { p = pos + 1; return false; }
  });
  assert.ok(p !== null, s);
  return p;
};
const select = (ed, a, b = a) => ed.view.dispatch(ed.view.state.tr.setSelection(TextSelection.create(ed.view.state.doc, a, b)));
/** paste with clipboardData {type: value}; returns whether handlePaste handled it */
const paste = (ed, data) => {
  const ev = new window.Event('paste', { cancelable: true });
  ev.clipboardData = { getData: (t) => data[t] ?? '', files: [] };
  return ed.view.someProp('handlePaste', (f) => f(ed.view, ev, null)) ?? false;
};
async function withEd(md, fn) {
  const ed = await createEditor({ root: mount(), markdown: md });
  try { await fn(ed); } finally { await ed.destroy(); }
}
/** paste into the end of cell "c"; checks shape, round trip, one undo; returns the cell node */
async function intoCell(data, wantText) {
  let cell = null;
  await withEd(T22, (ed) => {
    const before = ed.view.state.doc;
    select(ed, cellPos(ed, 'c') + 1);
    assert.equal(paste(ed, data), true);
    const doc = ed.view.state.doc;
    doc.check();
    assert.deepEqual(rowsOf(doc), [['a', 'b'], [wantText, 'd']]);
    const md = ed.getMarkdown();
    const re = parseMarkdown(md);
    assert.deepEqual(rowsOf(re), rowsOf(doc), md);
    for (const line of md.split('\n').filter((l) => l.startsWith('|'))) assert.equal(line.split(/(?<!\\)\|/).length, 4, line);
    doc.descendants((n) => { if (n.type.name === 'table_cell') { cell ??= n.textContent === wantText ? n : null; } });
    assert.equal(undo(ed), true);
    assert.ok(ed.view.state.doc.eq(before), 'one undo step');
  });
  return cell;
}

test('cell paste: two HTML paragraphs join with one space in the one cell', async () => {
  await intoCell({ 'text/html': '<p>one</p><p>two</p>' }, 'cone two');
});

test('cell paste: one textblock keeps its marks', async () => {
  const cell = await intoCell({ 'text/html': '<p><strong>bo</strong> <em>it</em> <a href="https://x.test/">l</a></p>' }, 'cbo it l');
  const marks = [];
  cell.forEach((n) => marks.push(n.marks.map((m) => m.type.name).join(',')));
  assert.ok(marks.includes('strong') && marks.includes('em') && marks.includes('link'), JSON.stringify(marks));
});

test('cell paste: Markdown text/plain with a list, heading, code block and hard break flattens to one line', async () => {
  const cell = await intoCell({ 'text/plain': '# H\n\n- one\n- two\n\n```\nx\ny\n```\n\na  \nb' }, 'cH one two x y a b');
  let code = false;
  cell.forEach((n) => { if (n.marks.some((m) => m.type.name === 'code')) code = true; });
  assert.ok(code, 'code block text keeps a code mark');
});

test('cell paste: plain text with blank lines and line breaks joins with spaces', async () => {
  await intoCell({ 'text/plain': 'p one\nline\n\np two' }, 'cp one line p two');
});

test('cell paste: a pasted table enters as its cell texts, never new cells', async () => {
  await intoCell({ 'text/html': '<table><tr><td>x</td><td>y</td></tr><tr><td>z</td><td>w</td></tr></table>' }, 'cx y z w');
});

test('cell paste: a horizontal rule is dropped; a path image stays inline; a data: image never enters', async () => {
  const cell = await intoCell({ 'text/html': '<p>a</p><hr><p><img src="pic.png" alt="p"><img src="data:image/png;base64,AAAA"></p><p>b</p>' }, 'ca  b'); // text around the image: one space each side
  const imgs = [];
  cell.forEach((n) => { if (n.type.name === 'image') imgs.push(n.attrs.src); });
  assert.deepEqual(imgs, ['pic.png']);
});

test('cell paste: a selection across two cells is refused, document unchanged', async () => {
  await withEd(T22, (ed) => {
    const before = ed.view.state.doc;
    select(ed, cellPos(ed, 'a'), cellPos(ed, 'd') + 1);
    for (const data of [{ 'text/html': '<p>x</p><p>y</p>' }, { 'text/plain': '- x' }, { 'text/plain': 'x' }]) {
      assert.equal(paste(ed, data), true);
      assert.ok(ed.view.state.doc.eq(before));
    }
  });
});

test('cell paste: a selection with one end outside the table is refused, document unchanged', async () => {
  await withEd(T22, (ed) => {
    const before = ed.view.state.doc;
    select(ed, 2, cellPos(ed, 'c') + 1);
    assert.equal(paste(ed, { 'text/plain': 'x\n\ny' }), true);
    assert.ok(ed.view.state.doc.eq(before));
    select(ed, cellPos(ed, 'c') + 1, 2);
    assert.equal(paste(ed, { 'text/html': '<p>x</p>' }), true);
    assert.ok(ed.view.state.doc.eq(before));
  });
});

test('cell paste: a range inside one cell is replaced inline', async () => {
  await withEd(T22, (ed) => {
    const p = cellPos(ed, 'c');
    select(ed, p, p + 1);
    assert.equal(paste(ed, { 'text/html': '<p>q</p><p>r</p>' }), true);
    assert.deepEqual(rowsOf(ed.view.state.doc), [['a', 'b'], ['q r', 'd']]);
  });
});
