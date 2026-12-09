// BH-01: table row/column commands and Tab/Shift-Tab cell navigation.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setupDom } from './dom.js';

setupDom();
const { createEditor, undo, insertTable, addRowBefore, addRowAfter, deleteRow, addColumnBefore,
  addColumnAfter, deleteColumn } = await import('../src/index.js');
const { parseMarkdown } = await import('docmodel');
const { TextSelection } = await import('@milkdown/prose/state');

const mount = () => document.body.appendChild(document.createElement('div'));
const T22 = '| a | b |\n| :-- | --: |\n| c | d |\n';
const T33 = 'Intro.\n\n| h1 | h2 | h3 |\n| :-- | :-: | --: |\n| a1 | a2 | a3 |\n| b1 | b2 | b3 |\n\nOutro.\n';

/** rows of cell texts plus header aligns, from a doc's first table */
function tableShape(doc) {
  let t = null;
  doc.descendants((n) => { if (!t && n.type.name === 'table') t = n; return !t; });
  if (!t) return null;
  const rows = [];
  t.forEach((r) => { const cs = []; r.forEach((c) => cs.push(c.textContent)); rows.push(cs); });
  const aligns = [];
  t.firstChild.forEach((c) => aligns.push(c.attrs.align));
  const colAligns = [];
  t.forEach((r) => { const a = []; r.forEach((c) => a.push(c.attrs.align)); colAligns.push(a); });
  return { rows, aligns, colAligns };
}

/** serialized Markdown re-parses to the same table structure (rows, cells, align) */
function assertRoundTrip(ed) {
  const md = ed.getMarkdown();
  const re = parseMarkdown(md);
  const a = tableShape(ed.view.state.doc);
  const b = tableShape(re);
  assert.deepEqual(b?.rows ?? null, a?.rows ?? null, md);
  assert.deepEqual(b?.aligns ?? null, a?.aligns ?? null, md);
  if (a) for (const r of a.colAligns) assert.deepEqual(r, a.aligns, 'every cell keeps its column align');
  return md;
}

/** put the cursor inside the cell whose text is `s` */
function cursorIn(ed, s) {
  let p = null;
  ed.view.state.doc.descendants((n, pos) => {
    if (p !== null) return false;
    if (n.type.name === 'table_cell' && n.textContent === s) { p = pos + 1; return false; }
  });
  assert.ok(p !== null, s);
  ed.view.dispatch(ed.view.state.tr.setSelection(TextSelection.create(ed.view.state.doc, p)));
}
const run = (ed, cmd) => cmd(ed.view.state, ed.view.dispatch);
const cellText = (ed) => {
  const $f = ed.view.state.selection.$from;
  for (let d = $f.depth; d > 0; d--) if ($f.node(d).type.name === 'table_cell') return $f.node(d).textContent;
  return null;
};
const key = (ed, shift = false) => {
  const ev = new window.KeyboardEvent('keydown', { key: 'Tab', code: 'Tab', keyCode: 9, shiftKey: shift, bubbles: true, cancelable: true });
  return ed.view.someProp('handleKeyDown', (f) => f(ed.view, ev)) ?? false;
};

async function withEd(md, fn) {
  const ed = await createEditor({ root: mount(), markdown: md });
  try { await fn(ed); } finally { await ed.destroy(); }
}

/** apply, check round trip, undo restores exactly (ids included), check one undo step */
function checkOp(ed, cmd, expectRows) {
  const before = ed.view.state.doc;
  assert.equal(run(ed, cmd), true);
  const md = assertRoundTrip(ed);
  if (expectRows) assert.deepEqual(tableShape(ed.view.state.doc)?.rows ?? null, expectRows, md);
  assert.equal(undo(ed), true);
  assert.ok(ed.view.state.doc.eq(before), 'one undo restores the exact prior document');
  return md;
}

test('existing table round-trips byte-identical without edit', async () => {
  for (const md of [T22, T33]) await withEd(md, (ed) => assert.equal(ed.getMarkdown(), md));
});

test('every command returns false outside a table and changes nothing', async () => {
  await withEd(T33, (ed) => {
    ed.view.dispatch(ed.view.state.tr.setSelection(TextSelection.create(ed.view.state.doc, 2)));
    const before = ed.view.state.doc;
    for (const c of [addRowBefore, addRowAfter, deleteRow, addColumnBefore, addColumnAfter, deleteColumn]) {
      assert.equal(run(ed, c), false);
      assert.equal(c(ed.view.state), false);
    }
    assert.ok(ed.view.state.doc.eq(before));
  });
});

test('insertTable: header plus body rows, cursor in first cell, refuses inside a table', async () => {
  await withEd('Intro.\n', (ed) => {
    ed.view.dispatch(ed.view.state.tr.setSelection(TextSelection.create(ed.view.state.doc, 3)));
    const before = ed.view.state.doc;
    assert.equal(run(ed, insertTable(3, 2)), true);
    const s = tableShape(ed.view.state.doc);
    assert.equal(s.rows.length, 3);
    assert.ok(s.rows.every((r) => r.length === 2));
    const $f = ed.view.state.selection.$from;
    assert.equal($f.parent.type.name, 'table_cell');
    assert.equal($f.index($f.depth - 1), 0);
    assert.equal($f.index($f.depth - 2), 0);
    assertRoundTrip(ed);
    assert.equal(insertTable(2, 2)(ed.view.state), false, 'refuses inside a table');
    assert.equal(undo(ed), true);
    assert.ok(ed.view.state.doc.eq(before));
  });
});

test('rows on 2x2 and 3x3', async () => {
  await withEd(T22, (ed) => {
    cursorIn(ed, 'c');
    checkOp(ed, addRowBefore, [['a', 'b'], ['', ''], ['c', 'd']]);
    checkOp(ed, addRowAfter, [['a', 'b'], ['c', 'd'], ['', '']]);
    checkOp(ed, deleteRow, [['a', 'b']]);
    cursorIn(ed, 'a');
    checkOp(ed, addRowAfter, [['a', 'b'], ['', ''], ['c', 'd']]);
    assert.equal(deleteRow(ed.view.state), false, 'header row refused while body rows remain');
  });
  await withEd(T33, (ed) => {
    cursorIn(ed, 'a2');
    checkOp(ed, addRowBefore, [['h1', 'h2', 'h3'], ['', '', ''], ['a1', 'a2', 'a3'], ['b1', 'b2', 'b3']]);
    checkOp(ed, addRowAfter, [['h1', 'h2', 'h3'], ['a1', 'a2', 'a3'], ['', '', ''], ['b1', 'b2', 'b3']]);
    checkOp(ed, deleteRow, [['h1', 'h2', 'h3'], ['b1', 'b2', 'b3']]);
  });
});

test('deleting the last row removes the table', async () => {
  await withEd('| a | b |\n| --- | --- |\n\nAfter.\n', (ed) => {
    cursorIn(ed, 'a');
    const md = checkOp(ed, deleteRow, null);
    assert.equal(md, 'After.\n');
  });
});

test('columns on 2x2 and 3x3, align kept', async () => {
  await withEd(T22, (ed) => {
    cursorIn(ed, 'd');
    checkOp(ed, addColumnBefore, [['a', '', 'b'], ['c', '', 'd']]);
    assert.equal(run(ed, addColumnBefore), true);
    assert.deepEqual(tableShape(ed.view.state.doc).aligns, ['left', 'right', 'right']);
    undo(ed);
    checkOp(ed, addColumnAfter, [['a', 'b', ''], ['c', 'd', '']]);
    checkOp(ed, deleteColumn, [['a'], ['c']]);
    assert.equal(run(ed, deleteColumn), true);
    assert.deepEqual(tableShape(ed.view.state.doc).aligns, ['left']);
    undo(ed);
  });
  await withEd(T33, (ed) => {
    cursorIn(ed, 'a2');
    checkOp(ed, addColumnBefore, [['h1', '', 'h2', 'h3'], ['a1', '', 'a2', 'a3'], ['b1', '', 'b2', 'b3']]);
    checkOp(ed, addColumnAfter, [['h1', 'h2', '', 'h3'], ['a1', 'a2', '', 'a3'], ['b1', 'b2', '', 'b3']]);
    checkOp(ed, deleteColumn, [['h1', 'h3'], ['a1', 'a3'], ['b1', 'b3']]);
    run(ed, deleteColumn);
    assert.deepEqual(tableShape(ed.view.state.doc).aligns, ['left', 'right']);
    assert.match(ed.getMarkdown(), /\| :-- \| --: \|/);
  });
});

test('deleting the last column removes the table', async () => {
  await withEd('Before.\n\n| a |\n| --- |\n| b |\n', (ed) => {
    cursorIn(ed, 'b');
    assert.equal(checkOp(ed, deleteColumn, null), 'Before.\n');
  });
});

test('new cells get fresh unique ids from idPlugin', async () => {
  await withEd(T22, (ed) => {
    cursorIn(ed, 'c');
    run(ed, addRowAfter); run(ed, addColumnAfter);
    const ids = [];
    ed.view.state.doc.descendants((n) => { if ('id' in n.attrs) ids.push(n.attrs.id); });
    assert.ok(ids.every((i) => typeof i === 'string'));
    assert.equal(new Set(ids).size, ids.length);
  });
});

test('Tab / Shift-Tab cell order, Tab at last cell adds a row', async () => {
  await withEd(T22, (ed) => {
    cursorIn(ed, 'a');
    assert.equal(key(ed, true), true, 'Shift-Tab at first cell is handled (no-op)');
    assert.equal(cellText(ed), 'a');
    const order = [];
    for (let i = 0; i < 3; i++) { assert.equal(key(ed), true); order.push(cellText(ed)); }
    assert.deepEqual(order, ['b', 'c', 'd']);
    const back = [];
    for (let i = 0; i < 3; i++) { key(ed, true); back.push(cellText(ed)); }
    assert.deepEqual(back, ['c', 'b', 'a']);
    cursorIn(ed, 'd');
    assert.equal(key(ed), true);
    assert.deepEqual(tableShape(ed.view.state.doc).rows, [['a', 'b'], ['c', 'd'], ['', '']]);
    const $f = ed.view.state.selection.$from;
    assert.equal($f.index($f.depth - 2), 2);
    assert.equal($f.index($f.depth - 1), 0);
    assertRoundTrip(ed);
  });
});

test('Tab outside a table is not handled', async () => {
  await withEd('Para.\n', (ed) => {
    ed.view.dispatch(ed.view.state.tr.setSelection(TextSelection.create(ed.view.state.doc, 2)));
    assert.equal(key(ed), false);
    assert.equal(key(ed, true), false);
  });
});

test('a new column takes the align of the column it was added beside', async () => {
  await withEd(T33, (ed) => {
    cursorIn(ed, 'a2');
    assert.equal(run(ed, addColumnBefore), true);
    assert.deepEqual(tableShape(ed.view.state.doc).aligns, ['left', 'center', 'center', 'right']);
    assertRoundTrip(ed);
    assert.match(ed.getMarkdown(), /\| :-- \| :-: \| :-: \| --: \|/);
    undo(ed);
    cursorIn(ed, 'a3');
    assert.equal(run(ed, addColumnAfter), true);
    assert.deepEqual(tableShape(ed.view.state.doc).aligns, ['left', 'center', 'right', 'right']);
    assertRoundTrip(ed);
    undo(ed);
    cursorIn(ed, 'b1');
    assert.equal(run(ed, addColumnAfter), true);
    assert.deepEqual(tableShape(ed.view.state.doc).aligns, ['left', 'left', 'center', 'right']);
    assertRoundTrip(ed);
  });
  await withEd('| a | b |\n| --- | --- |\n| c | d |\n', (ed) => {
    cursorIn(ed, 'a');
    assert.equal(run(ed, addColumnAfter), true);
    assert.deepEqual(tableShape(ed.view.state.doc).aligns, [null, null, null], 'no align stays none');
  });
});
