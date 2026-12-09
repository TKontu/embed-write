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

// A186: a text selection whose anchor and head lie in different cells of one table.
/** select from inside the cell with text `a` to inside the cell with text `b` */
function spanCells(ed, a, b) {
  const at = (s) => {
    let p = null;
    ed.view.state.doc.descendants((n, pos) => {
      if (p !== null) return false;
      if (n.type.name === 'table_cell' && n.textContent === s) { p = pos + 2; return false; }
    });
    assert.ok(p !== null, s);
    return p;
  };
  ed.view.dispatch(ed.view.state.tr.setSelection(TextSelection.create(ed.view.state.doc, at(a), at(b))));
}
const T44 = '| h1 | h2 | h3 | h4 |\n| :-- | :-: | --: | --- |\n| a1 | a2 | a3 | a4 |\n| b1 | b2 | b3 | b4 |\n| c1 | c2 | c3 | c4 |\n';

test('multi-cell: deleteRow deletes every spanned row, either direction', async () => {
  await withEd(T44, (ed) => {
    spanCells(ed, 'a2', 'b3');
    checkOp(ed, deleteRow, [['h1', 'h2', 'h3', 'h4'], ['c1', 'c2', 'c3', 'c4']]);
    spanCells(ed, 'c1', 'a4');
    checkOp(ed, deleteRow, [['h1', 'h2', 'h3', 'h4']]);
  });
});

test('multi-cell: deleteColumn deletes every spanned column, aligns of the rest kept', async () => {
  await withEd(T44, (ed) => {
    spanCells(ed, 'b3', 'a2');
    checkOp(ed, deleteColumn, [['h1', 'h4'], ['a1', 'a4'], ['b1', 'b4'], ['c1', 'c4']]);
    assert.equal(run(ed, deleteColumn), true);
    assert.deepEqual(tableShape(ed.view.state.doc).aligns, ['left', null]);
  });
});

test('multi-cell: spanning the header with body rows left is refused; spanning all rows or all columns removes the table', async () => {
  await withEd(T44, (ed) => {
    spanCells(ed, 'h1', 'a1');
    assert.equal(deleteRow(ed.view.state), false, 'header row refused while body rows remain');
  });
  await withEd(`Before.\n\n${T44}\nAfter.\n`, (ed) => {
    spanCells(ed, 'h2', 'c2');
    assert.equal(checkOp(ed, deleteRow, null), 'Before.\n\nAfter.\n');
    spanCells(ed, 'a1', 'b4');
    assert.equal(checkOp(ed, deleteColumn, null), 'Before.\n\nAfter.\n');
  });
});

test('multi-cell: add row/column goes beside the spanned block\'s outer edge', async () => {
  await withEd(T44, (ed) => {
    spanCells(ed, 'b3', 'a2');
    checkOp(ed, addRowBefore, [['h1', 'h2', 'h3', 'h4'], ['', '', '', ''], ['a1', 'a2', 'a3', 'a4'], ['b1', 'b2', 'b3', 'b4'], ['c1', 'c2', 'c3', 'c4']]);
    checkOp(ed, addRowAfter, [['h1', 'h2', 'h3', 'h4'], ['a1', 'a2', 'a3', 'a4'], ['b1', 'b2', 'b3', 'b4'], ['', '', '', ''], ['c1', 'c2', 'c3', 'c4']]);
    checkOp(ed, addColumnBefore, [['h1', '', 'h2', 'h3', 'h4'], ['a1', '', 'a2', 'a3', 'a4'], ['b1', '', 'b2', 'b3', 'b4'], ['c1', '', 'c2', 'c3', 'c4']]);
    assert.equal(run(ed, addColumnBefore), true);
    assert.deepEqual(tableShape(ed.view.state.doc).aligns, ['left', 'center', 'center', 'right', null]);
    undo(ed);
    checkOp(ed, addColumnAfter, [['h1', 'h2', 'h3', '', 'h4'], ['a1', 'a2', 'a3', '', 'a4'], ['b1', 'b2', 'b3', '', 'b4'], ['c1', 'c2', 'c3', '', 'c4']]);
    assert.equal(run(ed, addColumnAfter), true);
    assert.deepEqual(tableShape(ed.view.state.doc).aligns, ['left', 'center', 'right', 'right', null]);
  });
});

test('multi-cell: a selection reaching outside the table, or into another table, is refused', async () => {
  const md = `Intro.\n\n${T22}\nMid.\n\n| x | y |\n| --- | --- |\n| z | w |\n`;
  await withEd(md, (ed) => {
    const cmds = [addRowBefore, addRowAfter, deleteRow, addColumnBefore, addColumnAfter, deleteColumn];
    const before = ed.view.state.doc;
    const cell = (s) => { let p = null; before.descendants((n, pos) => { if (p === null && n.type.name === 'table_cell' && n.textContent === s) p = pos + 2; return p === null; }); return p; };
    for (const [a, b] of [[2, cell('c')], [cell('d'), cell('d') + 12], [cell('c'), cell('z')]]) {
      ed.view.dispatch(ed.view.state.tr.setSelection(TextSelection.create(ed.view.state.doc, a, b)));
      for (const c of cmds) { assert.equal(run(ed, c), false, `${a}-${b}`); }
      ed.view.dispatch(ed.view.state.tr.setSelection(TextSelection.create(ed.view.state.doc, b, a)));
      for (const c of cmds) { assert.equal(run(ed, c), false, `${b}-${a}`); }
    }
    assert.ok(ed.view.state.doc.eq(before));
  });
});

// A186 (2): docmodel's table_cell content is `inline*`, so no cell can hold a block. These prove
// the parse and paste paths keep it so.
const allCellsInline = (doc) => {
  let ok = true;
  doc.descendants((n) => { if (n.type.name === 'table_cell') n.forEach((c) => { if (!c.isInline) ok = false; }); });
  return ok;
};

test('inline cells: the schema allows only inline content in a cell; parse of block-ish Markdown keeps cells inline', async () => {
  const { schema } = await import('docmodel');
  const cellType = schema.nodes.table_cell;
  assert.equal(cellType.contentMatch.matchType(schema.nodes.paragraph), null);
  assert.ok(cellType.contentMatch.matchType(schema.nodes.text));
  assert.throws(() => cellType.createChecked(null, [schema.nodes.paragraph.create()]));
  const doc = parseMarkdown('| a | b |\n| --- | --- |\n| - item x | > q `c` **b** $x$ |\n| # h | 1. n |\n');
  doc.check();
  assert.ok(allCellsInline(doc));
});

test('inline cells: pasting blocks (paragraphs, a list, a heading) into a cell keeps every cell inline and the table intact', async () => {
  // jsdom has no ClipboardEvent; view.pasteHTML/pasteText only construct one to pass to handlers.
  if (!globalThis.ClipboardEvent) globalThis.ClipboardEvent = class extends window.Event { constructor(t) { super(t); this.clipboardData = null; } };
  await withEd(T22, (ed) => {
    cursorIn(ed, 'c');
    ed.view.pasteHTML('<p>one</p><ul><li>two</li><li>three</li></ul><h2>four</h2>');
    const doc = ed.view.state.doc;
    doc.check();
    assert.ok(allCellsInline(doc), 'every cell stays inline');
    // ProseMirror fits each pasted block into a new cell of the row: the row is now ragged.
    const rows = tableShape(doc).rows;
    assert.ok(rows[1].length > 2, JSON.stringify(rows));
    // Column commands refuse a ragged table (column indices are ambiguous) and change nothing.
    cursorIn(ed, 'a');
    for (const c of [addColumnBefore, addColumnAfter, deleteColumn]) assert.equal(run(ed, c), false);
    assert.ok(ed.view.state.doc.eq(doc));
    // Row commands still work; deleting the ragged row repairs the table in one undo step.
    cursorIn(ed, 'd');
    checkOp(ed, deleteRow, [['a', 'b']]);
    assert.equal(run(ed, deleteRow), true);
    assert.equal(run(ed, addColumnAfter), true);
    assert.deepEqual(tableShape(ed.view.state.doc).rows, [['a', 'b', '']]);
    assertRoundTrip(ed);
  });
  await withEd(T22, (ed) => {
    cursorIn(ed, 'b');
    ed.view.pasteText('x\n\n- y\n\n# z');
    ed.view.state.doc.check();
    assert.ok(allCellsInline(ed.view.state.doc));
  });
});
