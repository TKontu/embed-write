// @ts-check
// BH-01: GFM table commands (insert table, add/delete row and column) and Tab/Shift-Tab cell
// navigation. Pure ProseMirror commands over docmodel's table/table_row/table_cell; no merged cells.
// Ids: every node made here has id null and idPlugin (docmodel) gives it a fresh ULID in the same
// history event (appendTransaction), the docmodel's rule for new nodes; kept rows and cells are
// copied with their ids. Align: GFM stores align per column (the delimiter row); parse puts it on
// every cell of the column and serialize reads the header row, so a new cell takes its column's
// header align and a new column takes the align of the column it was added beside.
// Production caller: createEditor wires tableKeymap (Tab/Shift-Tab). The other commands are
// exported and unwired by design: no menu/toolbar UI calls them yet (BH-01 note).
import { keymap } from '@milkdown/prose/keymap';
import { TextSelection } from '@milkdown/prose/state';
import { ownUndoStep } from './undostep.js';
import { Fragment } from '@milkdown/prose/model';
import { schema } from 'docmodel';

/** @typedef {import('prosemirror-state').Command} Command */
/** @typedef {import('prosemirror-model').Node} PMNode */

/**
 * The table around the selection head, or null.
 * @param {import('prosemirror-state').EditorState} state
 * @returns {{ table: PMNode, pos: number, row: number, col: number } | null}
 */
function tableAt(state) {
  const $h = state.selection.$head;
  for (let d = $h.depth; d > 1; d--) {
    if ($h.node(d).type === schema.nodes.table_cell) {
      return { table: $h.node(d - 2), pos: $h.before(d - 2), row: $h.index(d - 2), col: $h.index(d - 1) };
    }
  }
  return null;
}

/** @param {PMNode} table @param {number} col */
const alignOf = (table, col) => table.firstChild?.maybeChild(col)?.attrs.align ?? null;

/** @param {PMNode} table @returns {PMNode} an empty row with the columns' aligns */
const emptyRow = (table) => {
  const cells = [];
  for (let c = 0; c < (table.firstChild?.childCount ?? 0); c++) {
    cells.push(schema.nodes.table_cell.create({ align: alignOf(table, c) }));
  }
  return schema.nodes.table_row.create(null, cells);
};

/** Position just inside the end of cell (row, col) of a table starting at tablePos. */
function cellEnd(/** @type {PMNode} */ table, /** @type {number} */ tablePos, /** @type {number} */ row, /** @type {number} */ col) {
  let p = tablePos + 1;
  for (let r = 0; r < row; r++) p += table.child(r).nodeSize;
  p += 1;
  const tr = table.child(row);
  for (let c = 0; c < col; c++) p += tr.child(c).nodeSize;
  return p + 1 + tr.child(col).content.size;
}

/**
 * Replace the table with `next` (or remove it when null), put the cursor in (row, col) and dispatch
 * as its own undo step.
 * @param {import('prosemirror-state').EditorState} state
 * @param {((tr: import('prosemirror-state').Transaction) => void) | undefined} dispatch
 * @param {{ table: PMNode, pos: number }} at
 * @param {PMNode | null} next @param {number} row @param {number} col
 */
function apply(state, dispatch, at, next, row, col) {
  if (!dispatch) return true;
  const end = at.pos + at.table.nodeSize;
  const tr = state.tr;
  if (next) {
    tr.replaceWith(at.pos, end, next);
    tr.setSelection(TextSelection.create(tr.doc, cellEnd(next, at.pos, row, col)));
  } else {
    tr.delete(at.pos, end);
    tr.setSelection(TextSelection.near(tr.doc.resolve(Math.min(at.pos, tr.doc.content.size)), -1));
  }
  dispatch(ownUndoStep(tr).scrollIntoView());
  return true;
}

/** @param {PMNode} table @param {(rows: PMNode[]) => void} edit */
const withRows = (table, edit) => {
  /** @type {PMNode[]} */ const rows = [];
  table.forEach((r) => rows.push(r));
  edit(rows);
  return table.copy(Fragment.fromArray(rows));
};

/** @param {PMNode} table @param {(cells: PMNode[]) => void} edit */
const withCells = (table, edit) => {
  /** @type {PMNode[]} */ const rows = [];
  table.forEach((r) => {
    /** @type {PMNode[]} */ const cells = [];
    r.forEach((c) => cells.push(c));
    edit(cells);
    rows.push(r.copy(Fragment.fromArray(cells)));
  });
  return table.copy(Fragment.fromArray(rows));
};

/**
 * Insert a `rows` x `cols` table (rows counts the header row; both at least 1) after the block
 * holding the cursor, or in place of an empty top-level paragraph. Cursor in the first header cell.
 * @param {number} rows @param {number} cols @returns {Command}
 */
export const insertTable = (rows, cols) => (state, dispatch) => {
  if (tableAt(state) || !(rows >= 1 && cols >= 1)) return false;
  const $h = state.selection.$head;
  const cells = () => Array.from({ length: cols }, () => schema.nodes.table_cell.create());
  const table = schema.nodes.table.create(null,
    Array.from({ length: rows }, () => schema.nodes.table_row.create(null, cells())));
  let from; let to;
  if ($h.depth === 0) { from = to = $h.pos; } else {
    const top = $h.node(1);
    const empty = top.type === schema.nodes.paragraph && top.content.size === 0;
    from = empty ? $h.before(1) : $h.after(1);
    to = empty ? $h.after(1) : from;
  }
  if (!dispatch) return true;
  const tr = state.tr.replaceWith(from, to, table);
  tr.setSelection(TextSelection.create(tr.doc, from + 3));
  dispatch(ownUndoStep(tr).scrollIntoView());
  return true;
};

/** @param {0 | 1} side @returns {Command} */
const addRow = (side) => (state, dispatch) => {
  const at = tableAt(state);
  if (!at) return false;
  const i = Math.max(1, at.row + side);
  return apply(state, dispatch, at, withRows(at.table, (rs) => rs.splice(i, 0, emptyRow(at.table))), i, at.col);
};
/** New empty row above the cursor's row (below the header when the cursor is in the header). */
export const addRowBefore = addRow(0);
/** New empty row below the cursor's row. */
export const addRowAfter = addRow(1);

/**
 * Delete the cursor's row. Refuses the header row while body rows remain; removes the table when
 * it is the last row.
 * @type {Command}
 */
export const deleteRow = (state, dispatch) => {
  const at = tableAt(state);
  if (!at) return false;
  const n = at.table.childCount;
  if (n === 1) return apply(state, dispatch, at, null, 0, 0);
  if (at.row === 0) return false;
  const next = withRows(at.table, (rs) => rs.splice(at.row, 1));
  return apply(state, dispatch, at, next, Math.min(at.row, n - 2), at.col);
};

/** @param {0 | 1} side @returns {Command} */
const addColumn = (side) => (state, dispatch) => {
  const at = tableAt(state);
  if (!at) return false;
  const i = at.col + side;
  const align = alignOf(at.table, at.col);
  const next = withCells(at.table, (cs) => cs.splice(i, 0, schema.nodes.table_cell.create({ align })));
  return apply(state, dispatch, at, next, at.row, i);
};
/** New empty column, with the cursor column's align, left of the cursor's column. */
export const addColumnBefore = addColumn(0);
/** New empty column, with the cursor column's align, right of the cursor's column. */
export const addColumnAfter = addColumn(1);

/**
 * Delete the cursor's column; removes the table when it is the last column.
 * @type {Command}
 */
export const deleteColumn = (state, dispatch) => {
  const at = tableAt(state);
  if (!at) return false;
  const n = at.table.firstChild?.childCount ?? 0;
  if (n <= 1) return apply(state, dispatch, at, null, 0, 0);
  const next = withCells(at.table, (cs) => cs.splice(at.col, 1));
  return apply(state, dispatch, at, next, at.row, Math.min(at.col, n - 2));
};

/**
 * Tab: next cell; at the last cell adds a row and moves to its first cell (one undo step).
 * @type {Command}
 */
export const nextCell = (state, dispatch) => {
  const at = tableAt(state);
  if (!at) return false;
  const cols = at.table.child(at.row).childCount;
  if (at.col + 1 < cols) {
    if (dispatch) {
      const p = cellEnd(at.table, at.pos, at.row, at.col + 1);
      dispatch(state.tr.setSelection(TextSelection.create(state.doc, p)).scrollIntoView());
    }
    return true;
  }
  if (at.row + 1 < at.table.childCount) {
    if (dispatch) {
      const p = cellEnd(at.table, at.pos, at.row + 1, 0);
      dispatch(state.tr.setSelection(TextSelection.create(state.doc, p)).scrollIntoView());
    }
    return true;
  }
  const next = withRows(at.table, (rs) => rs.push(emptyRow(at.table)));
  return apply(state, dispatch, at, next, at.row + 1, 0);
};

/**
 * Shift-Tab: previous cell; at the first cell a handled no-op.
 * @type {Command}
 */
export const previousCell = (state, dispatch) => {
  const at = tableAt(state);
  if (!at) return false;
  if (at.row === 0 && at.col === 0) return true;
  const row = at.col > 0 ? at.row : at.row - 1;
  const col = at.col > 0 ? at.col - 1 : at.table.child(row).childCount - 1;
  if (dispatch) {
    const p = cellEnd(at.table, at.pos, row, col);
    dispatch(state.tr.setSelection(TextSelection.create(state.doc, p)).scrollIntoView());
  }
  return true;
};

/**
 * Tab/Shift-Tab inside a table; outside one the keys are not handled (unchanged behaviour).
 * Production caller: createEditor.
 * @param {{ isRich?: () => boolean }} [opts]
 */
export function tableKeymap({ isRich = () => true } = {}) {
  /** @param {Command} c @returns {Command} */
  const gate = (c) => (s, d, v) => isRich() && c(s, d, v);
  return keymap({ Tab: gate(nextCell), 'Shift-Tab': gate(previousCell) });
}

/**
 * BH-03: tables in document order, numbered 1..N (computed, never stored). `pos` is the table's
 * start. Production caller: xref.js tableRefs/insertTableRef (unwired by design until a
 * cross-reference UI row).
 * @param {PMNode} doc @returns {{ number: number, pos: number }[]}
 */
export function tableNumbers(doc) {
  /** @type {{ number: number, pos: number }[]} */
  const out = [];
  doc.descendants((n, pos) => {
    if (n.type.name !== 'table') return !n.isTextblock;
    out.push({ number: out.length + 1, pos });
    return false;
  });
  return out;
}
