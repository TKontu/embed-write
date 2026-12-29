// BH-08 slice 1 (A181): the demo's insert bar. Each button gives the Markdown its command (from
// src/index.js) gives, is disabled where that command refuses at the cursor, is one undo step and
// puts the focus back in the editor. The figure path and caption come from an in-page dialog,
// never window.prompt. Drives the real demo page (index.html, app.js) over the synthetic samples.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { setupDom } from './dom.js';

const w = setupDom();
// jsdom has no layout; scrollIntoView after a command or an undo measures ranges (as in demo-noscroll.test.js).
w.Range.prototype.getClientRects = () => [];
w.Range.prototype.getBoundingClientRect = () => ({ top: 0, bottom: 0, left: 0, right: 0, width: 0, height: 0 });
const demoDir = fileURLToPath(new URL('../demo/', import.meta.url));
const dataDir = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const html = readFileSync(join(demoDir, 'index.html'), 'utf8');
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = /<body>([\s\S]*)<\/body>/.exec(html)[1].replace(/<script[\s\S]*?<\/script>/g, '');

const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
globalThis.fetch = async (url) => {
  const u = String(url);
  if (u === '/api/legend') return json(JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')));
  if (u === '/api/genre') return json(JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8')));
  if (u === '/api/samples') return json({ samples: ['synthetic-sample-1.md'] });
  if (u === '/api/sample/synthetic-sample-1.md') return new Response(readFileSync(join(dataDir, 'synthetic-sample-1.md'), 'utf8'));
  if (u === '/api/corrections/synthetic-sample-1.md') return json([]);
  return json({ error: 'not found' }, 404);
};
let prompted = 0;
w.prompt = globalThis.prompt = () => { prompted += 1; return 'wrong.png'; };

const { demoState } = await import('../demo/app.js');
for (let i = 0; i < 300 && !demoState.editor; i += 1) await new Promise((r) => setTimeout(r, 10));
// D-216 deleted mountInsertBar from app.js by default; mount it explicitly here to keep testing insert-bar.js.
assert.equal(document.getElementById('insert-bar'), null, 'D-216: insert-bar is not mounted by default in app.js');
const { mountInsertBar } = await import('../demo/insert-bar.js');
const { Plugin, TextSelection } = await import('@milkdown/prose/state');
const insertBar = mountInsertBar(/** @type {HTMLElement} */ (document.querySelector('main.layout')), () => demoState.editor);
demoState.editor.view.updateState(demoState.editor.view.state.reconfigure({
  plugins: [...demoState.editor.view.state.plugins, new Plugin({ view: () => ({ update: () => insertBar.refresh() }) })],
}));
insertBar.refresh();
const { insertTable, addRowAfter, addColumnAfter, deleteRow, deleteColumn, insertFigure, insertFootnote, undo, footnoteLabelAt, deleteFootnote, footnoteReferencesFor, footnoteDefinitionFor } = await import('../src/index.js');
const { serializeMarkdown } = await import('docmodel');

const tick = () => new Promise((r) => setTimeout(r, 0));
const view = () => demoState.editor.view;
const md = () => demoState.editor.getMarkdown();
const btn = (id) => /** @type {HTMLButtonElement} */ (document.getElementById(id));
const loaded = md();

/** Markdown the command gives at the current state (state copy, the view untouched). */
const expected = (cmd) => {
  let next = null;
  assert.equal(cmd(view().state, (tr) => { next = view().state.apply(tr); }), true, 'the command applies');
  return serializeMarkdown(next.doc);
};
/** Cursor at the end of the first paragraph's text. */
const cursorInParagraph = () => {
  let pos = -1;
  view().state.doc.descendants((n, p) => { if (pos < 0 && n.type.name === 'paragraph' && n.textContent.length > 5) pos = p + 1 + n.content.size; });
  view().dispatch(view().state.tr.setSelection(TextSelection.create(view().state.doc, pos)));
};
/** Press the bar's button, as a pointer would (focus moves to the button first). */
const press = async (id) => { btn(id).focus(); btn(id).click(); await tick(); };
const reset = () => { while (md() !== loaded && undo({ view: view() })); assert.equal(md(), loaded); };

test('the bar is above the editor with the seven slice-1 buttons', () => {
  const bar = document.getElementById('insert-bar');
  assert.ok(bar, 'bar present on the served page');
  for (const id of ['insert-table', 'add-row', 'add-column', 'delete-row', 'delete-column', 'insert-figure', 'insert-footnote']) {
    assert.ok(bar.contains(btn(id)), id);
    assert.equal(btn(id).type, 'button');
  }
  assert.ok(bar.compareDocumentPosition(document.getElementById('editor')) & w.Node.DOCUMENT_POSITION_FOLLOWING);
});

test('outside a table: table insert, figure and footnote enabled; row and column buttons disabled', async () => {
  cursorInParagraph(); await tick();
  for (const id of ['insert-table', 'insert-figure', 'insert-footnote']) assert.equal(btn(id).disabled, false, id);
  for (const id of ['add-row', 'add-column', 'delete-row', 'delete-column']) assert.equal(btn(id).disabled, true, id);
});

test('insert table gives the Markdown of insertTable(2, 3) (3 columns by 2 rows), one undo step, focus back', async () => {
  cursorInParagraph();
  const want = expected(insertTable(2, 3));
  await press('insert-table');
  assert.equal(md(), want);
  assert.match(md(), /\|[^\n]*\|[^\n]*\|[^\n]*\|\n\|[ :-]+\|[ :-]+\|[ :-]+\|\n\|[^\n]*\|[^\n]*\|[^\n]*\|\n/, 'header, delimiter and one body row of 3 cells');
  assert.equal(view().hasFocus() || document.activeElement === view().dom, true, 'focus in the editor');
  assert.equal(btn('insert-table').disabled, true, 'insert table refuses inside a table');
  // the cursor is in the header row: delete row refuses there (own test below)
  for (const id of ['add-row', 'add-column', 'delete-column']) assert.equal(btn(id).disabled, false, id);
  undo({ view: view() });
  assert.equal(md(), loaded, 'one undo step');
});

const inTable = async () => {
  cursorInParagraph();
  await press('insert-table');
  // into the first body cell, where delete row applies
  let pos = -1;
  view().state.doc.descendants((n, p) => { if (pos < 0 && n.type.name === 'table') pos = p + n.child(0).nodeSize + 3; });
  view().dispatch(view().state.tr.setSelection(TextSelection.create(view().state.doc, pos)));
  await tick();
  return md();
};

for (const [id, cmd] of [['add-row', addRowAfter], ['add-column', addColumnAfter], ['delete-row', deleteRow], ['delete-column', deleteColumn]]) {
  test(`${id} gives the Markdown its command gives, one undo step, focus back`, async () => {
    const before = await inTable();
    assert.equal(btn(id).disabled, false);
    const want = expected(cmd);
    await press(id);
    assert.equal(md(), want);
    assert.notEqual(md(), before);
    assert.equal(document.activeElement, view().dom, 'focus in the editor');
    undo({ view: view() });
    assert.equal(md(), before, 'one undo step');
    reset();
  });
}

test('delete row is disabled in the header row (deleteRow refuses there)', async () => {
  cursorInParagraph();
  await press('insert-table');
  assert.equal(deleteRow(view().state), false);
  assert.equal(btn('delete-row').disabled, true);
  reset();
});

const dialog = () => document.getElementById('figure-dialog');
test('insert figure asks path and caption in an in-page dialog and gives insertFigure\'s Markdown', async () => {
  cursorInParagraph();
  const want = expected(insertFigure('figures/synthetic.png', 'A synthetic caption'));
  await press('insert-figure');
  assert.ok(dialog() && !dialog().hidden, 'dialog shown');
  assert.equal(document.activeElement, document.getElementById('figure-path'));
  document.getElementById('figure-path').value = 'figures/synthetic.png';
  document.getElementById('figure-caption').value = 'A synthetic caption';
  document.getElementById('figure-ok').click();
  await tick();
  assert.equal(dialog().hidden, true);
  assert.equal(md(), want);
  assert.equal(document.activeElement, view().dom, 'focus in the editor');
  assert.equal(prompted, 0, 'never window.prompt');
  undo({ view: view() });
  assert.equal(md(), loaded, 'one undo step');
});

test('figure dialog: Cancel, an empty path or Escape change nothing and give the focus back', async () => {
  for (const act of [
    () => document.getElementById('figure-cancel').click(),
    () => { document.getElementById('figure-path').value = '  '; document.getElementById('figure-ok').click(); },
    () => document.getElementById('figure-path').dispatchEvent(new w.KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true })),
  ]) {
    cursorInParagraph();
    await press('insert-figure');
    act(); await tick();
    assert.equal(dialog().hidden, true);
    assert.equal(md(), loaded);
    assert.equal(document.activeElement, view().dom);
  }
});

test('insert footnote gives insertFootnote\'s Markdown, one undo step, focus back', async () => {
  cursorInParagraph();
  const want = expected(insertFootnote());
  await press('insert-footnote');
  assert.equal(md(), want);
  assert.match(md(), /\[\^\d+\]:/);
  assert.equal(document.activeElement, view().dom);
  undo({ view: view() });
  assert.equal(md(), loaded, 'one undo step');
});

test('figure and footnote buttons are disabled inside a code block (their commands refuse)', async () => {
  const { state } = view();
  const code = state.schema.nodes.code_block.create(null, state.schema.text('x = 1'));
  view().dispatch(state.tr.insert(state.doc.content.size, code));
  view().dispatch(view().state.tr.setSelection(TextSelection.create(view().state.doc, view().state.doc.content.size - 2)));
  await tick();
  assert.equal(insertFootnote()(view().state), false);
  assert.equal(btn('insert-footnote').disabled, true);
  assert.equal(btn('insert-figure').disabled, true);
  reset();
});

// BH-04 (A189): "Go to footnote" and "Delete footnote" beside "Footnote", on the footnote at the
// caret (footnoteLabelAt from src/index.js). No dialog: undo is the safety.
describeFootnoteFollowDelete();
function describeFootnoteFollowDelete() {
  /** Insert a footnote through the bar with text in its definition and a second reference to it at the doc's first paragraph start. */
  const setup = async () => {
    cursorInParagraph();
    await press('insert-footnote');
    view().dispatch(view().state.tr.insertText('Note text.'));
    const label = footnoteLabelAt(view().state);
    assert.ok(label, 'caret in the new definition');
    const { schema } = view().state;
    let first = -1;
    view().state.doc.descendants((n, p) => { if (first < 0 && n.type.name === 'paragraph') first = p + 1; });
    view().dispatch(view().state.tr.insert(first, [schema.text(label, [schema.marks.footnote_reference.create({ label })]), schema.text(' ')]));
    await tick();
    return label;
  };
  const toPos = async (pos) => { view().dispatch(view().state.tr.setSelection(TextSelection.create(view().state.doc, pos))); await tick(); };
  const esc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

  test('the two footnote buttons sit beside "Footnote"; in ordinary text both are disabled', async () => {
    assert.equal(btn('insert-footnote').nextElementSibling, btn('goto-footnote'));
    assert.equal(btn('goto-footnote').nextElementSibling, btn('delete-footnote'));
    for (const id of ['goto-footnote', 'delete-footnote']) assert.equal(btn(id).type, 'button', id);
    cursorInParagraph(); await tick();
    assert.equal(footnoteLabelAt(view().state), null);
    assert.equal(btn('goto-footnote').disabled, true);
    assert.equal(btn('delete-footnote').disabled, true);
  });

  test('go to footnote: from the definition to its first reference and back, focus in the editor', async () => {
    const label = await setup();
    const refs = footnoteReferencesFor(view().state, label);
    const def = footnoteDefinitionFor(view().state, label);
    await toPos(def.from + 3);
    assert.equal(btn('goto-footnote').disabled, false);
    assert.equal(btn('delete-footnote').disabled, false);
    await press('goto-footnote');
    assert.equal(view().state.selection.head, refs[0].from);
    assert.equal(document.activeElement, view().dom);
    assert.equal(btn('goto-footnote').disabled, false, 'at a reference');
    await press('goto-footnote');
    assert.equal(view().state.selection.head, def.from + 2, 'start of the definition content');
    assert.equal(document.activeElement, view().dom);
    reset();
  });

  test('delete footnote: every reference and the definition go, one undo step restores both, focus back', async () => {
    const label = await setup();
    assert.equal(footnoteReferencesFor(view().state, label).length, 2);
    const before = md();
    await toPos(footnoteReferencesFor(view().state, label)[1].to);
    let next = null;
    deleteFootnote(label)(view().state, (tr) => { next = view().state.apply(tr); });
    const want = serializeMarkdown(next.doc);
    await press('delete-footnote');
    assert.equal(md(), want);
    assert.doesNotMatch(md(), new RegExp(`\\[\\^${esc(label)}\\]`));
    assert.equal(document.activeElement, view().dom);
    assert.equal(prompted, 0, 'no window.prompt');
    assert.equal(btn('delete-footnote').disabled, true, 'no footnote at the caret after the delete');
    undo({ view: view() });
    assert.equal(md(), before, 'one undo step restores every reference and the definition');
    reset();
  });

  test('delete footnote from inside the definition', async () => {
    const label = await setup();
    await toPos(footnoteDefinitionFor(view().state, label).from + 3);
    await press('delete-footnote');
    assert.equal(footnoteReferencesFor(view().state, label).length, 0);
    assert.equal(footnoteDefinitionFor(view().state, label), null);
    reset();
  });
}
