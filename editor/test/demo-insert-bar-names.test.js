// BH-08 slice 2 (A182): names and references in the demo's insert bar. "Name…" names the figure,
// table or top-level section at the cursor (in-page dialog, never window.prompt); "Reference…" lists
// the document's named targets with their current numbers and inserts the chosen one; a status area
// beside the bar lists dangling references, duplicate names and detached names. Each gives the
// Markdown its command (src/index.js) gives and is one undo step. Synthetic samples only.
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
const { insertTable, insertFigure, setFigureName, setTableName, setSectionName, insertFigureRef, insertTableRef,
  insertSectionRef, undo } = await import('../src/index.js');
const { serializeMarkdown } = await import('docmodel');

const tick = () => new Promise((r) => setTimeout(r, 0));
const view = () => demoState.editor.view;
const md = () => demoState.editor.getMarkdown();
const $ = (id) => /** @type {any} */ (document.getElementById(id));
const loaded = md();

const expected = (cmd) => {
  let next = null;
  assert.equal(cmd(view().state, (tr) => { next = view().state.apply(tr); }), true, 'the command applies');
  return serializeMarkdown(next.doc);
};
const setCursor = (pos) => view().dispatch(view().state.tr.setSelection(TextSelection.create(view().state.doc, pos)));
const cursorInParagraph = () => {
  let pos = -1;
  view().state.doc.descendants((n, p) => { if (pos < 0 && n.type.name === 'paragraph' && n.textContent.length > 5) pos = p + 1 + n.content.size; });
  setCursor(pos);
};
/** Cursor into the first top-level heading whose text is `text`. */
const cursorInHeading = (text) => {
  let pos = -1;
  view().state.doc.forEach((n, p) => { if (pos < 0 && n.type.name === 'heading' && n.textContent === text) pos = p + 1; });
  setCursor(pos);
};
/** Insert a figure after the first paragraph; the cursor ends in it. */
const addFigure = (src = 'figures/a.png') => { cursorInParagraph(); insertFigure(src, 'Cap')(view().state, view().dispatch); };
const cursorInTable = () => {
  cursorInParagraph();
  insertTable(2, 3)(view().state, view().dispatch);
  let pos = -1;
  view().state.doc.descendants((n, p) => { if (pos < 0 && n.type.name === 'table') pos = p + n.child(0).nodeSize + 3; });
  setCursor(pos);
};
const press = async (id) => { $(id).focus(); $(id).click(); await tick(); };
const reset = () => { while (md() !== loaded && undo({ view: view() })); assert.equal(md(), loaded); };
const focused = () => document.activeElement === view().dom;

/** Name the target at the cursor through the dialog. */
const nameIt = async (name) => {
  await press('name-target');
  assert.equal($('name-dialog').hidden, false, 'name dialog shown');
  assert.equal(document.activeElement, $('name-input'));
  $('name-input').value = name;
  $('name-ok').click();
  await tick();
};

test('the bar has Name… and Reference… and a status area beside it', () => {
  const bar = $('insert-bar');
  assert.ok(bar.contains($('name-target')) && bar.contains($('insert-ref')));
  assert.ok($('xref-status'), 'status area present');
});

for (const [kind, place, cmd] of [
  ['figure', () => addFigure(), setFigureName],
  ['table', () => cursorInTable(), setTableName],
  ['section', () => cursorInHeading('Context'), setSectionName],
]) {
  test(`naming a ${kind} gives the Markdown its command gives, one undo step, focus back`, async () => {
    place(); await tick();
    const before = md();
    assert.equal($('name-target').disabled, false);
    const want = expected(cmd('n1'));
    await nameIt('n1');
    assert.equal($('name-dialog').hidden, true);
    assert.equal(md(), want);
    assert.ok(focused(), 'focus in the editor');
    assert.equal(prompted, 0, 'never window.prompt');
    undo({ view: view() });
    assert.equal(md(), before, 'one undo step');
    reset();
  });
}

test('a refused name keeps the dialog open with a message; Cancel changes nothing', async () => {
  addFigure(); await tick();
  const before = md();
  await nameIt('bad name!');
  assert.equal($('name-dialog').hidden, false, 'dialog stays open');
  assert.match($('name-message').textContent, /\S/, 'a message');
  assert.equal(md(), before);
  $('name-cancel').click(); await tick();
  assert.equal($('name-dialog').hidden, true);
  assert.equal(md(), before);
  assert.ok(focused());
  reset();
});

test('Name… is disabled where no set-name command applies; Reference… with no names is disabled', async () => {
  cursorInParagraph(); await tick();
  assert.equal($('name-target').disabled, true);
  assert.equal($('insert-ref').disabled, true, 'no names in the document');
});

const entries = () => [...document.querySelectorAll('#ref-list button')].map((b) => b.textContent);

test('the reference list shows each named target with its current number, following a renumbering', async () => {
  addFigure('figures/a.png'); setFigureName('fa')(view().state, view().dispatch);
  cursorInTable(); setTableName('ta')(view().state, view().dispatch);
  cursorInHeading('Method'); setSectionName('sm')(view().state, view().dispatch);
  cursorInParagraph(); await tick();
  assert.equal($('insert-ref').disabled, false);
  await press('insert-ref');
  assert.equal($('ref-dialog').hidden, false);
  const list = entries();
  assert.equal(list.length, 3);
  assert.ok(list.some((t) => /Figure/.test(t) && /\bfa\b/.test(t) && /\b1\b/.test(t)), list.join(' | '));
  assert.ok(list.some((t) => /Table/.test(t) && /\bta\b/.test(t) && /\b1\b/.test(t)), list.join(' | '));
  assert.ok(list.some((t) => /Section/.test(t) && /\bsm\b/.test(t) && /\b2\b/.test(t)), list.join(' | '));
  $('ref-cancel').click(); await tick();
  assert.equal($('ref-dialog').hidden, true);
  assert.ok(focused());
  // an earlier figure: fa becomes Figure 2
  let first = -1;
  view().state.doc.forEach((n, p) => { if (first < 0 && n.type.name === 'paragraph') first = p; });
  view().dispatch(view().state.tr.insert(first, view().state.schema.nodes.paragraph.create(null, view().state.schema.nodes.image.create({ src: 'figures/z.png' }))));
  cursorInParagraph(); await tick();
  await press('insert-ref');
  assert.ok(entries().some((t) => /Figure/.test(t) && /\bfa\b/.test(t) && /\b2\b/.test(t)), entries().join(' | '));
  $('ref-cancel').click(); await tick();
  reset();
});

for (const [kind, word, cmd] of [['figure', 'Figure', insertFigureRef], ['table', 'Table', insertTableRef], ['section', 'Section', insertSectionRef]]) {
  test(`choosing the ${kind} entry gives ${cmd.name}'s Markdown, one undo step, focus back`, async () => {
    addFigure(); setFigureName('x1')(view().state, view().dispatch);
    cursorInTable(); setTableName('x1')(view().state, view().dispatch);
    cursorInHeading('Method'); setSectionName('x1')(view().state, view().dispatch);
    cursorInParagraph(); await tick();
    const before = md();
    const want = expected(cmd('x1'));
    await press('insert-ref');
    const b = [...document.querySelectorAll('#ref-list button')].find((x) => x.textContent.startsWith(word));
    assert.ok(b, `${word} entry`);
    b.click(); await tick();
    assert.equal($('ref-dialog').hidden, true);
    assert.equal(md(), want);
    assert.ok(focused());
    undo({ view: view() });
    assert.equal(md(), before, 'one undo step');
    reset();
  });
}

test('Reference… is disabled inside a code block even with names (the insert commands refuse)', async () => {
  addFigure(); setFigureName('c1')(view().state, view().dispatch);
  const { state } = view();
  view().dispatch(state.tr.insert(state.doc.content.size, state.schema.nodes.code_block.create(null, state.schema.text('x = 1'))));
  setCursor(view().state.doc.content.size - 2); await tick();
  assert.equal(insertFigureRef('c1')(view().state), false);
  assert.equal($('insert-ref').disabled, true);
  assert.equal($('name-target').disabled, true);
  reset();
});

const status = () => $('xref-status').textContent;
test('the status area is empty for a clean document', async () => {
  reset(); await tick();
  assert.equal(status().trim(), '');
});

test('the status area lists a dangling reference', async () => {
  cursorInParagraph();
  const { state } = view();
  view().dispatch(state.tr.insert(state.selection.from, state.schema.text('Figure', [state.schema.marks.link.create({ href: '#fig:ghost' })])));
  await tick();
  assert.match(status(), /ghost/);
  assert.match(status(), /dangling/i);
  reset(); await tick();
  assert.equal(status().trim(), '');
});

test('the status area lists a duplicate name', async () => {
  addFigure('figures/a.png'); setFigureName('twin')(view().state, view().dispatch);
  addFigure('figures/b.png'); setFigureName('twin')(view().state, view().dispatch);
  await tick();
  assert.match(status(), /twin/);
  assert.match(status(), /duplicate/i);
  reset(); await tick();
  assert.equal(status().trim(), '');
});

test('the status area lists a detached name', async () => {
  const { state } = view();
  let first = -1;
  state.doc.forEach((n, p) => { if (first < 0 && n.type.name === 'paragraph') first = p; });
  view().dispatch(state.tr.insert(first, state.schema.nodes.html_block.create({ value: '<!-- tbl:lost -->' })));
  await tick();
  assert.match(status(), /lost/);
  assert.match(status(), /detached/i);
  reset(); await tick();
  assert.equal(status().trim(), '');
});
