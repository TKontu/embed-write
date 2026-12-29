// BH-08 slice-2 minors (A184): the bar's name parsing comes from xref.js (namedTargets), the name
// dialog says why a name was refused, and each of the bar's dialogs (Name…, Reference…, Figure…)
// keeps Tab inside it, and closes on Escape or a press outside with the document unchanged.
// Synthetic samples only.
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
// D-216 deleted mountInsertBar from app.js by default; mount it explicitly here to keep testing insert-bar.js dialogs.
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
  $('name-input').value = name;
  $('name-ok').click();
  await tick();
};
const key = (target, k, shiftKey = false) => {
  const e = new w.KeyboardEvent('keydown', { key: k, shiftKey, bubbles: true, cancelable: true });
  target.dispatchEvent(e);
  if (k === 'Tab' && !e.defaultPrevented) {
    // jsdom does not move focus on Tab; emulate the browser's next/previous focusable in the page.
    const all = [...document.querySelectorAll('button:not([disabled]), input, [contenteditable="true"]')]
      .filter((x) => !x.closest('[hidden]'));
    const i = all.indexOf(target);
    all[(i + (shiftKey ? -1 : 1) + all.length) % all.length].focus();
  }
};
const { namedTargets } = await import('../src/index.js');

test('namedTargets (src/index.js) lists named figures, tables and sections with kind, name, position, number', async () => {
  addFigure('figures/a.png'); setFigureName('fa')(view().state, view().dispatch);
  addFigure('figures/b.png'); setFigureName('fa')(view().state, view().dispatch); // duplicate: the first keeps it
  cursorInTable(); setTableName('ta')(view().state, view().dispatch);
  cursorInHeading('Context'); setSectionName('sc')(view().state, view().dispatch);
  const got = namedTargets(view().state.doc);
  assert.deepEqual(got.map((t) => [t.kind, t.name]), [['fig', 'fa'], ['tbl', 'ta'], ['sec', 'sc']]);
  for (const t of got) {
    assert.equal(typeof t.pos, 'number');
    const n = view().state.doc.nodeAt(t.pos);
    assert.ok(n, `a node at ${t.kind} pos`);
    assert.equal(n.type.name, { fig: 'paragraph', tbl: 'table', sec: 'heading' }[t.kind]);
  }
  assert.equal(String(got[0].number), '1');
  assert.match(String(got[2].number), /^\d+(\.\d+)*$/, 'a section number such as 2 or 1.1');
  reset();
});

test('xref-bar.js does not parse the name forms itself', () => {
  const src = readFileSync(join(demoDir, 'xref-bar.js'), 'utf8').replace(/^\s*\/\/.*$/gm, '');
  assert.doesNotMatch(src, /<!--|fig:\(|\^fig:|figureNumbers|tableNumbers|sectionNumbers/);
});

for (const [name, why] of [['', /empty/i], ['  ', /empty/i], ['bad name!', /letters, digits/i]]) {
  test(`the name dialog refuses ${JSON.stringify(name)} and says why`, async () => {
    addFigure(); await tick();
    const before = md();
    await nameIt(name);
    assert.equal($('name-dialog').hidden, false);
    assert.match($('name-message').textContent, why);
    assert.equal(md(), before);
    $('name-cancel').click(); await tick();
    reset();
  });
}

test('the name dialog refuses a name another target of the kind holds, and says so', async () => {
  addFigure('figures/a.png'); setFigureName('taken')(view().state, view().dispatch);
  addFigure('figures/b.png'); await tick();
  const before = md();
  await nameIt('taken');
  assert.equal($('name-dialog').hidden, false);
  assert.match($('name-message').textContent, /already/i);
  assert.equal(md(), before);
  // Re-giving a target its own name is not "another target".
  $('name-cancel').click(); await tick();
  cursorInHeading('Context'); await tick();
  await nameIt('taken');
  assert.equal($('name-dialog').hidden, true, 'a section may share a figure name (another kind)');
  reset();
});

const DIALOGS = [
  ['Name…', 'name-dialog', async () => { addFigure(); await tick(); await press('name-target'); }, 'name-input', 'name-cancel'],
  ['Reference…', 'ref-dialog', async () => {
    addFigure(); setFigureName('ra')(view().state, view().dispatch); cursorInParagraph(); await tick(); await press('insert-ref');
  }, () => $('ref-list').querySelector('button'), 'ref-cancel'],
  ['Figure…', 'figure-dialog', async () => { cursorInParagraph(); await tick(); await press('insert-figure'); }, 'figure-path', 'figure-cancel'],
];
const get = (x) => (typeof x === 'function' ? x() : $(x));

for (const [label, dlg, open, first, last] of DIALOGS) {
  test(`${label} dialog: Tab and Shift-Tab wrap inside it`, async () => {
    await open();
    assert.equal($(dlg).hidden, false);
    get(last).focus(); key(get(last), 'Tab');
    assert.equal(document.activeElement, get(first), 'Tab from the last control goes to the first');
    key(get(first), 'Shift', false);
    key(get(first), 'Tab', true);
    assert.equal(document.activeElement, get(last), 'Shift-Tab from the first goes to the last');
    for (let i = 0; i < 8; i += 1) {
      key(document.activeElement, 'Tab');
      assert.ok($(dlg).contains(document.activeElement), `Tab ${i + 1} stays inside`);
    }
    for (let i = 0; i < 8; i += 1) {
      key(document.activeElement, 'Tab', true);
      assert.ok($(dlg).contains(document.activeElement), `Shift-Tab ${i + 1} stays inside`);
    }
    get(last).click(); await tick();
    reset();
  });

  test(`${label} dialog: Escape closes it, document unchanged`, async () => {
    await open();
    const before = md();
    if (dlg !== 'ref-dialog') get(first).value = 'typed';
    key(document.activeElement, 'Escape'); await tick();
    assert.equal($(dlg).hidden, true);
    assert.equal(md(), before);
    reset();
  });

  test(`${label} dialog: a press outside closes it, document unchanged`, async () => {
    await open();
    const before = md();
    if (dlg !== 'ref-dialog') get(first).value = 'typed';
    view().dom.dispatchEvent(new w.MouseEvent('mousedown', { bubbles: true, cancelable: true }));
    view().dom.dispatchEvent(new w.MouseEvent('click', { bubbles: true, cancelable: true }));
    await tick();
    assert.equal($(dlg).hidden, true);
    assert.equal(md(), before);
    reset();
  });
}
