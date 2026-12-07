// DE-07: stored placement suggestions ("machine suggestion") shown as a dotted underline and a
// margin mark per item, an inspector with the score and a "show the other paragraph" action, all
// through plugin state: the document and its Markdown are the same with and without the sidecar.
// Synthetic, invented text and a synthetic sidecar only.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setupDom } from './dom.js';

setupDom();
const { createEditor } = await import('../src/index.js');
const { checkPlacement, resolvePlacement, placementPlugin, placementKey, placementAtSelection, renderPlacementInspector,
  showOtherParagraph, PLACEMENT_LABEL } = await import('../src/placement.js');
const sha = (text) => createHash('sha256').update(Buffer.from(text, 'utf8')).digest('hex');
const { startServer } = await import('../demo/server.js');

const source = [
  '# Invented heading',
  '',
  'Harbour cranes lift crates at dawn over the quay. Gulls circle 𝑥 the masts while ropes creak.',
  '',
  'Bakers knead rye dough in the old town. Ovens warm the street long before sunrise.',
  '',
  '- a list item that stays put',
  '',
  'Lanterns *glow* along the canal at night. Boats drift past the sleeping houses slowly.',
  '',
].join('\n');

/** A synthetic sidecar in the builder's shape: UTF-16 offsets of exact single occurrences. */
function sidecar(md = source) {
  const at = (s) => { const k = md.indexOf(s); assert.ok(k >= 0 && md.indexOf(s, k + 1) < 0, s); return { start: k, end: k + s.length }; };
  const item = (score, s, p, o, q) => ({ list: 'N', score, sentence: { paragraph: p, ...at(s) }, other: { paragraph: q, ...at(o) } });
  return {
    schema: 1, row: 'DE-07', list: 'N', report_sha256: sha(md),
    wording: { label: 'machine suggestion', limits: 'Each machine suggestion is computed from sentence vectors; no person has judged them, and many will be wrong.' },
    items: [
      item(0.41, 'Gulls circle 𝑥 the masts while ropes creak.', 0, 'Bakers knead rye dough in the old town.', 1),
      item(0.33, 'Ovens warm the street long before sunrise.', 1, 'Lanterns *glow* along the canal at night.', 3),
      item(0.12, 'Boats drift past the sleeping houses slowly.', 3, 'Bakers knead rye dough in the old town.', 1),
    ],
  };
}

const textOf = (doc, it) => doc.textBetween(it.from, it.to);

test('items resolve to their top-level blocks and exact text ranges', async () => {
  const root = document.body.appendChild(document.createElement('div'));
  const editor = await createEditor({ root, markdown: source });
  try {
    const { items, dropped } = resolvePlacement(source, sidecar(), editor.view.state.doc);
    assert.equal(dropped, 0);
    assert.deepEqual(items.map((i) => [i.block, i.otherBlock]), [[1, 2], [2, 4], [4, 2]]);
    assert.deepEqual(items.map((i) => textOf(editor.view.state.doc, i)), [
      'Gulls circle 𝑥 the masts while ropes creak.', 'Ovens warm the street long before sunrise.',
      'Boats drift past the sleeping houses slowly.']);
  } finally { await editor.destroy(); root.remove(); }
});

test('an item whose text is not found once in its block is dropped and counted', async () => {
  const root = document.body.appendChild(document.createElement('div'));
  const editor = await createEditor({ root, markdown: source });
  try {
    const side = sidecar();
    side.items[1].sentence.end += 3; // now spans markup-free text that is not in the block as written
    side.items[2].sentence = { paragraph: 3, start: source.indexOf('Lanterns *glow*'), end: source.indexOf('Lanterns *glow*') + 15 };
    const { items, dropped } = resolvePlacement(source, side, editor.view.state.doc);
    assert.equal(items.length, 1);
    assert.equal(dropped, 2);
  } finally { await editor.destroy(); root.remove(); }
});

test('checkPlacement refuses a sidecar without the fixed label or with a forbidden word', () => {
  assert.doesNotThrow(() => checkPlacement(sidecar()));
  const a = sidecar(); a.wording.label = 'suggestion';
  assert.throws(() => checkPlacement(a), /label/);
  for (const bad of ['misplaced', 'error', 'should']) {
    const b = sidecar(); b.wording.limits += ` It ${bad} be here.`;
    assert.throws(() => checkPlacement(b), /forbidden/);
  }
  const c = sidecar(); c.items = 'x';
  assert.throws(() => checkPlacement(c), /items/);
  const d = sidecar(); delete d.report_sha256;
  assert.throws(() => checkPlacement(d), /report_sha256/);
  const e = sidecar(); e.report_sha256 = 'abc';
  assert.throws(() => checkPlacement(e), /report_sha256/);
  assert.equal(PLACEMENT_LABEL, 'machine suggestion');
});

test('one dotted underline and one margin mark per item; doc and Markdown unchanged', async () => {
  const plain = document.body.appendChild(document.createElement('div'));
  const root = document.body.appendChild(document.createElement('div'));
  const without = await createEditor({ root: plain, markdown: source });
  const editor = await createEditor({ root, markdown: source });
  try {
    const view = editor.view;
    const md = editor.getMarkdown();
    const json = JSON.stringify(view.state.doc.toJSON());
    const { items } = resolvePlacement(source, sidecar(), view.state.doc);
    view.updateState(view.state.reconfigure({ plugins: [...view.state.plugins, placementPlugin(items)] }));
    view.dispatch(view.state.tr.setMeta('demo:loaded', true));
    const lines = [...root.querySelectorAll('.placement-suggestion')];
    const marks = [...root.querySelectorAll('.placement-mark')];
    assert.equal(lines.length, 3);
    assert.equal(marks.length, 3);
    assert.deepEqual(lines.map((l) => l.textContent), items.map((i) => textOf(view.state.doc, i)));
    assert.deepEqual(marks.map((m) => m.dataset.placement), ['0', '1', '2']);
    for (const m of marks) {
      assert.equal(m.getAttribute('contenteditable'), 'false');
      const block = [...root.querySelector('.ProseMirror').children].indexOf(m.closest('.ProseMirror > *'));
      assert.equal(block, items[Number(m.dataset.placement)].block, 'the mark sits in its sentence\'s block');
      assert.match(m.title, /machine suggestion/);
    }
    assert.equal(editor.getMarkdown(), md);
    assert.equal(JSON.stringify(view.state.doc.toJSON()), json);
    assert.equal(editor.getMarkdown(), without.getMarkdown());
    // Two separately opened editors mint different block ids; everything else is the same.
    const noIds = (doc) => JSON.stringify(doc.toJSON(), (k, v) => (k === 'id' ? undefined : v));
    assert.equal(noIds(view.state.doc), noIds(without.view.state.doc));
    assert.equal(editor.snapshot().markdown, without.snapshot().markdown, 'a no-edit save is the same');
    assert.equal(placementKey.getState(view.state).outlined, null);
  } finally {
    await editor.destroy(); await without.destroy(); root.remove(); plain.remove();
  }
});

test('the inspector shows the wording, the score and the action', () => {
  const item = { index: 0, score: 0.4123, block: 1, otherBlock: 2, from: 1, to: 2 };
  const el = renderPlacementInspector(document, item, sidecar().wording, () => {});
  const text = el.textContent;
  assert.match(text, /^machine suggestion/);
  assert.match(text, /0\.412/);
  assert.match(text, /on list N/);
  assert.doesNotMatch(text, /neighbour/i); // DE-08: the page's own wording does not say "neighbouring"
  const where = renderPlacementInspector(document, item, sidecar().wording, () => {},
    { nth: 2, total: 7, distance: '1 block between, below' });
  assert.match(where.textContent, /^machine suggestion 2 of 7/);
  assert.equal(where.querySelector('.placement-distance')?.textContent, '1 block between, below');
  assert.match(text, /no person has judged/);
  for (const bad of ['misplaced', 'error', 'should']) assert.doesNotMatch(text.toLowerCase(), new RegExp(bad));
  const button = el.querySelector('button');
  assert.equal(button?.textContent, 'show the other paragraph');
});

test('the action selects the other block, outlines it and changes nothing', async () => {
  const root = document.body.appendChild(document.createElement('div'));
  const editor = await createEditor({ root, markdown: source });
  try {
    const view = editor.view;
    const md = editor.getMarkdown();
    const { items } = resolvePlacement(source, sidecar(), view.state.doc);
    let seen = null;
    view.updateState(view.state.reconfigure({ plugins: [...view.state.plugins,
      placementPlugin(items, { onSelect: (it) => { seen = it; } })] }));
    view.dispatch(view.state.tr.setMeta('demo:loaded', true));
    const { TextSelection } = await import('@milkdown/prose/state');
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, items[1].from + 2)));
    assert.equal(seen?.index, 1, 'the cursor in a suggestion selects it for the inspector');
    let steps = -1;
    showOtherParagraph(view, items[1], (tr) => { steps = tr.steps.length; view.dispatch(tr); });
    assert.equal(steps, 0);
    assert.equal(view.state.selection.$from.index(0), items[1].otherBlock);
    assert.equal(placementKey.getState(view.state).outlined, items[1].otherBlock);
    const outlined = [...root.querySelectorAll('.placement-other')];
    assert.equal(outlined.length, 1);
    assert.equal([...root.querySelector('.ProseMirror').children].indexOf(outlined[0]), items[1].otherBlock);
    assert.equal(editor.getMarkdown(), md);
  } finally { await editor.destroy(); root.remove(); }
});

test('server: --placement serves the sidecar; without it 404; it needs --report', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'demo-placement-'));
  try {
    const report = join(dir, 'report.md');
    const file = join(dir, 'report.placement.json');
    writeFileSync(report, source);
    writeFileSync(file, JSON.stringify(sidecar()));
    const url = (run) => new URL('api/placement/report.md', run.url);
    let run = await startServer({ report, placement: file, port: 0 });
    try {
      assert.equal(run.report?.placement, file);
      const r = await fetch(url(run));
      assert.equal(r.status, 200);
      assert.deepEqual(await r.json(), sidecar());
      assert.equal((await fetch(new URL('api/placement/other.md', run.url))).status, 404);
    } finally { await run.close(); }
    run = await startServer({ report, port: 0 });
    try {
      assert.equal((await fetch(url(run))).status, 404);
    } finally { await run.close(); }
    await assert.rejects(startServer({ placement: file, port: 0 }), /--placement needs --report/);
    assert.equal(readFileSync(report, 'utf8'), source);
    // A sidecar built for another text of the report, or without the hash, is refused at start.
    const other = join(dir, 'other.md');
    writeFileSync(other, source.replace('rye', 'oat'));
    await assert.rejects(startServer({ report: other, placement: file, port: 0 }), /placement file was built for a different text/);
    const bare = join(dir, 'bare.placement.json');
    const noHash = sidecar(); delete noHash.report_sha256;
    writeFileSync(bare, JSON.stringify(noHash));
    await assert.rejects(startServer({ report, placement: bare, port: 0 }), /placement file was built for a different text/);
    // The report changed after the start (a save): the sidecar is no longer served.
    run = await startServer({ report, placement: file, port: 0 });
    try {
      assert.equal((await fetch(url(run))).status, 200);
      writeFileSync(report, source.replace('rye', 'oat'));
      const r = await fetch(url(run));
      assert.equal(r.status, 409);
      const body = await r.json();
      assert.equal(body.items, undefined);
      assert.match(body.error, /different text/);
      writeFileSync(report, source);
      assert.equal((await fetch(url(run))).status, 200);
    } finally { await run.close(); }
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('CLI: a placement file that does not match the report is refused in one line', async () => {
  const { spawnSync } = await import('node:child_process');
  const { fileURLToPath } = await import('node:url');
  const server = fileURLToPath(new URL('../demo/server.js', import.meta.url));
  const dir = mkdtempSync(join(tmpdir(), 'demo-placement-'));
  try {
    const report = join(dir, 'report.md');
    const file = join(dir, 'report.placement.json');
    writeFileSync(report, source.replace('rye', 'oat'));
    writeFileSync(file, JSON.stringify(sidecar()));
    const out = spawnSync(process.execPath, [server, '--report', report, '--placement', file, '--port', '0'], { encoding: 'utf8', timeout: 10000 });
    assert.equal(out.status, 2);
    const lines = out.stderr.trim().split('\n');
    assert.equal(lines.length, 1);
    assert.match(lines[0], /placement file was built for a different text/);
    for (const bad of ['misplaced', 'error', 'should']) assert.doesNotMatch(lines[0].toLowerCase(), new RegExp(bad));
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('CLI: --placement without --report is a one-line usage error', async () => {
  const { spawnSync } = await import('node:child_process');
  const { fileURLToPath } = await import('node:url');
  const server = fileURLToPath(new URL('../demo/server.js', import.meta.url));
  const out = spawnSync(process.execPath, [server, '--placement', 'x.json', '--port', '0'], { encoding: 'utf8', timeout: 10000 });
  assert.notEqual(out.status, 0);
  assert.notEqual(out.status, null);
  const lines = out.stderr.trim().split('\n');
  assert.equal(lines.length, 1);
  assert.match(lines[0], /--placement needs --report/);
});

// Review fixes (R313/A122): positions follow the edited document; nothing is redrawn from the
// positions of the document as opened.
const SENTENCES = ['Gulls circle 𝑥 the masts while ropes creak.', 'Ovens warm the street long before sunrise.',
  'Boats drift past the sleeping houses slowly.'];

async function opened(md = source, side = sidecar(md)) {
  const root = document.body.appendChild(document.createElement('div'));
  const editor = await createEditor({ root, markdown: md });
  const view = editor.view;
  const { items } = resolvePlacement(md, side, view.state.doc);
  view.updateState(view.state.reconfigure({ plugins: [...view.state.plugins, placementPlugin(items)] }));
  view.dispatch(view.state.tr.setMeta('demo:loaded', true));
  const blocks = () => [...root.querySelector('.ProseMirror').children];
  const lineTexts = () => {
    /** @type {Record<string, string>} */
    const by = {};
    for (const l of root.querySelectorAll('.placement-suggestion')) by[l.dataset.placement] = (by[l.dataset.placement] ?? '') + l.textContent;
    return by;
  };
  const markBlocks = () => Object.fromEntries([...root.querySelectorAll('.placement-mark')]
    .map((m) => [m.dataset.placement, blocks().indexOf(m.closest('.ProseMirror > *'))]));
  const blockStart = (n) => { let p = 0; for (let i = 0; i < n; i += 1) p += view.state.doc.child(i).nodeSize; return p; };
  const close = async () => { await editor.destroy(); root.remove(); };
  return { root, editor, view, items, blocks, lineTexts, markBlocks, blockStart, close };
}
const click = (el) => el.dispatchEvent(new window.MouseEvent('mousedown', { bubbles: true, cancelable: true }));

test('after an edit the action keeps each underline on its sentence and outlines the right block', async () => {
  const t = await opened();
  try {
    t.view.dispatch(t.view.state.tr.insertText('eleven char', 1));
    assert.deepEqual(t.lineTexts(), { 0: SENTENCES[0], 1: SENTENCES[1], 2: SENTENCES[2] });
    showOtherParagraph(t.view, t.items[1]);
    assert.deepEqual(t.lineTexts(), { 0: SENTENCES[0], 1: SENTENCES[1], 2: SENTENCES[2] });
    assert.deepEqual(t.markBlocks(), { 0: 1, 1: 2, 2: 4 });
    const outlined = [...t.root.querySelectorAll('.placement-other')];
    assert.equal(outlined.length, 1);
    assert.equal(t.blocks().indexOf(outlined[0]), 4);
    assert.equal(t.view.state.selection.$from.index(0), 4);
  } finally { await t.close(); }
});

test('after a block is inserted above, the action outlines the same paragraph one block lower', async () => {
  const t = await opened();
  try {
    const { schema } = t.view.state;
    t.view.dispatch(t.view.state.tr.insert(0, schema.nodes.paragraph.create(null, schema.text('An invented line above.'))));
    showOtherParagraph(t.view, t.items[1]);
    assert.deepEqual(t.lineTexts(), { 0: SENTENCES[0], 1: SENTENCES[1], 2: SENTENCES[2] });
    assert.deepEqual(t.markBlocks(), { 0: 2, 1: 3, 2: 5 });
    const outlined = [...t.root.querySelectorAll('.placement-other')];
    assert.equal(outlined.length, 1);
    assert.equal(t.blocks().indexOf(outlined[0]), 5);
    assert.match(outlined[0].textContent, /^◆?Lanterns/);
    assert.equal(t.view.state.selection.$from.index(0), 5);
    assert.equal(placementKey.getState(t.view.state).outlined, 5);
    // A later edit above keeps the outline on that paragraph.
    t.view.dispatch(t.view.state.tr.insert(0, schema.nodes.paragraph.create(null, schema.text('One more.'))));
    const again = [...t.root.querySelectorAll('.placement-other')];
    assert.equal(again.length, 1);
    assert.match(again[0].textContent, /^◆?Lanterns/);
    assert.equal(placementKey.getState(t.view.state).outlined, 6);
  } finally { await t.close(); }
});

test('clicking a mark after an edit selects inside its sentence', async () => {
  const t = await opened();
  try {
    t.view.dispatch(t.view.state.tr.insertText('eleven char', 1));
    click(t.root.querySelector('.placement-mark[data-placement="2"]'));
    const { doc, selection } = t.view.state;
    assert.equal(doc.textBetween(selection.from, selection.from + SENTENCES[2].length), SENTENCES[2]);
    assert.equal(placementAtSelection(t.view.state)?.index, 2);
  } finally { await t.close(); }
});

test('a shorter document: the mark still selects its sentence; deleted targets do nothing', async () => {
  const t = await opened();
  try {
    // Blocks 1 to 3 go: suggestions 0 and 1 lose their sentences, suggestion 2 loses its other paragraph.
    t.view.dispatch(t.view.state.tr.delete(t.blockStart(1), t.blockStart(4)));
    assert.ok(t.items[2].from > t.view.state.doc.content.size, 'the opened position is past the end now');
    assert.deepEqual(t.lineTexts(), { 2: SENTENCES[2] });
    assert.deepEqual(t.markBlocks(), { 2: 1 });
    assert.doesNotThrow(() => click(t.root.querySelector('.placement-mark[data-placement="2"]')));
    const { doc, selection } = t.view.state;
    assert.equal(doc.textBetween(selection.from, selection.from + SENTENCES[2].length), SENTENCES[2]);
    let sent = 0;
    for (const item of t.items) assert.doesNotThrow(() => showOtherParagraph(t.view, item, () => { sent += 1; }));
    assert.equal(sent, 0, 'no action without the other paragraph or without the sentence');
    assert.equal(t.root.querySelectorAll('.placement-other').length, 0);
    // Deleting everything after the heading leaves nothing drawn and nothing throws.
    t.view.dispatch(t.view.state.tr.delete(t.blockStart(1), t.view.state.doc.content.size));
    assert.deepEqual(t.lineTexts(), {});
    assert.deepEqual(t.markBlocks(), {});
    assert.equal(placementAtSelection(t.view.state), null);
  } finally { await t.close(); }
});

test('the outlined paragraph deleted: the outline goes, nothing throws', async () => {
  const t = await opened();
  try {
    showOtherParagraph(t.view, t.items[0]);
    assert.equal(t.root.querySelectorAll('.placement-other').length, 1);
    t.view.dispatch(t.view.state.tr.delete(t.blockStart(2), t.blockStart(3)));
    assert.equal(t.root.querySelectorAll('.placement-other').length, 0);
    assert.equal(placementKey.getState(t.view.state).outlined, null);
  } finally { await t.close(); }
});

test('three suggestions in one block: each margin mark has its own offset', async () => {
  const md = ['Reeds bend by the pond. Frogs call after rain. Herons wait in the shallows. Mist lifts at noon.', '',
    'Carts roll to the market early.', ''].join('\n');
  const at = (s) => ({ start: md.indexOf(s), end: md.indexOf(s) + s.length });
  const side = sidecar();
  side.report_sha256 = sha(md);
  side.items = ['Frogs call after rain.', 'Herons wait in the shallows.', 'Mist lifts at noon.'].map((s, i) => (
    { list: 'N', score: 0.3 - i / 10, sentence: { paragraph: 0, ...at(s) }, other: { paragraph: 1, ...at('Carts roll to the market early.') } }));
  const t = await opened(md, side);
  try {
    const marks = [...t.root.querySelectorAll('.placement-mark')];
    assert.deepEqual(marks.map((m) => m.style.getPropertyValue('--placement-n')), ['0', '1', '2']);
    const css = readFileSync(new URL('../demo/demo.css', import.meta.url), 'utf8');
    assert.match(css, /\.placement-mark \{[^}]*var\(--placement-n/);
  } finally { await t.close(); }
});
