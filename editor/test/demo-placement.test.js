// DE-07: stored placement suggestions ("machine suggestion") shown as a dotted underline and a
// margin mark per item, an inspector with the score and a "show the other paragraph" action, all
// through plugin state: the document and its Markdown are the same with and without the sidecar.
// Synthetic, invented text and a synthetic sidecar only.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setupDom } from './dom.js';

setupDom();
const { createEditor } = await import('../src/index.js');
const { checkPlacement, resolvePlacement, placementPlugin, placementKey, renderPlacementInspector,
  showOtherParagraph, PLACEMENT_LABEL } = await import('../src/placement.js');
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
    schema: 1, row: 'DE-07', list: 'N',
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
  assert.match(text, /neighbour list N/);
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
