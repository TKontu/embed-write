// DE-19: a paragraph whose stored zone runs back against the forward order gets one quiet margin
// mark with a one-click explanation; other kinds, or no stored zones, get none and one panel line.
// Invented fixture text and an invented order sidecar only.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setupDom } from './dom.js';

setupDom();
const { createEditor } = await import('../src/index.js');
const { serializeMarkdown } = await import('docmodel');
const order = await import('../demo/order.js');

const source = [
  '# Invented note', '',
  'Invented cranes frame the harbour question.', '',
  'Invented findings about crate weights.', '',
  'Invented method of weighing crates.', '',
  'Invented verdict on the quay.', '',
].join('\n');
const sidecar = (kind) => ({ schema: 1, kind, paragraphs: [
  { paragraph: 0, zone: 'frame', flagged: false, against: [] },
  { paragraph: 1, zone: 'findings', flagged: false, against: [] },
  { paragraph: 2, zone: 'method', flagged: true, against: ['findings'] },
  { paragraph: 3, zone: 'verdict', flagged: false, against: [] }] });

async function mounted(data) {
  const root = document.body.appendChild(document.createElement('div'));
  const editor = await createEditor({ root, markdown: source });
  const view = order.orderView(data);
  editor.view.updateState(editor.view.state.reconfigure({
    plugins: [...editor.view.state.plugins, order.orderPlugin(view.marks)] }));
  return { root, editor, view };
}

test('a flagged paragraph gets one mark, unflagged none; text unchanged', async () => {
  const { root, editor } = await mounted(sidecar('engineering'));
  try {
    const before = serializeMarkdown(editor.view.state.doc);
    const marks = [...root.querySelectorAll('.order-mark')];
    assert.equal(marks.length, 1);
    const para = marks[0].closest('p');
    assert.ok(para, 'the mark sits in its paragraph');
    assert.match(para.textContent, /Invented method of weighing/);
    assert.equal(marks[0].closest('[contenteditable="false"]') !== null, true);
    assert.equal(serializeMarkdown(editor.view.state.doc), before);
  } finally { await editor.destroy(); root.remove(); }
});

test('one click explains the zone and the zones it runs back against', async () => {
  const { root, editor } = await mounted(sidecar('social-science'));
  try {
    const button = root.querySelector('.order-mark button');
    const note = root.querySelector('.order-note');
    assert.ok(button && note);
    assert.equal(note.hidden, true);
    button.dispatchEvent(new window.MouseEvent('mousedown', { bubbles: true }));
    button.click();
    assert.equal(note.hidden, false);
    assert.match(note.textContent, /method/);
    assert.match(note.textContent, /findings/);
    assert.equal(button.getAttribute('aria-expanded'), 'true');
  } finally { await editor.destroy(); root.remove(); }
});

test('a kind outside the two, or no zones, shows no mark and the panel says why once', async () => {
  for (const data of [sidecar('biology'), null]) {
    const { root, editor, view } = await mounted(data);
    try {
      assert.equal(root.querySelectorAll('.order-mark').length, 0);
      assert.equal(view.shown, false);
      const panel = document.createElement('div');
      order.renderOrderPanel(panel, view);
      assert.equal(panel.textContent.trim(), order.ORDER_NOT_SHOWN);
      assert.equal(panel.querySelectorAll('p').length, 1);
    } finally { await editor.destroy(); root.remove(); }
  }
});

test('the strength line carries ZP-05\'s figures for the report\'s kind', () => {
  const eng = order.strengthLine('engineering');
  for (const s of ['weak', '0.57', '0.53', '0.60', 'moved', 'two', 'no expert', 'ZP-14 found it noise on real paragraphs']) assert.ok(eng.includes(s), s);
  const soc = order.strengthLine('social-science');
  for (const s of ['moderate', '0.68', '0.61', '0.74', 'ZP-14 found it noise on real paragraphs']) assert.ok(soc.includes(s), s);
  assert.equal(order.strengthLine('biology'), null);
  const panel = document.createElement('div');
  order.renderOrderPanel(panel, order.orderView(sidecar('engineering')));
  assert.ok(panel.textContent.includes(eng));
});

test('a malformed sidecar is refused, not drawn', () => {
  assert.throws(() => order.checkOrder({ kind: 'engineering', paragraphs: [{ paragraph: -1 }] }));
  assert.throws(() => order.checkOrder({ kind: 'engineering', paragraphs: [{ paragraph: 0, zone: 'intro', flagged: true, against: [] }] }));
});

test('the server serves <sample>.order.json by the sample name, 404 when absent', async () => {
  const { startServer } = await import('../demo/server.js');
  const { fileURLToPath } = await import('node:url');
  const dir = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
  const run = await startServer({ dir, port: 0 });
  try {
    const ok = await fetch(new URL(`api/order/synthetic-sample-1.md`, run.url));
    assert.equal(ok.status, 200);
    const view = order.orderView(await ok.json());
    assert.equal(view.shown, true);
    assert.deepEqual(view.marks.map((m) => [m.paragraph, m.zone, m.against]), [[2, 'method', ['findings']]]);
    assert.equal((await fetch(new URL(`api/order/synthetic-sample-2.md`, run.url))).status, 404);
  } finally { await run.close(); }
});
