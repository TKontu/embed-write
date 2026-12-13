// IN-05 (D-009 slice): expert label correction from the inspector. Synthetic samples only; the
// store is a temp dir. Precedence mirrors analysis/label_precedence.py (DS-02).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { setupDom } from './dom.js';

setupDom();
const { createEditor } = await import('../src/index.js');
const { moveOverlayPlugin } = await import('../demo/overlay.js');
const { startServer } = await import('../demo/server.js');
const { TextSelection } = await import('@milkdown/prose/state');
const { mountInspector, renderCorrectionControl } = await import('../src/inspector.js');
const { resolveMoveLabel, applyCorrections, addCorrection, checkCorrections, EXPERT_LAYER } = await import('../src/corrections.js');

const dir = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const genre = JSON.parse(readFileSync(join(dir, 'genre.json'), 'utf8'));
const nameOf = (id) => genre.moves.find((m) => m.id === id)?.name ?? id;

test('(a) resolveMoveLabel: expert > slow_layer > fast in any order; latest timestamp; throws', () => {
  const fast = { block: 1, label: 'context', source: 'fast' };
  const slow = { block: 1, label: 'gap', source: 'slow_layer', timestamp: 5 };
  const expert = { block: 1, label: 'finding', source: 'expert', timestamp: 1 };
  for (const order of [[fast, slow, expert], [expert, slow, fast], [slow, expert, fast]]) {
    assert.equal(resolveMoveLabel(order), expert);
  }
  assert.equal(resolveMoveLabel([slow, fast]), slow);
  assert.equal(resolveMoveLabel([fast, slow]), slow);
  assert.equal(resolveMoveLabel([]), null);
  const e2 = { ...expert, label: 'method', timestamp: 9 };
  assert.equal(resolveMoveLabel([e2, expert]), e2);
  const noTs = { block: 1, label: 'gap', source: 'expert' };
  assert.equal(resolveMoveLabel([expert, noTs]), expert);
  const tie = { ...expert, label: 'gap' };
  assert.equal(resolveMoveLabel([expert, tie]), tie);
  for (const bad of [[{ ...fast, source: 'model' }], [{ label: 'x', source: 'fast' }],
    [{ block: 1, source: 'fast' }], [null], [fast, { ...fast, block: 2 }]]) {
    assert.throws(() => resolveMoveLabel(bad), TypeError, JSON.stringify(bad));
  }
});

test('(b) applyCorrections changes only corrected blocks and marks the layer', () => {
  const entries = [{ block: 0, move: 'context' }, { block: 1, move: 'context' }, { block: 2, move: 'gap' }];
  const corr = [{ block: 1, label: 'gap', previous: 'context', source: 'expert', timestamp: 1 },
    { block: 1, label: 'finding', previous: 'context', source: 'expert', timestamp: 2 },
    { block: 7, label: 'gap', previous: null, source: 'expert', timestamp: 3 }];
  const out = applyCorrections(entries, corr);
  assert.deepEqual(out, [{ block: 0, move: 'context', layer: 'provisional' },
    { block: 1, move: 'finding', layer: EXPERT_LAYER, previous: 'context' },
    { block: 2, move: 'gap', layer: 'provisional' }]);
  assert.equal(entries[1].move, 'context');
  assert.throws(() => applyCorrections(entries, [{ block: 1, label: 'gap', source: 'fast', timestamp: 1, previous: null }]), TypeError);
  assert.deepEqual(addCorrection([], entries, 2, 'finding', 7),
    [{ block: 2, label: 'finding', previous: 'gap', source: 'expert', timestamp: 7 }]);
});

test('(c) renderCorrectionControl lists genre moves, preselects current, calls onSave', () => {
  const saved = [];
  const el = renderCorrectionControl(document, { moves: genre.moves, current: 'gap', onSave: (id) => saved.push(id) });
  const select = el.querySelector('select');
  assert.equal(el.querySelector('label').textContent.startsWith('Correct label'), true);
  assert.deepEqual([...select.options].map((o) => o.value), genre.moves.map((m) => m.id));
  assert.equal(select.value, 'gap');
  select.value = 'finding';
  el.querySelector('button').click();
  assert.deepEqual(saved, ['finding']);
});

async function withEditor(name, fn) {
  const root = document.body.appendChild(document.createElement('div'));
  const mount = document.body.appendChild(document.createElement('div'));
  const editor = await createEditor({ root, markdown: readFileSync(join(dir, `${name}.md`), 'utf8') });
  try { await fn(editor.view, root, mount); } finally {
    await editor.destroy();
    root.remove();
    mount.remove();
  }
}

test('(d) mountInspector without onCorrect has no correction control', async () => {
  const moves = JSON.parse(readFileSync(join(dir, 'synthetic-sample-1.moves.json'), 'utf8'));
  await withEditor('synthetic-sample-1', async (view, root, mount) => {
    const inspector = mountInspector(view.dom, mount, () => genre);
    view.updateState(view.state.reconfigure({ plugins: [...view.state.plugins, moveOverlayPlugin(() => moves, () => genre)] }));
    view.dispatch(view.state.tr.setMeta('demo:loaded', true));
    root.querySelector('[data-signal-kind]').dispatchEvent(new window.MouseEvent('mouseover', { bubbles: true }));
    assert.ok(mount.querySelector('.inspector dl'));
    assert.equal(mount.querySelector('.inspector-correct'), null);
    assert.equal(mount.querySelector('.inspector-corrected'), null);
    assert.equal(mount.querySelector('[data-field="layer"]').textContent, 'provisional');
    inspector.destroy();
  });
});

test('(e) /api/corrections round-trips in the configured dir and refuses bad input', async () => {
  const tmp = mkdtempSync(join(tmpdir(), 'demo-corr-samples-'));
  const store = mkdtempSync(join(tmpdir(), 'demo-corr-store-'));
  writeFileSync(join(tmp, 'a.md'), '# A\n');
  const run = await startServer({ dir: tmp, port: 0, correctionsDir: join(store, 'nested') });
  const url = (p) => new URL(p, run.url);
  const put = (p, body, headers = {}) => fetch(url(p), { method: 'PUT', headers: { 'content-type': 'application/json', ...headers }, body });
  try {
    assert.deepEqual(await (await fetch(url('api/corrections/a.md'))).json(), []);
    const list = [{ block: 0, label: 'finding', previous: null, source: 'expert', timestamp: 1 }];
    const ok = await put('api/corrections/a.md', JSON.stringify(list));
    assert.equal(ok.status, 200);
    assert.deepEqual(await (await fetch(url('api/corrections/a.md'))).json(), list);
    assert.ok(existsSync(join(store, 'nested', 'a.corrections.json')));
    assert.deepEqual(readdirSync(tmp), ['a.md']);
    assert.equal((await put('api/corrections/a.md', JSON.stringify([{ ...list[0], label: 'nope' }]))).status, 400);
    assert.equal((await put('api/corrections/a.md', '{not json')).status, 400);
    assert.equal((await put('api/corrections/a.md', '{"block":0}')).status, 400);
    assert.equal((await put('api/corrections/a.md', JSON.stringify([{ ...list[0], source: 'fast' }]))).status, 400);
    for (const attempt of ['..%2Fsecret.md', '%2e%2e%2fsecret.md', '%2Fetc%2Fpasswd.md']) {
      const got = await put(`api/corrections/${attempt}`, JSON.stringify(list));
      assert.ok([400, 404].includes(got.status), `${attempt} -> ${got.status}`);
    }
    const foreign = await put('api/corrections/a.md', JSON.stringify(list), { origin: 'http://evil.example' });
    assert.equal(foreign.status, 403);
    assert.deepEqual(await (await fetch(url('api/corrections/a.md'))).json(), list);
  } finally {
    await run.close();
    rmSync(tmp, { recursive: true, force: true });
    rmSync(store, { recursive: true, force: true });
  }
});

test('(f) demo wiring: correcting a block relabels the mark and the inspector says so', async () => {
  const name = 'synthetic-sample-1';
  const sidecar = JSON.parse(readFileSync(join(dir, `${name}.moves.json`), 'utf8'));
  await withEditor(name, async (view, root, mount) => {
    let corrections = [];
    let moves = applyCorrections(sidecar, corrections);
    const blockOf = (el) => view.state.doc.resolve(view.posAtDOM(el, 0)).index(0);
    // Same wiring as editor/demo/app.js correctLabel() (minus the PUT).
    const inspector = mountInspector(view.dom, mount, () => genre, undefined, undefined, undefined,
      (el, label) => {
        corrections = addCorrection(corrections, sidecar, blockOf(el), label, 1);
        moves = applyCorrections(sidecar, corrections);
        view.dispatch(view.state.tr.setMeta('demo:corrected', true));
      });
    view.updateState(view.state.reconfigure({ plugins: [...view.state.plugins, moveOverlayPlugin(() => moves, () => genre)] }));
    view.dispatch(view.state.tr.setMeta('demo:loaded', true));
    const markAt = (b) => [...root.querySelectorAll('[data-signal-kind]')].find((m) => blockOf(m) === b);
    const hover = (b) => markAt(b).dispatchEvent(new window.MouseEvent('mouseover', { bubbles: true }));
    // IN-10: the control is the selected passage's, so block 0 is selected first.
    view.dispatch(view.state.tr.setSelection(TextSelection.near(view.state.doc.resolve(1))));
    inspector.update(view);
    hover(0);
    assert.equal(markAt(0).getAttribute('data-move'), 'context');
    const select = mount.querySelector('.inspector-correct-select');
    assert.equal(select.value, 'context');
    select.value = 'finding';
    mount.querySelector('.inspector-correct-save').click();
    assert.equal(markAt(0).getAttribute('data-move'), 'finding');
    assert.equal(markAt(0).getAttribute('data-signal-layer'), EXPERT_LAYER);
    assert.equal(markAt(1).getAttribute('data-move'), 'context');
    hover(0);
    assert.equal(mount.querySelector('[data-field="layer"]').textContent, EXPERT_LAYER);
    assert.equal(mount.querySelector('[data-field="value"]').textContent, nameOf('finding'));
    assert.equal(mount.querySelector('.inspector-corrected').textContent, `Corrected by expert (was ${nameOf('context')})`);
    hover(1);
    assert.equal(mount.querySelector('.inspector-corrected'), null);
    inspector.destroy();
  });
});

// IN-08: a correction is a paragraph's label, so it relabels the block's paragraph-level move entry
// only. Made-up lists and labels; no person judged anything.
const mixedLevels = () => [
  { block: 0, move: 'method', level: 'sentence', sentence: 0 },
  { block: 0, move: 'context' },
  { block: 0, move: 'gap', level: 'section' },
  { block: 0, overlay: 'register', kind: 'long-sentence' },
  { block: 1, move: 'gap', level: 'section' },
];
const expertRecord = (block, label, timestamp = 1, previous = null) => ({ block, label, previous, source: 'expert', timestamp });

test('IN-08 (1) a correction relabels the paragraph-level move entry only', () => {
  assert.deepEqual(applyCorrections(mixedLevels(), [expertRecord(0, 'finding')]), [
    { block: 0, move: 'method', level: 'sentence', sentence: 0, layer: 'provisional' },
    { block: 0, move: 'finding', layer: 'expert correction', previous: 'context' },
    { block: 0, move: 'gap', level: 'section', layer: 'provisional' },
    { block: 0, overlay: 'register', kind: 'long-sentence', layer: 'provisional' },
    { block: 1, move: 'gap', level: 'section', layer: 'provisional' },
  ]);
});

test('IN-08 (2) addCorrection stores the paragraph-level label as previous, not the first move entry', () => {
  assert.deepEqual(addCorrection([], mixedLevels(), 0, 'finding', 1), [expertRecord(0, 'finding', 1, 'context')]);
  // A null entry is passed over, as before.
  assert.deepEqual(addCorrection([], [null, ...mixedLevels()], 0, 'finding', 1), [expertRecord(0, 'finding', 1, 'context')]);
});

test('IN-08 (3) a block with only a section-level move entry: previous null, entry unchanged', () => {
  // Written out: since IN-09 addCorrection refuses it, but an older store may hold it.
  const corrections = [expertRecord(1, 'finding', 1, null)];
  // One comparison, so that a failure shows both the record and the entry.
  assert.deepEqual({ corrections, entry: applyCorrections(mixedLevels(), corrections)[4] }, {
    corrections: [expertRecord(1, 'finding', 1, null)],
    entry: { block: 1, move: 'gap', level: 'section', layer: 'provisional' },
  });
});

test('IN-08 (4) an entry with an empty move does not throw under a correction', () => {
  /** @type {any[] | undefined} */
  let out;
  assert.doesNotThrow(() => { out = applyCorrections([{ block: 0, move: '' }], [expertRecord(0, 'finding')]); });
  assert.deepEqual(out, [{ block: 0, move: '', layer: 'provisional' }]);
});

test('IN-08 (5) guard: overlay and level written out, the later correction, no mutation, plain lists as before', () => {
  const corrections = [expertRecord(0, 'method', 2), expertRecord(0, 'finding', 1), expertRecord(2, 'gap', 3)];
  const written = [{ block: 0, move: 'context', overlay: 'moves', level: 'paragraph' }, { block: 1, move: 'context', overlay: 'moves' },
    { block: 2, move: 'method', level: 'paragraph' }];
  const plain = [{ block: 0, move: 'context' }, { block: 1, move: 'context' }, { block: 2, move: 'method' }];
  const before = structuredClone({ corrections, written, plain });
  assert.deepEqual(applyCorrections(written, corrections), [
    { block: 0, move: 'method', overlay: 'moves', level: 'paragraph', layer: 'expert correction', previous: 'context' },
    { block: 1, move: 'context', overlay: 'moves', layer: 'provisional' },
    { block: 2, move: 'gap', level: 'paragraph', layer: 'expert correction', previous: 'method' },
  ]);
  assert.deepEqual(applyCorrections(plain, corrections), [
    { block: 0, move: 'method', layer: 'expert correction', previous: 'context' },
    { block: 1, move: 'context', layer: 'provisional' },
    { block: 2, move: 'gap', layer: 'expert correction', previous: 'method' },
  ]);
  for (const list of [written, plain]) {
    assert.deepEqual(addCorrection(corrections, list, 2, 'finding', 4), [...corrections, expertRecord(2, 'finding', 4, 'method')]);
  }
  assert.deepEqual({ corrections, written, plain }, before);
});

test('IN-08 (8) guard: without corrections every sample entry is only marked provisional', () => {
  for (const n of [1, 2, 3]) {
    const sidecar = JSON.parse(readFileSync(join(dir, `synthetic-sample-${n}.moves.json`), 'utf8'));
    assert.ok(sidecar.length > 0);
    assert.deepEqual(applyCorrections(sidecar, []), sidecar.map((e) => ({ ...e, layer: 'provisional' })), `sample ${n}`);
  }
});

// IN-09: a correction that would relabel nothing is refused. Made-up lists and labels.
const refusal = (block) => ({ name: 'RangeError', message: `block ${block} has no paragraph-level move label to correct` });

test('IN-09 (1) addCorrection refuses a block with only a section-level move entry, inputs untouched', () => {
  const sidecar = mixedLevels();
  const corrections = [expertRecord(0, 'finding', 1, 'context')];
  const before = structuredClone({ sidecar, corrections });
  assert.throws(() => addCorrection(corrections, sidecar, 1, 'finding', 2), refusal(1));
  assert.throws(() => addCorrection(corrections, sidecar, 1, 'finding', 2), RangeError);
  assert.deepEqual({ sidecar, corrections }, before);
});

test('IN-09 (2) the same refusal for an empty sidecar, an unnamed block and an empty move', () => {
  for (const [sidecar, block] of [[[], 5], [mixedLevels(), 7], [[{ block: 2, move: '' }], 2]]) {
    assert.throws(() => addCorrection([], sidecar, block, 'finding', 1), refusal(block));
  }
});

test('IN-09 (3) guard: a block with a paragraph-level label is recorded after the corrections given', () => {
  const given = [expertRecord(0, 'method', 1, 'context')];
  assert.deepEqual(addCorrection(given, mixedLevels(), 0, 'finding', 2), [...given, expertRecord(0, 'finding', 2, 'context')]);
});

test('IN-09 (4) guard: a stored record with previous null is still valid and changes nothing', () => {
  const stored = [expertRecord(1, 'finding', 1, null)];
  assert.deepEqual(checkCorrections(stored, new Set(genre.moves.map((m) => m.id))), stored);
  assert.deepEqual(applyCorrections(mixedLevels(), stored)[4], { block: 1, move: 'gap', level: 'section', layer: 'provisional' });
});
