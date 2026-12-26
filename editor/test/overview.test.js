// OV-01/OV-03 refresh on correction (R188/A1). Synthetic fixtures below are LLM-built; examples/demo
// is the shipped synthetic demo.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { setupDom } from './dom.js';
import { startServer } from '../demo/server.js';

setupDom();
const { refreshOverview } = await import('../src/overview.js');
const { addCorrection, applyCorrections } = await import('../src/corrections.js');

const dir = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const genre = JSON.parse(readFileSync(join(dir, 'genre.json'), 'utf8'));
const sidecar = [{ block: 0, move: 'context' }, { block: 1, move: 'context' }, { block: 2, move: 'method' }];

function mounts() {
  const minimapMount = document.createElement('div');
  const issuesMount = document.createElement('div');
  document.body.append(minimapMount, issuesMount);
  return { minimapMount, issuesMount };
}
const segs = (m) => [...m.querySelectorAll('.minimap-segment')].map((s) =>
  `${s.getAttribute('data-signal-kind') ?? 'unlabeled'}:${s.getAttribute('data-start')}+${s.getAttribute('data-count')}`);

test('(a) a correction supplying a missing move removes it from the rendered issues list', () => {
  const { minimapMount, issuesMount } = mounts();
  const opts = { minimapMount, issuesMount, blockCount: 3, genre, onNavigate: () => {} };
  const before = refreshOverview({ ...opts, moves: sidecar });
  assert.ok(before.some((i) => i.moveId === 'gap'));
  const gapText = before.find((i) => i.moveId === 'gap').text;
  assert.ok([...issuesMount.querySelectorAll('li')].some((li) => li.textContent === gapText));

  const corrected = applyCorrections(sidecar, addCorrection([], sidecar, 1, 'gap', 1));
  const after = refreshOverview({ ...opts, moves: corrected });
  assert.ok(!after.some((i) => i.moveId === 'gap'));
  assert.ok(![...issuesMount.querySelectorAll('li')].some((li) => li.textContent === gapText));
  assert.equal(issuesMount.querySelectorAll('ul.issues').length, 1);
});

test('(b) minimap segments follow the correction and the collapsed/expanded state is kept', () => {
  const { minimapMount, issuesMount } = mounts();
  const opts = { minimapMount, issuesMount, blockCount: 3, genre, onNavigate: () => {} };
  refreshOverview({ ...opts, moves: sidecar });
  assert.deepEqual(segs(minimapMount), ['context:0+2', 'method:2+1']);
  minimapMount.querySelector('.minimap-toggle').click();
  assert.equal(minimapMount.dataset.expanded, 'true');

  const corrected = applyCorrections(sidecar, addCorrection([], sidecar, 1, 'gap', 1));
  refreshOverview({ ...opts, moves: corrected });
  assert.deepEqual(segs(minimapMount), ['context:0+1', 'gap:1+1', 'method:2+1']);
  assert.equal(minimapMount.dataset.expanded, 'true');
  assert.equal(minimapMount.querySelector('.minimap').hidden, false);
  assert.equal(minimapMount.querySelector('.minimap-toggle').getAttribute('aria-expanded'), 'true');
});

test('(c) PUT /api/corrections: missing genre.json -> 404 JSON, malformed -> 400 JSON', async () => {
  const tmp = mkdtempSync(join(tmpdir(), 'ov03-genre-'));
  const store = mkdtempSync(join(tmpdir(), 'ov03-store-'));
  writeFileSync(join(tmp, 'a.md'), '# A\n');
  const run = await startServer({ dir: tmp, port: 0, correctionsDir: store, genreFallback: null });
  const list = [{ block: 0, label: 'gap', previous: null, source: 'expert', timestamp: 1 }];
  const put = () => fetch(new URL('api/corrections/a.md', run.url),
    { method: 'PUT', headers: { 'content-type': 'application/json' }, body: JSON.stringify(list) });
  try {
    const missing = await put();
    assert.equal(missing.status, 404);
    assert.match(missing.headers.get('content-type'), /json/);
    assert.match((await missing.json()).error, /genre\.json not found/);

    writeFileSync(join(tmp, 'genre.json'), '{not json');
    const bad = await put();
    assert.equal(bad.status, 400);
    assert.match(bad.headers.get('content-type'), /json/);
    assert.match((await bad.json()).error, /genre\.json/);

    writeFileSync(join(tmp, 'genre.json'), JSON.stringify(genre));
    assert.equal((await put()).status, 200);
  } finally {
    await run.close();
    rmSync(tmp, { recursive: true, force: true });
    rmSync(store, { recursive: true, force: true });
  }
});

function readOverview(moves, blockCount) {
  const minimapMount = document.createElement('div');
  const issuesMount = document.createElement('div');
  refreshOverview({ minimapMount, issuesMount, moves, blockCount, genre, onNavigate: () => {} });
  return {
    segments: segs(minimapMount),
    issues: [...issuesMount.querySelectorAll('li')].map((li) => ({
      text: li.textContent, block: li.querySelector('button')?.dataset.block,
    })),
  };
}

test('OV-07: the overview draws the paragraph move and lists the three remaining blocks as one passage', () => {
  const moves = [
    { block: 0, overlay: 'register', kind: 'formal' },
    { block: 0, move: 'context' },
    { block: 1, move: 'gap', level: 'section' },
    { block: 2, overlay: 'support', kind: 'unsupported-claim' },
  ];
  assert.deepEqual(readOverview(moves, 4), {
    segments: ['context:0+1', 'unlabeled:1+3'],
    issues: [
      { text: 'Missing move: Gap', block: undefined },
      { text: 'Missing move: Method', block: undefined },
      { text: 'Missing move: Finding', block: undefined },
      { text: 'Unlabeled passage', block: '1' },
    ],
  });
});

test('OV-07: each shipped sample draws the same segments and issues as its paragraph moves alone', async () => {
  const { parseMarkdown } = await import('docmodel');
  for (const n of [1, 2, 3]) {
    const sample = join(dir, 'synthetic-sample-' + n);
    const moves = JSON.parse(readFileSync(sample + '.moves.json', 'utf8'));
    const blockCount = parseMarkdown(readFileSync(sample + '.md', 'utf8')).childCount;
    const paragraphs = moves.filter(({ block, move, overlay, level }) =>
      Number.isInteger(block) && typeof move === 'string' && move.length > 0
      && [undefined, 'moves'].includes(overlay) && [undefined, 'paragraph'].includes(level));
    assert.deepEqual(readOverview(moves, blockCount), readOverview(paragraphs, blockCount), 'sample ' + n);
  }
});

test('OV-03 live: refreshOverview forwards supportFlags and registerFlags to openIssues and renders clickable buttons', () => {
  const { minimapMount, issuesMount } = mounts();
  const calls = [];
  const allMoves = genre.moves.map((m, block) => ({ block, move: m.id }));
  const issues = refreshOverview({
    minimapMount,
    issuesMount,
    moves: allMoves,
    blockCount: genre.moves.length,
    genre,
    supportFlags: [
      { block: 0, candidates: [] },
      { block: 1, candidates: [{ block: 2, score: 0.9 }] },
    ],
    registerFlags: [
      { block: 2, feature: 'passive voice' },
    ],
    onNavigate: (b) => calls.push(b),
  });
  assert.deepEqual(issues, [
    { kind: 'unsupported-claim', block: 0, text: 'Unsupported claim' },
    { kind: 'off-register', block: 2, text: 'Off-register passage: passive voice' },
  ]);
  const items = [...issuesMount.querySelectorAll('ul.issues > li')];
  assert.deepEqual(items.map((li) => ({
    kind: li.dataset.kind,
    block: li.querySelector('button')?.dataset.block,
    text: li.querySelector('button')?.textContent,
  })), [
    { kind: 'unsupported-claim', block: '0', text: 'Unsupported claim' },
    { kind: 'off-register', block: '2', text: 'Off-register passage: passive voice' },
  ]);
  items[0].querySelector('button').click();
  items[1].querySelector('button').click();
  assert.deepEqual(calls, [0, 2]);
});
