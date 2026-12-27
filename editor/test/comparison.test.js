// OV-02: comparison strip — typical move order from the demo samples beside the draft's.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { setupDom } from './dom.js';

setupDom();
const { moveSequence, typicalSequence, renderComparison, mountComparison } = await import('../src/comparison.js');
const { createEditor } = await import('../src/index.js');
const { mountCollapsibleMinimap } = await import('../src/minimap.js');

const dir = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const genre = JSON.parse(readFileSync(join(dir, 'genre.json'), 'utf8'));
const order = genre.moves.map((m) => m.id);
const names = readdirSync(dir).filter((n) => n.endsWith('.md')).sort();
const movesOf = (n) => JSON.parse(readFileSync(join(dir, n.replace(/\.md$/, '.moves.json')), 'utf8'));

test('(a) moveSequence sorts by block and collapses repeats', () => {
  assert.deepEqual(moveSequence([
    { block: 5, move: 'finding' }, { block: 0, move: 'context' }, { block: 3, move: 'method' },
    { block: 1, move: 'context' }, { block: 4, move: 'method' }, { block: 6, move: 'finding' },
  ]), ['context', 'method', 'finding']);
  assert.deepEqual(moveSequence([]), []);
});

test('(b) typicalSequence follows the most frequent unused transition with support counts', () => {
  const r = typicalSequence([
    ['context', 'method', 'finding'],
    ['context', 'gap', 'method', 'finding'],
    ['context', 'gap', 'method', 'finding'],
  ], order);
  assert.deepEqual(r.sequence, ['context', 'gap', 'method', 'finding']);
  assert.deepEqual(r.support, [
    { from: null, to: 'context', count: 3, of: 3 },
    { from: 'context', to: 'gap', count: 2, of: 3 },
    { from: 'gap', to: 'method', count: 2, of: 2 },
    { from: 'method', to: 'finding', count: 3, of: 3 },
  ]);
});

test('(b) ties break by genre order, then id; deterministic', () => {
  const seqs = [['context', 'method'], ['context', 'gap'], ['context', 'zeta'], ['context', 'alpha']];
  const a = typicalSequence(seqs, order);
  assert.deepEqual(a.sequence, ['context', 'gap']);
  assert.deepEqual(typicalSequence([...seqs].reverse(), order), a);
  // without genre order: by id
  assert.deepEqual(typicalSequence(seqs).sequence, ['context', 'alpha']);
  // unknown ids rank after genre ids
  assert.deepEqual(typicalSequence([['context', 'zeta'], ['context', 'finding']], order).sequence, ['context', 'finding']);
  // a used move is never revisited
  assert.deepEqual(typicalSequence([['a', 'b', 'a', 'b']]).sequence, ['a', 'b']);
});

test('(c) empty input gives an empty sequence without throwing', () => {
  assert.deepEqual(typicalSequence([]), { sequence: [], support: [] });
  assert.deepEqual(typicalSequence([[], []]), { sequence: [], support: [] });
  const el = renderComparison(document, { draft: [], typical: typicalSequence([]), genre });
  assert.equal(el.querySelectorAll('.minimap').length, 2);
  assert.equal(el.querySelectorAll('.comparison-steps li').length, 0);
});

test('(d) renderComparison shows two labelled strips, count captions and no inline colours', () => {
  const typical = typicalSequence([['context', 'method', 'finding'], ['context', 'gap', 'method', 'finding'],
    ['context', 'method', 'finding']], order);
  const el = renderComparison(document, { draft: ['context', 'finding', 'oops'], typical, genre, samples: 3 });
  const labels = [...el.querySelectorAll('.comparison-label')].map((l) => l.textContent);
  assert.deepEqual(labels, ['This draft', 'Typical sequence (3 synthetic samples, LLM-built)']);
  const strips = [...el.querySelectorAll('.minimap')];
  assert.deepEqual([...strips[0].querySelectorAll('.minimap-segment')].map((s) => s.getAttribute('data-signal-kind')),
    ['context', 'finding', 'other']);
  assert.deepEqual([...strips[1].querySelectorAll('.minimap-segment')].map((s) => s.getAttribute('data-signal-kind')),
    ['context', 'method', 'finding']);
  const captions = [...el.querySelectorAll('.comparison-steps li')].map((l) => l.textContent);
  const n = (id) => genre.moves.find((m) => m.id === id).name;
  assert.equal(captions[0], `${n('context')} comes first in 3 of 3 samples`);
  assert.equal(captions[1], `${n('method')} follows ${n('context')} in 2 of 3 samples`);
  assert.match(el.textContent, /pattern fit, not a verdict/i);
  for (const node of el.querySelectorAll('*')) {
    assert.doesNotMatch(node.getAttribute('style') ?? '', /colou?r|background/i);
  }
});

test('(e) demo wiring: comparison present, typical fixed, draft strip changes on sample switch', async () => {
  // Same wiring as editor/demo/app.js load(): minimap mount, comparison mount after it.
  const minimap = document.body.appendChild(document.createElement('div'));
  const mount = document.createElement('div');
  minimap.after(mount);
  const all = names.map(movesOf);
  const root = document.body.appendChild(document.createElement('div'));
  const drafts = [];
  try {
    for (const name of names.slice(0, 2)) {
      const editor = await createEditor({ root, markdown: readFileSync(join(dir, name), 'utf8') });
      try {
        mountCollapsibleMinimap(minimap, movesOf(name), editor.view.state.doc.childCount, genre);
        mountComparison(mount, movesOf(name), all, genre);
      } finally { await editor.destroy(); }
      const el = mount.querySelector('.comparison');
      assert.ok(el);
      assert.match(el.textContent, new RegExp(`Typical sequence \\(${names.length} synthetic samples, LLM-built\\)`));
      const kinds = (sel) => [...mount.querySelectorAll(`${sel} .minimap-segment`)].map((s) => s.getAttribute('data-signal-kind')).join(',');
      drafts.push({ draft: kinds('.comparison-draft'), typical: kinds('.comparison-typical') });
    }
    assert.notEqual(drafts[0].draft, drafts[1].draft);
    assert.equal(drafts[0].typical, drafts[1].typical);
    assert.equal(drafts[0].typical, typicalSequence(all.map(moveSequence), order).sequence
      .map((id) => (order.includes(id) ? id : 'other')).join(','));
  } finally {
    minimap.remove(); mount.remove(); root.remove();
  }
});

// OV-06: the strip and the inspector's sequence line read paragraph-level move labels only. The lists
// are made up and the sidecars synthetic, LLM-built. Imported here so the lines above stay as they were.
const { blockEvidence, previousMove, transitionStats } = await import('../src/comparison.js');

test('OV-06 (1) entries of the three other overlays do not change the sequence', () => {
  const plain = [{ block: 0, move: 'context' }, { block: 1, move: 'context', overlay: 'moves' },
    { block: 3, move: 'method', level: 'paragraph' }, { block: 4, move: 'finding' }];
  const mixed = [{ block: 0, overlay: 'register', kind: 'formal' }, ...plain,
    { block: 2, overlay: 'support', kind: 'unsupported' }, { block: 3, overlay: 'redundancy', kind: 'repeated' }];
  const sequence = moveSequence(mixed);
  assert.ok(!sequence.includes(undefined), `an undefined step: ${sequence}`);
  assert.deepEqual(sequence, moveSequence(plain));
  assert.deepEqual(sequence, ['context', 'method', 'finding']);
  // An entry of another overlay is no step even when it carries a move, nor is an empty move.
  assert.deepEqual(moveSequence([...plain, { block: 2, overlay: 'register', move: 'gap' }, { block: 5, move: '' }]), sequence);
});

test('OV-06 (2) section-level and sentence-level move entries do not change the sequence', () => {
  const plain = [{ block: 0, move: 'context' }, { block: 1, move: 'method' }, { block: 2, move: 'finding' }];
  for (const extra of [{ block: 1, move: 'gap', level: 'section' }, { block: 1, move: 'gap', level: 'sentence', sentence: 0 }]) {
    assert.deepEqual(moveSequence([extra, ...plain]), ['context', 'method', 'finding'], `${extra.level} first`);
    assert.deepEqual(moveSequence([...plain, extra]), ['context', 'method', 'finding'], `${extra.level} last`);
  }
});

test('OV-06 (3) previousMove passes over a block that holds only an entry of another overlay', () => {
  const plain = [{ block: 0, move: 'context' }, { block: 2, move: 'method' }];
  const mixed = [...plain, { block: 1, overlay: 'register', kind: 'formal' }];
  assert.equal(previousMove(mixed, 1), undefined);
  assert.equal(previousMove(plain, 2), 'context');
  assert.equal(previousMove(mixed, 2), 'context');
});

test('OV-06 (4) blockEvidence reads the move entry of a block, whatever stands before it', () => {
  const stats = transitionStats([['context', 'method'], ['context', 'finding']]);
  const draft = [{ block: 0, move: 'context' }, { block: 1, overlay: 'support', kind: 'unsupported' },
    { block: 1, move: 'method' }, { block: 2, overlay: 'register', kind: 'formal' }];
  const name = (id) => genre.moves.find((m) => m.id === id).name;
  assert.deepEqual(blockEvidence(stats, draft, 1, genre),
    { from: 'context', to: 'method', count: 1, of: 2, fromName: name('context'), toName: name('method') });
  assert.equal(blockEvidence(stats, draft, 2, genre), null);
});

test('OV-06 (5) the sample 3 sidecar gives its four moves in order', () => {
  assert.deepEqual(moveSequence(movesOf('synthetic-sample-3.md')), ['context', 'gap', 'method', 'finding']);
});

test('OV-06 (6) the strip over the three sidecars never says undefined, whichever is the draft', () => {
  const sidecars = [1, 2, 3].map((i) => movesOf(`synthetic-sample-${i}.md`));
  const mount = document.body.appendChild(document.createElement('div'));
  try {
    sidecars.forEach((draft, i) => {
      mountComparison(mount, draft, sidecars, genre);
      assert.ok(mount.querySelectorAll('.comparison-steps li').length > 0);
      assert.doesNotMatch(mount.textContent, /undefined/, `text, sample ${i + 1} as the draft`);
      // A guard: an unknown move is titled Other, so this held before OV-06 too.
      for (const el of mount.querySelectorAll('[title]')) assert.doesNotMatch(el.getAttribute('title'), /undefined/);
    });
  } finally { mount.remove(); }
});

// OV-02 section-scoped transition statistics & precomputed corpusStats rendering.
const { sectionMoveSequence, sectionTransitionStats, typicalSequenceFromStats } =
  await import('../src/comparison.js');

test('OV-02 sectionMoveSequence filters block moves for one section_type and collapses repeats', () => {
  const moves = [
    { block: 0, move: 'context', section_type: 'introduction' },
    { block: 1, move: 'context', section_type: 'introduction' },
    { block: 2, move: 'gap', section_type: 'introduction', level: 'section' },
    { block: 2, move: 'gap', section_type: 'introduction', level: 'sentence', sentence: 0 },
    { block: 2, move: 'gap', section_type: 'introduction', overlay: 'register' },
    { block: 3, move: 'gap', section_type: 'introduction' },
    { block: 4, move: 'method', section_type: 'methods' },
    { block: 5, move: 'finding', section_type: 'results' },
  ];
  assert.deepEqual(sectionMoveSequence(moves, 'introduction'), ['context', 'gap']);
  assert.deepEqual(sectionMoveSequence(moves, 'methods'), ['method']);
  assert.deepEqual(sectionMoveSequence(moves, 'results'), ['finding']);
  assert.deepEqual(sectionMoveSequence(moves, 'discussion'), []);
});

test('OV-02 sectionTransitionStats groups block moves per section_type with distinct typical sequences', () => {
  const records = [
    {
      section_type: 'introduction',
      moves: [
        { block: 0, move: 'context' },
        { block: 1, move: 'context', overlay: 'register' },
        { block: 1, move: 'gap', level: 'sentence', sentence: 0 },
        { block: 2, move: 'gap' },
      ],
    },
    {
      section_type: 'introduction',
      moves: [
        { block: 0, move: 'context' },
        { block: 1, move: 'gap', level: 'section' },
        { block: 2, move: 'gap' },
      ],
    },
    {
      section_type: 'methods',
      moves: [
        { block: 0, move: 'method' },
        { block: 1, move: 'method' },
        { block: 2, move: 'context' },
      ],
    },
    {
      section_type: 'methods',
      sequence: ['method', 'method', 'context'],
    },
    {
      section_type: 'results',
      sequence: ['finding', 'context'],
    },
    {
      section_type: 'results',
      moves: [
        { block: 0, move: 'finding' },
        { block: 1, overlay: 'support', kind: 'unsupported' },
        { block: 2, move: 'finding' },
      ],
    },
    // Ignored invalid/empty records
    { section_type: '', moves: [{ block: 0, move: 'context' }] },
    { section_type: 'discussion', moves: [{ block: 0, overlay: 'register', kind: 'formal' }] },
  ];

  const bySection = sectionTransitionStats(records);
  assert.ok(bySection instanceof Map);
  assert.deepEqual([...bySection.keys()].sort(), ['introduction', 'methods', 'results']);

  const introStats = bySection.get('introduction');
  const methodsStats = bySection.get('methods');
  const resultsStats = bySection.get('results');

  assert.equal(introStats.samples, 2);
  assert.equal(methodsStats.samples, 2);
  assert.equal(resultsStats.samples, 2);

  const introTypical = typicalSequenceFromStats(introStats, order);
  const methodsTypical = typicalSequenceFromStats(methodsStats, order);
  const resultsTypical = typicalSequenceFromStats(resultsStats, order);

  assert.deepEqual(introTypical.sequence, ['context', 'gap']);
  assert.deepEqual(introTypical.support, [
    { from: null, to: 'context', count: 2, of: 2 },
    { from: 'context', to: 'gap', count: 2, of: 2 },
  ]);

  assert.deepEqual(methodsTypical.sequence, ['method', 'context']);
  assert.deepEqual(methodsTypical.support, [
    { from: null, to: 'method', count: 2, of: 2 },
    { from: 'method', to: 'context', count: 2, of: 2 },
  ]);

  assert.deepEqual(resultsTypical.sequence, ['finding', 'context']);
  assert.deepEqual(resultsTypical.support, [
    { from: null, to: 'finding', count: 2, of: 2 },
    { from: 'finding', to: 'context', count: 1, of: 2 },
  ]);
});

test('OV-02 renderComparison and mountComparison accept precomputed corpusStats and sectionType', () => {
  const bySection = sectionTransitionStats([
    { section_type: 'introduction', sequence: ['context', 'gap'] },
    { section_type: 'introduction', sequence: ['context', 'gap'] },
    { section_type: 'methods', sequence: ['method', 'finding'] },
    { section_type: 'methods', sequence: ['method', 'finding'] },
  ]);
  const introStats = bySection.get('introduction');
  const methodsStats = bySection.get('methods');

  const el = renderComparison(
    document,
    { draft: ['context', 'method'], genre },
    { sectionType: 'introduction', corpusStats: introStats },
  );
  const labels = [...el.querySelectorAll('.comparison-label')].map((l) => l.textContent);
  assert.equal(labels[0], 'This draft');
  assert.match(labels[1], /introduction/i);
  assert.match(labels[1], /2 samples/);
  assert.deepEqual(
    [...el.querySelectorAll('.comparison-draft .minimap-segment')].map((s) => s.getAttribute('data-signal-kind')),
    ['context', 'method'],
  );
  assert.deepEqual(
    [...el.querySelectorAll('.comparison-typical .minimap-segment')].map((s) => s.getAttribute('data-signal-kind')),
    ['context', 'gap'],
  );
  const steps = [...el.querySelectorAll('.comparison-steps li')].map((li) => li.textContent);
  assert.equal(steps.length, 2);
  assert.match(steps[0], /2 of 2 samples/);
  assert.match(steps[1], /2 of 2 samples/);
  assert.match(el.textContent, /Pattern fit, not a verdict\./);
  assert.doesNotMatch(el.textContent, /quality_score|overall_score|combined_score|aggregate_score|writing_score/i);
  for (const node of el.querySelectorAll('*')) {
    assert.doesNotMatch(node.getAttribute('style') ?? '', /colou?r|background/i);
  }

  // mountComparison uses corpusStats directly even when sampleMoves is empty.
  const mount = document.body.appendChild(document.createElement('div'));
  try {
    mountComparison(
      mount,
      [{ block: 0, move: 'method' }, { block: 1, move: 'finding' }],
      [],
      genre,
      { sectionType: 'methods', corpusStats: methodsStats },
    );
    assert.deepEqual(
      [...mount.querySelectorAll('.comparison-typical .minimap-segment')].map((s) => s.getAttribute('data-signal-kind')),
      ['method', 'finding'],
    );
    assert.match(mount.querySelector('.comparison-typical .comparison-label').textContent, /methods/i);
    assert.match(mount.textContent, /Pattern fit, not a verdict\./);
  } finally {
    mount.remove();
  }
});

test('OV-02 renderComparison renders hostile sectionType safely via textContent (XSS-safe)', () => {
  const hostile = '<img src=x onerror=alert(1)><script>window.__xss=1</script>';
  const stats = transitionStats([['context', 'gap']]);
  const el = renderComparison(
    document,
    { draft: ['context'], genre },
    { sectionType: hostile, corpusStats: stats },
  );
  assert.equal(el.querySelectorAll('img, script').length, 0);
  const label = el.querySelector('.comparison-typical .comparison-label').textContent;
  assert.ok(label.includes(hostile), 'hostile string must appear literally as textContent');
});
