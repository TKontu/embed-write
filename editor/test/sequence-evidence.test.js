// IN-02 (D-009 slice): the inspector shows sequence evidence for a move mark — sample support for
// (previous move -> this move) over the synthetic, LLM-built demo samples. Pattern fit, not a verdict.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { setupDom } from './dom.js';

setupDom();
const { createEditor } = await import('../src/index.js');
const { moveOverlayPlugin } = await import('../demo/overlay.js');
const { blockEvidence, moveSequence, previousMove, sequenceEvidence, transitionStats } =
  await import('../src/comparison.js');
const { evidenceSentence, mountInspector, renderInspector, renderSequenceEvidence } =
  await import('../src/inspector.js');

const dir = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const genre = JSON.parse(readFileSync(join(dir, 'genre.json'), 'utf8'));
const sampleNames = [1, 2, 3].map((i) => `synthetic-sample-${i}`);
const sampleMoves = sampleNames.map((n) => JSON.parse(readFileSync(join(dir, `${n}.moves.json`), 'utf8')));

const info = { signal: 'Move', value: 'Finding', confidence: '1', layer: 'provisional',
  methodId: 'finding', methodText: 'x' };

test('(a) transitionStats counts each transition once per sample', () => {
  const s = transitionStats([['a', 'b', 'a', 'b'], ['a', 'c'], []]);
  assert.equal(s.samples, 2);
  assert.equal(s.firsts.get('a'), 2);
  assert.equal(s.contains.get('a'), 2);
  assert.equal(s.contains.get('b'), 1);
  assert.equal(s.trans.get('a').get('b'), 1);
  assert.equal(s.trans.get('b').get('a'), 1);
  assert.equal(s.trans.get('a').get('c'), 1);
});

test('(b) sequenceEvidence: follows, opens and zero cases', () => {
  const s = transitionStats([['a', 'b'], ['a', 'c'], ['b', 'a']]);
  assert.deepEqual(sequenceEvidence(s, 'a', 'b'), { from: 'a', to: 'b', count: 1, of: 3 });
  assert.deepEqual(sequenceEvidence(s, null, 'a'), { from: null, to: 'a', count: 2, of: 3 });
  assert.deepEqual(sequenceEvidence(s, 'c', 'a'), { from: 'c', to: 'a', count: 0, of: 1 });
  assert.equal(previousMove([{ block: 0, move: 'a' }, { block: 1, move: 'a' }, { block: 3, move: 'b' }], 3), 'a');
  assert.equal(previousMove([{ block: 0, move: 'a' }, { block: 1, move: 'a' }], 1), null);
  assert.equal(previousMove([{ block: 0, move: 'a' }], 2), undefined);
});

test('(d) renderInspector with evidence shows sentence and labels; without, as before', () => {
  const plain = renderInspector(document, info);
  assert.equal(plain.querySelector('.inspector-evidence'), null);
  assert.equal(renderInspector(document, info, null).outerHTML, plain.outerHTML);
  const cases = [
    [{ from: 'method', to: 'finding', count: 2, of: 3, fromName: 'Method', toName: 'Finding' },
      'Finding follows Method in 2 of 3 samples'],
    [{ from: null, to: 'finding', count: 1, of: 3, toName: 'Finding' }, 'Finding opens the report in 1 of 3 samples'],
    [{ from: 'method', to: 'finding', count: 0, of: 3, fromName: 'Method', toName: 'Finding' },
      'No sample has Finding after Method'],
  ];
  for (const [ev, text] of cases) {
    const el = renderInspector(document, info, ev);
    assert.equal(el.querySelector('.inspector-evidence-text').textContent, text);
    assert.match(el.textContent, /synthetic samples, LLM-built/);
    assert.match(el.querySelector('.inspector-evidence').textContent, /Pattern fit, not a verdict/);
  }
});

test('(e) demo wiring: hovered move mark shows evidence text in the inspector', async () => {
  const name = 'synthetic-sample-1';
  const moves = sampleMoves[0];
  const stats = transitionStats(sampleMoves.map(moveSequence));
  const root = document.body.appendChild(document.createElement('div'));
  const mount = document.body.appendChild(document.createElement('div'));
  const editor = await createEditor({ root, markdown: readFileSync(join(dir, `${name}.md`), 'utf8') });
  try {
    const view = editor.view;
    // Same wiring as editor/demo/app.js evidenceFor().
    const inspector = mountInspector(view.dom, mount, () => genre, (el) =>
      blockEvidence(stats, moves, view.state.doc.resolve(view.posAtDOM(el, 0)).index(0), genre));
    view.updateState(view.state.reconfigure({ plugins: [...view.state.plugins,
      moveOverlayPlugin(() => moves, () => genre)] }));
    view.dispatch(view.state.tr.setMeta('demo:loaded', true));
    const marks = [...root.querySelectorAll('[data-signal-kind]')];
    const later = marks.find((m) => m.getAttribute('data-signal-kind') !== marks[0].getAttribute('data-signal-kind'));
    assert.ok(later);
    later.dispatchEvent(new window.MouseEvent('mouseover', { bubbles: true }));
    const block = view.state.doc.resolve(view.posAtDOM(later, 0)).index(0);
    const ev = sequenceEvidence(stats, previousMove(moves, block), moves.find((e) => e.block === block).move);
    const text = mount.querySelector('.inspector-evidence-text')?.textContent ?? '';
    assert.match(text, new RegExp(`in ${ev.count} of ${ev.of} samples|No sample has`), mount.textContent);
    assert.match(mount.textContent, /synthetic samples, LLM-built/);
    marks[0].dispatchEvent(new window.MouseEvent('mouseover', { bubbles: true }));
    assert.match(mount.querySelector('.inspector-evidence-text').textContent, /opens the report in \d+ of 3 samples/);
    inspector.destroy();
  } finally {
    await editor.destroy();
    root.remove();
    mount.remove();
  }
});

test('(f) evidenceSentence: unit reports, sectionType scope, and default backward compatibility', () => {
  // Default omitted options stay byte-for-byte identical.
  assert.equal(
    evidenceSentence({ from: 'context', to: 'method', count: 18, of: 20, fromName: 'Context', toName: 'Method' }),
    'Method follows Context in 18 of 20 samples',
  );
  assert.equal(
    evidenceSentence({ from: null, to: 'context', count: 18, of: 20, toName: 'Context' }),
    'Context opens the report in 18 of 20 samples',
  );
  assert.equal(
    evidenceSentence({ from: 'context', to: 'finding', count: 0, of: 20, fromName: 'Context', toName: 'Finding' }),
    'No sample has Finding after Context',
  );

  // unit: 'reports' across all 3 branches.
  assert.equal(
    evidenceSentence({
      from: 'context', to: 'method', count: 18, of: 20, fromName: 'Context', toName: 'Method', unit: 'reports',
    }),
    'Method follows Context in 18 of 20 reports',
  );
  assert.equal(
    evidenceSentence({ from: null, to: 'context', count: 18, of: 20, toName: 'Context', unit: 'reports' }),
    'Context opens the report in 18 of 20 reports',
  );
  assert.equal(
    evidenceSentence({
      from: 'context', to: 'finding', count: 0, of: 20, fromName: 'Context', toName: 'Finding', unit: 'reports',
    }),
    'No report has Finding after Context',
  );

  // sectionType scope (trimmed) across all 3 branches with unit: 'reports' and default 'samples'.
  assert.equal(
    evidenceSentence({
      from: 'context', to: 'method', count: 18, of: 20, fromName: 'Context', toName: 'Method',
      unit: 'reports', sectionType: '  introduction  ',
    }),
    'Method follows Context in 18 of 20 reports (introduction)',
  );
  assert.equal(
    evidenceSentence({
      from: null, to: 'context', count: 18, of: 20, toName: 'Context',
      unit: 'reports', sectionType: 'introduction',
    }),
    'Context opens introduction in 18 of 20 reports',
  );
  assert.equal(
    evidenceSentence({
      from: 'context', to: 'finding', count: 0, of: 20, fromName: 'Context', toName: 'Finding',
      unit: 'reports', sectionType: 'introduction',
    }),
    'No report has Finding after Context (introduction)',
  );
  assert.equal(
    evidenceSentence({
      from: 'context', to: 'method', count: 2, of: 3, fromName: 'Context', toName: 'Method',
      sectionType: 'methods',
    }),
    'Method follows Context in 2 of 3 samples (methods)',
  );
  // Empty/whitespace sectionType falls back to unscoped output.
  assert.equal(
    evidenceSentence({
      from: 'context', to: 'method', count: 2, of: 3, fromName: 'Context', toName: 'Method',
      sectionType: '   ',
    }),
    'Method follows Context in 2 of 3 samples',
  );
  // I8/D-197: forbidden directive/score terms in sectionType are rejected/omitted.
  assert.equal(
    evidenceSentence({
      from: 'context', to: 'method', count: 18, of: 20, fromName: 'Context', toName: 'Method',
      unit: 'reports', sectionType: 'quality_score',
    }),
    'Method follows Context in 18 of 20 reports',
  );
  assert.equal(
    evidenceSentence({
      from: null, to: 'context', count: 18, of: 20, toName: 'Context',
      unit: 'reports', sectionType: 'should_cut verbose',
    }),
    'Context opens the report in 18 of 20 reports',
  );
});

test('(g) renderSequenceEvidence: sourceLabel, sectionType, I3/I8 invariants, and XSS safety', () => {
  // Default heading preserved byte-for-byte.
  const def = renderSequenceEvidence(document, {
    from: 'context', to: 'method', count: 2, of: 3, fromName: 'Context', toName: 'Method',
  });
  assert.equal(def.querySelector('h3').textContent, 'Sequence evidence (synthetic samples, LLM-built)');
  assert.equal(def.querySelector('.inspector-evidence-text').textContent, 'Method follows Context in 2 of 3 samples');
  assert.equal(def.querySelector('.inspector-evidence-note').textContent, 'Pattern fit, not a verdict.');

  // Custom sourceLabel + sectionType + unit: 'reports'.
  const corpus = renderSequenceEvidence(document, {
    from: 'context', to: 'method', count: 18, of: 20, fromName: 'Context', toName: 'Method',
    unit: 'reports', sectionType: 'introduction', sourceLabel: '  corpus statistics  ',
  });
  assert.equal(corpus.querySelector('h3').textContent, 'Sequence evidence (corpus statistics)');
  assert.equal(
    corpus.querySelector('.inspector-evidence-text').textContent,
    'Method follows Context in 18 of 20 reports (introduction)',
  );
  assert.equal(corpus.querySelector('.inspector-evidence-note').textContent, 'Pattern fit, not a verdict.');

  // I3: zero inline colour styles anywhere in the rendered subtree.
  for (const el of [corpus, ...corpus.querySelectorAll('*')]) {
    assert.equal(/colou?r|background/i.test(el.getAttribute('style') ?? ''), false);
  }

  // I8/D-197: forbidden directive/aggregate words in sourceLabel fall back to neutral default.
  const banned = renderSequenceEvidence(document, {
    from: 'context', to: 'method', count: 18, of: 20, fromName: 'Context', toName: 'Method',
    unit: 'reports', sourceLabel: 'overall_score quality verdict',
  });
  assert.equal(banned.querySelector('h3').textContent, 'Sequence evidence (synthetic samples, LLM-built)');
  assert.doesNotMatch(banned.textContent, /quality|score|coherence|must_fix|should_cut/i);

  // XSS safety: hostile HTML in sectionType and sourceLabel is rendered strictly via textContent.
  const xssPayload = '<img src=x onerror=alert(1)>';
  const xss = renderSequenceEvidence(document, {
    from: 'context', to: 'method', count: 18, of: 20, fromName: 'Context', toName: 'Method',
    unit: 'reports', sectionType: xssPayload, sourceLabel: xssPayload,
  });
  assert.equal(xss.querySelector('img'), null);
  assert.equal(xss.querySelector('script'), null);
  assert.equal(xss.querySelector('h3').textContent, `Sequence evidence (${xssPayload})`);
  assert.equal(
    xss.querySelector('.inspector-evidence-text').textContent,
    `Method follows Context in 18 of 20 reports (${xssPayload})`,
  );
});
