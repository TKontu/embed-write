// OV-03: open-issues list. Synthetic fixtures are LLM-built; examples/demo is the shipped synthetic demo.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { setupDom } from './dom.js';

setupDom();
const { openIssues, renderIssues } = await import('../src/issues.js');

const dir = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const genre = JSON.parse(readFileSync(join(dir, 'genre.json'), 'utf8'));
const sample1 = JSON.parse(readFileSync(join(dir, 'synthetic-sample-1.moves.json'), 'utf8'));
const ids = genre.moves.map((m) => m.id);

test('(a) sample 1 yields a missing-move issue per absent genre move, in genre order', () => {
  const missing = openIssues(sample1, 10, genre).filter((i) => i.kind === 'missing-move');
  const present = new Set(sample1.map((e) => e.move));
  assert.deepEqual(missing.map((i) => i.moveId), ids.filter((id) => !present.has(id)));
  assert.ok(missing.some((i) => i.moveId === 'gap'));
  assert.match(missing[0].text, /^Missing move: /);
  // all moves absent -> every genre move, genre order
  assert.deepEqual(openIssues([], 0, genre).map((i) => i.moveId), ids);
});

test('(b) one unlabeled issue per run, block = first block of the run', () => {
  const issues = openIssues(sample1, 10, genre);
  const unl = issues.filter((i) => i.kind === 'unlabeled');
  assert.deepEqual(unl.map((i) => i.block), [4]);
  assert.equal(unl[0].text, 'Unlabeled passage');
  assert.equal(issues.at(-1).kind, 'unlabeled', 'missing moves come first');
  const two = openIssues([{ block: 1, move: 'gap' }, { block: 3, move: 'gap' }], 6, genre)
    .filter((i) => i.kind === 'unlabeled').map((i) => i.block);
  assert.deepEqual(two, [0, 2, 4]);
});

test('(c) clicking a block item calls onNavigate with its block', () => {
  const calls = [];
  const ul = renderIssues(document, openIssues(sample1, 10, genre), (b) => calls.push(b));
  const buttons = [...ul.querySelectorAll('button')];
  assert.equal(buttons.length, 1);
  buttons[0].click();
  assert.deepEqual(calls, [4]);
  assert.equal(ul.querySelectorAll('li').length, openIssues(sample1, 10, genre).length);
});

test('(d) no issues renders "No open issues"', () => {
  const all = ids.map((id, block) => ({ block, move: id }));
  assert.deepEqual(openIssues(all, ids.length, genre), []);
  const ul = renderIssues(document, [], () => {});
  assert.equal(ul.textContent, 'No open issues');
  assert.equal(ul.querySelectorAll('button').length, 0);
});

test('(e) unknown move ids are ignored', () => {
  const issues = openIssues([{ block: 0, move: 'nonsense' }, ...ids.slice(1).map((id, i) => ({ block: i + 1, move: id }))],
    ids.length, genre);
  assert.deepEqual(issues.map((i) => [i.kind, i.moveId ?? i.block]), [['missing-move', ids[0]], ['unlabeled', 0]]);
});

test('OV-07: section-only and sentence-only moves leave their moves missing and blocks unlabeled', () => {
  const moves = [
    { block: 0, move: 'gap', level: 'section' },
    { block: 1, move: 'context' },
    { block: 2, move: 'method', level: 'sentence' },
    { block: 3, move: 'finding' },
  ];
  const issues = openIssues(moves, 4, genre);
  assert.deepEqual(issues.map((i) => [i.kind, i.moveId ?? i.block]), [
    ['missing-move', 'gap'], ['missing-move', 'method'], ['unlabeled', 0], ['unlabeled', 2],
  ]);
});

test('OV-07: other overlays leave issues unchanged even when they carry a known move id', () => {
  const moves = [{ block: 0, move: 'context' }];
  const other = [
    { block: 1, overlay: 'register', kind: 'formal' },
    { block: 2, overlay: 'support', kind: 'unsupported-claim' },
    { block: 3, overlay: 'redundancy', kind: 'repeats-earlier' },
  ];
  const expected = openIssues(moves, 4, genre);
  assert.deepEqual(openIssues([...moves, ...other], 4, genre), expected);
  const withMove = { ...other[0], move: 'gap' };
  assert.deepEqual(openIssues([...moves, ...other, withMove], 4, genre), expected);
});

test('OV-03 live: omitted, null, or empty opts are byte-for-byte unchanged', () => {
  const baseline = openIssues(sample1, 10, genre);
  assert.deepEqual(openIssues(sample1, 10, genre, undefined), baseline);
  assert.deepEqual(openIssues(sample1, 10, genre, null), baseline);
  assert.deepEqual(openIssues(sample1, 10, genre, {}), baseline);
  assert.deepEqual(openIssues(sample1, 10, genre, { supportFlags: [], registerFlags: [] }), baseline);
});

test('OV-03 live: unsupported-claim emitted for empty/absent candidates, skipped with candidates, deduplicated and sorted', () => {
  const allMoves = ids.map((id, block) => ({ block, move: id }));
  const blockCount = ids.length + 2; // last 2 blocks unlabeled (run at block ids.length)
  const supportFlags = [
    { block: 3, candidates: [] },
    { block: 1 }, // absent candidates => unsupported
    { block: 2, candidates: [{ block: 0, score: 0.85 }] }, // has evidence => NOT unsupported
    { block: 3, candidates: [] }, // duplicate => deduplicated
    { block: -1, candidates: [] }, // out of range
    { block: blockCount, candidates: [] }, // out of range
    { block: 1.5, candidates: [] }, // non-integer
    null,
    'malformed',
    { candidates: [] }, // missing block
  ];
  const issues = openIssues(allMoves, blockCount, genre, { supportFlags });
  assert.deepEqual(issues, [
    { kind: 'unlabeled', block: ids.length, text: 'Unlabeled passage' },
    { kind: 'unsupported-claim', block: 1, text: 'Unsupported claim' },
    { kind: 'unsupported-claim', block: 3, text: 'Unsupported claim' },
  ]);
});

test('OV-03 live: off-register emitted after unsupported-claim, deduplicated (first valid wins), sorted, I8/D-197 filtered', () => {
  const allMoves = ids.map((id, block) => ({ block, move: id }));
  const blockCount = ids.length;
  const supportFlags = [{ block: 2, candidates: [] }];
  const registerFlags = [
    { block: 3, feature: '  colloquial idiom  ' },
    { block: 1, feature: 'high quality score' }, // forbidden I8 -> skipped, so next valid for block 1 wins
    { block: 1, feature: 'passive voice' },
    { block: 1, feature: 'first-person pronoun' }, // duplicate after valid -> ignored
    { block: 2, feature: 'filler phrase' }, // forbidden D-197 -> skipped
    { block: 2, feature: 'rewrite needed' }, // forbidden D-197 -> skipped
    { block: 2, feature: '   ' }, // empty after trim -> skipped
    { block: 2, feature: 'coherence drop' }, // forbidden I8 -> skipped
    { block: 2, feature: 'correctness issue' }, // forbidden I8 -> skipped
    { block: 2, feature: 'cuttable fluff' }, // forbidden D-197 -> skipped
    { block: 2, feature: 'trim keep delete remove' }, // forbidden D-197 -> skipped
    { block: 0, feature: 123 }, // non-string -> skipped
    { block: -1, feature: 'passive voice' }, // out of range
    { block: blockCount, feature: 'passive voice' }, // out of range
    { block: 0.5, feature: 'passive voice' }, // non-integer
    null,
    { block: 0, feature: 'archaic diction' },
  ];
  const issues = openIssues(allMoves, blockCount, genre, { supportFlags, registerFlags });
  assert.deepEqual(issues, [
    { kind: 'unsupported-claim', block: 2, text: 'Unsupported claim' },
    { kind: 'off-register', block: 0, text: 'Off-register passage: archaic diction' },
    { kind: 'off-register', block: 1, text: 'Off-register passage: passive voice' },
    { kind: 'off-register', block: 3, text: 'Off-register passage: colloquial idiom' },
  ]);
});

test('OV-03 live: renderIssues renders clickable buttons with data-kind, data-block, XSS-safe textContent, no inline colors', () => {
  const calls = [];
  const xss = '<img src=x onerror=alert(1)>';
  const issues = openIssues(
    ids.map((id, block) => ({ block, move: id })),
    ids.length,
    genre,
    {
      supportFlags: [{ block: 1, candidates: [] }],
      registerFlags: [{ block: 2, feature: xss }],
    },
  );
  const ul = renderIssues(document, issues, (b) => calls.push(b));
  const items = [...ul.querySelectorAll('li')];
  assert.equal(items.length, 2);

  assert.equal(items[0].dataset.kind, 'unsupported-claim');
  const btn0 = items[0].querySelector('button');
  assert.ok(btn0);
  assert.equal(btn0.type, 'button');
  assert.equal(btn0.dataset.block, '1');
  assert.equal(btn0.textContent, 'Unsupported claim');
  assert.equal(btn0.getAttribute('style'), null);

  assert.equal(items[1].dataset.kind, 'off-register');
  const btn1 = items[1].querySelector('button');
  assert.ok(btn1);
  assert.equal(btn1.type, 'button');
  assert.equal(btn1.dataset.block, '2');
  assert.equal(btn1.textContent, `Off-register passage: ${xss}`);
  assert.equal(ul.querySelector('img'), null, 'XSS payload must not be parsed as HTML');
  assert.equal(btn1.getAttribute('style'), null);

  btn0.click();
  btn1.click();
  assert.deepEqual(calls, [1, 2]);
});
