// UX-05: Local acceptance statistics UI component unit, jsdom & Python<->JS contract tests
// (invariants I3, I5, I8, I9, D-197, D-210).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { resolve } from 'node:path';
import { setupDom } from './dom.js';

setupDom();

const {
  ACTIONS,
  computeAcceptanceStats,
  formatAcceptanceStats,
  renderAcceptanceStats,
} = await import('../src/acceptance-stats.js');

const REPO_DIR = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const SHARED_VENV_PYTHON = '/work/embed-write/.venv/bin/python';

/**
 * Resolve a Python executable portably across local worktrees and CI runners.
 * Passes under both default env and `env -u PYTHON_BIN`.
 */
function resolvePythonBin() {
  const fromEnv = typeof process.env.PYTHON_BIN === 'string' ? process.env.PYTHON_BIN.trim() : '';
  if (fromEnv) return fromEnv;
  const localVenv = resolve(REPO_DIR, '.venv', 'bin', 'python');
  if (existsSync(localVenv)) return localVenv;
  if (existsSync(SHARED_VENV_PYTHON)) return SHARED_VENV_PYTHON;
  return 'python3';
}

const PYTHON_BIN = resolvePythonBin();

const FORBIDDEN_I8_KEYS = [
  'quality_score',
  'overall_score',
  'combined_score',
  'aggregate_score',
  'acceptance_score',
  'composite_score',
  'total_score',
  'overall_quality',
  'document_score',
  'writing_score',
];

const BANNED_D197_DIRECTIVE_RE = /\b(filler|fluff|cuttable|trim|keep|cut|delete|remove|rewrite|bloat|bloated|verbose|verbosity|wordy|shorten|condense|eliminate|must[_ -]fix|should[_ -](?:cut|trim|delete|remove|rewrite|shorten))\b/i;
const BANNED_I8_WORDS_RE = /\b(quality|score|correct|coherence)\b/i;

test('ACTIONS is frozen and matches editlog.stats._ACTIONS order', () => {
  assert.deepEqual(ACTIONS, ['accept', 'edit', 'reject']);
  assert.equal(Object.isFrozen(ACTIONS), true);
});

test('computeAcceptanceStats handles empty iterables and returns frozen structures', () => {
  function* emptyGen() {
    // yields nothing
  }
  for (const input of [[], emptyGen()]) {
    const stats = computeAcceptanceStats(input);
    assert.deepEqual(stats, {
      total: 0,
      accept: 0,
      edit: 0,
      reject: 0,
      by_genre: [],
    });
    assert.equal(Object.isFrozen(stats), true);
    assert.equal(Object.isFrozen(stats.by_genre), true);
  }
});

test('computeAcceptanceStats aggregates single-genre and unsorted multi-genre iterables lexicographically', () => {
  const single = computeAcceptanceStats([
    { genre: 'paper', action: 'accept' },
    { genre: 'paper', action: 'edit' },
  ]);
  assert.deepEqual(single, {
    total: 2,
    accept: 1,
    edit: 1,
    reject: 0,
    by_genre: [
      { genre: 'paper', total: 2, accept: 1, edit: 1, reject: 0 },
    ],
  });

  function* multiGen() {
    yield { genre: 'paper', action: 'accept' };
    yield { genre: 'grant', action: 'reject' };
    yield { genre: 'paper', action: 'accept' };
    yield { genre: 'Brief', action: 'edit' };
    yield { genre: 'paper', action: 'edit' };
    yield { genre: 'grant', action: 'accept' };
    yield { genre: 'paper', action: 'reject' };
  }

  const multi = computeAcceptanceStats(multiGen());
  assert.deepEqual(multi, {
    total: 7,
    accept: 3,
    edit: 2,
    reject: 2,
    by_genre: [
      { genre: 'Brief', total: 1, accept: 0, edit: 1, reject: 0 },
      { genre: 'grant', total: 2, accept: 1, edit: 0, reject: 1 },
      { genre: 'paper', total: 4, accept: 2, edit: 1, reject: 1 },
    ],
  });
  assert.equal(Object.isFrozen(multi), true);
  assert.equal(Object.isFrozen(multi.by_genre), true);
  for (const row of multi.by_genre) {
    assert.equal(Object.isFrozen(row), true);
  }
});

test('computeAcceptanceStats does not mutate input entries', () => {
  const entries = [
    { genre: 'paper', action: 'accept', panel_values: { move: 'gap' } },
    { genre: 'grant', action: 'reject', panel_values: { move: 'claim' } },
  ];
  const snapshot = structuredClone(entries);
  computeAcceptanceStats(entries);
  assert.deepEqual(entries, snapshot);
});

test('computeAcceptanceStats rejects invalid iterables, entries, actions, and genres', () => {
  for (const badIterable of [null, undefined, 42, {}, 'accept']) {
    assert.throws(() => computeAcceptanceStats(badIterable), TypeError);
  }
  for (const badEntry of [null, undefined, 123, 'paper', ['paper', 'accept']]) {
    assert.throws(() => computeAcceptanceStats([badEntry]), TypeError);
  }
  for (const badAction of [null, undefined, 1, '', 'skip', 'ACCEPT']) {
    assert.throws(
      () => computeAcceptanceStats([{ genre: 'paper', action: badAction }]),
      (err) => err instanceof TypeError || err instanceof RangeError,
    );
  }
  for (const badGenre of [null, undefined, 1, '', '   ']) {
    assert.throws(
      () => computeAcceptanceStats([{ genre: badGenre, action: 'accept' }]),
      (err) => err instanceof TypeError || err instanceof RangeError,
    );
  }
});

test('computeAcceptanceStats rejects I8 forbidden aggregate keys top-level and nested without mutating inputs', () => {
  for (const key of FORBIDDEN_I8_KEYS) {
    const topEntry = { genre: 'paper', action: 'accept', [key]: 0.9 };
    const topSnap = structuredClone(topEntry);
    assert.throws(() => computeAcceptanceStats([topEntry]), RangeError);
    assert.deepEqual(topEntry, topSnap);

    const mixedKey = key.toUpperCase();
    const nestedEntry = {
      genre: 'paper',
      action: 'edit',
      panel_values: { nested: [{ [mixedKey]: 0.5 }] },
    };
    const nestedSnap = structuredClone(nestedEntry);
    assert.throws(() => computeAcceptanceStats([nestedEntry]), RangeError);
    assert.deepEqual(nestedEntry, nestedSnap);
  }
});

test('formatAcceptanceStats formats empty and populated stats with exact rounding and zero banned words', () => {
  const empty = computeAcceptanceStats([]);
  const emptyText = formatAcceptanceStats(empty);
  assert.equal(emptyText, 'all: total 0, accept 0 (n/a), edit 0 (n/a), reject 0 (n/a)');
  assert.ok(emptyText.includes('n/a'));
  assert.ok(!emptyText.includes('%'));
  assert.doesNotMatch(emptyText, BANNED_I8_WORDS_RE);
  assert.doesNotMatch(emptyText, BANNED_D197_DIRECTIVE_RE);

  const stats = computeAcceptanceStats([
    { genre: 'paper', action: 'accept' },
    { genre: 'paper', action: 'accept' },
    { genre: 'paper', action: 'edit' },
    { genre: 'grant', action: 'reject' },
    { genre: 'grant', action: 'accept' },
    { genre: 'paper', action: 'reject' },
  ]);
  const text = formatAcceptanceStats(stats);
  assert.equal(
    text,
    [
      'all: total 6, accept 3 (50.0%), edit 1 (16.7%), reject 2 (33.3%)',
      'genre grant: total 2, accept 1 (50.0%), edit 0 (0.0%), reject 1 (50.0%)',
      'genre paper: total 4, accept 2 (50.0%), edit 1 (25.0%), reject 1 (25.0%)',
    ].join('\n'),
  );
  assert.doesNotMatch(text, BANNED_I8_WORDS_RE);
  assert.doesNotMatch(text, BANNED_D197_DIRECTIVE_RE);
});

test('formatAcceptanceStats rejects I8 forbidden keys and invalid counts without mutating input', () => {
  const withScore = {
    total: 1,
    accept: 1,
    edit: 0,
    reject: 0,
    by_genre: [{ genre: 'paper', total: 1, accept: 1, edit: 0, reject: 0 }],
    acceptance_score: 1.0,
  };
  const snap = structuredClone(withScore);
  assert.throws(() => formatAcceptanceStats(withScore), RangeError);
  assert.deepEqual(withScore, snap);

  assert.throws(
    () => formatAcceptanceStats({ total: 2, accept: 1, edit: 0, reject: 0, by_genre: [] }),
    RangeError,
  );
  assert.throws(
    () => formatAcceptanceStats({ total: -1, accept: 0, edit: 0, reject: 0, by_genre: [] }),
    RangeError,
  );
  assert.throws(() => formatAcceptanceStats(null), TypeError);
});

test('real Python<->JS contract: computeAcceptanceStats and formatAcceptanceStats match editlog.stats byte-for-byte', () => {
  const syntheticEntries = [
    { genre: 'paper', action: 'accept' },
    { genre: 'paper', action: 'accept' },
    { genre: 'paper', action: 'edit' },
    { genre: 'grant', action: 'reject' },
    { genre: 'grant', action: 'accept' },
    { genre: 'paper', action: 'reject' },
    { genre: 'Brief', action: 'edit' },
    { genre: 'memo', action: 'reject' },
    { genre: 'memo', action: 'reject' },
    { genre: 'memo', action: 'accept' },
  ];

  const pyCode = [
    'import dataclasses, json, os, sys, tempfile',
    'from editlog.store import EditLogStore',
    'from editlog.schema import EditLogEntry',
    'from editlog.stats import acceptance_stats, format_stats',
    'entries = json.loads(sys.argv[1])',
    'with tempfile.TemporaryDirectory() as tmp:',
    '    empty_path = os.path.join(tmp, "empty.sqlite")',
    '    with EditLogStore(empty_path) as store:',
    '        empty_stats = acceptance_stats(store)',
    '        empty_fmt = format_stats(empty_stats)',
    '    pop_path = os.path.join(tmp, "pop.sqlite")',
    '    with EditLogStore(pop_path) as store:',
    '        for row in entries:',
    '            store.append(EditLogEntry(',
    '                genre=row["genre"], section_type="intro", move="gap",',
    '                original_text="o", candidate="c", final_text="f",',
    '                action=row["action"], panel_values={},',
    '                generation_run_id="run", timestamp="2026-12-27T10:00:00+00:00"))',
    '        pop_stats = acceptance_stats(store)',
    '        pop_fmt = format_stats(pop_stats)',
    'print(json.dumps({',
    '    "empty_stats": dataclasses.asdict(empty_stats),',
    '    "empty_fmt": empty_fmt,',
    '    "pop_stats": dataclasses.asdict(pop_stats),',
    '    "pop_fmt": pop_fmt,',
    '}), end="")',
  ].join('\n');

  const res = spawnSync(PYTHON_BIN, ['-c', pyCode, JSON.stringify(syntheticEntries)], {
    cwd: REPO_DIR,
    encoding: 'utf8',
    timeout: 20_000,
  });
  assert.equal(res.status, 0, `Python producer failed (${PYTHON_BIN}): ${res.stderr}`);
  const pyOut = JSON.parse(res.stdout);

  const jsEmptyStats = computeAcceptanceStats([]);
  const jsEmptyFmt = formatAcceptanceStats(jsEmptyStats);
  assert.deepEqual(jsEmptyStats, pyOut.empty_stats);
  assert.equal(jsEmptyFmt, pyOut.empty_fmt);

  const jsPopStats = computeAcceptanceStats(syntheticEntries);
  const jsPopFmt = formatAcceptanceStats(jsPopStats);
  assert.deepEqual(jsPopStats, pyOut.pop_stats);
  assert.equal(jsPopFmt, pyOut.pop_fmt);
});

test('renderAcceptanceStats renders empty state with I3/I5/I8/D-197 invariants', () => {
  const stats = computeAcceptanceStats([]);
  const el = renderAcceptanceStats(document, stats);

  assert.equal(el.tagName, 'SECTION');
  assert.equal(el.className, 'acceptance-stats');
  assert.equal(el.getAttribute('aria-label'), 'Local acceptance statistics');

  const heading = el.querySelector('h3');
  assert.ok(heading);
  assert.equal(heading.textContent, 'Local acceptance statistics');

  const emptyMsg = el.querySelector('p.acceptance-stats-empty');
  assert.ok(emptyMsg);
  assert.equal(emptyMsg.textContent, 'No local proposal actions recorded yet.');

  const caption = el.querySelector('p.acceptance-stats-caption');
  assert.ok(caption);
  assert.equal(caption.textContent, 'Local edit-log counts only, not a quality score.');

  const rows = el.querySelectorAll('tbody tr');
  assert.equal(rows.length, 1);
  assert.ok(rows[0].textContent.includes('all'));
  assert.ok(rows[0].textContent.includes('0 (n/a)'));

  // I3: zero inline colour styles
  assert.equal(el.getAttribute('style'), null);
  assert.equal(el.querySelectorAll('[style]').length, 0);

  // I5: strictly read-only
  assert.equal(el.querySelectorAll('button, input, select, textarea, form').length, 0);

  // I8/D-197: zero directive terms anywhere; zero banned quality/score words outside caption disclaimer
  assert.doesNotMatch(el.textContent, BANNED_D197_DIRECTIVE_RE);
  assert.doesNotMatch(heading.textContent, BANNED_I8_WORDS_RE);
  assert.doesNotMatch(emptyMsg.textContent, BANNED_I8_WORDS_RE);
  assert.doesNotMatch(el.querySelector('table').textContent, BANNED_I8_WORDS_RE);
});

test('renderAcceptanceStats renders populated multi-genre table cleanly with I3/I5/I8/D-197 invariants', () => {
  const stats = computeAcceptanceStats([
    { genre: 'paper', action: 'accept' },
    { genre: 'paper', action: 'accept' },
    { genre: 'paper', action: 'edit' },
    { genre: 'grant', action: 'reject' },
    { genre: 'grant', action: 'accept' },
    { genre: 'paper', action: 'reject' },
  ]);
  const el = renderAcceptanceStats(document, stats);

  assert.equal(el.querySelector('p.acceptance-stats-empty'), null);
  const headers = Array.from(el.querySelectorAll('thead th')).map((th) => th.textContent);
  assert.deepEqual(headers, ['Genre', 'Total', 'Accept', 'Edit', 'Reject']);

  const bodyRows = Array.from(el.querySelectorAll('tbody tr'));
  assert.equal(bodyRows.length, 3); // all + grant + paper

  const rowTexts = bodyRows.map((tr) => Array.from(tr.querySelectorAll('td')).map((td) => td.textContent));
  assert.deepEqual(rowTexts, [
    ['all', '6', '3 (50.0%)', '1 (16.7%)', '2 (33.3%)'],
    ['grant', '2', '1 (50.0%)', '0 (0.0%)', '1 (50.0%)'],
    ['paper', '4', '2 (50.0%)', '1 (25.0%)', '1 (25.0%)'],
  ]);

  assert.equal(el.querySelectorAll('[style]').length, 0);
  assert.equal(el.querySelectorAll('button, input, select, textarea, form').length, 0);
  assert.doesNotMatch(el.textContent, BANNED_D197_DIRECTIVE_RE);
  assert.doesNotMatch(el.querySelector('table').textContent, BANNED_I8_WORDS_RE);
});

test('renderAcceptanceStats rejects I8 aggregate keys and invalid doc without mutating input', () => {
  const badStats = {
    total: 1,
    accept: 1,
    edit: 0,
    reject: 0,
    by_genre: [{ genre: 'paper', total: 1, accept: 1, edit: 0, reject: 0, overall_score: 0.9 }],
  };
  const snap = structuredClone(badStats);
  assert.throws(() => renderAcceptanceStats(document, badStats), RangeError);
  assert.deepEqual(badStats, snap);

  assert.throws(() => renderAcceptanceStats(null, computeAcceptanceStats([])), TypeError);
});

test('renderAcceptanceStats uses XSS-safe textContent for hostile genre payloads', () => {
  const payloads = [
    '<img src=x onerror=alert(1)>',
    '<script>window.__xss=1</script>',
    '<svg onload=alert(2)>',
  ];
  const stats = computeAcceptanceStats(payloads.map((genre) => ({ genre, action: 'accept' })));
  const el = renderAcceptanceStats(document, stats);

  assert.equal(el.querySelectorAll('script, img, svg, iframe').length, 0);
  for (const payload of payloads) {
    assert.ok(el.textContent.includes(payload), `literal payload preserved: ${payload}`);
  }
});
