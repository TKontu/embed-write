// R262/A1: heading ending in a URL then a long `#` run parsed in quadratic time (PR #652 regression).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parseMarkdown, serializeMarkdown } from '../src/index.js';
import { escapeClosingHashes } from '../src/serialize.js';

test('heading with URL + 40k # parses well under 1 s', () => {
  const src = '# https://a.bc/' + '#'.repeat(40000) + '\n';
  const t = performance.now();
  const doc = parseMarkdown(src);
  serializeMarkdown(doc);
  assert.ok(performance.now() - t < 1000, `took ${Math.round(performance.now() - t)} ms`);
});

test('escapeClosingHashes equals the regex it replaces', () => {
  const old = (s) => s.replace(/(?<!\\)#+$/, (m) => '\\' + m);
  const alpha = ['#', '#', '\\', 'a', ' ', '>'];
  let seed = 7;
  const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };
  for (let i = 0; i < 20000; i++) {
    let s = '';
    const n = Math.floor(rnd() * 8);
    for (let j = 0; j < n; j++) s += alpha[Math.floor(rnd() * alpha.length)];
    assert.equal(escapeClosingHashes(s), old(s), JSON.stringify(s));
  }
});
