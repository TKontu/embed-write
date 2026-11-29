// DM-02 / DE-05 (R269/A3): a no-edit save keeps unescaped text an ATX heading or a lone `~` does
// not need escaped; the relaxed form is still reparse-verified. Synthetic strings only.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parseMarkdown, serializeMarkdown } from '../src/index.js';

const json = (doc) => JSON.parse(JSON.stringify(doc.toJSON()));
function same(src, want = src) {
  const doc = parseMarkdown(src);
  const out = serializeMarkdown(doc);
  assert.equal(out, want);
  assert.deepEqual(json(parseMarkdown(out)), json(doc), 'reparse equals the model');
  assert.equal(serializeMarkdown(parseMarkdown(out)), out, 'fixed point');
}

for (const s of ['## 3.1 Scope of work\n', '### 2.4.1 Test plan\n', '## 7) Notes\n', '# 12. Twelve\n',
  '## # not closing x\n', '## > not quote\n', '## - not item\n', '## + plus\n', '## = eq\n']) {
  test(`ATX heading keeps line-start text bare: ${JSON.stringify(s)}`, () => same(s));
}

test('lone tilde before a digit stays bare in a paragraph', () => same('approx ~5 units\n'));
test('lone tilde in a table cell stays bare', () => same('| a | b |\n| --- | --- |\n| 1/2 ~3x | y |\n'));
test('lone tilde in a heading stays bare', () => same('## about ~40 sites\n'));

// Unchanged: escapes that are needed.
test('two tildes stay escaped (strikethrough)', () => same('a \\~b\\~ c\n'));
test('paragraph line-start digit-dot stays escaped', () => same('3\\. not a list\n'));
test('setext heading line start stays escaped', () => same('3\\. x\n=====\n'));
test('ATX heading of only hashes stays escaped', () => same('## \\#\n'));
test('tilde fence at paragraph start stays escaped', () => same('\\~\\~\\~\n'));

// R270/A2: several `~` that cannot pair (GFM strikethrough: equal runs of 1-2, opener left-flanking,
// closer right-flanking) stay bare; pairable ones keep the escape.
test('spaced tildes stay bare', () => same('a ~ b ~ c\n'));
test('tildes that cannot open-then-close stay bare', () => same('x~ y ~z\n'));
test('single tilde beside a double run stays bare', () => same('about ~5 and ~3 vs \\~\\~ ok\n', 'about ~5 and ~3 vs ~~ ok\n'));
test('approx tildes before digits stay bare', () => same('from ~5 to ~10 units\n'));
test('pairable single tildes stay escaped', () => same('\\~a\\~\n'));
test('pairable double tildes stay escaped', () => same('\\~\\~a\\~\\~\n'));
test('only the pairing tildes are escaped', () => same('n ~ m \\~a\\~ z\n'));
test('several non-pairing tildes: 200k chars serializes within a constant of a tilde-free block', () => {
  const time = (src) => { const d = parseMarkdown(src); const t = performance.now(); serializeMarkdown(d); return performance.now() - t; };
  const base = time('a - b '.repeat(34000) + '\n');
  const got = time('a ~ b '.repeat(34000) + '\n');
  assert.ok(got < base * 5 + 200, `${got} vs ${base}`);
});
