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
// R271/A1: non-pairing `~` beside emphasis, strong, code and link boundaries stay bare; ones that
// could pair across a mark boundary keep the escape.
test('spaced tildes after strong stay bare', () => same('**a** ~ b ~ c\n'));
test('tildes touching emphasis that cannot pair stay bare', () => same('*x*~ y ~*z*\n'));
test('tildes after inline code stay bare', () => same('`c`~ d ~ e\n'));
test('tildes after a link stay bare', () => same('[l](u)~ m ~ n\n'));
test('pairable tildes inside emphasis stay escaped', () => same('*\\~x\\~*\n'));
test('pairable tildes after strong stay escaped', () => same('**a**\\~b\\~\n'));
test('pairable tildes after code stay escaped', () => same('`c`\\~d\\~\n'));
test('pairable tildes around emphasis stay escaped', () => same('\\~*a*\\~\n'));
test('pairable tildes around a link stay escaped', () => same('\\~[l](u)\\~\n'));

// Linear-baseline timing: per-char cost on a tilde-heavy block stays within a small constant of a
// tilde-free block, and doubling the input does not much more than double the time.
test('several non-pairing tildes: serialize time is linear and near a tilde-free baseline', () => {
  const time = (src) => {
    const d = parseMarkdown(src);
    serializeMarkdown(d); // warm-up
    let best = Infinity;
    for (let i = 0; i < 3; i++) { const t = performance.now(); serializeMarkdown(d); best = Math.min(best, performance.now() - t); }
    return best;
  };
  const n = 34000; // ~200k chars
  const base = time('a - b '.repeat(n) + '\n');
  const got = time('a ~ b '.repeat(n) + '\n');
  const got2 = time('a ~ b '.repeat(2 * n) + '\n');
  assert.ok(got < base * 3 + 20, `tilde ${got}ms vs baseline ${base}ms`);
  assert.ok(got2 < got * 3 + 20, `doubled ${got2}ms vs ${got}ms`);
});
