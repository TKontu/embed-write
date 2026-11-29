// R261/A2 (DM-02/DM-03): bare autolink literals stay bare; no unneeded escapes. Synthetic lines only.
import test from 'node:test';
import assert from 'node:assert/strict';
import { parseMarkdown, serializeMarkdown } from '../src/index.js';

const rt = (s) => serializeMarkdown(parseMarkdown(s));
const fixed = (s) => {
  const out = rt(s);
  assert.deepEqual(parseMarkdown(out).toJSON(), parseMarkdown(s).toJSON());
  assert.equal(rt(out), out);
  return out;
};

test('bare https URL and e-mail stay bare', () => {
  const s = 'See https://example.org/a_b/report.pdf or mail team.lead@example.com today.\n';
  assert.equal(fixed(s), s);
});

test('bare www literal stays bare', () => {
  const s = 'Visit www.example.org for data.\n';
  assert.equal(fixed(s), s);
});

test('bracketed link whose text equals its URL keeps brackets', () => {
  const s = '[https://x.y](https://x.y) and <https://a.b>\n';
  assert.equal(fixed(s), '[https://x.y](https://x.y) and <https://a.b>\n'.replace('<https://a.b>', '[https://a.b](https://a.b)'));
});

test('intraword underscore is not escaped', () => {
  const s = 'Column total_cost_eur and file_name.\n';
  assert.equal(fixed(s), s);
});

test('< before space or digit is not escaped', () => {
  const s = 'Significant at p < 0.05 and x <5 kg.\n';
  assert.equal(fixed(s), s);
});

test('needed escapes are kept', () => {
  for (const s of ['\\<https://a.b>\n', 'x\\<b>y\n', 'a \\<*b*\n', 'a \\_b\\_ c\n', '\\<div> x\n', 'snake\\_\n', '\\_x\\_\n']) fixed(s);
  assert.equal(rt('a \\_b\\_ c\n'), 'a \\_b\\_ c\n');
  assert.equal(rt('\\<div> x\n'), '\\<div> x\n');
});

test('literal autolink inside emphasis stays bare', () => {
  for (const s of ['*em https://a.org* x\n', '**https://a.org**\n', '_see a@b.co_\n']) assert.equal(fixed(s), s);
});
