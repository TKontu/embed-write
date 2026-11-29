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

// Review finding on 3be4a0d: an escape or other text written directly after a bare literal is
// absorbed into the autolink on reparse (GFM takes `\` as part of the URL).
test('literal followed by an escaped character stays a fixed point', () => {
  for (const s of ['See www.ex.org]\n', 'See https://ex.org/a_b_ and\n', 'https://ex.org/a*\n', 'https://ex.org/a_.\n',
    'https://ex.org/a<\n', 'www.x.org_\n', 'Ref [1] https://ex.org/a*\n', '# https://ex.org/a_b~~\n',
    '- a_b@ex.org__\n', '**a_b@ex.org_**\n', '**https://ex.org/a*b*..**\n', '**-http://e.com/x(y)(,*****\n']) fixed(s);
});

test('literal with plain punctuation around it stays bare', () => {
  for (const s of ['(see https://ex.org/a), then\n', 'At https://ex.org/a. Next\n', 'Mail a@b.co, or www.ex.org: ok?\n']) assert.equal(fixed(s), s);
});

test('text edited in directly beside a literal does not change the link', async () => {
  const { schema } = await import('../src/index.js');
  const href = 'https://ex.org/a';
  const link = schema.text(href, [schema.marks.link.create({ href, literal: true })]);
  for (const kids of [[link, schema.text('x')], [link, schema.text('.html')], [schema.text('see'), link]]) {
    const doc = schema.node('doc', null, [schema.node('paragraph', null, kids)]);
    const hrefs = [];
    parseMarkdown(serializeMarkdown(doc)).descendants((n) => { const m = n.marks.find((k) => k.type.name === 'link'); if (m) hrefs.push(m.attrs.href); });
    assert.deepEqual(hrefs, [href]);
  }
});
