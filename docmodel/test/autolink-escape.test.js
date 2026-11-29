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

// Second review (bb0409a): a backslash written after the literal by a hard break or a heading's
// trailing-# escape, a `mailto:` literal, and the cost of the `@`-word rule on a long token.
test('literal before a hard break, at a heading end, and mailto: text stay fixed points', () => {
  for (const s of ['see https://x.com/a.  \nfoo\n', 'https://x.com/a.  \nfoo\n', '# https://x.com/a#\n', '## t https://x.com/a#\n',
    'a [mailto:a@b.co\n', '> ""[mailto:a@b.co\n', 'see https://x.com/a  \nfoo\n',
    '_x___[www.ex.orga.b-c+d@ex.org\n', '**https://e.com/x)<1)www.ex.org**\n']) fixed(s);
});

test('escaping a long token with underscores is linear', () => {
  const doc = parseMarkdown('x\n');
  const { schema } = doc.type;
  const big = schema.node('doc', null, [schema.node('paragraph', null, [schema.text('a_'.repeat(100000) + ' b_c@d.e_ p < 1 <')])]);
  const t0 = Date.now();
  const out = serializeMarkdown(big);
  assert.ok(Date.now() - t0 < 2000, 'took ' + (Date.now() - t0) + ' ms');
  assert.ok(out.endsWith(' b\\_c@d.e\\_ p < 1 \\<\n'));
});

// Third review (e4120b6): `@` before a literal, markers written against it, hand-set hrefs.
test('literal after text ending in @ stays a fixed point', () => {
  for (const s of ['u@a.bc+d@e.fg_b@c.ef\n', '# u@a.bca.b-c+d@e.fga_b@c_d.ef\n', '_}  \n[https://x.y](https://x.y)@www.a.bc/pa_\n',
    '- > `&[https://a.bc/x(y;)?\n', '- =[**a.b-c+d@e.fgxmpp:u@a.bc-http://a.bc/x\n']) fixed(s);
});

test('editor-built neighbours with other marks or hand-set hrefs keep the href', async () => {
  const { schema } = await import('../src/index.js');
  const mk = (...names) => names.map((n) => schema.marks[n].create());
  const lit = (text, href, ...names) => schema.text(text, [schema.marks.link.create({ href, literal: true }), ...mk(...names)]);
  const cases = [
    [[lit('http://a.bc/x', 'http://a.bc/x'), schema.text('!', mk('strong'))], ['http://a.bc/x']],
    [[schema.text('('), lit('u@a.bc', 'mailto:u@a.bc'), schema.text(')', mk('em'))], ['mailto:u@a.bc']],
    [[schema.text('see'), lit('http://a.bc/x', 'http://a.bc/x', 'strong'), schema.text(' x')], ['http://a.bc/x']],
    [[schema.text('http://'), lit('http://a.bc/x(y)', 'http://a.bc/x(y)')], ['http://a.bc/x(y)']],
    [[lit('www.a.bc', 'www.a.bc')], ['www.a.bc']],
    [[lit('http://a.bc/x', 'mailto:http://a.bc/x')], ['mailto:http://a.bc/x']],
  ];
  for (const [kids, want] of cases) {
    const doc = schema.node('doc', null, [schema.node('paragraph', null, kids)]);
    const out = serializeMarkdown(doc);
    const hrefs = new Set();
    parseMarkdown(out).descendants((n) => { const m = n.marks.find((k) => k.type.name === 'link'); if (m) hrefs.add(m.attrs.href); });
    assert.deepEqual([...hrefs], want, out);
    assert.equal(serializeMarkdown(parseMarkdown(out)), out);
  }
});
