// DM-07: emphasis and strong around a code span or a footnote reference, and a repeated reference,
// survive a round trip without an edit. Synthetic sources of probe 4 in the R313 stream audit.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkGfm from 'remark-gfm';
import { EditorState, TextSelection } from 'prosemirror-state';
import { schema, openMarkdown, parseMarkdown, serializeMarkdown } from '../src/index.js';

const D = '\n\n[^1]: Made-up note.\n';
const trip = (src) => serializeMarkdown(parseMarkdown(src));

const DAMAGED = ['*soft `code`*\n', '*`code` soft*\n', '**loud `code`**\n', '*`code`*\n', `*A claim [^1]*${D}`,
  `**A claim [^1]**${D}`, `*A claim[^1]*${D}`, `A claim[^1][^1].${D}`];
for (const src of DAMAGED) {
  test(`damaged case is byte-equal: ${JSON.stringify(src)}`, () => {
    assert.equal(trip(src), src);
    assert.equal(openMarkdown(src).readOnly, false);
  });
}

const EQUAL = ['Plain made-up line.\n', 'Two lines\nof one paragraph.\n',
  'A *soft* word.\n', 'A _soft_ word.\n', 'un*real*istic\n', '*One. Two.*\n', 'A **loud** word.\n', 'A __loud__ word.\n',
  '**loud *both* loud**\n', '*soft **both** soft*\n', '***both***\n', '_**both**_\n', '*soft [link](https://a.example) soft*\n',
  'one\\\ntwo\n', '- one\\\n  two\n', '> one\\\n> two\n', 'one\\\ntwo\n===\n',
  `A claim[^1].${D}`, `A claim[^1] and again[^1].${D}`,
  'A[^a].\n\n[^a]: Note with *soft* and **loud**.\n', 'A[^a].\n\n[^a]: First part.\n\n    Second part.\n',
  'A[^a].\n\n[^a]: one\\\n    two\n', 'A[^a].\n\n[^a]: one\n    two\n', 'A[^a].\n\n[^a]: - item\n    - item\n',
  '[^a]: Note first.\n\nA[^a].\n', 'No reference.\n\n[^a]: Unused note.\n'];
test('the byte-equal cases of the probe stay byte-equal', () => {
  // 27 cases in the record; `A claim[^1].` stands in two of its groups.
  assert.equal(EQUAL.length, 26);
  for (const src of EQUAL) assert.equal(trip(src), src);
});

test('neighbouring forms are byte-equal: nesting, mixed markers, tables, headings, repeats', () => {
  for (const src of ['*soft `code` soft*\n', '**loud `code` loud**\n', `*A claim [^1] here*${D}`, '_soft `code`_\n',
    '***`code`***\n', '*a **`code`***\n', '**`a` *`b`***\n', '*`code`*_x_\n', '_x_*`code`*\n', '(*`code`*).\n',
    '# *soft `code`*\n', '| *`a\\|b`* | **x `c`** |\n| --- | --- |\n', '*one `a b` two*\n',
    `*A claim[^1][^1]*${D}`, `*A claim[^1]*[^1]${D}`, `A[^1][^1][^1] b.${D}`, 'A[^1][^11][^11].\n\n[^1]: One.\n\n[^11]: Two.\n']) {
    assert.equal(trip(src), src);
  }
});

/** Emphasised and plain text of the first block, and the references, by a remark parse. @param {string} src */
function meaning(src) {
  const out = [];
  const walk = (n, m) => {
    if (n.type === 'text' || n.type === 'inlineCode') for (const c of n.value) out.push(`${c}:${[...m, n.type === 'inlineCode' ? 'code' : ''].join('')}`);
    else if (n.type === 'footnoteReference') out.push(`ref ${n.identifier}:${m.join('')}`);
    else n.children?.forEach((c) => walk(c, n.type === 'emphasis' || n.type === 'strong' ? [...m, n.type] : m));
  };
  walk(unified().use(remarkParse).use(remarkGfm).parse(src).children[0], []);
  return out;
}

test('typing one character in the plain part keeps the emphasis', () => {
  for (const [src, at, want] of [
    ['*soft `code`*\n', 3, '*soXft `code`*\n'],
    ['*soft `code`*\n', 6, '*soft X`code`*\n'],
    ['*`code` soft*\n', 10, '*`code` softX*\n'],
    ['**loud `code`**\n', 1, '**Xloud `code`**\n'],
    [`*A claim [^1]*${D}`, 8, `*A claimX [^1]*${D}`],
    [`*A claim[^1]*${D}`, 8, `*A claimX[^1]*${D}`],
    [`A claim[^1][^1].${D}`, 8, `A claimX[^1][^1].${D}`],
  ]) {
    const state = EditorState.create({ doc: parseMarkdown(src) });
    const tr = state.tr.setSelection(TextSelection.create(state.doc, at)).insertText('X');
    const out = serializeMarkdown(tr.doc);
    assert.equal(out, want);
    assert.deepEqual(meaning(out).filter((c) => !c.startsWith('X')), meaning(src));
  }
});

// An edit can put a letter directly outside the mark. CommonMark has no emphasis there, so the mark
// gives way on the code span or reference, and no asterisk becomes text.
test('emphasis that cannot stand next to a letter never changes the text', () => {
  const m = schema.marks;
  const em = m.em.create(), strong = m.strong.create(), code = m.code.create(), ref = m.footnote_reference.create({ label: '1' });
  const t = (s, ...marks) => schema.text(s, marks);
  for (const [kids, want] of [
    [[t('claim'), t('1', em, ref)], 'claim[^1]\n'],
    [[t('claim', em), t('1', em, ref), t('b')], '*claim*[^1]b\n'],
    [[t('soft ', em), t('code', em, code), t('b')], '*soft* `code`b\n'],
    [[t('b'), t('code', strong, code), t(' loud', strong)], 'b`code` **loud**\n'],
    [[t('b'), t('code', em, strong, code), t('b')], 'b`code`b\n'],
    [[t('a ', em), t('x', em, code), t(' ', em), t('1', em, ref), t('b')], '*a* `x` [^1]b\n'],
    [[t('f', code), t('oo', em, code), t('b')], '`foo`b\n'],
    [[t('a'), t('x', em, code), t(' mid ', em), t('y', em, code), t('b')], 'a`x` *mid* `y`b\n'],
  ]) {
    const doc = schema.node('doc', null, [schema.node('paragraph', null, kids)]);
    assert.equal(serializeMarkdown(doc), want);
  }
});

test('one reference stays one when emphasis covers only a part of its label', () => {
  const ref = schema.marks.footnote_reference.create({ label: 'n12' }), em = schema.marks.em.create();
  const p = (...kids) => serializeMarkdown(schema.node('doc', null, [schema.node('paragraph', null, kids)]));
  assert.equal(p(schema.text('A '), schema.text('n', [ref]), schema.text('12', [em, ref])), 'A [^n12]\n');
  assert.equal(p(schema.text('A '), schema.text('n1x2', [ref])), 'A [^n12]\n');
});

// DM-08 let a link cover both; before that they excluded it too.
test('code and footnote_reference still exclude each other', () => {
  const { code, footnote_reference: ref, link, em, strong } = schema.marks;
  for (const a of [code, ref]) {
    for (const b of [code, ref]) assert.ok(a.excludes(b), `${a.name} ${b.name}`);
    for (const b of [em, strong, link]) assert.ok(!a.excludes(b) && !b.excludes(a), `${a.name} ${b.name}`);
  }
});

test('a long run of references before a letter serializes in linear time', () => {
  const em = schema.marks.em.create();
  const kids = Array.from({ length: 4000 }, (_, i) => schema.text(`n${i}`, [em, schema.marks.footnote_reference.create({ label: `n${i}` })]));
  const doc = schema.node('doc', null, [schema.node('paragraph', null, [...kids, schema.text('b')])]);
  const t0 = performance.now();
  assert.ok(!serializeMarkdown(doc).includes('*'));
  assert.ok(performance.now() - t0 < 5000);
});
