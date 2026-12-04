// DM-08: a link around a code span or a footnote reference keeps its target.
// DM-09: text typed directly after a footnote reference is plain text. Synthetic sources only.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkGfm from 'remark-gfm';
import { EditorState, TextSelection } from 'prosemirror-state';
import { schema, nodeHash, openMarkdown, parseMarkdown, serializeMarkdown } from '../src/index.js';

const D = '\n\n[^1]: Made-up note.\n';
const U = 'https://a.example', V = 'https://b.example';
const md = unified().use(remarkParse).use(remarkGfm);

/** Blocks, and each character with its marks and link target, by a parse that is not docmodel's. @param {string} src */
function meaning(src) {
  const tree = md.parse(src), defs = new Map(), out = [];
  const collect = (n) => { if (n.type === 'definition') defs.set(n.identifier, n); n.children?.forEach(collect); };
  collect(tree);
  const walk = (n, m) => {
    const at = [...new Set(m)].sort().join('+');
    if (n.type === 'definition') return;
    if (n.type === 'text' || n.type === 'inlineCode') for (const c of n.value) out.push(`${c} ${n.type} ${at}`);
    else if (n.type === 'footnoteReference') out.push(`REF ${n.identifier} ${at}`);
    else if (n.type === 'emphasis' || n.type === 'strong') n.children.forEach((c) => walk(c, [...m, n.type]));
    else if (n.type === 'link' || n.type === 'linkReference') {
      const d = n.type === 'link' ? n : defs.get(n.identifier);
      n.children.forEach((c) => walk(c, [...m, `link ${d.url} ${d.title ?? ''}`]));
    } else { out.push(`<${n.type}`); n.children?.forEach((c) => walk(c, m)); out.push('>'); }
  };
  walk(tree, []);
  return out;
}

const EQUAL = [
  `[\`code\`](${U})\n`, `[\`code\` end](${U})\n`, `[start \`code\` end](${U})\n`, `[start \`code\`](${U})\n`,
  `[[^1]](${U})${D}`, `[[^1] end](${U})${D}`, `[start[^1] end](${U})${D}`, `[start[^1]](${U})${D}`,
  `[\`code\`](${U} "Title")\n`, `[start[^1]](${U} "Title")${D}`,
  `[\`code\`][r]\n\n[r]: ${U} "Title"\n`, `[a[^1]][r]\n\n[^1]: Made-up note.\n\n[r]: ${U}\n`,
  `*see [\`code\`](${U}) here*\n`, `**see [\`code\`](${U})**\n`, `*[\`code\`](${U}) here*\n`, `**[a[^1]](${U}) here**${D}`,
  `_**[\`code\`](${U}) here**_\n`,
  // Emphasis that goes on after the link, also when it starts inside it or holds other emphasis.
  `[\`a\` ](${U})*[\`b\`](${U}) c*\n`,
  `[**_\`code\`_ b**](${U})\n`, `**[_\`code\`_ b](${U}) c**\n`, `*[text](${U}) here*\n`,
  `[*\`code\`*](${U})\n`, `[**a \`code\`** b](${U})\n`, `[a *[^1]*](${U})${D}`, `[*\`code\`*](${U})b\n`,
  `[\`\`a\`b\`\`](${U})\n`, `[\`a]b\`](${U})\n`, `[\`a[0]\`](${U})\n`, `[\`](x)\`](${U})\n`,
  `| [\`a\\|b\`](${U}) | [c[^1]](${U}) |\n| --- | --- |${D}`,
  `[\`a\`](${U})[\`b\`](${V})\n`, `[a[^1]](${U})[[^1]](${V})${D}`, `\`a\`[\`b\`](${U})\`c\`\n`,
  `# [\`code\`](${U})\n`, `- [\`code\`](${U})\n`,
];
for (const src of EQUAL) {
  test(`DM-08 byte-equal: ${JSON.stringify(src)}`, () => {
    const out = serializeMarkdown(parseMarkdown(src));
    assert.equal(out, src);
    assert.deepEqual(openMarkdown(src).warnings, []);
  });
}

const RESPELLED = [
  // Emphasis that covers exactly the link is written inside it, as for a link around text.
  [`*[\`code\`](${U})*\n`, `[*\`code\`*](${U})\n`],
  [`**[a[^1]](${U})**${D}`, `[**a[^1]**](${U})${D}`],
  // A collapsed or shortcut reference is written in full, as for a link around text.
  [`[\`code\`][]\n\n[\`code\`]: ${U}\n`, `[\`code\`][\`code\`]\n\n[\`code\`]: ${U}\n`],
  [`[\`code\`]\n\n[\`code\`]: ${U}\n`, `[\`code\`][\`code\`]\n\n[\`code\`]: ${U}\n`],
  // The label of such a reference may hold an escaped bracket, a backslash or, in a table, a pipe.
  [`[\`a\\[0\\]\`]\n\n[\`a\\[0\\]\`]: ${U}\n`, `[\`a\\[0\\]\`][\`a\\[0\\]\`]\n\n[\`a\\[0\\]\`]: ${U}\n`],
  [`| [\`a\\|b\`] |\n| --- |\n\n[\`a\\|b\`]: ${U}\n`, `| [\`a\\|b\`][\`a\\|b\`] |\n| --- |\n\n[\`a\\|b\`]: ${U}\n`],
  [`[\`a\`](${U})[\`b\`](${U})\n`, `[\`ab\`](${U})\n`],
];
for (const [src, want] of RESPELLED) {
  test(`DM-08 respelled, same meaning: ${JSON.stringify(src)}`, () => {
    const out = serializeMarkdown(parseMarkdown(src));
    assert.equal(out, want);
    assert.deepEqual(meaning(out), meaning(src));
    assert.equal(serializeMarkdown(parseMarkdown(out)), out);
    assert.deepEqual(openMarkdown(src).warnings, []);
  });
}

test('the block hash is that of the same text without a link', () => {
  for (const [a, b] of [[`[a \`code\`](${U})\n`, 'a `code`\n'], [`[a[^1]](${U})${D}`, `a[^1]${D}`], [`a[^1][^1]${D}`, 'a11\n']]) {
    assert.equal(nodeHash(parseMarkdown(a).firstChild), nodeHash(parseMarkdown(b).firstChild));
  }
});

/** Type `text` one character at a time at `at`, as the editor's default input does. */
function type(src, at, text) {
  let state = EditorState.create({ doc: parseMarkdown(src) });
  state = state.apply(state.tr.setSelection(TextSelection.create(state.doc, at)));
  for (const c of text) state = state.apply(state.tr.insertText(c));
  state.doc.check();
  return serializeMarkdown(state.doc);
}
const E = '\n\n[^1]: One.\n\n[^2]: Two.\n';
for (const [name, src, at, text, want] of [
  ['at the end of a paragraph', `A[^1]${D}`, 3, 'X', `A[^1]X${D}`],
  ['before a space', `A[^1] b${D}`, 3, 'X', `A[^1]X b${D}`],
  ['between two references', `A[^1][^2]${E}`, 3, 'X', `A[^1]X[^2]${E}`],
  ['between two references with one label', `A[^1][^1]${D}`, 3, 'X', `A[^1]X[^1]${D}`],
  ['a copy of the label', `A[^1]${D}`, 3, '1', `A[^1]1${D}`],
  ['a copy of the label before a space', `A[^1] b${D}`, 3, '11', `A[^1]11 b${D}`],
  ['a copy of the label between two references with one label', `A[^1][^1]${D}`, 3, '1', `A[^1]1[^1]${D}`],
  ['between the second and third of three', `A[^1][^1][^1]${D}`, 4, '12', `A[^1][^1]12[^1]${D}`],
  ['between references of which one is emphasised', `A *b[^1]*[^1]${D}`, 5, '1', `A *b[^1]1*[^1]${D}`],
  ['after a reference at the end of a link', `[a[^1]](${U})${D}`, 3, '1', `[a[^1]](${U})1${D}`],
  ['inside a link', `[a[^1] b](${U})${D}`, 3, '1', `[a[^1]1 b](${U})${D}`],
  ['directly before a reference', `A[^1]${D}`, 2, '1', `A1[^1]${D}`],
  ['at the end of a code span (it joins the span)', 'A `b` c\n', 4, 'X', 'A `bX` c\n'],
]) {
  test(`DM-09 typing ${name}`, () => assert.equal(type(src, at, text), want));
}

test('a long run of linked code spans and references serializes in linear time', () => {
  const { link, code, em, footnote_reference: ref } = schema.marks;
  const kids = Array.from({ length: 4000 }, (_, i) => schema.text(`n${i}`, [link.create({ href: `/${i >> 1}` }), em.create(),
    i % 2 ? code.create() : ref.create({ label: `n${i}` })]));
  const doc = schema.node('doc', null, [schema.node('paragraph', null, [...kids, schema.text(' b', [em.create()])])]);
  doc.check();
  const t0 = performance.now();
  const out = serializeMarkdown(doc);
  assert.ok(out.startsWith('[*[^n0]`n1`*](/0)[*[^n2]`n3`*](/1)'));
  assert.ok(out.endsWith('*[[^n3998]`n3999`](/1999) b*\n'));
  assert.ok(performance.now() - t0 < 5000);
});
