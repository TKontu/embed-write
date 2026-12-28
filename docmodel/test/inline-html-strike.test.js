// @ts-check
// D-211 M1a: allowlisted passthrough inline HTML (<br>, <sup>, <sub>) and GFM strikethrough (~~x~~).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  parseMarkdown,
  serializeMarkdown,
  openMarkdown,
  nodeHash,
  normalizeText,
  UnsupportedNodeError,
} from '../src/index.js';

const json = (doc) => JSON.parse(JSON.stringify(doc.toJSON()));

/** Assert editable open, exact round-trip, and parse->serialize->parse fixed point. */
function assertEditableRoundTrip(src, { exact = true } = {}) {
  const res = openMarkdown(src);
  assert.equal(res.readOnly, false, `expected editable for: ${JSON.stringify(src)} (warnings: ${res.warnings.join('; ')})`);
  assert.deepEqual(res.warnings, []);
  assert.ok(res.doc);
  const out1 = serializeMarkdown(res.doc);
  if (exact) assert.equal(out1, src, 'exact source round-trip');
  const doc2 = parseMarkdown(out1);
  assert.deepEqual(json(doc2), json(res.doc), 'parse -> serialize -> parse doc JSON equal');
  assert.equal(serializeMarkdown(doc2), out1, 'serialize is a fixed point');
  return res.doc;
}

test('allowlisted inline HTML tags parse editable and round-trip verbatim', () => {
  const cases = [
    'Line one<br>Line two.\n',
    'Line one<br/>Line two.\n',
    'Line one<br />Line two.\n',
    'Line one<br   />Line two.\n',
    'Line one<BR>Line two<BR />Line three.\n',
    'Water is H<sub>2</sub>O and energy is E = mc<sup>2</sup>.\n',
    'Case-insensitive <SUP>1</SUP> and <SUB>i</SUB> tags.\n',
    'Nested **x<sup>2</sup>** and *a<sub>i</sub>* and [ref<sup>1</sup>](https://example.com).\n',
    '# Heading with x<sup>2</sup> and H<sub>2</sub>O\n',
    '> Quoted line<br />continued with a<sub>0</sub>.\n',
    '- Item with<br>break and <sup>1</sup>\n',
    '| Formula | Notes |\n| --- | --- |\n| H<sub>2</sub>O | line 1<br />line 2<sup>a</sup> |\n',
  ];
  for (const src of cases) assertEditableRoundTrip(src);
});

test('non-allowlisted inline HTML fails closed with UnsupportedNodeError("html")', () => {
  const forbidden = [
    'Text with <span>inline</span> html.\n',
    'Bad <script>alert(1)</script> tag.\n',
    'Attributed <sup class="x">1</sup> tag.\n',
    'Attributed <sub id="a">i</sub> tag.\n',
    'Attributed <br class="tight"> break.\n',
    'Link <a href="https://example.com">x</a> tag.\n',
    'Inline <div>block</div> in text.\n',
    'Inline <!-- secret --> comment.\n',
    'Emphasis <em>italic</em> html.\n',
  ];
  for (const src of forbidden) {
    assert.throws(
      () => parseMarkdown(src),
      (e) => e instanceof UnsupportedNodeError && e.nodeType === 'html',
      `expected UnsupportedNodeError("html") for: ${JSON.stringify(src)}`,
    );
    const res = openMarkdown(src);
    assert.equal(res.readOnly, true, `expected readOnly for: ${JSON.stringify(src)}`);
    assert.equal(res.doc, null);
    assert.equal(res.warnings.length, 1);
    assert.match(res.warnings[0], /"html"/);
  }
});

test('GFM strikethrough parses editable and round-trips across contexts and mark combinations', () => {
  const cases = [
    'Some ~~struck~~ text.\n',
    'Single ~tilde~ strike.\n',
    'Combined ~~**bold**~~ and ~~*italic*~~ and ~~`code`~~.\n',
    'Linked [~~struck link~~](https://example.com) and ~~[link inside](https://example.com)~~.\n',
    '# Heading ~~old~~ new\n',
    '> Quoted ~~removed~~ kept.\n',
    '- ~~done~~ item\n- kept item\n',
    '| Col A | Col B |\n| --- | --- |\n| ~~old~~ | ~~**both**~~ |\n',
    'Strike with footnote ~~claim[^1]~~.\n\n[^1]: Note text.\n',
    'Strike with html ~~H<sub>2</sub>O<br/>old~~.\n',
  ];
  for (const src of cases) {
    // Combinations like ~~[link](url)~~ may normalize nesting order on first pass; fixed point always holds.
    assertEditableRoundTrip(src, { exact: !src.includes('~~[link inside]') });
  }
});

test('hash normalization: strike ignored, <br> acts as space, <sup>/<sub> contribute nothing', () => {
  assert.equal(
    nodeHash(parseMarkdown('~~alpha~~ beta\n').firstChild),
    nodeHash(parseMarkdown('alpha beta\n').firstChild),
  );
  assert.equal(normalizeText(parseMarkdown('foo<br>bar\n').firstChild), 'foo bar');
  assert.equal(normalizeText(parseMarkdown('foo<br />bar\n').firstChild), 'foo bar');
  assert.equal(normalizeText(parseMarkdown('H<sub>2</sub>O\n').firstChild), 'H2O');
  assert.equal(normalizeText(parseMarkdown('E = mc<sup>2</sup>\n').firstChild), 'E = mc2');
});

test('realistic MinerU/arXiv-style manuscript opens editable and editing 1 paragraph diffs only that paragraph', () => {
  const src = [
    '# 1 Introduction',
    '',
    'We evaluate model accuracy on H<sub>2</sub>O spectra<sup>1</sup> using ~~baseline v1~~ revised v2[^n1].',
    '',
    'The second paragraph stays untouched<br />across a manual break with x<sup>2</sup> + y<sub>i</sub>.',
    '',
    '| Metric | Value | Notes |',
    '| --- | --: | --- |',
    '| F<sub>1</sub> | 0.94<sup>a</sup> | ~~old 0.88~~<br>updated |',
    '',
    '[^n1]: MinerU parsed footnote with CO<sub>2</sub> reference.',
    '',
  ].join('\n');

  const doc = assertEditableRoundTrip(src);

  // Edit only paragraph index 1 (the first body paragraph) by replacing "revised v2" -> "revised v3".
  const pPos = 1 + doc.child(0).nodeSize; // start of second block (paragraph 1)
  const pNode = doc.child(1);
  assert.equal(pNode.type.name, 'paragraph');
  const fullText = pNode.textContent;
  assert.ok(fullText.includes('revised v2'));

  // Replace the text inside paragraph 1 using a ProseMirror transaction-like node copy.
  const editedChildren = [];
  pNode.forEach((child) => {
    if (child.isText && child.text?.includes('revised v2')) {
      editedChildren.push(child.type.schema.text(child.text.replace('revised v2', 'revised v3'), child.marks));
    } else {
      editedChildren.push(child);
    }
  });
  const editedBlocks = [];
  doc.forEach((b, _off, idx) => editedBlocks.push(idx === 1 ? b.copy(b.content.constructor.from(editedChildren)) : b));
  const editedDoc = doc.copy(doc.content.constructor.from(editedBlocks));
  assert.ok(pPos > 0);

  const beforeLines = src.split('\n');
  const afterLines = serializeMarkdown(editedDoc).split('\n');
  assert.equal(afterLines.length, beforeLines.length);
  const changedIndices = beforeLines
    .map((line, idx) => (line !== afterLines[idx] ? idx : -1))
    .filter((idx) => idx >= 0);
  assert.deepEqual(changedIndices, [2], 'only the edited paragraph line should differ');
  assert.equal(
    afterLines[2],
    'We evaluate model accuracy on H<sub>2</sub>O spectra<sup>1</sup> using ~~baseline v1~~ revised v3[^n1].',
  );
});
