// DM-02 residual (R263/A1): heading text with leading or trailing space/tab must survive save;
// CommonMark strips edge whitespace from ATX and setext heading content.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parseMarkdown, serializeMarkdown, schema } from '../src/index.js';

const json = (doc) => JSON.parse(JSON.stringify(doc.toJSON()));

function stable(doc) {
  const out1 = serializeMarkdown(doc);
  const doc2 = parseMarkdown(out1);
  assert.deepEqual(json(doc2), json(doc), `reparse equals the model: ${JSON.stringify(out1)}`);
  assert.equal(serializeMarkdown(doc2), out1, 'serialize is a fixed point');
  return out1;
}

const CASES = ['x ', ' x', '\tx\t', '  x  ', ' x\t', 'x #', 'a # ', ' ', '\t'];
const heading = (attrs, s) =>
  schema.node('doc', null, [schema.node('heading', attrs, s ? [schema.text(s)] : [])]);

for (const t of CASES) {
  test(`ATX heading with edge whitespace ${JSON.stringify(t)} round-trips`, () => {
    stable(heading({ level: 2 }, t));
  });
  test(`setext heading with edge whitespace ${JSON.stringify(t)} round-trips`, () => {
    stable(heading({ level: 1, setext: true }, t));
  });
}

test('200 kB single heading with edge whitespace serializes quickly', () => {
  const t = ' ' + 'ab #'.repeat(50000) + '\t';
  const doc = heading({ level: 1 }, t);
  const s = performance.now();
  const out = serializeMarkdown(doc);
  const ms = performance.now() - s;
  console.log(`# 200kB heading serialize: ${ms.toFixed(1)} ms`);
  assert.ok(out.startsWith('# &#32;ab #') && out.endsWith('&#9;\n'));
  assert.ok(ms < 1000, `took ${Math.round(ms)} ms`);
});

test('interior heading spaces stay plain', () => {
  assert.equal(stable(parseMarkdown('# x  y\n')), '# x  y\n');
});
