// DM-02 residual (R261/R263): table-cell text with leading or trailing space/tab must survive
// save; GFM trims plain edge whitespace from cells, so the next save differed textually.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parseMarkdown, serializeMarkdown, schema } from '../src/index.js';

const json = (doc) => JSON.parse(JSON.stringify(doc.toJSON()));

function stable(doc) {
  const out1 = serializeMarkdown(doc);
  const doc2 = parseMarkdown(out1);
  assert.deepEqual(json(doc2), json(doc), 'reparse equals the model');
  assert.equal(serializeMarkdown(doc2), out1, 'serialize is a fixed point');
  return out1;
}

test('angle-bracket URL followed by an encoded space in a cell is a fixed point', () => {
  stable(parseMarkdown('| a |\n| - |\n| <https://example.com/a>&#32; |\n'));
});

test('schema-built cell text with edge spaces and tabs round-trips', () => {
  const cell = (s) => schema.node('table_cell', null, s ? [schema.text(s)] : []);
  const row = (...c) => schema.node('table_row', null, c.map(cell));
  for (const t of ['x ', ' x', '\tx\t', '  x  ', ' ', 'a | b ']) {
    const doc = schema.node('doc', null, [schema.node('table', null, [row('h'), row(t)])]);
    stable(doc);
  }
});

test('interior cell spaces stay plain', () => {
  const out = stable(parseMarkdown('| a |\n| - |\n| x  y |\n'));
  assert.match(out, /\| x {2}y \|/);
});
