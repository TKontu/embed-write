// DM-02 residual (R263/A1 lane report): an autolink literal before `\|` in a table cell was not a
// fixed point. The strict link form wrote `|` bare in the destination, which split the cell.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parseMarkdown, serializeMarkdown, schema } from '../src/index.js';

const json = (doc) => JSON.parse(JSON.stringify(doc.toJSON()));
const cell = (c) => `| a |\n| - |\n| ${c} |\n`;

function stable(doc) {
  const out1 = serializeMarkdown(doc);
  const doc2 = parseMarkdown(out1);
  assert.deepEqual(json(doc2), json(doc), 'reparse equals the model');
  assert.equal(serializeMarkdown(doc2), out1, 'serialize is a fixed point');
  return out1;
}

test('autolink literal before \\| then punctuation in a cell is a fixed point', () => {
  for (const c of ['www.e.com\\|*', 'www.e.com\\|_', 'https://example.com\\|*', 'x http://e.com/a\\|_ y',
    'www.e.com)\\|*', 'https://example.com\\|x', 'www.example.com\\|']) {
    stable(parseMarkdown(cell(c)));
  }
});

test('schema-built link with | in href and title inside a cell round-trips', () => {
  const link = schema.marks.link.create({ href: 'http://e.com/a|b', title: 't|u' });
  const row = (n) => schema.node('table_row', null, [schema.node('table_cell', null, n)]);
  const doc = schema.node('doc', null, [schema.node('table', null, [
    row([schema.text('h')]), row([schema.text('x|y', [link])]),
  ])]);
  stable(doc);
});
