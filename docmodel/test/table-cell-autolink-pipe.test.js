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

// DM-02 residual (R264/A1): an image whose destination and/or title holds `|` inside a cell.
/** Cells in the body row (line 3), ignoring escaped pipes. @param {string} md */
const cellCount = (md) => md.split('\n')[2].replace(/\\\|/g, '').split('|').length - 2;
const twice = (s) => serializeMarkdown(parseMarkdown(s));

test('image with | in destination and/or title inside a cell is a fixed point', () => {
  for (const [src, title] of [['http://e.com/a|b.png', null], ['a.png', 't|u'], ['x|y.png', 'p|q|r']]) {
    const img = schema.nodes.image.create({ src, alt: 'i', title });
    const row = (n) => schema.node('table_row', null, [
      schema.node('table_cell', null, n), schema.node('table_cell', null, [schema.text('z')]),
    ]);
    const doc = schema.node('doc', null, [schema.node('table', null, [row([schema.text('h')]), row([img])])]);
    const out = stable(doc);
    assert.ok(out.includes(src.replace(/\|/g, '\\|')), `destination escaped: ${out}`);
    if (title) assert.ok(out.includes(title.replace(/\|/g, '\\|')), `title escaped: ${out}`);
    assert.equal(cellCount(out), 2, 'table shape unchanged');
    assert.equal(twice(twice(out)), twice(out));
  }
});

test('parsed image with \\| in a cell destination and title is a fixed point', () => {
  const md = '| a | b |\n| - | - |\n| ![i](http://e.com/a\\|b.png "t\\|u") | z |\n';
  const s1 = twice(md);
  assert.ok(s1.includes('a\\|b.png') && s1.includes('t\\|u'), s1);
  assert.equal(cellCount(s1), 2);
  assert.equal(twice(s1), s1);
  stable(parseMarkdown(s1));
});
