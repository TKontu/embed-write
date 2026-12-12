// RE-06/RE-07: the judging code of the state-change check on planted inputs (no browser here;
// `npm run bench:state` is the browser run).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { deflateSync } from 'node:zlib';
import * as rule from '../bench/state-rule.js';

const WHITE = [255, 255, 255];
const RED = [204, 51, 51];
const kindsOf = (faults) => faults.map((f) => f.fault);

// --- screenshot decoding -------------------------------------------------------------------------
/** A PNG of `rows` ([r,g,b] pixels), each row with its own filter type; zero checksums (not read). */
function png(rows, filters, { type = 2, depth = 8, interlace = 0 } = {}) {
  const width = rows[0].length;
  const bpp = type === 6 ? 4 : 3;
  const flat = rows.map((r) => r.flatMap((p) => (type === 6 ? [...p, 255] : p)));
  const raw = flat.flatMap((row, y) => [filters[y], ...row.map((v, i) => {
    const a = i >= bpp ? row[i - bpp] : 0;
    const b = y ? flat[y - 1][i] : 0;
    const c = y && i >= bpp ? flat[y - 1][i - bpp] : 0;
    const p = a + b - c;
    const [pa, pb, pc] = [a, b, c].map((q) => Math.abs(p - q));
    const guess = [0, a, b, (a + b) >> 1, pa <= pb && pa <= pc ? a : pb <= pc ? b : c][filters[y]];
    return (v - guess) & 255;
  })]);
  const chunk = (name, data) => {
    const len = Buffer.alloc(4);
    len.writeUInt32BE(data.length);
    return Buffer.concat([len, Buffer.from(name, 'latin1'), data, Buffer.alloc(4)]);
  };
  const head = Buffer.alloc(13);
  head.writeUInt32BE(width, 0);
  head.writeUInt32BE(rows.length, 4);
  head.set([depth, type, 0, 0, interlace], 8);
  const packed = deflateSync(Buffer.from(raw));
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', head),
    chunk('IDAT', packed.subarray(0, 5)), chunk('IDAT', packed.subarray(5)), chunk('IEND', Buffer.alloc(0))]);
}

test('decodePng returns every pixel, for each row filter, with and without alpha', () => {
  const rows = Array.from({ length: 5 }, (_, y) => Array.from({ length: 4 }, (_, x) => [x * 60 + y, 255 - x * 31, (x * y * 47) % 256]));
  for (const type of [2, 6]) {
    const shot = rule.decodePng(png(rows, [0, 1, 2, 3, 4], { type }));
    assert.deepEqual([shot.width, shot.height], [4, 5]);
    rows.forEach((row, y) => row.forEach((p, x) => assert.deepEqual(shot.at(x, y), p, `${x},${y}`)));
    assert.throws(() => shot.at(4, 0), /outside/);
  }
});

test('decodePng refuses what it cannot read', () => {
  assert.throws(() => rule.decodePng(Buffer.from('not a png, not at all')), /not a PNG/);
  assert.throws(() => rule.decodePng(png([[WHITE]], [0], { depth: 16 })), /unsupported/);
  assert.throws(() => rule.decodePng(png([[WHITE]], [0], { interlace: 1 })), /unsupported/);
});

// --- colours and places --------------------------------------------------------------------------
test('the stated colours: the page\'s five kinds, 18 %, 8 % and 60 %', () => {
  const page = readFileSync(new URL('../bench/typing-page.html', import.meta.url), 'utf8');
  const inPage = Object.fromEntries([...page.matchAll(/data-signal-kind="(m\d)"\] \{ --signal-color: #(\w)(\w)(\w); \}/g)]
    .map(([, k, ...hex]) => [k, hex.map((h) => parseInt(h + h, 16))]));
  assert.equal(Object.keys(inPage).length, 5);
  assert.deepEqual(rule.KIND_COLOURS, inPage);
  assert.deepEqual(rule.MIX, { confirmed: { fill: 0.18 }, provisional: { fill: 0.08, edge: 0.6 } });
  assert.equal(rule.TOLERANCE, 2);
  assert.deepEqual(rule.mix(RED, 0.18, WHITE).map(Math.round), [246, 218, 218]);
  assert.deepEqual(rule.mix(RED, 0, WHITE), WHITE);
});

test('the fill is read clear of text and edge', () => {
  const box = [10, 10.5, 200, 78];
  const texts = [[10, 12, 199, 30], [10, 34, 198, 52], [10, 56, 60, 74]];
  const points = rule.fillPoints(box, texts);
  assert.equal(points.length, 9);
  for (const [x, y] of points) {
    assert.ok(x > 12 && x < 197 && y > 13 && y < 75, `${x},${y} is inside the box`);
    assert.ok(!texts.some(([l, t, r, b]) => x >= l - 1 && x <= r + 1 && y >= t - 1 && y <= b + 1), `${x},${y} is off the text`);
  }
  assert.throws(() => rule.fillPoints([0, 0, 50, 20], [[0, 0, 50, 20]]), /no point without text/);
});

test('the edge is the outermost pixel ring of the box, without pixels under text', () => {
  const edges = rule.edgePoints([10, 10.4, 30, 25.2], [[10, 14, 15, 20]]);
  assert.deepEqual(edges.top, Array.from({ length: 20 }, (_, i) => [10 + i, 10]));
  assert.deepEqual(edges.bottom, Array.from({ length: 20 }, (_, i) => [10 + i, 24]));
  assert.deepEqual(edges.right, Array.from({ length: 15 }, (_, i) => [29, 10 + i]));
  assert.ok(edges.left.length > 0 && edges.left.every(([x, y]) => x === 10 && (y < 13 || y > 20)));
});

// --- look (RE-06) --------------------------------------------------------------------------------
const fillOf = (state) => rule.mix(RED, rule.MIX[state].fill, WHITE).map(Math.round);
const DASH = rule.mix?.(RED, 0.6, WHITE)?.map(Math.round);
const ring = (pixel) => Object.fromEntries(['top', 'bottom', 'left', 'right'].map((s) => [s, Array.from({ length: 30 }, (_, i) => pixel(i))]));
const look = (state, over = {}) => ({ kind: 'm0', state, colour: RED, background: WHITE, fill: Array(9).fill(fillOf(state)),
  edges: state === 'provisional' ? ring((i) => (i % 5 < 3 ? DASH : fillOf(state))) : ring(() => fillOf(state)), ...over });

test('look: the stated confirmed and provisional looks pass, and the readings are kept', () => {
  const c = rule.judgeLook(look('confirmed'));
  assert.deepEqual(c.faults, []);
  assert.deepEqual([c.fill_read, c.fill_expected, c.edge_read, c.edge_expected], [[246, 218, 218], [246, 218, 218], null, null]);
  const p = rule.judgeLook(look('provisional'));
  assert.deepEqual(p.faults, []);
  assert.deepEqual(p.fill_read, [251, 239, 239]);
  assert.deepEqual(p.edge_read, DASH);
  assert.ok(p.edge_expected.every(Number.isInteger));
  assert.deepEqual(p.edge_pixels.top, { dash: 18, gap: 12 });
  assert.deepEqual(rule.judgePair(look('confirmed'), look('provisional')), []);
});

test('look: the fill may be off by 2 of 255 and not by 3, in any channel and at any of the points', () => {
  const off = (d) => { const f = Array(9).fill(fillOf('confirmed')); f[7] = [f[7][0], f[7][1] + d, f[7][2]]; return f; };
  const edges = ring(() => fillOf('confirmed'));
  assert.deepEqual(rule.judgeLook(look('confirmed', { fill: off(2), edges })).faults, []);
  assert.deepEqual(kindsOf(rule.judgeLook(look('confirmed', { fill: off(3), edges })).faults), ['fill']);
});

test('look: a provisional edge without dash, without gap, or plain on one side fails; a confirmed edge with one dash fails', () => {
  const fill = fillOf('provisional');
  for (const edges of [ring(() => fill), ring(() => DASH), { ...look('provisional').edges, bottom: Array(30).fill(fill) }]) {
    assert.ok(kindsOf(rule.judgeLook(look('provisional', { edges })).faults).includes('edge'));
  }
  const edges = ring((i) => (i === 4 ? DASH : fillOf('confirmed')));
  assert.ok(kindsOf(rule.judgeLook(look('confirmed', { edges })).faults).includes('edge'));
});

test('look: a side with under 10 clear pixels must show a dash, but need not show a gap too', () => {
  // A dash and its gap take about 5 pixels; text covers most of the left edge of a short block.
  const left = (pixels) => kindsOf(rule.judgeLook(look('provisional', { edges: { ...look('provisional').edges, left: pixels } })).faults);
  assert.deepEqual(left(Array(9).fill(DASH)), []);
  assert.deepEqual(left(Array(10).fill(DASH)), ['edge']);
  assert.deepEqual(left(Array(9).fill(fillOf('provisional'))), ['edge']);
});

test('look: an edge that was not read fails', () => {
  for (const state of ['confirmed', 'provisional']) {
    assert.ok(kindsOf(rule.judgeLook(look(state, { edges: { ...look(state).edges, top: [] } })).faults).includes('edge'));
  }
});

test('look: a section-level signal or a kind without colour shows neither fill nor edge', () => {
  for (const state of ['confirmed', 'provisional']) {
    const bare = { colour: null, fill: Array(9).fill(WHITE), edges: ring(() => WHITE) };
    assert.deepEqual(rule.judgeLook(look(state, bare)).faults, []);
    assert.deepEqual(kindsOf(rule.judgeLook(look(state, { ...bare, fill: look(state).fill })).faults), ['fill']);
    assert.deepEqual(kindsOf(rule.judgeLook(look(state, { ...bare, edges: ring((i) => (i % 5 < 3 ? DASH : WHITE)) })).faults), Array(4).fill('edge')); // one per side
  }
});

test('look: equal looks fail, whichever of the two both have', () => {
  for (const state of ['confirmed', 'provisional']) {
    const { fill, edges } = look(state);
    const c = look('confirmed', { fill, edges });
    const p = look('provisional', { fill, edges });
    assert.deepEqual(kindsOf(rule.judgePair(c, p)), ['same look']);
    assert.ok([...rule.judgeLook(c).faults, ...rule.judgeLook(p).faults].length > 0);
  }
});

// --- change (RE-07) ------------------------------------------------------------------------------
const CLASS = { provisional: 'signal signal-provisional signal-strong', confirmed: 'signal signal-confirmed signal-strong' };
/** Two signalled blocks going provisional to confirmed, as ProseMirror writes it: the class loses one token, then gains one. */
const change = () => {
  const sample = (at, state) => ({ at, blocks: [0, 1].map((block) => ({ block, className: CLASS[state], layer: state })) });
  return {
    before: { blocks: [[0, 0, 100, 40], [0, 55.5, 100, 95.5]], lines: [[0, 2, 90, 20], [0, 57.5, 80, 75.5]] },
    after: { blocks: [[0, 0, 100, 40], [0, 55.5, 100, 95.5]], lines: [[0, 2, 90, 20], [0, 57.5, 80, 75.5]] },
    nodesBefore: [1, 2, 3, 4], nodesAfter: [1, 2, 3, 4], shifts: [],
    wantBefore: ['provisional', 'provisional'], wantAfter: ['confirmed', 'confirmed'],
    samples: [sample('before', 'provisional'), sample('after the call', 'confirmed'), sample('frame 1', 'confirmed'), sample('frame 2', 'confirmed')],
    written: [0, 1].map((block) => ({ block, classes: [CLASS.provisional, 'signal signal-strong', 'signal signal-strong signal-confirmed'] })),
  };
};

test('change: nothing moved, rebuilt or without state passes, with its figures', () => {
  const r = rule.judgeChange(change());
  assert.deepEqual(r.faults, []);
  assert.equal(r.largest_box_difference_px, 0);
  assert.deepEqual(r.layout_shift_entries, []);
  assert.equal(r.same_nodes, true);
  assert.deepEqual([r.blocks, r.text_lines, r.nodes], [2, 2, 4]);
});

test('change: a moved block, a moved line or a line more fails', () => {
  const block = change();
  block.after.blocks[1] = [0, 55.5, 100, 95.6];
  assert.deepEqual(kindsOf(rule.judgeChange(block).faults), ['moved']);
  assert.ok(Math.abs(rule.judgeChange(block).largest_box_difference_px - 0.1) < 1e-9);
  const line = change();
  line.after.lines[0] = [1, 2, 91, 20];
  assert.deepEqual(kindsOf(rule.judgeChange(line).faults), ['moved']);
  assert.equal(rule.judgeChange(line).largest_box_difference_px, 1);
  const more = change();
  more.after.lines.push([0, 80, 10, 95]);
  assert.deepEqual(kindsOf(rule.judgeChange(more).faults), ['moved']);
});

test('change: a rebuilt, added or reordered node fails', () => {
  for (const nodes of [[1, 2, 5, 4], [1, 2, 3, 4, 5], [2, 1, 3, 4], [1, 2, 3]]) {
    const r = rule.judgeChange({ ...change(), nodesAfter: nodes });
    assert.deepEqual(kindsOf(r.faults), ['rebuilt']);
    assert.equal(r.same_nodes, false);
  }
});

test('change: a layout-shift entry fails', () => {
  const r = rule.judgeChange({ ...change(), shifts: [0.0004] });
  assert.deepEqual(kindsOf(r.faults), ['layout-shift']);
  assert.deepEqual(r.layout_shift_entries, [0.0004]);
});

test('change: a block without .signal, without state or with both states fails at any sampled moment', () => {
  const broken = [
    { className: 'signal-confirmed signal-strong', layer: 'confirmed' },
    { className: 'signal signal-strong', layer: null },
    { className: `${CLASS.confirmed} signal-provisional`, layer: 'confirmed' },
    { className: CLASS.confirmed, layer: 'provisional' }, // the attribute says one, the class the other
    { className: '', layer: null },
  ];
  for (const b of broken) for (const at of [1, 2, 3]) {
    const s = change();
    Object.assign(s.samples[at].blocks[1], b);
    assert.deepEqual(kindsOf(rule.judgeChange(s).faults), ['state'], `${JSON.stringify(b)} at ${at}`);
  }
  const gone = change();
  gone.samples[2].blocks.pop();
  assert.deepEqual(kindsOf(rule.judgeChange(gone).faults), ['state']);
});

test('change: a class written in between without .signal or with both states fails', () => {
  for (const between of ['signal-strong', `${CLASS.provisional} signal-confirmed`]) {
    const s = change();
    s.written[0].classes.splice(1, 0, between);
    assert.deepEqual(kindsOf(rule.judgeChange(s).faults), ['state']);
  }
});

test('change: a change that did not take place fails', () => {
  const s = change();
  for (const at of s.samples) for (const b of at.blocks) Object.assign(b, { className: CLASS.provisional, layer: 'provisional' });
  s.written = [];
  assert.deepEqual(kindsOf(rule.judgeChange(s).faults), ['no effect']);
  assert.deepEqual(kindsOf(rule.judgeChange({ ...change(), wantBefore: [], wantAfter: [], samples: change().samples.map((x) => ({ ...x, blocks: [] })), written: [] }).faults), ['no effect']);
  assert.ok(kindsOf(rule.judgeChange({ ...change(), samples: [] }).faults).includes('state'));
});

// --- the whole reading ---------------------------------------------------------------------------
const level = (over = {}) => ({ look_faults: 0, change_faults: 0, border_control: [true, true, true], look_control: [true, true, true, true, true], shift_observer_alive: true, ...over });

test('reading: both parts must pass at both levels; a control not caught means the check says nothing', () => {
  assert.equal(rule.reading([level(), level()]), 'both parts pass');
  assert.equal(rule.reading([level(), level({ look_faults: 1 })]), 'fails: look');
  assert.equal(rule.reading([level({ change_faults: 2 }), level({ look_faults: 1 })]), 'fails: look, change');
  for (const over of [{ border_control: [true, false, true] }, { look_control: [true, true, false, true, true] }, { border_control: [] },
    { look_control: [] }, { shift_observer_alive: false }]) {
    assert.equal(rule.reading([level({ look_faults: 1 }), level(over)]), 'the check says nothing: a control was not caught');
  }
  assert.throws(() => rule.reading([level()]), /both levels/);
});
