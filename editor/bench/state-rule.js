// @ts-check
// RE-06/RE-07: the judging code of the provisional/confirmed check (state-browser.js), free of the browser:
// screenshot decoding, where fill and edge are read, and the frozen lines of docs/todo-05-visualization.md.
// Boxes are [left, top, right, bottom] in CSS pixels, which are screenshot pixels at scale 1.
import { inflateSync } from 'node:zlib';

/** @typedef {number[]} Rgb @typedef {number[]} Box @typedef {'provisional' | 'confirmed'} State */
/** The five kind colours of bench/typing-page.html. @type {Record<string, Rgb>} */
export const KIND_COLOURS = { m0: [0xcc, 0x33, 0x33], m1: [0x33, 0xaa, 0x33], m2: [0x33, 0x33, 0xcc], m3: [0xaa, 0x88, 0x33], m4: [0x88, 0x33, 0x88] };
export const MIX = { confirmed: { fill: 0.18 }, provisional: { fill: 0.08, edge: 0.6 } };
/** Largest difference per channel, of 255. */
export const TOLERANCE = 2;
/** A side with fewer clear pixels than this (two dashes and gaps of a 1px outline) need not show a gap as well as a dash. */
const GAP_FROM = 10;

/** `alpha` of a colour over an opaque one. @param {Rgb} top @param {number} alpha @param {Rgb} under @returns {Rgb} */
export const mix = (top, alpha, under) => top.map((v, i) => v * alpha + under[i] * (1 - alpha));
const rounded = (/** @type {Rgb} */ c) => c.map(Math.round);
const distance = (/** @type {Rgb} */ a, /** @type {Rgb} */ b) => Math.max(...a.map((v, i) => Math.abs(v - b[i])));

/**
 * An 8-bit RGB or RGBA PNG without interlace, as Chromium's screenshots are; alpha is dropped.
 * @param {Buffer} file @returns {{ width: number, height: number, at: (x: number, y: number) => Rgb }}
 */
export function decodePng(file) {
  if (file.toString('latin1', 1, 4) !== 'PNG') throw new Error('not a PNG');
  let width = 0;
  let height = 0;
  let bpp = 0;
  const packed = [];
  for (let o = 8; o < file.length;) {
    const size = file.readUInt32BE(o);
    const name = file.toString('latin1', o + 4, o + 8);
    const data = file.subarray(o + 8, o + 8 + size);
    if (name === 'IHDR') {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      const [depth, type, , , interlace] = data.subarray(8);
      bpp = type === 2 ? 3 : type === 6 ? 4 : 0;
      if (depth !== 8 || !bpp || interlace) throw new Error(`unsupported PNG: depth ${depth}, type ${type}, interlace ${interlace}`);
    } else if (name === 'IDAT') packed.push(data);
    o += 12 + size;
  }
  const raw = inflateSync(Buffer.concat(packed));
  const stride = width * bpp;
  const px = Buffer.alloc(stride * height);
  for (let y = 0; y < height; y += 1) {
    const filter = raw[y * (stride + 1)];
    for (let i = 0; i < stride; i += 1) {
      const at = y * stride + i;
      const a = i >= bpp ? px[at - bpp] : 0;
      const b = y ? px[at - stride] : 0;
      const c = y && i >= bpp ? px[at - stride - bpp] : 0;
      let guess = [0, a, b, (a + b) >> 1][filter];
      if (filter === 4) {
        const [pa, pb, pc] = [Math.abs(b - c), Math.abs(a - c), Math.abs(a + b - 2 * c)];
        guess = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
      }
      px[at] = raw[y * (stride + 1) + 1 + i] + guess; // a Buffer keeps the low byte
    }
  }
  return { width, height, at(x, y) {
    if (!(x >= 0 && x < width && y >= 0 && y < height)) throw new Error(`pixel ${x},${y} is outside the screenshot`);
    return [...px.subarray(y * stride + x * bpp, y * stride + x * bpp + 3)];
  } };
}

/** Whether pixel x,y lies within one pixel of a text box. @param {Box[]} texts */
const onText = (texts, /** @type {number} */ x, /** @type {number} */ y) => texts.some(([l, t, r, b]) => x >= l - 1 && x <= r + 1 && y >= t - 1 && y <= b + 1);

/** A 3x3 patch inside the box, clear of its edge and of every line of text. @param {Box} box @param {Box[]} texts @returns {number[][]} */
export function fillPoints(box, texts) {
  const [left, top, right, bottom] = box.map(Math.round);
  for (let x = right - 8; x >= left + 5; x -= 3) {
    for (let y = top + 5; y <= bottom - 6; y += 1) {
      const patch = [-1, 0, 1].flatMap((dy) => [-1, 0, 1].map((dx) => [x + dx, y + dy]));
      if (!patch.some(([px, py]) => onText(texts, px, py))) return patch;
    }
  }
  throw new Error('no point without text in the block');
}

/** The outermost ring of pixels of the box, side by side, without the pixels under text. @param {Box} box @param {Box[]} texts */
export function edgePoints(box, texts) {
  const [left, top, right, bottom] = box.map(Math.round);
  const across = Array.from({ length: right - left }, (_, i) => left + i);
  const down = Array.from({ length: bottom - top }, (_, i) => top + i);
  const clear = (/** @type {number[][]} */ points) => points.filter(([x, y]) => !onText(texts, x, y));
  return { top: clear(across.map((x) => [x, top])), bottom: clear(across.map((x) => [x, bottom - 1])),
    left: clear(down.map((y) => [left, y])), right: clear(down.map((y) => [right - 1, y])) };
}

/**
 * One block of a screenshot. `colour` is null where neither fill nor edge may show (section level, a kind
 * without colour). An edge pixel is dash when it is not the expected fill.
 * @typedef {{ kind: string, state: State, colour: Rgb | null, background: Rgb, fill: Rgb[], edges: Record<string, Rgb[]> }} Look
 * @param {Look} s
 */
export function judgeLook({ kind, state, colour, background, fill, edges }) {
  /** @type {Array<Record<string, any>>} */
  const faults = [];
  const want = colour ? mix(colour, MIX[state].fill, background) : background;
  const worst = fill.reduce((a, b) => (distance(b, want) > distance(a, want) ? b : a));
  if (distance(worst, want) > TOLERANCE) faults.push({ fault: 'fill', read: worst, expected: rounded(want) });
  const dashed = colour !== null && state === 'provisional';
  /** @type {Record<string, { dash: number, gap: number }>} */
  const counts = {};
  /** @type {Rgb | null} */
  let edge = null;
  for (const [side, pixels] of Object.entries(edges)) {
    const dash = pixels.filter((p) => distance(p, want) > TOLERANCE);
    counts[side] = { dash: dash.length, gap: pixels.length - dash.length };
    for (const p of dash) if (!edge || distance(p, want) > distance(edge, want)) edge = p;
    const ok = pixels.length > 0 && (dashed ? dash.length > 0 && (dash.length < pixels.length || pixels.length < GAP_FROM) : dash.length === 0);
    if (!ok) faults.push({ fault: 'edge', side, ...counts[side], expected: dashed ? 'dash and gap' : 'fill only' });
  }
  return { kind, state, fill_read: worst, fill_expected: rounded(want), edge_read: edge,
    edge_expected: dashed ? rounded(mix(/** @type {Rgb} */ (colour), MIX.provisional.edge, want)) : null, edge_pixels: counts, faults };
}

/** The two states of one kind must differ in fill or edge. @param {Look} confirmed @param {Look} provisional */
export function judgePair(confirmed, provisional) {
  const own = (/** @type {Look} */ s) => Object.values(s.edges).flat().some((p) => distance(p, s.fill[0]) > TOLERANCE);
  const same = distance(confirmed.fill[0], provisional.fill[0]) <= TOLERANCE && own(confirmed) === own(provisional);
  return same ? [{ fault: 'same look', kind: confirmed.kind }] : [];
}

/** The one state a block shows, or null: `.signal`, exactly one state class, and the attribute agreeing. @param {{ className: string, layer: string | null }} b */
function stateOf({ className, layer }) {
  const classes = className.split(/\s+/);
  const states = ['provisional', 'confirmed'].filter((s) => classes.includes(`signal-${s}`));
  return classes.includes('signal') && states.length === 1 && states[0] === layer ? layer : null;
}

/**
 * One change of state. `samples` are what the signalled blocks show just before the change, when the call has
 * returned, and in the two frames after it; `written` is every class value a block had on the way, from the
 * mutation records. ProseMirror drops one class and then adds the other within the call, so a written value
 * may lack a state for that moment (it is never painted); it may not lack `.signal` or hold both.
 * @param {{ before: { blocks: Box[], lines: Box[] }, after: { blocks: Box[], lines: Box[] }, nodesBefore: number[], nodesAfter: number[],
 *   shifts: number[], wantBefore: string[], wantAfter: string[], samples: Array<{ at: string, blocks: Array<{ block: number, className: string, layer: string | null }> }>,
 *   written: Array<{ block: number, classes: string[] }> }} s
 */
export function judgeChange(s) {
  /** @type {Array<Record<string, any>>} */
  const faults = [];
  let largest = 0;
  for (const what of /** @type {const} */ (['blocks', 'lines'])) {
    const [a, b] = [s.before[what], s.after[what]];
    const moved = a.flatMap((box, i) => {
      const d = b[i] ? distance(box, b[i]) : 0;
      largest = Math.max(largest, d);
      return d > 0 ? [i] : [];
    });
    if (moved.length || a.length !== b.length) faults.push({ fault: 'moved', what, moved: moved.length, first: moved[0] ?? null, before: a.length, after: b.length });
  }
  const same = s.nodesBefore.length === s.nodesAfter.length && s.nodesBefore.every((n, i) => n === s.nodesAfter[i]);
  if (!same) faults.push({ fault: 'rebuilt', before: s.nodesBefore.length, after: s.nodesAfter.length });
  if (s.shifts.length) faults.push({ fault: 'layout-shift', entries: s.shifts });

  const bad = s.samples.flatMap(({ at, blocks }) => [
    ...(blocks.length === s.wantBefore.length ? [] : [{ at, blocks: blocks.length }]),
    ...blocks.filter((b) => stateOf(b) === null).map((b) => ({ at, ...b }))]);
  for (const { block, classes } of s.written) {
    for (const className of classes) {
      const c = className.split(/\s+/);
      if (!c.includes('signal') || (c.includes('signal-provisional') && c.includes('signal-confirmed'))) bad.push({ at: 'written', block, className, layer: null });
    }
  }
  if (bad.length || !s.samples.length) faults.push({ fault: 'state', count: bad.length, first: bad[0] ?? null });
  else {
    const shown = (/** @type {number} */ i) => s.samples[i].blocks.map(stateOf);
    const differs = (/** @type {Array<string | null>} */ a, /** @type {string[]} */ b) => a.some((v, i) => v !== b[i]);
    if (!differs(s.wantBefore, s.wantAfter) || differs(shown(0), s.wantBefore)
      || s.samples.slice(1).some((_, i) => differs(shown(i + 1), s.wantAfter))) faults.push({ fault: 'no effect' });
  }
  return { blocks: s.before.blocks.length, text_lines: s.before.lines.length, nodes: s.nodesBefore.length,
    largest_box_difference_px: largest, layout_shift_entries: s.shifts, same_nodes: same, faults };
}

/**
 * The check's reading over both levels; the controls come first.
 * @param {Array<{ look_faults: number, change_faults: number, border_control: boolean[], look_control: boolean[], shift_observer_alive: boolean }>} levels
 */
export function reading(levels) {
  if (levels.length !== 2) throw new Error('the reading needs both levels');
  const caught = (/** @type {boolean[]} */ c) => c.length > 0 && c.every(Boolean);
  if (!levels.every((l) => caught(l.border_control) && caught(l.look_control) && l.shift_observer_alive)) return 'the check says nothing: a control was not caught';
  const failed = [levels.some((l) => l.look_faults > 0) && 'look', levels.some((l) => l.change_faults > 0) && 'change'].filter(Boolean);
  return failed.length ? `fails: ${failed.join(', ')}` : 'both parts pass';
}
