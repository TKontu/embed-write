// DE-17: WCAG 2 contrast ratios computed from the palette module (editor/src/palette.js), the one source
// of the placement page's colours, in both themes. Alpha fills are composited over the theme's background
// first. Each failure names the pair, the theme and the ratio. No text, colours only.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { PALETTE, ZONES, DIMS, paletteCss } from '../src/palette.js';

/** @param {string} hex '#rrggbb' or '#rrggbbaa' */
export function parse(hex) {
  const m = /^#([0-9a-f]{6})([0-9a-f]{2})?$/i.exec(hex);
  if (!m) throw new Error(`not a hex colour: ${hex}`);
  const n = parseInt(m[1], 16);
  return { r: (n >> 16) & 255, g: (n >> 8) & 255, b: n & 255, a: m[2] ? parseInt(m[2], 16) / 255 : 1 };
}
/** Composite `top` (alpha a, or its own) over opaque `under`. */
export function over(top, under, a = top.a) {
  return { r: top.r * a + under.r * (1 - a), g: top.g * a + under.g * (1 - a), b: top.b * a + under.b * (1 - a), a: 1 };
}
function lum(c) {
  const f = (v) => { const s = v / 255; return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4; };
  return 0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b);
}
export function ratio(a, b) {
  const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p);
  return (x + 0.05) / (y + 0.05);
}

/**
 * Every pair the page draws, per class, for one theme palette. Also used by the record's table.
 * @param {any} p
 * @param {'light' | 'dark'} theme
 */
export function pairs(p, theme) {
  const bg = parse(p.bg), text = parse(p.text);
  const fill = (d) => over(parse(p.hl[d]), bg);
  const sugg = over(parse(p.suggFill), bg);
  const out = [];
  // A148-r1: the page draws one highlight fill per sentence (demo-highlight-structure.test.js pins it), and a
  // suggestion's fill composites over that one fill, so the worst case under body text is fill + suggestion
  // fill; the earlier four-fill stack is withdrawn. Dark: text at least 7:1 and fills at least 2.0:1.
  const textMin = theme === 'dark' ? 7 : 4.5, hlMin = theme === 'dark' ? 2.0 : 1.3;
  for (const d of DIMS) {
    out.push({ cls: 'text_over_highlight', name: `text over highlight ${d}`, a: text, b: fill(d), min: textMin });
    out.push({ cls: 'text_over_highlight', name: `text over suggestion fill on highlight ${d}`, a: text, b: over(parse(p.suggFill), fill(d)), min: textMin });
  }
  out.push({ cls: 'text_over_highlight', name: 'text over suggestion fill', a: text, b: sugg, min: 4.5 });
  for (const d of DIMS) out.push({ cls: 'highlight_vs_background', name: `highlight ${d} against background`, a: fill(d), b: bg, min: hlMin });
  for (const z of ZONES) {
    out.push({ cls: 'bands_outlines', name: `zone ${z} band (agreed, solid)`, a: parse(p.zone[z]), b: bg, min: 3 });
    out.push({ cls: 'bands_outlines', name: `zone ${z} band (probe, at alpha ${p.probeAlpha})`, a: over(parse(p.zone[z]), bg, p.probeAlpha), b: bg, min: 3 });
  }
  out.push({ cls: 'bands_outlines', name: 'suggestion outline, underline and mark', a: parse(p.sugg), b: bg, min: 3 });
  // The page draws one fill per highlighted span (the classes share one element), so the outline meets one fill at a time.
  for (const d of DIMS) out.push({ cls: 'bands_outlines', name: `suggestion outline over highlight ${d}`, a: parse(p.sugg), b: fill(d), min: 3 });
  out.push({ cls: 'bands_outlines', name: 'hedged underline', a: parse(p.hlUnderline), b: bg, min: 3 });
  out.push({ cls: 'bands_outlines', name: 'other-paragraph outline', a: parse(p.other), b: bg, min: 3 });
  for (const [t, s] of [['bannerText', 'bannerBg'], ['panelText', 'panelBg'], ['panelMuted', 'panelBg'], ['panelText', 'currentBg'],
    ['panelMuted', 'currentBg'], ['legendText', 'legendBg'], ['legendMuted', 'legendBg']]) {
    out.push({ cls: 'ui_text', name: `${t} on ${s}`, a: parse(p[t]), b: parse(p[s]), min: 4.5 });
  }
  return out.map((x) => ({ ...x, ratio: ratio(x.a, x.b) }));
}

for (const theme of ['light', 'dark']) {
  test(`DE-17 ${theme}: every pair meets its WCAG 2 ratio`, () => {
    const bad = pairs(PALETTE[theme], theme).filter((x) => x.ratio < x.min).map((x) => `${theme}: ${x.name} ${x.ratio.toFixed(2)} < ${x.min}`);
    assert.deepEqual(bad, []);
  });
  test(`DE-17 ${theme}: the seven zone colours are pairwise distinct`, () => {
    const v = ZONES.map((z) => PALETTE[theme].zone[z].toLowerCase());
    assert.equal(new Set(v).size, 7, `${theme}: ${v.join(' ')}`);
  });
}

test('DE-17: findings and other differ from the old Okabe-Ito values in at least one theme', () => {
  assert.ok(PALETTE.light.zone.findings.toLowerCase() !== '#f0e442' || PALETTE.dark.zone.findings.toLowerCase() !== '#f0e442');
  assert.ok(PALETTE.light.zone.other.toLowerCase() !== '#000000' || PALETTE.dark.zone.other.toLowerCase() !== '#000000');
});

test('DE-17: no mark colour outside the palette (characterisation.js none; demo.css placement rules none)', () => {
  const char = readFileSync(new URL('../src/characterisation.js', import.meta.url), 'utf8');
  assert.deepEqual(char.match(/#[0-9a-f]{3,8}\b/gi) ?? [], []);
  const css = readFileSync(new URL('../demo/demo.css', import.meta.url), 'utf8');
  const placement = css.slice(css.indexOf('/* DE-07'));
  assert.ok(placement.length > 100);
  assert.deepEqual(placement.match(/#[0-9a-f]{3,8}\b/gi) ?? [], []);
  assert.ok(!/\bCanvas\b/.test(placement), 'placement rules use the palette background, not Canvas');
});

test('DE-17: paletteCss names every value of both themes', () => {
  const css = paletteCss();
  for (const theme of ['light', 'dark']) {
    for (const z of ZONES) assert.ok(css.includes(`--zone-${z}: ${PALETTE[theme].zone[z]}`), `${theme} ${z}`);
    for (const d of DIMS) assert.ok(css.includes(`--hl-${d}: ${PALETTE[theme].hl[d]}`), `${theme} ${d}`);
  }
  assert.match(css, /prefers-color-scheme: dark/);
  assert.match(css, /:root\[data-theme="dark"\]/);
  assert.match(css, /:root\[data-theme="light"\]/);
});

test('DE-18: every fill that can lie under text has a text pair in both themes', () => {
  // With bands each pixel carries one dimension's fill (the .ep-hl.ep-bands rule clears the single fill), alone
  // or under a suggestion's fill; or the suggestion's fill alone. Those are exactly the pairs below.
  for (const theme of ['light', 'dark']) {
    const names = new Set(pairs(PALETTE[theme], theme).filter((x) => x.cls === 'text_over_highlight').map((x) => x.name));
    const under = [...DIMS.map((d) => `text over highlight ${d}`), ...DIMS.map((d) => `text over suggestion fill on highlight ${d}`), 'text over suggestion fill'];
    for (const n of under) assert.ok(names.has(n), `${theme}: ${n}`);
  }
  const css = readFileSync(new URL('../demo/demo.css', import.meta.url), 'utf8');
  assert.match(css, /\.ep-hl\.ep-bands \{[^}]*background-color: transparent/);
});
