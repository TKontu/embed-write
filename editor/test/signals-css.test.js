// RE-04: paragraph and sentence level signals are tinted by move via --signal-color only (I3).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { setupDom } from './dom.js';

setupDom();
const { signalDecorations } = await import('../src/index.js');
const { parseMarkdown, assignIds } = await import('docmodel');

const css = readFileSync(new URL('../src/signals.css', import.meta.url), 'utf8');
const code = css.replace(/\/\*[\s\S]*?\*\//g, '');
const rules = [...code.matchAll(/([^{}]+)\{([^}]*)\}/g)].map((m) => ({ sel: m[1].trim(), body: m[2] }));
const tintRule = (level) => rules.find((r) => r.sel.split(',').map((s) => s.trim())
  .includes(`.signal[data-signal-level="${level}"]`));

for (const level of ['paragraph', 'sentence']) {
  test(`${level} level sets background from var(--signal-color, transparent)`, () => {
    const r = tintRule(level);
    assert.ok(r, `no rule for ${level}`);
    assert.match(r.body, /background(-color)?\s*:[^;]*var\(--signal-color,\s*transparent\)/);
  });
}

test('section level is not tinted (RE-03 ribbon)', () => {
  assert.ok(!/data-signal-level="section"/.test(code));
});

test('no literal colours outside comments (I3)', () => {
  assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(code), 'hex colour');
  assert.ok(!/\b(rgba?|hsla?|hwb|lab|lch|oklab|oklch)\(/i.test(code), 'colour function');
});

test('RE-08 opacity rules unchanged', () => {
  assert.match(code, /\.signal-strong\s*\{\s*opacity:\s*1;\s*\}/);
  assert.match(code, /\.signal-weak\s*\{\s*opacity:\s*0\.55;\s*\}/);
});

test('a decorated paragraph node matches the tint selector; section does not', () => {
  const doc = assignIds(parseMarkdown('# Title\n\nFirst para.\n'));
  const ids = [];
  doc.descendants((n) => { if (n.attrs.id) ids.push(n.attrs.id); });
  const sig = (node_id, level) => ({ node_id, level, kind: 'claim', value: 1, confidence: 0.9,
    method_ref: 'm@1', layer: 'provisional' });
  const el = (level) => {
    const [d] = signalDecorations(doc, [sig(ids[1], level)]).find();
    const e = document.createElement('p');
    for (const [k, v] of Object.entries(d.type.attrs)) e.setAttribute(k, v);
    return e;
  };
  for (const level of ['paragraph', 'sentence']) assert.ok(el(level).matches(tintRule(level).sel));
  const section = el('section');
  for (const level of ['paragraph', 'sentence']) assert.ok(!section.matches(tintRule(level).sel));
});

// RE-06/RE-07: provisional against confirmed. The browser side is bench/state-browser.js.
const provisional = (level) => `.signal[data-signal-level="${level}"][data-signal-layer="provisional"]`;
const provisionalRule = (level) => rules.find((r) => r.sel.split(',').map((s) => s.trim()).includes(provisional(level)));
const declarations = (body) => Object.fromEntries(body.split(';').map((d) => d.trim()).filter(Boolean)
  .map((d) => [d.slice(0, d.indexOf(':')).trim(), d.slice(d.indexOf(':') + 1).trim().replace(/\s+/g, ' ')]));
const mixOf = (percent) => `color-mix(in srgb, var(--signal-color, transparent) ${percent}%, transparent)`;

for (const level of ['paragraph', 'sentence']) {
  test(`RE-06 ${level}: provisional is an 8% tint with a 1px dashed outline drawn inside the box, nothing else`, () => {
    const r = provisionalRule(level);
    assert.ok(r, `no provisional rule for ${level}`);
    assert.deepEqual(declarations(r.body), { 'background-color': mixOf(8), outline: `1px dashed ${mixOf(60)}`, 'outline-offset': '-1px' });
  });

  test(`RE-06 ${level}: confirmed is the base rule, the 18% tint without an outline`, () => {
    assert.deepEqual(declarations(tintRule(level).body), { 'background-color': mixOf(18) });
    assert.ok(provisionalRule(level), 'the provisional rule is a separate one');
    assert.notEqual(provisionalRule(level), tintRule(level));
  });
}

test('RE-06: the state is selected by data-signal-layer="provisional" only', () => {
  assert.ok(!/signal-provisional|signal-confirmed/.test(code), 'the class is also on expert corrections');
  assert.deepEqual([...new Set([...code.matchAll(/data-signal-layer[^\]]*/g)].map((m) => m[0]))], ['data-signal-layer="provisional"']);
});

test('RE-07: no rule sets a property that takes space or plays over time', () => {
  const allowed = new Set(['opacity', 'background-color', 'outline', 'outline-offset',
    'text-decoration-line', 'text-decoration-thickness', 'text-decoration-style', 'text-underline-offset']);
  const used = rules.flatMap((r) => Object.keys(declarations(r.body)));
  assert.ok(used.includes('outline'), 'the provisional outline is there');
  assert.deepEqual(used.filter((p) => !allowed.has(p)), []);
  assert.ok(!code.includes('@'), 'no at-rule, so no keyframes and no theme branch');
});

test('RE-06: the provisional rule matches provisional paragraph and sentence signals; not confirmed, corrected or section ones', () => {
  const el = (level, layer) => {
    const e = document.createElement('p');
    e.className = 'signal signal-provisional signal-strong'; // the class an expert correction in the demo carries too
    e.setAttribute('data-signal-level', level);
    e.setAttribute('data-signal-layer', layer);
    return e;
  };
  const { sel } = provisionalRule('paragraph') ?? {};
  assert.ok(sel);
  for (const level of ['paragraph', 'sentence']) {
    assert.ok(el(level, 'provisional').matches(sel));
    for (const layer of ['confirmed', 'expert correction']) assert.ok(!el(level, layer).matches(sel), layer);
  }
  assert.ok(!el('section', 'provisional').matches(sel));
});
