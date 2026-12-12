// RE-12: the stated values of the provenance bar, and what its stylesheet may not do. What a browser makes of
// it is bench/provenance-browser.js.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { setupDom } from './dom.js';

setupDom();
const read = (name) => readFileSync(new URL(`../src/${name}`, import.meta.url), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '');
const code = read('provenance-marks.css');
const declarations = (body) => Object.fromEntries(body.split(';').map((d) => d.trim()).filter(Boolean)
  .map((d) => [d.slice(0, d.indexOf(':')).trim(), d.slice(d.indexOf(':') + 1).trim().replace(/\s+/g, ' ')]));
const rules = [...code.matchAll(/([^{}]+)\{([^}]*)\}/g)].flatMap((m, place) => m[1].split(',').map((s) => ({ sel: s.trim(), place, body: declarations(m[2]) })));
const weight = (sel) => (sel.match(/\.|\[/g) ?? []).length * 100 + (sel.replace(/\[[^\]]*\]|::after/g, '').match(/\b[a-z]+\b/g) ?? []).length;
/** The declarations that win on an element, or on its ::after. */
const shownOn = (tag, kind, after) => {
  const e = document.createElement(tag);
  if (kind) e.setAttribute('data-provenance', kind);
  const hits = rules.filter((r) => r.sel.endsWith('::after') === after && e.matches(r.sel.replace('::after', '')));
  return Object.assign({}, ...hits.sort((a, b) => weight(a.sel) - weight(b.sel) || a.place - b.place).map((r) => r.body));
};
const BAR = { content: '""', position: 'absolute', top: '0', bottom: '0', right: '-8px', width: '3px', 'pointer-events': 'none' };
const LOOK = { machine: 'currentColor', 'machine-edited': 'repeating-linear-gradient(to bottom, currentColor 0 6px, transparent 6px 10px)' };

for (const kind of ['machine', 'machine-edited']) {
  test(`${kind}: the stated bar on every kind of textblock, at the edge inside a table cell`, () => {
    for (const tag of ['p', 'h1', 'h6', 'pre']) {
      assert.deepEqual(shownOn(tag, kind, false), { position: 'relative' });
      assert.deepEqual(shownOn(tag, kind, true), { ...BAR, background: LOOK[kind] });
    }
    assert.deepEqual(shownOn('td', kind, false), { position: 'relative' });
    assert.deepEqual(shownOn('td', kind, true), { ...BAR, right: '0', background: LOOK[kind] });
  });
}

test('a block without the attribute gets nothing', () => {
  for (const after of [false, true]) for (const tag of ['p', 'td']) assert.deepEqual(shownOn(tag, null, after), {});
});

test('no literal colour (I3): the bar is currentColor or nothing', () => {
  assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(code), 'hex colour');
  assert.ok(!/\b(rgba?|hsla?|hwb|lab|lch|oklab|oklch|color|color-mix|var)\(/i.test(code), 'colour function or variable');
  const words = rules.flatMap((r) => (r.body.background ?? '').match(/[a-zA-Z-]+/g) ?? []);
  assert.deepEqual([...new Set(words)].sort(), ['bottom', 'currentColor', 'px', 'repeating-linear-gradient', 'to', 'transparent']);
});

test('no property takes space in the text or plays over time', () => {
  const allowed = new Set(['content', 'position', 'top', 'bottom', 'right', 'width', 'pointer-events', 'background']);
  assert.deepEqual(rules.flatMap((r) => Object.keys(r.body)).filter((p) => !allowed.has(p)), []);
  for (const r of rules) if (!r.sel.endsWith('::after')) assert.deepEqual(r.body, { position: 'relative' }, 'the block itself');
  assert.ok(!code.includes('@'), 'no at-rule, so no keyframes and no theme branch');
});

test('the marks are in their own stylesheet, not in signals.css, and use nothing of the signals', () => {
  assert.ok(!read('signals.css').includes('provenance'));
  assert.ok(!code.includes('signal'));
});
