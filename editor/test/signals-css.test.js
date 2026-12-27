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

test('section level is not tinted: no background on the block itself (the RE-03 ribbon is its ::before)', () => {
  for (const layer of ['confirmed', 'provisional']) {
    for (const strength of ['strong', 'weak']) {
      assert.deepEqual(Object.keys(shownOn('section', layer, strength)).filter((p) => p.startsWith('background')), []);
    }
  }
});

test('no literal colours outside comments (I3)', () => {
  assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(code), 'hex colour');
  assert.ok(!/\b(rgba?|hsla?|hwb|lab|lch|oklab|oklch)\(/i.test(code), 'colour function');
});

// RE-08: a weak signal has a weaker mark; the writer's text keeps its colour. The browser side is bench/weak-browser.js.
test('RE-08: no rule sets opacity, and none selects on the strength or state classes', () => {
  assert.ok(!/opacity/.test(code));
  assert.ok(!/signal-weak|signal-strong|signal-provisional|confirmed/.test(code));
});

const BEFORE = '::before';
const AFTER = '::after';
const selectorsOf = (r) => r.sel.split(',').map((s) => s.trim());
/** The declarations of `entries` ({ sel, place, body }) that win on a block, by specificity (classes and attributes) and then by place. */
const winning = (entries, { level, layer, strength, fit, marker }) => {
  const e = document.createElement('p');
  e.className = `signal signal-${layer} signal-${strength}`;
  for (const [k, v] of Object.entries({ level, layer, strength, ...(fit ? { fit } : {}), ...(marker ? { marker } : {}) })) {
    e.setAttribute(`data-signal-${k}`, v);
  }
  const weight = (sel) => (sel.match(/\.|\[/g) ?? []).length;
  const hits = entries.filter((h) => e.matches(h.sel)).map((h) => ({ ...h, w: weight(h.sel) }));
  return Object.assign({}, ...hits.sort((a, b) => a.w - b.w || a.place - b.place).map((h) => declarations(h.body)));
};
const entries = rules.flatMap((r, place) => selectorsOf(r).map((sel) => ({ sel, place, body: r.body })));
/** What the block itself shows: rules of its ::before and ::after are skipped. */
const shownOn = (level, layer, strength, fit, marker) => winning(
  entries.filter((h) => !h.sel.endsWith(BEFORE) && !h.sel.endsWith(AFTER)),
  { level, layer, strength, fit, marker },
);
/** What the ::before of a block shows, the ribbon of the section level. */
const ribbonOn = (layer, strength, { level = 'section', fit, marker } = {}) =>
  winning(entries.filter((h) => h.sel.endsWith(BEFORE)).map((h) => ({ ...h, sel: h.sel.slice(0, -BEFORE.length) })), { level, layer, strength, fit, marker });
/** What the ::after of a block shows, the section-level move-sequence marker. */
const markerOn = (marker, { level = 'section', layer = 'confirmed', strength = 'strong', fit } = {}) =>
  winning(entries.filter((h) => h.sel.endsWith(AFTER)).map((h) => ({ ...h, sel: h.sel.slice(0, -AFTER.length) })), { level, layer, strength, fit, marker });
const edged = (fill, edge) => ({ 'background-color': mixOf(fill), outline: `1px dashed ${mixOf(edge)}`, 'outline-offset': '-1px' });

for (const level of ['paragraph', 'sentence']) {
  test(`RE-08 ${level}: the weak mark is 0.55 of the strong one in both states, the strong one as before`, () => {
    assert.deepEqual(shownOn(level, 'confirmed', 'strong'), { 'background-color': mixOf(18) });
    assert.deepEqual(shownOn(level, 'confirmed', 'weak'), { 'background-color': mixOf(9.9) });
    assert.deepEqual(shownOn(level, 'provisional', 'strong'), edged(8, 60));
    assert.deepEqual(shownOn(level, 'provisional', 'weak'), edged(4.4, 33));
  });

  test(`RE-08 ${level}: the weak rules carry the frozen selectors, in the frozen order`, () => {
    const place = (sel) => rules.findIndex((r) => r.sel.split(',').map((s) => s.trim()).includes(sel));
    const base = `.signal[data-signal-level="${level}"]`;
    const order = [base, `${base}[data-signal-strength="weak"]`, provisional(level), `${provisional(level)}[data-signal-strength="weak"]`].map(place);
    assert.ok(order.every((n, i) => n >= 0 && (i === 0 || n > order[i - 1])), String(order));
  });
}

test('RE-08: a weak section-level signal shows nothing on the block itself but position', () => {
  for (const layer of ['confirmed', 'provisional']) assert.deepEqual(shownOn('section', layer, 'weak'), { position: 'relative' });
});

// RE-03: the margin ribbon of the section level. The browser side is bench/ribbon-browser.js.
const HUE = 'var(--signal-color, transparent)';
const WEAK_HUE = `color-mix(in srgb, ${HUE} 55%, transparent)`;
const broken = (colour) => `repeating-linear-gradient(to bottom, ${colour} 0 6px, transparent 6px 10px)`;
const ribbon = (background) => ({ content: '""', position: 'absolute', top: '0', bottom: '0', left: '-12px', width: '4px', 'pointer-events': 'none', background });

test('RE-03: the four states of the ribbon; provisional differs by shape, weak by intensity', () => {
  assert.deepEqual(ribbonOn('confirmed', 'strong'), ribbon(HUE));
  assert.deepEqual(ribbonOn('confirmed', 'weak'), ribbon(WEAK_HUE));
  assert.deepEqual(ribbonOn('provisional', 'strong'), ribbon(broken(HUE)));
  assert.deepEqual(ribbonOn('provisional', 'weak'), ribbon(broken(WEAK_HUE)));
});

test('RE-03: the ribbon rules carry the frozen selectors, in the frozen order', () => {
  const base = '.signal[data-signal-level="section"]';
  const [weak, provisionalLayer] = ['[data-signal-strength="weak"]', '[data-signal-layer="provisional"]'];
  assert.deepEqual(entries.filter((h) => h.sel.endsWith(BEFORE)).map((h) => h.sel),
    ['', weak, provisionalLayer, provisionalLayer + weak].map((more) => `${base}${more}${BEFORE}`));
});

test('RE-03: no ribbon at the paragraph and sentence levels, and a fit on a section-level signal draws nothing', () => {
  for (const layer of ['confirmed', 'provisional']) {
    for (const strength of ['strong', 'weak']) {
      for (const level of ['paragraph', 'sentence']) assert.deepEqual(ribbonOn(layer, strength, { level }), {});
      for (const fit of ['out-of-place', 'off-register', 'unsupported']) {
        assert.deepEqual(shownOn('section', layer, strength, fit), { position: 'relative' });
        assert.deepEqual(ribbonOn(layer, strength, { fit }), ribbonOn(layer, strength));
      }
    }
  }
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
  const allowed = new Set(['background-color', 'outline', 'outline-offset',
    'text-decoration-line', 'text-decoration-thickness', 'text-decoration-style', 'text-underline-offset']);
  // RE-03: the ribbon's own properties, only in a rule of a ::before; `position: relative` in one rule, alone there.
  const onRibbon = new Set(['position', 'content', 'top', 'bottom', 'left', 'width', 'pointer-events', 'background']);
  // RE-03: the section-level marker's own non-reflowing properties, only in a rule of a ::after.
  const onMarker = new Set(['position', 'content', 'top', 'left', 'width', 'height', 'box-sizing', 'pointer-events',
    'border', 'border-top', 'border-radius', 'background', 'transform']);
  const isRibbon = (r) => selectorsOf(r).every((s) => s.endsWith(BEFORE));
  const isMarker = (r) => selectorsOf(r).every((s) => s.endsWith(AFTER));
  const isAnchor = (r) => r.sel === '.signal[data-signal-level="section"]';
  const used = rules.filter((r) => !isRibbon(r) && !isMarker(r) && !isAnchor(r)).flatMap((r) => Object.keys(declarations(r.body)));
  assert.ok(used.includes('outline'), 'the provisional outline is there');
  assert.deepEqual(used.filter((p) => !allowed.has(p)), []);
  assert.equal(rules.filter(isRibbon).length, 4);
  assert.deepEqual(rules.filter(isRibbon).flatMap((r) => Object.keys(declarations(r.body))).filter((p) => !onRibbon.has(p)), []);
  assert.equal(rules.filter(isMarker).length, 4);
  assert.deepEqual(rules.filter(isMarker).flatMap((r) => Object.keys(declarations(r.body))).filter((p) => !onMarker.has(p)), []);
  assert.deepEqual(rules.filter(isAnchor).map((r) => declarations(r.body)), [{ position: 'relative' }]);
  assert.ok(!code.includes('@'), 'no at-rule, so no keyframes and no theme branch');
});

test('RE-03: section-level ::after markers render only at section level with data-signal-marker and distinct shapes', () => {
  assert.deepEqual(markerOn(undefined), {});
  for (const marker of ['missing', 'misplaced', 'foreign']) {
    for (const level of ['paragraph', 'sentence']) {
      assert.deepEqual(markerOn(marker, { level }), {}, `no marker at ${level}`);
    }
    assert.deepEqual(shownOn('section', 'confirmed', 'strong', undefined, marker), { position: 'relative' });
    const decls = markerOn(marker);
    assert.equal(decls.content, '""');
    assert.equal(decls.position, 'absolute');
    assert.equal(decls['pointer-events'], 'none');
  }
  assert.match(markerOn('missing')['border-top'], /dashed.*var\(--signal-color,\s*transparent\)/);
  assert.equal(markerOn('misplaced').transform, 'rotate(45deg)');
  assert.equal(markerOn('foreign')['border-radius'], '50%');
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
