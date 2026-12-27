// @ts-check
// LG-03/LG-04/LG-05: real examples/demo/genre.json carries both light (legend) and dark
// (legend.dark) palettes; legendCss emits both verbatim (I3) and renderLegendPanel renders
// every move + other in genre order.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { setupDom } from './dom.js';

setupDom();
const { legendCss, renderLegendPanel } = await import('../src/legend.js');

const genrePath = fileURLToPath(new URL('../../examples/demo/genre.json', import.meta.url));
const genre = JSON.parse(readFileSync(genrePath, 'utf8'));

test('examples/demo/genre.json emits verbatim light and dark --signal-color rules for all 4 moves and other', () => {
  assert.ok(genre.legend && typeof genre.legend === 'object', 'genre.legend present');
  assert.ok(genre.legend.dark && typeof genre.legend.dark === 'object', 'genre.legend.dark present (LG-05)');

  const ids = genre.moves.map((/** @type {{ id: string }} */ m) => m.id);
  assert.deepEqual(ids, ['context', 'gap', 'method', 'finding']);

  const css = legendCss(genre);
  const expectedLines = [
    ...ids.map((/** @type {string} */ id) => `.signal[data-signal-kind="${id}"] { --signal-color: ${genre.legend.colors[id].toLowerCase()}; }`),
    `.signal[data-signal-kind="other"] { --signal-color: ${genre.legend.other.toLowerCase()}; }`,
    '@media (prefers-color-scheme: dark) {',
    ...ids.map((/** @type {string} */ id) => `  .signal[data-signal-kind="${id}"] { --signal-color: ${genre.legend.dark.colors[id].toLowerCase()}; }`),
    `  .signal[data-signal-kind="other"] { --signal-color: ${genre.legend.dark.other.toLowerCase()}; }`,
    '}',
    '',
  ];
  assert.equal(css, expectedLines.join('\n'));

  // Verify the stylesheet parses in jsdom with both light rules and the dark @media block.
  const style = document.createElement('style');
  style.textContent = css;
  document.head.appendChild(style);
  try {
    const sheetRules = [...(style.sheet?.cssRules ?? [])];
    const lightRules = sheetRules.filter((r) => r.type === 1);
    const mediaRules = sheetRules.filter((r) => r.type === 4);
    assert.equal(lightRules.length, ids.length + 1);
    assert.equal(mediaRules.length, 1);
    assert.equal(/** @type {CSSMediaRule} */ (mediaRules[0]).conditionText, '(prefers-color-scheme: dark)');

    const darkRules = [.../** @type {CSSMediaRule} */ (mediaRules[0]).cssRules];
    assert.equal(darkRules.length, ids.length + 1);

    for (let i = 0; i < ids.length; i += 1) {
      const id = ids[i];
      assert.equal(
        /** @type {CSSStyleRule} */ (lightRules[i]).style.getPropertyValue('--signal-color').trim(),
        genre.legend.colors[id].toLowerCase(),
      );
      assert.equal(
        /** @type {CSSStyleRule} */ (darkRules[i]).style.getPropertyValue('--signal-color').trim(),
        genre.legend.dark.colors[id].toLowerCase(),
      );
    }
    assert.equal(
      /** @type {CSSStyleRule} */ (lightRules[ids.length]).style.getPropertyValue('--signal-color').trim(),
      genre.legend.other.toLowerCase(),
    );
    assert.equal(
      /** @type {CSSStyleRule} */ (darkRules[ids.length]).style.getPropertyValue('--signal-color').trim(),
      genre.legend.dark.other.toLowerCase(),
    );
  } finally {
    style.remove();
  }
});

test('renderLegendPanel renders all 4 moves and other from examples/demo/genre.json verbatim', () => {
  const panel = renderLegendPanel(genre, { document });
  const entries = [...panel.querySelectorAll('.legend-entry')];
  assert.deepEqual(
    entries.map((el) => el.getAttribute('data-signal-kind')),
    ['context', 'gap', 'method', 'finding', 'other'],
  );
  genre.moves.forEach((/** @type {{ id: string, name: string, definition: string }} */ m, /** @type {number} */ i) => {
    const entry = entries[i];
    assert.equal(entry.querySelector('.legend-swatch')?.getAttribute('data-color'), genre.legend.colors[m.id].toLowerCase());
    assert.equal(entry.querySelector('.legend-name')?.textContent, m.name);
    assert.equal(entry.querySelector('.legend-definition')?.textContent, m.definition);
  });
  const otherEntry = entries[4];
  assert.equal(otherEntry.querySelector('.legend-swatch')?.getAttribute('data-color'), genre.legend.other.toLowerCase());
  assert.equal(otherEntry.querySelector('.legend-name')?.textContent, 'Other');
});
