// DE-17: the placement page's theme switch (`?theme=dark` / `?theme=light` force one; without it the
// page follows prefers-color-scheme). Synthetic text only (theme-page.js).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { loadPage } from './theme-page.js';
import { paletteCss } from '../src/palette.js';

const { demoState, scrolls } = await loadPage('http://127.0.0.1/p/demo-invented?noscroll=1\&theme=light');

test('theme light: the page loads with the palette and the expected theme', () => {
  assert.ok(demoState.editor && document.querySelector('.char-legends'), 'the page loaded with its legends');
  assert.equal(document.getElementById('palette-css')?.textContent, paletteCss(), 'the palette stylesheet is the module\'s');
  assert.equal(document.documentElement.getAttribute('data-theme'), 'light');
  assert.ok(document.body.classList.contains('placement-page'));
  assert.equal(document.querySelectorAll('#editor .zone-band').length, 2, 'bands drawn as before');
  const band = document.querySelector('#editor .zone-band.zone-findings');
  assert.equal(band.style.getPropertyValue('--zone-colour'), 'var(--zone-findings)');
  if ('light' === 'auto') assert.ok(scrolls.length > 0, 'without noscroll the load-time scroll is made');
  else assert.deepEqual(scrolls, [], 'theme combines with noscroll=1');
});
