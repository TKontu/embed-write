// @ts-check
// R313/A139: the served-page check fails on a blank page (served-check.js's verdict, no browser here).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { MIN_SHOT_BYTES, servedFailures } from '../demo/served-check.js';

const rendered = { loaded: true, exceptions: 0, consoleErrors: 0, textLength: 880_000, textHits: 40, points: 60,
  bands: 3, highlights: 3, legends: 2, legendsIn: 2, mark: true, banner: true, shotBytes: 290_000 };

test('a rendered served page passes', () => {
  assert.deepEqual(servedFailures(rendered), []);
});

test('a blank served page fails on text, painted points and the screenshot', () => {
  const blank = { ...rendered, loaded: false, textLength: 0, textHits: 0, bands: 0, highlights: 0, legends: 0, legendsIn: 0,
    mark: false, shotBytes: 5_288 };
  const out = servedFailures(blank);
  assert.ok(out.some((f) => /rendered text 0 characters/.test(f)));
  assert.ok(out.some((f) => /0 of 60 window points/.test(f)));
  assert.ok(out.some((f) => /blank image/.test(f)));
  assert.ok(5_288 < MIN_SHOT_BYTES);
});

test('an uncaught exception or console error fails even when the text is there', () => {
  assert.match(servedFailures({ ...rendered, exceptions: 1 }).join(), /uncaught exception/);
  assert.match(servedFailures({ ...rendered, consoleErrors: 2 }).join(), /2 console error/);
});

test('a white screenshot alone fails', () => {
  assert.deepEqual(servedFailures({ ...rendered, shotBytes: 5_000 }), ['screenshot 5000 bytes: a blank image']);
});

// DE-13 (2): DE-11's one-line banner must lie inside the window after the load-time scroll.
test('a banner outside the window fails', () => {
  assert.deepEqual(servedFailures({ ...rendered, banner: false }), ['the one-line banner is not in view']);
});

// DE-17: `--scheme light|dark` emulates prefers-color-scheme before the load and names the saved files.
import { schemeOption, schemeMedia, shotName } from '../demo/served-check.js';

test('--scheme takes light or dark; absent is null; anything else is refused', () => {
  assert.equal(schemeOption(['node', 'x', 'http://h/p/a', '--scheme', 'dark']), 'dark');
  assert.equal(schemeOption(['node', 'x', 'http://h/p/a', '--scheme', 'light']), 'light');
  assert.equal(schemeOption(['node', 'x', 'http://h/p/a']), null);
  assert.throws(() => schemeOption(['node', 'x', 'http://h/p/a', '--scheme', 'blue']), /--scheme light\|dark/);
  assert.throws(() => schemeOption(['node', 'x', 'http://h/p/a', '--scheme']), /--scheme light\|dark/);
});

test('the emulation is Emulation.setEmulatedMedia with prefers-color-scheme', () => {
  assert.deepEqual(schemeMedia('dark'), { media: '', features: [{ name: 'prefers-color-scheme', value: 'dark' }] });
  assert.deepEqual(schemeMedia('light').features, [{ name: 'prefers-color-scheme', value: 'light' }]);
});

test('the scheme is in the saved file names; without it the names are as before', () => {
  assert.equal(shotName('first-screen', 'dark', 1366, 768), 'first-screen-dark-1366x768.png');
  assert.equal(shotName('block-7', 'light', 1280, 900), 'block-7-light-1280x900.png');
  assert.equal(shotName('first-screen', null, 1280, 900), 'first-screen-1280x900.png');
});
