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
