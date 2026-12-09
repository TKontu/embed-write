// DE-22: behind the explicit test switch (build-static --order-test O; served ?order-test=1) the marks
// show, with the test-only words above the strength line, which names ZP-14's reading. Invented text only.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { loadOrderPage, TEST_WORDS } from './de22-page.js';

await loadOrderPage({ orderTest: true });
const order = await import('../demo/order.js');

test('switch page draws the marks and carries the exact words above the strength line', () => {
  assert.equal(document.querySelectorAll('#editor .order-mark').length, 1);
  const lines = [...document.querySelectorAll('#order-panel p')].map((p) => p.textContent);
  assert.equal(lines[0], TEST_WORDS);
  assert.match(lines[1], /^How strong this mark is/);
  assert.match(lines[1], /ZP-14 found it noise on real paragraphs/);
  assert.match(lines[1], /AUC 0\.57/, 'figures kept');
  assert.match(document.querySelector('.char-legends').textContent, /Order: see the margin marks/);
});

test('the served switch is the query flag order-test=1 only', () => {
  assert.equal(order.orderTestOn('?order-test=1'), true);
  for (const s of ['', '?order-test=0', '?order-test', '?x=1']) assert.equal(order.orderTestOn(s), false, s);
});
