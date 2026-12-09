// DE-22: by default the demo draws no order mark, strength line or legend order sentence, even with an
// order sidecar beside the report (ZP-14: noise on real text). Invented text only.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { loadOrderPage, TEST_WORDS } from './de22-page.js';

await loadOrderPage({ orderTest: false });

test('default page with an order sidecar: 0 marks, no strength line, legend says no claim about order', () => {
  assert.equal(document.querySelectorAll('#editor .order-mark').length, 0);
  const panel = document.getElementById('order-panel');
  assert.equal(panel.textContent, '', 'no order line at all');
  assert.doesNotMatch(document.body.textContent, /How strong this mark is/);
  assert.doesNotMatch(document.body.textContent, /Order: see the margin marks/);
  assert.ok(document.querySelector('.char-legends').textContent.includes('No claim about order or structure.'));
  assert.ok(!document.body.textContent.includes(TEST_WORDS));
});
