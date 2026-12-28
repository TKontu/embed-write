// @ts-check
// R313/A947: offline unit tests for editor/bench/d211-m4b-proposal-ui-browser.js helpers
// and schema/acceptance validation of experiments/results/D211-M4b-proposal-ui-browser.json.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import {
  DEFAULT_OUT,
  EXPECTED_AXIS_ORDER,
  THEMES,
  VIEWPORTS,
  isLoopbackOrLocalUrl,
  normalizeLlmUrl,
  validateResultArtifact,
} from '../bench/d211-m4b-proposal-ui-browser.js';

test('D211-M4b harness helpers: normalizeLlmUrl and isLoopbackOrLocalUrl', () => {
  assert.equal(normalizeLlmUrl('http://127.0.0.1:9292'), 'http://127.0.0.1:9292/v1');
  assert.equal(normalizeLlmUrl('http://127.0.0.1:9292/'), 'http://127.0.0.1:9292/v1');
  assert.equal(normalizeLlmUrl('http://127.0.0.1:9292/v1/'), 'http://127.0.0.1:9292/v1');
  assert.equal(isLoopbackOrLocalUrl('http://127.0.0.1:9292/v1'), true);
  assert.equal(isLoopbackOrLocalUrl('http://localhost:8080/api'), true);
  assert.equal(isLoopbackOrLocalUrl('data:text/plain;base64,QQ=='), true);
  assert.equal(isLoopbackOrLocalUrl('https://example.com/v1'), false);
  assert.equal(EXPECTED_AXIS_ORDER.length, 6);
  assert.equal(VIEWPORTS.length, 2);
  assert.deepEqual([...THEMES], ['light', 'dark']);
});

test('D211-M4b harness validateResultArtifact rejects invalid/incomplete artifacts fail-closed', () => {
  assert.equal(validateResultArtifact(null).ok, false);
  assert.equal(validateResultArtifact({}).ok, false);
  assert.equal(validateResultArtifact({
    item: 'D211-M4b-ui-proposal-streaming-vf-panel-and-chromium-e2e',
    offline_local_only: true,
    expert_count: 0,
    all_passed: true,
    default_off_i6: { passed: true },
    cases: [],
  }).ok, false);
});

test('D211-M4b committed result artifact experiments/results/D211-M4b-proposal-ui-browser.json passes schema and acceptance checks', () => {
  assert.ok(existsSync(DEFAULT_OUT), `expected result artifact at ${DEFAULT_OUT}`);
  const raw = readFileSync(DEFAULT_OUT, 'utf8');
  const parsed = JSON.parse(raw);
  const check = validateResultArtifact(parsed);
  assert.deepEqual(check.errors, []);
  assert.equal(check.ok, true);
  assert.equal(parsed.cases.length, 4);
  assert.equal(parsed.default_off_i6.passed, true);
  assert.equal(parsed.all_passed, true);
});
