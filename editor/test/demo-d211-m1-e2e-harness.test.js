// @ts-check
// R313/A946 (D-211 M1c): Offline unit tests for the real-manuscript Chromium E2E harness helpers
// and schema/acceptance validation of experiments/results/D211-M1-real-manuscript-e2e.json.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  D161_FROZEN_ROLES,
  buildArxivManuscriptMarkdown,
  checkI8D197Clean,
  computeParagraphDiffCount,
  validateD211M1Result,
} from '../bench/d211-m1-real-manuscript-browser.js';

const REPO_DIR = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const RESULT_JSON_PATH = join(REPO_DIR, 'experiments', 'results', 'D211-M1-real-manuscript-e2e.json');

test('computeParagraphDiffCount counts exact paragraph-level diffs cleanly', () => {
  const before = [
    '# Title',
    '',
    'First paragraph stays identical.',
    '',
    'Second paragraph will be edited.',
    '',
    'Third paragraph stays identical.',
    '',
  ].join('\n');

  const same = computeParagraphDiffCount(before, before);
  assert.equal(same.changed_paragraphs, 0);
  assert.equal(same.before_count, 4);
  assert.equal(same.after_count, 4);

  const afterOne = before.replace('Second paragraph will be edited.', 'Second paragraph will be edited checked.');
  const oneDiff = computeParagraphDiffCount(before, afterOne);
  assert.equal(oneDiff.changed_paragraphs, 1);

  const afterTwo = afterOne.replace('Third paragraph stays identical.', 'Third paragraph also changed.');
  const twoDiff = computeParagraphDiffCount(before, afterTwo);
  assert.equal(twoDiff.changed_paragraphs, 2);
});

test('checkI8D197Clean allows descriptive non-directive copy and flags banned directive/aggregate terms', () => {
  const clean = checkI8D197Clean([
    'Provisional moves active (D-161 academic inventory).',
    'Pattern fit, not a verdict.',
    'Background / Context — Finding / Observation.',
  ]);
  assert.equal(clean.clean, true);
  assert.equal(clean.hits, 0);

  const dirty = checkI8D197Clean([
    'Your overall_score is 0.72 and you should delete this paragraph.',
  ]);
  assert.equal(dirty.clean, false);
  assert.ok(dirty.hits >= 3);
});

test('buildArxivManuscriptMarkdown preserves sections/paragraphs and includes MinerU/academic inline constructs', () => {
  const md = buildArxivManuscriptMarkdown([
    {
      doc: 'arxiv_cs__9999.00001',
      section: 'sec-1',
      heading: 'Introduction',
      paragraphs: [
        { paragraph: 0, text: 'Alpha paragraph text.' },
        'Beta paragraph text.',
      ],
    },
    {
      doc: 'arxiv_cs__9999.00001',
      section: 'sec-2',
      heading: 'Method',
      paragraphs: [{ paragraph: 0, text: 'Gamma method paragraph.' }],
    },
  ]);
  assert.ok(md.includes('## Introduction'));
  assert.ok(md.includes('## Method'));
  assert.ok(md.includes('Alpha paragraph text.'));
  assert.ok(md.includes('Beta paragraph text.'));
  assert.ok(md.includes('Gamma method paragraph.'));
  assert.ok(!md.includes('[object Object]'));
  assert.ok(md.includes('<br>'));
  assert.ok(md.includes('<sup>1</sup>'));
  assert.ok(md.includes('<sub>i</sub>'));
  assert.ok(md.includes('~~'));
});

test('validateD211M1Result accepts a valid passing result and rejects failing invariants', () => {
  const mkCase = (viewport, theme) => ({
    viewport,
    width: viewport === 'desktop' ? 1440 : 390,
    height: viewport === 'desktop' ? 900 : 844,
    theme,
    ok: true,
    editable: true,
    colored_d161_overlay_count: 12,
    in05_role_count: 8,
    flags_notice_active: true,
    saved_changed_paragraphs: 1,
    console_page_errors: 0,
    horizontal_overflow_px: 0,
    i3_inline_style_violations: 0,
    i8_d197_hits: 0,
    i9_external_requests: 0,
  });
  const validPayload = {
    schema_version: 'd211-m1-real-manuscript-e2e-v1',
    basis: 'LLM-built / public arXiv live-GPU Chromium E2E (provisional)',
    gq_lease_id: 'test-lease-001',
    expert_count: 0,
    cost_usd: 0.0,
    peak_vram_mib: 3200,
    editable: true,
    colored_d161_overlay_count: 12,
    in05_role_count: 8,
    saved_changed_paragraphs: 1,
    default_off_i6_verified: true,
    zero_orphaned_pids: true,
    viewport_theme_results: [
      mkCase('desktop', 'light'),
      mkCase('desktop', 'dark'),
      mkCase('mobile', 'light'),
      mkCase('mobile', 'dark'),
    ],
    all_passed: true,
  };

  assert.equal(D161_FROZEN_ROLES.length, 8);
  assert.deepEqual(validateD211M1Result(validPayload), { valid: true, errors: [] });

  const overVram = validateD211M1Result({ ...validPayload, peak_vram_mib: 5500 });
  assert.equal(overVram.valid, false);
  assert.ok(overVram.errors.some((e) => /vram/i.test(e)));

  const notEditable = validateD211M1Result({ ...validPayload, editable: false });
  assert.equal(notEditable.valid, false);

  const wrongRoles = validateD211M1Result({ ...validPayload, in05_role_count: 4 });
  assert.equal(wrongRoles.valid, false);
});

test('committed experiments/results/D211-M1-real-manuscript-e2e.json satisfies all D-211 M1 acceptance criteria', () => {
  assert.ok(existsSync(RESULT_JSON_PATH), `missing result artifact: ${RESULT_JSON_PATH}`);
  const result = JSON.parse(readFileSync(RESULT_JSON_PATH, 'utf8'));
  const check = validateD211M1Result(result);
  assert.deepEqual(check, { valid: true, errors: [] });
  assert.equal(result.all_passed, true);
  assert.equal(result.editable, true);
  assert.ok(result.colored_d161_overlay_count > 0);
  assert.equal(result.in05_role_count, 8);
  assert.equal(result.saved_changed_paragraphs, 1);
  assert.ok(result.peak_vram_mib < 5427);
});
