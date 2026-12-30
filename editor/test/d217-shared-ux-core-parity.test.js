// D-217: Fast offline parity contract & build test verifying:
// 1. Both editor/src/writing-mode.js and editor/src/ux-core.js load with zero DOM / Node built-in
//    dependencies and satisfy stw.signal/v2, I9, I8/D-197, D-208, D-213, and zero-raw-float contracts.
// 2. Static anti-drift check: obsidian-plugin/src/ and editor/demo/live-analysis.js import directly
//    from the shared core and do NOT re-implement/copy-paste core functions or tables.
// 3. Active adapter contract/build check: obsidian-plugin typechecks (tsc --noEmit) and bundles
//    cleanly against the shared core when obsidian-plugin/node_modules is present (gracefully
//    skipping only the subprocess build step when node_modules is absent in a bare checkout).

import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import * as writingMode from '../src/writing-mode.js';
import * as uxCore from '../src/ux-core.js';

const __dirname = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(__dirname, '..', '..');
const editorSrcDir = resolve(repoRoot, 'editor', 'src');
const editorDemoDir = resolve(repoRoot, 'editor', 'demo');
const obsidianDir = resolve(repoRoot, 'obsidian-plugin');
const obsidianSrcDir = resolve(obsidianDir, 'src');

test('D-217 #1: writing-mode.js and ux-core.js have zero DOM / Node built-in / framework imports', () => {
  for (const filename of ['writing-mode.js', 'ux-core.js']) {
    const src = readFileSync(resolve(editorSrcDir, filename), 'utf8');
    assert.equal(/\bfrom\s+['"]node:/.test(src), false, `${filename} must not import node: built-ins`);
    assert.equal(/\brequire\s*\(/.test(src), false, `${filename} must not call require()`);
    assert.equal(/\b(?:document\.|window\.|HTMLElement|localStorage)\b/.test(src), false, `${filename} must not reference DOM globals`);
    assert.equal(/\bfrom\s+['"](?:obsidian|@codemirror|@milkdown|prosemirror)/.test(src), false, `${filename} must not import editor frameworks`);
    assert.equal(src.includes('<del'), false, `${filename} must not contain <del> tags (D-213)`);
  }

  // Companion .d.ts declarations exist for strict TypeScript adapters
  assert.equal(existsSync(resolve(editorSrcDir, 'writing-mode.d.ts')), true, 'writing-mode.d.ts must exist');
  assert.equal(existsSync(resolve(editorSrcDir, 'ux-core.d.ts')), true, 'ux-core.d.ts must exist');
  const uxCoreDts = readFileSync(resolve(editorSrcDir, 'ux-core.d.ts'), 'utf8');
  assert.match(
    uxCoreDts,
    /export\s+declare\s+function\s+stripSentenceSuffix\s*\(\s*id\s*:\s*unknown\s*\)\s*:\s*string\s*;/,
    'ux-core.d.ts must declare stripSentenceSuffix matching ux-core.js',
  );
  assert.equal(uxCore.stripSentenceSuffix('p1::s2'), 'p1');
});

test('D-217 #1: ux-core.js satisfies I9 loopback guard, D-208 palette/marks, D-197/I8, D-216 zero-raw-float & stw.signal/v2', () => {
  // I9 loopback guard
  assert.equal(uxCore.DEFAULT_BACKEND_URL, 'http://127.0.0.1:8765');
  assert.equal(uxCore.assertLoopbackUrl('http://127.0.0.1:8765'), 'http://127.0.0.1:8765');
  assert.equal(uxCore.assertLoopbackUrl('http://localhost:9000/'), 'http://localhost:9000');
  assert.equal(uxCore.assertLoopbackUrl('http://[::1]:8765'), 'http://[::1]:8765');
  for (const bad of [
    'https://api.openai.com/v1/chat',
    'http://192.168.0.10:8765',
    'https://127.0.0.1:8765',
    'http://127.0.0.1',
    'http://user:pass@127.0.0.1:8765',
    '',
  ]) {
    assert.throws(() => uxCore.assertLoopbackUrl(bad), uxCore.LoopbackGuardError, `expected I9 rejection for ${bad}`);
  }

  // D-208 Paul Tol role palette & discourse marks
  assert.equal(uxCore.ROLE_SPECS.length, 9);
  assert.equal(uxCore.MARK_SPECS.length, 8);
  assert.equal(uxCore.getRoleSpec('describe_method_or_procedure')?.color, '#0077BB');
  assert.equal(uxCore.getRoleSpec('context')?.cssSlug, 'background');
  assert.equal(uxCore.getMarkSpec('hedged')?.label, 'hedged');
  assert.equal(uxCore.getMarkSpec('own conclusion')?.key, 'states_own_conclusion');

  for (const role of uxCore.ROLE_SPECS) {
    assert.equal(uxCore.isNonDirectiveText(role.label), true, `role label must pass I8/D-197: ${role.label}`);
    assert.equal(uxCore.isNonDirectiveText(role.description), true, `role description must pass I8/D-197: ${role.description}`);
  }
  for (const mark of uxCore.MARK_SPECS) {
    assert.equal(uxCore.isNonDirectiveText(mark.label), true, `mark label must pass I8/D-197: ${mark.label}`);
    assert.equal(uxCore.isNonDirectiveText(mark.description), true, `mark description must pass I8/D-197: ${mark.description}`);
  }

  // D-216 verbal confidence tiers & zero raw floats
  assert.equal(uxCore.formatConfidenceTier(0.912), 'High');
  assert.equal(uxCore.formatConfidenceTier(0.612), 'Moderate');
  assert.equal(uxCore.formatConfidenceTier(0.212), 'Low');
  assert.equal(uxCore.formatPercent(0.912), '91%');
  assert.equal(uxCore.hasRawFloat('confidence 0.912'), true);
  assert.equal(uxCore.hasRawFloat('High (91%)'), false);

  // D-197 / I8 non-directive text guard
  assert.equal(uxCore.isNonDirectiveText('Repeated passage across sections.'), true);
  assert.equal(uxCore.isNonDirectiveText('Cut this filler sentence.'), false);
  assert.equal(uxCore.isNonDirectiveText('Quality score 0.85'), false);

  // stw.signal/v2 paired anchor extraction + D-216 priority order + RD-03 suppression
  const v2Signals = [
    {
      node_id: 'p1',
      level: 'paragraph',
      kind: 'redundancy',
      confidence: 0.914,
      value: {
        similarity: 0.914,
        pair: {
          anchor_a: { node_id: 'p1', sentence_text: 'Latency stayed below 100 ms.' },
          anchor_b: { node_id: 'p3', sentence_text: 'Latency remained under 100 ms across runs.' },
        },
      },
    },
    {
      node_id: 'p1',
      level: 'paragraph',
      kind: 'source_coverage',
      confidence: 0.812,
      value: {
        fact_id: 'src-1',
        fact_text: 'Benchmark ran on 20 trials.',
        best_similarity: 0.812,
      },
    },
    {
      node_id: 'p1',
      level: 'paragraph',
      kind: 'cross_section_consistency',
      confidence: 0.887,
      value: {
        pair: {
          anchor_a: { node_id: 'p1', sentence_text: 'Twenty trials were logged.' },
          anchor_b: { node_id: 'p4', sentence_text: 'Twelve trials were logged in the conclusion.' },
        },
      },
    },
  ];

  const topNote = uxCore.selectParagraphGuidingNote('p1', v2Signals, { sourcesAttached: true });
  assert.equal(topNote?.kind, 'cross_section_consistency');
  assert.equal(topNote?.peerText, 'Twelve trials were logged in the conclusion.');
  assert.equal(uxCore.hasRawFloat(`${topNote?.summary} ${topNote?.tier} ${topNote?.peerText}`), false);

  const withoutConsistency = v2Signals.filter((s) => s.kind !== 'cross_section_consistency');
  assert.equal(uxCore.selectParagraphGuidingNote('p1', withoutConsistency, { sourcesAttached: true })?.kind, 'source_coverage');
  assert.equal(uxCore.selectParagraphGuidingNote('p1', withoutConsistency, { sourcesAttached: false })?.kind, 'redundancy');
  assert.deepEqual(uxCore.extractSourceItems(v2Signals, false), []);
  assert.equal(uxCore.extractSourceItems(v2Signals, true).length, 1);

  const redNote = uxCore.selectParagraphGuidingNote('p1', [v2Signals[0]], { sourcesAttached: false });
  assert.equal(redNote?.pillLabel, 'Repeated passage');
  assert.equal(redNote?.peerText, 'Latency remained under 100 ms across runs.');
  const suppressed = new Set([uxCore.makePairKey(redNote.suppressionPair.first, redNote.suppressionPair.second)]);
  assert.equal(uxCore.selectParagraphGuidingNote('p1', [v2Signals[0]], { suppressedPairKeys: suppressed }), null);

  // writing-mode.js exports intact
  assert.equal(typeof writingMode.splitCompletedSentences, 'function');
  assert.equal(typeof writingMode.createWritingModeController, 'function');
});

test('D-217 #2: static anti-drift check — obsidian-plugin and editor/demo import from shared core with zero copy-paste', () => {
  const obsWritingMode = readFileSync(resolve(obsidianSrcDir, 'writing-mode.ts'), 'utf8');
  assert.match(obsWritingMode, /from\s+['"]\.\.\/\.\.\/editor\/src\/writing-mode\.js['"]/, 'obsidian-plugin/src/writing-mode.ts must import ../../editor/src/writing-mode.js');
  assert.equal(/\bfunction\s+splitCompletedSentences\b/.test(obsWritingMode), false, 'obsidian-plugin/src/writing-mode.ts must not re-implement splitCompletedSentences');
  assert.equal(/\bfunction\s+createWritingModeController\b/.test(obsWritingMode), false, 'obsidian-plugin/src/writing-mode.ts must not re-implement createWritingModeController');
  assert.equal(/\bconst\s+SENTENCE_STATES\s*=/.test(obsWritingMode), false, 'obsidian-plugin/src/writing-mode.ts must not re-define SENTENCE_STATES');

  const obsSignals = readFileSync(resolve(obsidianSrcDir, 'signals.ts'), 'utf8');
  assert.match(obsSignals, /from\s+['"]\.\.\/\.\.\/editor\/src\/ux-core\.js['"]/, 'obsidian-plugin/src/signals.ts must import ../../editor/src/ux-core.js');
  assert.equal(/\bconst\s+ROLE_SPECS\s*=/.test(obsSignals), false, 'obsidian-plugin/src/signals.ts must not re-define ROLE_SPECS');
  assert.equal(/\bconst\s+MARK_SPECS\s*=/.test(obsSignals), false, 'obsidian-plugin/src/signals.ts must not re-define MARK_SPECS');
  assert.equal(/\bfunction\s+formatConfidenceTier\b/.test(obsSignals), false, 'obsidian-plugin/src/signals.ts must not re-implement formatConfidenceTier');
  assert.equal(/\bfunction\s+selectParagraphGuidingNote\b/.test(obsSignals), false, 'obsidian-plugin/src/signals.ts must not re-implement selectParagraphGuidingNote');

  const obsClient = readFileSync(resolve(obsidianSrcDir, 'client.ts'), 'utf8');
  assert.match(obsClient, /from\s+['"]\.\.\/\.\.\/editor\/src\/ux-core\.js['"]/, 'obsidian-plugin/src/client.ts must import I9 loopback guard from ../../editor/src/ux-core.js');
  assert.equal(/\bfunction\s+assertLoopbackUrl\b/.test(obsClient), false, 'obsidian-plugin/src/client.ts must not re-implement assertLoopbackUrl');
  assert.equal(/\bclass\s+LoopbackGuardError\b/.test(obsClient), false, 'obsidian-plugin/src/client.ts must not re-define LoopbackGuardError');

  const webLiveAnalysis = readFileSync(resolve(editorDemoDir, 'live-analysis.js'), 'utf8');
  assert.match(webLiveAnalysis, /from\s+['"]\.\.\/src\/ux-core\.js['"]/, 'editor/demo/live-analysis.js must import ../src/ux-core.js');
  assert.equal(/\bfunction\s+formatConfidenceTier\b/.test(webLiveAnalysis), false, 'editor/demo/live-analysis.js must not re-implement formatConfidenceTier');
  assert.equal(/\bfunction\s+selectParagraphGuidingNote\b/.test(webLiveAnalysis), false, 'editor/demo/live-analysis.js must not re-implement selectParagraphGuidingNote');
  assert.equal(/\bfunction\s+makePairKey\b/.test(webLiveAnalysis), false, 'editor/demo/live-analysis.js must not re-implement makePairKey');
});

test('D-217 #3: active obsidian-plugin adapter typechecks and bundles cleanly against shared core', async (t) => {
  const obsNodeModules = resolve(obsidianDir, 'node_modules');
  const tscBin = resolve(obsNodeModules, '.bin', 'tsc');
  if (!existsSync(obsNodeModules) || !existsSync(tscBin)) {
    t.skip('obsidian-plugin/node_modules not present in bare checkout');
    return;
  }

  // 1. Strict TypeScript check against editor/src/{writing-mode,ux-core}.d.ts
  execFileSync(tscBin, ['--noEmit'], { cwd: obsidianDir, stdio: 'pipe', encoding: 'utf8' });

  // 2. Dry-run esbuild bundle (write: false so running tests never dirties obsidian-plugin/main.js)
  const esbuildEntry = resolve(obsNodeModules, 'esbuild', 'lib', 'main.js');
  const { default: esbuild } = await import(esbuildEntry);
  const result = await esbuild.build({
    entryPoints: [resolve(obsidianSrcDir, 'main.ts')],
    bundle: true,
    write: false,
    external: [
      'obsidian',
      'electron',
      '@codemirror/autocomplete',
      '@codemirror/collab',
      '@codemirror/commands',
      '@codemirror/language',
      '@codemirror/lint',
      '@codemirror/search',
      '@codemirror/state',
      '@codemirror/view',
      '@lezer/common',
      '@lezer/highlight',
      '@lezer/lr',
    ],
    format: 'cjs',
    target: 'es2020',
    treeShaking: true,
  });
  assert.equal(result.errors.length, 0, 'esbuild bundle must produce 0 errors');
  assert.equal(result.outputFiles.length, 1, 'esbuild bundle must emit main.js output');
  assert.ok(result.outputFiles[0].text.length > 1000, 'bundled output must be non-empty');
  assert.ok(result.outputFiles[0].text.includes('splitCompletedSentences'), 'bundle must include shared writing-mode core');
  assert.ok(result.outputFiles[0].text.includes('assertLoopbackUrl'), 'bundle must include shared ux-core loopback guard');
});
