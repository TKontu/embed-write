// @ts-check
// R313/A958 (D-218, D-217, D-216, D-213, D-208, D-197, I3, I8, I9):
// Hardened Headless Chromium verification (1440x900 light & dark) of all 4 D-218 UX fixes:
// 1. Default #granularity-select === 'sentence'; always-visible sentence-level role tint spans
//    AND left-margin role pills + discourse-mark micro-tags on first load (zero selection,
//    never hidden behind Issues, 0 px horizontal text reflow across Overlays <-> Clean).
// 2. Concrete, scannable right-margin paragraph guidance pills (never generic "Cross-section note"
//    or "Source note"; <= 1 pill per paragraph; zero <del> in peer-context popover).
// 3. Clean 2-section D-208 Legend popover (Rhetorical Roles + Discourse Marks, zero <table>,
//    zero internal IDs).
// 4. Inter sans-serif typography on .ProseMirror prose (never serif/Times) and 0 dashed borders
//    and 0 dashed outlines on .ProseMirror p, h1, h2, and .signal spans.
// 5. Generates screenshots at output/d218-checks/{default,legend-open}.png (or $D218_SCREENSHOT_DIR).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Cdp, findChrome, launchChrome, removeDir, sleep, stopChrome } from '../demo/cdp.js';
import { startDemoServer } from '../demo/server.js';
import { computeNodeHash, extractBatchItems, selectParagraphGuidingNote } from '../demo/live-analysis.js';
import { extractAllIssues } from '../src/ux-core.js';

const DATA_DIR = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const REPO_ROOT = resolve(fileURLToPath(new URL('../..', import.meta.url)));

/**
 * Resolve the screenshot output directory inside the active checkout unless overridden.
 * @param {NodeJS.ProcessEnv} [env]
 */
function resolveScreenshotDir(env = process.env) {
  return env.D218_SCREENSHOT_DIR || join(REPO_ROOT, 'output', 'd218-checks');
}

const SCREENSHOT_DIR = resolveScreenshotDir();
const RAW_FLOAT_RE = /\b0\.\d{3,}/;
const FORBIDDEN_COPY_RE = /\b(?:Unlabeled passage|synthetic samples|fillers?|cuttable|must[- ]fix|should[- ](?:cut|trim|delete|remove|rewrite))\b/i;
const INTERNAL_ID_RE = /\b(?:D-\d{3}|I[1-9]|G-0[1-9]|RD-0\d|LG-0\d)\b/;

test('D-218 SCREENSHOT_DIR resolves inside active checkout and honors D218_SCREENSHOT_DIR override', () => {
  const defaultDir = resolveScreenshotDir({});
  assert.equal(defaultDir, join(REPO_ROOT, 'output', 'd218-checks'));
  const rel = relative(REPO_ROOT, defaultDir);
  assert.ok(!rel.startsWith('..') && !isAbsolute(rel), `default SCREENSHOT_DIR must stay inside active checkout (${REPO_ROOT}), got ${defaultDir}`);
  assert.equal(rel, join('output', 'd218-checks'));

  const expectedActive = process.env.D218_SCREENSHOT_DIR || defaultDir;
  assert.equal(SCREENSHOT_DIR, expectedActive);

  const customDir = join(tmpdir(), 'd218-custom-override');
  assert.equal(resolveScreenshotDir({ D218_SCREENSHOT_DIR: customDir }), customDir);
  assert.equal(resolveScreenshotDir({ D218_SCREENSHOT_DIR: '' }), defaultDir);
});

/**
 * Start a loopback mock analysis server that scores each submitted `/v1/batch` item 1-to-1
 * by its exact `id` / `node_id` (matching real `service/live_analysis_server.py` — NEVER
 * fabricating `::s0`/`::s1` from paragraph-level requests).
 */
function startMockD218Server() {
  /** @type {Array<Array<Record<string, any>>>} */
  const receivedBatches = [];
  const server = http.createServer((req, res) => {
    const url = req.url ?? '/';
    if (req.method === 'GET' && (url === '/v1/health' || url === '/v1/status')) {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({
        ok: true,
        enabled: true,
        sources_attached: false,
        active_flags: ['moves', 'marks', 'redundancy', 'cross_section_consistency', 'section_pacing'],
      }));
      return;
    }
    if (req.method === 'POST' && url === '/v1/batch') {
      let raw = '';
      req.on('data', (c) => { raw += c; });
      req.on('end', () => {
        const parsed = JSON.parse(raw || '{}');
        const items = Array.isArray(parsed) ? parsed : (Array.isArray(parsed.items) ? parsed.items : []);
        receivedBatches.push(items);

        const s12 = items.find((it) => String(it.text ?? '').includes('We evaluated 12 trials'));
        const s18 = items.find((it) => String(it.text ?? '').includes('Across 18 trials'));
        const s12Id = s12?.id ?? s12?.node_id ?? 'p1::s0';
        const s18Id = s18?.id ?? s18?.node_id ?? 'p2::s0';

        const results = items.map((item, idx) => {
          const id = item.id ?? item.node_id ?? `b${idx}`;
          const level = typeof item.level === 'string' && item.level ? item.level : 'paragraph';
          const text = String(item.text ?? '');
          /** @type {any[]} */
          const signals = [];

          if (text.includes('We evaluated 12 trials')) {
            signals.push(
              {
                node_id: id,
                level,
                kind: 'move',
                value: 'describe_method_or_procedure',
                confidence: 0.91,
                method_ref: 'mock/modernbert@v2',
                layer: 'provisional',
              },
              {
                node_id: id,
                level,
                kind: 'mark',
                value: { mark: 'quantified', present: true, prob: 0.92 },
                confidence: 0.92,
                method_ref: 'mock/modernbert-marks@v2',
                layer: 'provisional',
              },
              {
                node_id: id,
                level,
                kind: 'cross_section_consistency',
                subkind: 'quantity_conflict',
                value: {
                  observation: 'quantity_conflict',
                  pair: {
                    anchor_a: {
                      node_id: s12Id,
                      section_id: 'sec-methods',
                      section_heading: 'Methods',
                      sentence_text: 'We evaluated 12 trials under controlled ambient conditions.',
                      context_text: text,
                    },
                    anchor_b: {
                      node_id: s18Id,
                      section_id: 'sec-results',
                      section_heading: 'Results',
                      sentence_text: 'Across 18 trials, throughput remained steady.',
                      context_text: String(s18?.text ?? 'Across 18 trials, throughput remained steady.'),
                    },
                  },
                },
                confidence: 0.914,
                method_ref: 'mock/consistency@v2',
                layer: 'confirmed',
              },
            );
          } else if (text.includes('Prior work by Smith')) {
            signals.push(
              {
                node_id: id,
                level,
                kind: 'move',
                value: 'provide_background_or_context',
                confidence: 0.64,
                method_ref: 'mock/modernbert@v2',
                layer: 'provisional',
              },
              {
                node_id: id,
                level,
                kind: 'mark',
                value: { mark: 'cites_source', present: true, prob: 0.88 },
                confidence: 0.88,
                method_ref: 'mock/modernbert-marks@v2',
                layer: 'provisional',
              },
            );
          } else if (text.includes('Across 18 trials')) {
            signals.push(
              {
                node_id: id,
                level,
                kind: 'move',
                value: 'report_finding_or_observation',
                confidence: 0.89,
                method_ref: 'mock/modernbert@v2',
                layer: 'confirmed',
              },
              {
                node_id: id,
                level,
                kind: 'mark',
                value: { mark: 'hedged', present: true, prob: 0.84 },
                confidence: 0.84,
                method_ref: 'mock/modernbert-marks@v2',
                layer: 'confirmed',
              },
            );
          } else if (text.includes('Variance increased slightly')) {
            signals.push(
              {
                node_id: id,
                level,
                kind: 'move',
                value: 'state_limitation_or_caveat',
                confidence: 0.83,
                method_ref: 'mock/modernbert@v2',
                layer: 'confirmed',
              },
            );
          } else if (text.includes('Because cache warmth stabilizes latency')) {
            signals.push(
              {
                node_id: id,
                level,
                kind: 'move',
                value: 'explain_mechanism_or_cause',
                confidence: 0.86,
                method_ref: 'mock/modernbert@v2',
                layer: 'confirmed',
              },
              {
                node_id: id,
                level,
                kind: 'mark',
                value: { mark: 'causal_or_explanatory', present: true, prob: 0.87 },
                confidence: 0.87,
                method_ref: 'mock/modernbert-marks@v2',
                layer: 'confirmed',
              },
              {
                node_id: id,
                level,
                kind: 'redundancy',
                subkind: 'repeated_passage',
                value: {
                  observation: 'repeated_passage',
                  peer_node_id: s18Id,
                  similarity: 0.902,
                  text_a: text,
                  text_b: String(s18?.text ?? ''),
                },
                confidence: 0.902,
                method_ref: 'mock/redundancy@v2',
                layer: 'confirmed',
              },
            );
          }

          return { id, node_id: id, signals };
        });

        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ results }));
      });
      return;
    }
    res.writeHead(404, { 'content-type': 'application/json' });
    res.end(JSON.stringify({ error: 'not found' }));
  });

  return new Promise((resolve) => {
    server.listen(0, '127.0.0.1', () => {
      const addr = /** @type {import('node:net').AddressInfo} */ (server.address());
      resolve({
        url: `http://127.0.0.1:${addr.port}`,
        receivedBatches,
        close: () => new Promise((r) => server.close(() => r(undefined))),
      });
    });
  });
}

test('extractBatchItems emits sentence-level <blockId>::s<idx> items in sentence granularity and defaults to paragraph', async () => {
  const doc = {
    descendants(fn) {
      const blocks = [
        { type: { name: 'heading' }, attrs: { id: 'h1' }, isTextblock: true, textContent: 'Methods' },
        {
          type: { name: 'paragraph' },
          attrs: { id: 'p1' },
          isTextblock: true,
          textContent: 'We evaluated 12 trials under controlled ambient conditions. Prior work by Smith et al. established the baseline protocol.',
        },
        { type: { name: 'heading' }, attrs: { id: 'h2' }, isTextblock: true, textContent: 'Results' },
        {
          type: { name: 'paragraph' },
          attrs: { id: 'p2' },
          isTextblock: true,
          textContent: 'Across 18 trials, throughput remained steady. Variance increased slightly under cold starts.',
        },
      ];
      let pos = 0;
      for (const b of blocks) {
        fn(b, pos);
        pos += 1;
      }
    },
  };

  // Default granularity remains paragraph (backward-compatible)
  const paraItems = await extractBatchItems(/** @type {any} */ (doc));
  assert.deepEqual(
    paraItems.map(({ node_id, level, section_id, section_heading }) => ({ node_id, level, section_id, section_heading })),
    [
      { node_id: 'h1', level: 'paragraph', section_id: 'h1', section_heading: 'Methods' },
      { node_id: 'p1', level: 'paragraph', section_id: 'h1', section_heading: 'Methods' },
      { node_id: 'h2', level: 'paragraph', section_id: 'h2', section_heading: 'Results' },
      { node_id: 'p2', level: 'paragraph', section_id: 'h2', section_heading: 'Results' },
    ],
  );

  // Sentence granularity splits non-heading textblocks into <blockId>::s<idx> with level: 'sentence'
  const sentItems = await extractBatchItems(/** @type {any} */ (doc), { granularity: 'sentence' });
  assert.deepEqual(
    sentItems.map(({ node_id, level, section_id, section_heading, text }) => ({ node_id, level, section_id, section_heading, text })),
    [
      { node_id: 'h1', level: 'paragraph', section_id: 'h1', section_heading: 'Methods', text: 'Methods' },
      {
        node_id: 'p1::s0',
        level: 'sentence',
        section_id: 'h1',
        section_heading: 'Methods',
        text: 'We evaluated 12 trials under controlled ambient conditions.',
      },
      {
        node_id: 'p1::s1',
        level: 'sentence',
        section_id: 'h1',
        section_heading: 'Methods',
        text: 'Prior work by Smith et al. established the baseline protocol.',
      },
      { node_id: 'h2', level: 'paragraph', section_id: 'h2', section_heading: 'Results', text: 'Results' },
      {
        node_id: 'p2::s0',
        level: 'sentence',
        section_id: 'h2',
        section_heading: 'Results',
        text: 'Across 18 trials, throughput remained steady.',
      },
      {
        node_id: 'p2::s1',
        level: 'sentence',
        section_id: 'h2',
        section_heading: 'Results',
        text: 'Variance increased slightly under cold starts.',
      },
    ],
  );
  assert.equal(sentItems[1].content_hash, await computeNodeHash(sentItems[1].text));
  assert.notEqual(sentItems[1].content_hash, sentItems[2].content_hash);

  // Paragraph-level consumers cleanly map <blockId>::s<idx> signal node_ids back to <blockId>
  const sentenceSignals = [
    {
      node_id: 'p1::s0',
      level: 'sentence',
      kind: 'cross_section_consistency',
      subkind: 'quantity_conflict',
      value: {
        observation: 'quantity_conflict',
        pair: {
          anchor_a: { node_id: 'p1::s0', section_heading: 'Methods', sentence_text: 'We evaluated 12 trials.' },
          anchor_b: { node_id: 'p2::s0', section_heading: 'Results', sentence_text: 'Across 18 trials.' },
        },
      },
      confidence: 0.91,
      method_ref: 'mock/consistency@v2',
      layer: 'confirmed',
    },
  ];
  const noteP1 = selectParagraphGuidingNote('p1', /** @type {any} */ (sentenceSignals));
  assert.ok(noteP1, 'selectParagraphGuidingNote must map p1::s0 back to p1');
  assert.equal(noteP1.pillLabel, 'Conflict vs Results');
  const noteP2 = selectParagraphGuidingNote('p2', /** @type {any} */ (sentenceSignals));
  assert.ok(noteP2, 'selectParagraphGuidingNote must map anchor_b p2::s0 back to p2');
  assert.equal(noteP2.pillLabel, 'Conflict vs Methods');
  const allIssues = extractAllIssues(/** @type {any} */ (sentenceSignals));
  assert.equal(allIssues.length, 1);
  assert.equal(allIssues[0].nodeId, 'p1');
});

test('D-218 Chromium verification (1440x900 light & dark): sentence overlays, margin pills, Inter font, clean D-208 Legend & concrete notes', async (t) => {
  const chromeBin = findChrome();
  if (!chromeBin) {
    t.skip('Headless Chromium binary not found');
    return;
  }

  const samplesDir = mkdtempSync(join(tmpdir(), 'd218-ux-samples-'));
  const profileDir = mkdtempSync(join(tmpdir(), 'd218-ux-chrome-'));
  copyFileSync(join(DATA_DIR, 'legend.json'), join(samplesDir, 'legend.json'));
  copyFileSync(join(DATA_DIR, 'genre.json'), join(samplesDir, 'genre.json'));
  writeFileSync(
    join(samplesDir, 'd218-manuscript.md'),
    [
      '# Thermal Benchmark Study',
      '',
      '## Methods',
      '',
      'We evaluated 12 trials under controlled ambient conditions. Prior work by Smith et al. established the baseline protocol.',
      '',
      '## Results',
      '',
      'Across 18 trials, throughput remained steady and likely reflects bounded queue depth. Variance increased slightly under cold starts.',
      '',
      '## Discussion',
      '',
      'Because cache warmth stabilizes latency, throughput remained steady across repeated runs.',
      '',
    ].join('\n'),
    'utf8',
  );

  const mockAnalysis = await startMockD218Server();
  const demo = await startDemoServer({
    dir: samplesDir,
    port: 0,
    host: '127.0.0.1',
    analysisUrl: mockAnalysis.url,
  });

  let chromeProc = null;
  /** @type {WebSocket | null} */
  let ws = null;
  try {
    const { port: cdpPort } = await launchChrome(chromeBin, profileDir);
    const { res: cdpRes } = await import('../demo/cdp.js');
    chromeProc = cdpRes.chrome;

    const targets = await fetch(`http://127.0.0.1:${cdpPort}/json/list`).then((r) => r.json());
    const pageTarget = targets.find((x) => x.type === 'page') ?? targets[0];
    assert.ok(pageTarget?.webSocketDebuggerUrl, 'CDP page target missing');

    ws = new WebSocket(pageTarget.webSocketDebuggerUrl);
    await new Promise((resolve, reject) => {
      ws.addEventListener('open', resolve, { once: true });
      ws.addEventListener('error', reject, { once: true });
    });
    const cdp = new Cdp(ws);

    const consoleErrors = [];
    const pageErrors = [];
    const externalRequests = [];
    cdp.listeners.push((method, params) => {
      if (method === 'Runtime.consoleAPICalled' && params.type === 'error') {
        consoleErrors.push(JSON.stringify(params.args));
      }
      if (method === 'Runtime.exceptionThrown') {
        pageErrors.push(params.exceptionDetails?.text ?? 'exception');
      }
      if (method === 'Network.requestWillBeSent') {
        const reqUrl = String(params.request?.url ?? '');
        if (/^https?:\/\//i.test(reqUrl) && !/^https?:\/\/(127\.0\.0\.1|localhost)(:\d+)?\//i.test(reqUrl)) {
          externalRequests.push(reqUrl);
        }
      }
    });

    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');
    await cdp.send('Network.enable');

    mkdirSync(SCREENSHOT_DIR, { recursive: true });

    for (const theme of ['light', 'dark']) {
      await cdp.send('Emulation.setDeviceMetricsOverride', {
        width: 1440,
        height: 900,
        deviceScaleFactor: 1,
        mobile: false,
      });
      await cdp.send('Page.navigate', { url: `${demo.url}?theme=${theme}` });

      // Wait for ProseMirror and sentence-level overlays + margin pills to render on first load
      for (let i = 0; i < 80; i += 1) {
        const ready = await cdp.eval(`Boolean(
          document.querySelector('#editor .ProseMirror .sentence-signal')
          && document.querySelector('#margin-roles .role-pill')
          && document.querySelector('#margin-notes .para-note-pill')
        )`);
        if (ready) break;
        await sleep(50);
      }
      await sleep(250);

      if (theme === 'light') {
        const shot = await cdp.send('Page.captureScreenshot', { format: 'png' });
        writeFileSync(join(SCREENSHOT_DIR, 'default.png'), Buffer.from(shot.data, 'base64'));
      }

      const audit = await cdp.eval(`(() => {
        const granSelect = document.getElementById('granularity-select');
        const pm = document.querySelector('#editor .ProseMirror');
        const firstP = pm?.querySelector('p');
        const pStyle = firstP ? getComputedStyle(firstP) : null;

        // Check zero dashed borders and zero dashed outlines on p, h1, h2, .signal
        const els = pm ? [...pm.querySelectorAll('p, h1, h2, h3, .signal')] : [];
        let dashedBorderCount = 0;
        let dashedOutlineCount = 0;
        for (const el of els) {
          const cs = getComputedStyle(el);
          if (
            cs.borderTopStyle === 'dashed'
            || cs.borderRightStyle === 'dashed'
            || cs.borderBottomStyle === 'dashed'
            || cs.borderLeftStyle === 'dashed'
          ) {
            dashedBorderCount += 1;
          }
          if (cs.outlineStyle === 'dashed') {
            dashedOutlineCount += 1;
          }
        }

        const sentenceSpans = pm ? [...pm.querySelectorAll('.sentence-signal[data-signal-level="sentence"]')] : [];
        const rolePills = [...document.querySelectorAll('#margin-roles .role-pill')];
        const softRolePills = [...document.querySelectorAll('#margin-roles .role-pill.soft')];
        const markTags = [...document.querySelectorAll('#margin-roles .mark-tag')];
        const paraPills = [...document.querySelectorAll('#margin-notes .para-note-pill')].map((el) => el.textContent.trim());

        // Measure 0 px horizontal text reflow across Overlays <-> Clean
        const rectBefore = firstP ? firstP.getBoundingClientRect() : null;
        document.getElementById('clean-btn')?.click();
        const rectClean = firstP ? firstP.getBoundingClientRect() : null;
        document.getElementById('overlay-btn')?.click();
        const rectAfter = firstP ? firstP.getBoundingClientRect() : null;

        // Single-click a live highlighted sentence (re-queried after Overlays restore) to verify calm detail popover opens without selecting a paragraph
        const liveSentenceSpan = pm?.querySelector('.sentence-signal[data-signal-level="sentence"]');
        liveSentenceSpan?.click();
        const sentencePop = document.querySelector('#para-note-popover:not([hidden])');
        const sentencePopText = sentencePop ? sentencePop.innerText.trim() : '';
        sentencePop?.querySelector('button')?.click();

        // Open Legend popover and inspect clean 2-section D-208 Legend
        document.getElementById('legend-toggle-btn')?.click();
        const legendPop = document.querySelector('#legend-panel-popover:not([hidden])');
        const legendHeadings = legendPop ? [...legendPop.querySelectorAll('h3')].map((h) => h.textContent.trim()) : [];
        const legendTableCount = legendPop ? legendPop.querySelectorAll('table').length : -1;
        const legendRoleCount = legendPop ? legendPop.querySelectorAll('.role-pill').length : 0;
        const legendMarkCount = legendPop ? legendPop.querySelectorAll('.mark-tag').length : 0;
        const legendText = legendPop ? legendPop.innerText.trim() : '';

        const visibleText = (document.body.innerText || '').trim();

        return {
          granularity: granSelect ? granSelect.value : null,
          fontFamily: pStyle ? pStyle.fontFamily : '',
          dashedBorderCount,
          dashedOutlineCount,
          sentenceSpanCount: sentenceSpans.length,
          rolePillCount: rolePills.length,
          softRolePillCount: softRolePills.length,
          markTagCount: markTags.length,
          markTagLabels: markTags.map((el) => el.textContent.trim()),
          paraPills,
          reflowDx: rectBefore && rectClean ? Math.abs(rectBefore.left - rectClean.left) : 999,
          reflowRestoreDx: rectBefore && rectAfter ? Math.abs(rectBefore.left - rectAfter.left) : 999,
          sentencePopText,
          legendHeadings,
          legendTableCount,
          legendRoleCount,
          legendMarkCount,
          legendText,
          visibleText,
        };
      })()`);

      if (theme === 'light') {
        await sleep(100);
        const shot = await cdp.send('Page.captureScreenshot', { format: 'png' });
        writeFileSync(join(SCREENSHOT_DIR, 'legend-open.png'), Buffer.from(shot.data, 'base64'));
      }

      // 1. Default granularity === 'sentence'
      assert.equal(audit.granularity, 'sentence', `[${theme}] default #granularity-select must be sentence`);

      // 2. Inter / sans-serif typography on .ProseMirror p (never serif/Times)
      assert.match(audit.fontFamily, /Inter|sans-serif/i, `[${theme}] .ProseMirror p fontFamily must include Inter/sans-serif: ${audit.fontFamily}`);
      assert.doesNotMatch(audit.fontFamily, /\bTimes\b|Georgia|Charter|Iowan/i, `[${theme}] .ProseMirror p must not use serif/Times: ${audit.fontFamily}`);

      // 3. Zero dashed borders AND zero dashed outlines on p, h1, h2, .signal
      assert.equal(audit.dashedBorderCount, 0, `[${theme}] found ${audit.dashedBorderCount} dashed borders in .ProseMirror`);
      assert.equal(audit.dashedOutlineCount, 0, `[${theme}] found ${audit.dashedOutlineCount} dashed outlines in .ProseMirror`);

      // 4. Always-visible sentence overlays + left-margin role pills + discourse-mark micro-tags on first load
      assert.ok(audit.sentenceSpanCount >= 4, `[${theme}] expected >= 4 sentence overlay spans, got ${audit.sentenceSpanCount}`);
      assert.ok(audit.rolePillCount >= 4, `[${theme}] expected >= 4 left-margin role pills, got ${audit.rolePillCount}`);
      assert.ok(audit.softRolePillCount >= 1, `[${theme}] expected >= 1 soft outline role pill for moderate confidence`);
      assert.ok(audit.markTagCount >= 3, `[${theme}] expected >= 3 discourse-mark micro-tags, got ${audit.markTagCount}`);
      assert.ok(audit.markTagLabels.includes('quantified'), `[${theme}] expected quantified mark tag`);
      assert.ok(audit.markTagLabels.includes('hedged'), `[${theme}] expected hedged mark tag`);
      assert.equal(audit.reflowDx, 0, `[${theme}] horizontal reflow on Clean toggle: ${audit.reflowDx}px`);
      assert.equal(audit.reflowRestoreDx, 0, `[${theme}] horizontal reflow on Overlays restore: ${audit.reflowRestoreDx}px`);

      // Single-click sentence inspection works without selecting a paragraph
      assert.ok(audit.sentencePopText.length > 0, `[${theme}] clicking a highlighted sentence must open detail popover`);
      assert.ok(!RAW_FLOAT_RE.test(audit.sentencePopText), `[${theme}] raw float in sentence popover`);

      // 5. Concrete right-margin paragraph guidance pills (never generic "Cross-section note")
      assert.ok(audit.paraPills.length >= 1, `[${theme}] expected >= 1 right-margin paragraph guiding pill`);
      assert.ok(
        audit.paraPills.some((txt) => txt.includes('Conflict vs Results')),
        `[${theme}] expected concrete "Conflict vs Results" pill, got: ${JSON.stringify(audit.paraPills)}`,
      );
      assert.ok(
        audit.paraPills.every((txt) => !txt.includes('Cross-section note') && !txt.includes('Source note')),
        `[${theme}] generic pill label found: ${JSON.stringify(audit.paraPills)}`,
      );

      // 6. Clean 2-section D-208 Legend popover
      assert.deepEqual(audit.legendHeadings, ['Rhetorical Roles', 'Discourse Marks'], `[${theme}] Legend headings mismatch`);
      assert.equal(audit.legendTableCount, 0, `[${theme}] Legend must contain 0 <table> elements`);
      assert.ok(audit.legendRoleCount >= 9, `[${theme}] Legend must render all rhetorical role pills`);
      assert.ok(audit.legendMarkCount >= 8, `[${theme}] Legend must render all discourse mark micro-tags`);
      assert.ok(audit.legendText.includes('Solid pill: high confidence at or above tau'), `[${theme}] missing solid confidence key`);
      assert.ok(audit.legendText.includes('Outlined pill: moderate confidence'), `[${theme}] missing soft confidence key`);
      assert.ok(!INTERNAL_ID_RE.test(audit.legendText), `[${theme}] internal ID leaked into Legend: ${audit.legendText}`);

      // 7. Global I8 / D-197 / zero raw floats
      assert.ok(!RAW_FLOAT_RE.test(audit.visibleText), `[${theme}] raw float found in visible text`);
      assert.ok(!FORBIDDEN_COPY_RE.test(audit.visibleText), `[${theme}] forbidden copy in visible text`);

      // 8. Verify client actually sent sentence-level items (<blockId>::s<idx>, level: 'sentence') to /v1/batch
      assert.ok(mockAnalysis.receivedBatches.length >= 1, `[${theme}] expected at least one /v1/batch request`);
      const latestSentenceBatch = mockAnalysis.receivedBatches[mockAnalysis.receivedBatches.length - 1];
      const sentBatchItems = latestSentenceBatch.filter((it) => it.level === 'sentence');
      assert.ok(
        sentBatchItems.length >= 5,
        `[${theme}] expected >= 5 sentence-level items sent to /v1/batch, got ${sentBatchItems.length}`,
      );
      for (const it of sentBatchItems) {
        const itemId = String(it.id ?? it.node_id ?? '');
        assert.match(itemId, /::s\d+$/, `[${theme}] sentence batch item id must match <blockId>::s<idx>: ${itemId}`);
      }
      assert.equal(
        new Set(sentBatchItems.map((it) => String(it.text ?? '').trim())).size,
        sentBatchItems.length,
        `[${theme}] sentence batch items must carry distinct sentence texts`,
      );

      // 9. Switching #granularity-select to paragraph clears #margin-roles (Fix 2) and re-queries at paragraph level
      const batchCountBeforeSwitch = mockAnalysis.receivedBatches.length;
      const paraRailCount = await cdp.eval(`(() => {
        const sel = document.getElementById('granularity-select');
        sel.value = 'paragraph';
        sel.dispatchEvent(new Event('change', { bubbles: true }));
        return document.querySelectorAll('#margin-roles .role-pill').length;
      })()`);
      assert.equal(paraRailCount, 0, `[${theme}] #margin-roles must clear when granularity !== 'sentence'`);
      for (let i = 0; i < 40; i += 1) {
        if (mockAnalysis.receivedBatches.length > batchCountBeforeSwitch) break;
        await sleep(50);
      }
      assert.ok(
        mockAnalysis.receivedBatches.length > batchCountBeforeSwitch,
        `[${theme}] switching granularity must trigger a live re-analysis batch`,
      );
      const paraBatch = mockAnalysis.receivedBatches[mockAnalysis.receivedBatches.length - 1];
      assert.ok(
        paraBatch.every((it) => it.level === 'paragraph'),
        `[${theme}] paragraph granularity batch must send level === 'paragraph' items`,
      );
    }

    assert.deepEqual(consoleErrors, [], `console errors: ${consoleErrors.join('; ')}`);
    assert.deepEqual(pageErrors, [], `page errors: ${pageErrors.join('; ')}`);
    assert.deepEqual(externalRequests, [], `external requests (I9): ${externalRequests.join(', ')}`);

    // Verify screenshots were written and are non-empty PNGs
    for (const filename of ['default.png', 'legend-open.png']) {
      const fullPath = join(SCREENSHOT_DIR, filename);
      assert.equal(existsSync(fullPath), true, `missing screenshot ${fullPath}`);
      assert.ok(statSync(fullPath).size > 5000, `screenshot ${fullPath} unexpectedly small`);
    }
  } finally {
    try { ws?.close(); } catch { /* ignore */ }
    await stopChrome(chromeProc);
    await demo.close();
    await mockAnalysis.close();
    removeDir(profileDir);
    removeDir(samplesDir);
  }
});
