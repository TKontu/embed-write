// @ts-check
// R313/A952 (D-216 Milestone N1): Headless Chromium verification of the calm
// embed-write-demo-grade web shell at 1440x900 (desktop) and 390x844 (mobile)
// in both light and dark modes.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { copyFileSync, mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Cdp, findChrome, launchChrome, removeDir, sleep, stopChrome } from '../demo/cdp.js';
import { startDemoServer } from '../demo/server.js';

const DATA_DIR = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const RAW_FLOAT_RE = /\b0\.\d{3,}/;
const FORBIDDEN_COPY_RE = /\b(?:Unlabeled passage|synthetic samples|fillers?|cuttable|must[- ]fix|should[- ](?:cut|trim|delete|remove|rewrite))\b/i;

/**
 * Start a lightweight loopback mock analysis server implementing /v1/health, /v1/status, /v1/batch.
 */
function startMockAnalysisServer() {
  /** @type {Array<{ url: string, body: any, at: number }>} */
  const batchRequests = [];
  const server = http.createServer((req, res) => {
    const url = req.url ?? '/';
    if (req.method === 'GET' && (url === '/v1/health' || url === '/v1/status')) {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({
        ok: true,
        enabled: true,
        sources_attached: false,
        active_flags: ['moves', 'redundancy', 'cross_section_consistency', 'section_pacing'],
      }));
      return;
    }
    if (req.method === 'POST' && url === '/v1/batch') {
      let raw = '';
      req.on('data', (c) => { raw += c; });
      req.on('end', () => {
        const parsed = JSON.parse(raw || '{}');
        batchRequests.push({ url, body: parsed, at: Date.now() });
        const items = Array.isArray(parsed) ? parsed : (Array.isArray(parsed.items) ? parsed.items : []);
        const p1 = items[0]?.id ?? items[0]?.node_id ?? 'p1';
        const p2 = items[1]?.id ?? items[1]?.node_id ?? 'p2';
        const results = items.map((item, idx) => {
          const id = item.id ?? item.node_id ?? `b${idx}`;
          const signals = [
            {
              node_id: id,
              level: 'paragraph',
              kind: 'move',
              value: { role: idx === 0 ? 'background' : 'finding', confidence: 0.874 },
              confidence: 0.874,
              method_ref: 'mock/move@v1',
              layer: 'confirmed',
            },
          ];
          if (idx === 0 && items.length >= 2) {
            signals.push({
              node_id: id,
              level: 'paragraph',
              kind: 'redundancy',
              subkind: 'repeated_passage',
              value: {
                observation: 'repeated_passage',
                peer_node_id: p2,
                similarity: 0.912,
                text_a: item.text,
                text_b: items[1].text,
              },
              confidence: 0.912,
              method_ref: 'mock/redundancy@v1',
              layer: 'confirmed',
            });
            signals.push({
              node_id: id,
              level: 'paragraph',
              kind: 'section_pacing',
              subkind: 'section_pacing_envelope',
              value: {
                observation: 'section_pacing_envelope',
                metric: 'word_count',
                direction: 'above_envelope',
                observed: 140,
                low_bound: 40,
                high_bound: 110,
              },
              confidence: 0.841,
              method_ref: 'mock/pacing@v1',
              layer: 'confirmed',
            });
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
        batchRequests,
        close: () => new Promise((r) => server.close(() => r(undefined))),
      });
    });
  });
}

test('D-216 N1 calm web shell passes Chromium checks (1440x900 & 390x844, light & dark, writing mode)', async (t) => {
  const chromeBin = findChrome();
  if (!chromeBin) {
    t.skip('Headless Chromium binary not found');
    return;
  }

  const samplesDir = mkdtempSync(join(tmpdir(), 'd216-n1-samples-'));
  const profileDir = mkdtempSync(join(tmpdir(), 'd216-n1-chrome-'));
  copyFileSync(join(DATA_DIR, 'legend.json'), join(samplesDir, 'legend.json'));
  copyFileSync(join(DATA_DIR, 'genre.json'), join(samplesDir, 'genre.json'));
  writeFileSync(
    join(samplesDir, 'calm-draft.md'),
    [
      '# Study Overview',
      '',
      'Thermal conductivity remained stable across all twenty trials in Fig. 1. Measurements used calibrated sensors.',
      '',
      'Thermal conductivity remained stable across all twenty trials in Fig. 1. Independent checks agreed closely.',
      '',
    ].join('\n'),
    'utf8',
  );

  const mockAnalysis = await startMockAnalysisServer();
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

    const matrix = [
      { label: 'desktop-light', width: 1440, height: 900, theme: 'light' },
      { label: 'desktop-dark', width: 1440, height: 900, theme: 'dark' },
      { label: 'mobile-light', width: 390, height: 844, theme: 'light' },
      { label: 'mobile-dark', width: 390, height: 844, theme: 'dark' },
    ];

    for (const cfg of matrix) {
      await cdp.send('Emulation.setDeviceMetricsOverride', {
        width: cfg.width,
        height: cfg.height,
        deviceScaleFactor: 1,
        mobile: cfg.width < 600,
      });
      await cdp.send('Page.navigate', { url: `${demo.url}?theme=${cfg.theme}` });

      // Wait for ProseMirror and initial live batch to settle
      for (let i = 0; i < 60; i += 1) {
        const ready = await cdp.eval(`Boolean(document.querySelector('#editor .ProseMirror p'))`);
        if (ready) break;
        await sleep(50);
      }
      await sleep(300);

      const audit = await cdp.eval(`(() => {
        const bar = document.querySelector('header.bar, #bar');
        const paper = document.querySelector('#editor, .paper');
        const pm = document.querySelector('#editor .ProseMirror');
        const barRect = bar ? bar.getBoundingClientRect() : null;
        const paperRect = paper ? paper.getBoundingClientRect() : null;
        const pmRectBefore = pm ? pm.getBoundingClientRect() : null;
        const firstPBefore = pm?.querySelector('p')?.getBoundingClientRect() ?? null;

        // Visible text check
        const visibleText = (document.body.innerText || '').trim();

        // Deleted legacy chrome elements must be absent
        const legacyIds = ['doc-warning', 'placement-limits', 'analysis-flags-notice', 'document-io-bar-host'];
        const presentLegacy = legacyIds.filter((id) => Boolean(document.getElementById(id)));
        const hasInsertBar = Boolean(document.querySelector('.insert-bar, [data-insert-bar]'));

        // Margin pills per paragraph check
        const pills = [...document.querySelectorAll('.para-note-pill')];
        const byPara = {};
        for (const pill of pills) {
          const pid = pill.dataset.nodeId || 'unknown';
          byPara[pid] = (byPara[pid] || 0) + 1;
        }
        const maxPillsPerPara = Object.values(byPara).reduce((a, b) => Math.max(a, b), 0);

        // Toggle Clean / Overlays and measure paper reflow
        const cleanBtn = document.getElementById('clean-btn');
        const overlayBtn = document.getElementById('overlay-btn');
        if (cleanBtn) cleanBtn.click();
        else if (overlayBtn) overlayBtn.click();
        const pmRectAfter = pm ? pm.getBoundingClientRect() : null;
        const firstPAfter = pm?.querySelector('p')?.getBoundingClientRect() ?? null;
        // Restore Overlays
        if (overlayBtn) overlayBtn.click();

        // Open first margin pill popover if present and check for <del>
        let delCountInPopover = 0;
        let popoverText = '';
        if (pills[0]) {
          pills[0].click();
          const pop = document.querySelector('.para-note-popover:not([hidden])');
          if (pop) {
            delCountInPopover = pop.querySelectorAll('del').length;
            popoverText = pop.innerText || '';
          }
        }

        return {
          barHeight: barRect ? barRect.height : 999,
          paperTop: paperRect ? paperRect.top : 999,
          overflowX: Math.max(0, document.documentElement.scrollWidth - window.innerWidth),
          visibleText,
          presentLegacy,
          hasInsertBar,
          pillCount: pills.length,
          maxPillsPerPara,
          delCountInPopover,
          popoverText,
          reflowDx: firstPBefore && firstPAfter ? Math.abs(firstPBefore.left - firstPAfter.left) : 999,
          reflowDy: firstPBefore && firstPAfter ? Math.abs(firstPBefore.top - firstPAfter.top) : 999,
          reflowDw: pmRectBefore && pmRectAfter ? Math.abs(pmRectBefore.width - pmRectAfter.width) : 999,
          reflowDh: pmRectBefore && pmRectAfter ? Math.abs(pmRectBefore.height - pmRectAfter.height) : 999,
        };
      })()`);

      assert.ok(audit.barHeight <= 56, `[${cfg.label}] top bar height ${audit.barHeight}px > 56px`);
      assert.ok(audit.paperTop <= 110, `[${cfg.label}] paper top y=${audit.paperTop}px > 110px`);
      assert.equal(audit.overflowX, 0, `[${cfg.label}] horizontal overflow ${audit.overflowX}px`);
      assert.deepEqual(audit.presentLegacy, [], `[${cfg.label}] legacy bars still present`);
      assert.equal(audit.hasInsertBar, false, `[${cfg.label}] insert bar must be deleted`);
      assert.ok(!RAW_FLOAT_RE.test(audit.visibleText), `[${cfg.label}] raw float found in visible text`);
      assert.ok(!FORBIDDEN_COPY_RE.test(audit.visibleText), `[${cfg.label}] forbidden copy in visible text`);
      assert.ok(audit.maxPillsPerPara <= 1, `[${cfg.label}] max pills per paragraph ${audit.maxPillsPerPara} > 1`);
      assert.equal(audit.delCountInPopover, 0, `[${cfg.label}] <del> found inside peer-context popover`);
      assert.ok(!FORBIDDEN_COPY_RE.test(audit.popoverText), `[${cfg.label}] forbidden copy in popover`);
      assert.equal(audit.reflowDx, 0, `[${cfg.label}] horizontal text reflow ${audit.reflowDx}px on Clean toggle`);
      assert.equal(audit.reflowDy, 0, `[${cfg.label}] vertical text reflow ${audit.reflowDy}px on Clean toggle`);
      assert.equal(audit.reflowDw, 0, `[${cfg.label}] paper width reflow ${audit.reflowDw}px on Clean toggle`);
      assert.equal(audit.reflowDh, 0, `[${cfg.label}] paper height reflow ${audit.reflowDh}px on Clean toggle`);
    }

    // Writing-mode live typing check on desktop-light: 0 mid-sentence fetches, 1 fetch after completion + debounce
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: 1440,
      height: 900,
      deviceScaleFactor: 1,
      mobile: false,
    });
    await cdp.send('Page.navigate', { url: `${demo.url}?theme=light` });
    for (let i = 0; i < 60; i += 1) {
      const ready = await cdp.eval(`Boolean(document.querySelector('#editor .ProseMirror p'))`);
      if (ready) break;
      await sleep(50);
    }
    await sleep(300);

    const beforeTypingCount = mockAnalysis.batchRequests.length;
    await cdp.eval(`(() => {
      const pm = document.querySelector('#editor .ProseMirror');
      const p = pm.querySelectorAll('p')[1] || pm.querySelector('p');
      p.focus();
      const range = document.createRange();
      range.selectNodeContents(p);
      range.collapse(false);
      const sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
    })()`);

    // Type an incomplete sentence mid-sentence
    await cdp.send('Input.insertText', { text: ' Typing an incomplete clause without punctuation' });
    await sleep(500);
    assert.equal(
      mockAnalysis.batchRequests.length,
      beforeTypingCount,
      'mid-sentence typing must trigger 0 /v1/batch requests',
    );

    // Complete sentence with punctuation + space -> single sealed batch after 350ms debounce
    await cdp.send('Input.insertText', { text: '. ' });
    await sleep(550);
    assert.equal(
      mockAnalysis.batchRequests.length,
      beforeTypingCount + 1,
      'completing sentence with punctuation + space must trigger exactly 1 /v1/batch request',
    );

    assert.deepEqual(consoleErrors, [], `console errors: ${consoleErrors.join('; ')}`);
    assert.deepEqual(pageErrors, [], `page errors: ${pageErrors.join('; ')}`);
    assert.deepEqual(externalRequests, [], `external requests (I9): ${externalRequests.join(', ')}`);
  } finally {
    try { ws?.close(); } catch { /* ignore */ }
    await stopChrome(chromeProc);
    await demo.close();
    await mockAnalysis.close();
    removeDir(profileDir);
    removeDir(samplesDir);
  }
});
