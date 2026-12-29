// @ts-check
// R313/A954 (D-216 Milestone N3 + PR #2045 follow-ups):
// Real Headless Chromium verification of:
// - 0 px added top-bar height (<= 56 px) & paper top y <= 110 px at 1440x900 & 390x844 (light & dark)
// - Sources drawer strictly hidden when no --sources attached; populated cleanly with 0 raw floats when attached
// - Export drawer wired to POST /api/analysis/export-context with Copy JSON + Download .json
// - "Mark intentional" (RD-03) from paragraph guiding-note popover (0 px reflow, persists across reload)
//   and nested val.pair.anchor_b.sentence_text rendering with 0 <del> tags (D-213)
// - Selection-only Mod+Shift+P word-diff proposal modal (non-mutating until Accept, I7 /api/edit-log provenance)
// - 0 console errors, 0 uncaught page errors, 0 external network requests (I9), clean teardown.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { copyFileSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Cdp, findChrome, launchChrome, removeDir, sleep, stopChrome } from '../demo/cdp.js';
import { startDemoServer } from '../demo/server.js';

const DATA_DIR = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const RAW_FLOAT_RE = /\b0\.\d{3,}/;
const FORBIDDEN_COPY_RE = /\b(?:Unlabeled passage|synthetic samples|fillers?|cuttable|must[- ]fix|should[- ](?:cut|trim|delete|remove|rewrite))\b/i;

/**
 * Start a loopback mock analysis server implementing /v1/health, /v1/status, /v1/batch, /v1/export-context.
 * @param {{ sourcesAttached: boolean }} opts
 */
function startMockAnalysisServer({ sourcesAttached }) {
  /** @type {Array<{ url: string, body: any }>} */
  const batchRequests = [];
  /** @type {Array<{ url: string, body: any }>} */
  const exportRequests = [];

  const server = http.createServer((req, res) => {
    const url = req.url ?? '/';
    if (req.method === 'GET' && (url === '/v1/health' || url === '/v1/status')) {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({
        ok: true,
        enabled: true,
        sources_attached: sourcesAttached,
        active_flags: sourcesAttached
          ? ['moves', 'redundancy', 'cross_section_consistency', 'source_coverage']
          : ['moves', 'redundancy', 'cross_section_consistency'],
      }));
      return;
    }
    if (req.method === 'POST' && url === '/v1/export-context') {
      let raw = '';
      req.on('data', (c) => { raw += c; });
      req.on('end', () => {
        const parsed = JSON.parse(raw || '{}');
        exportRequests.push({ url, body: parsed });
        const envelope = {
          schema: 'stw.llm_context/v1',
          format: 'format_signals_for_llm_context',
          signal_count: Array.isArray(parsed.signals) ? parsed.signals.length : 0,
          signals: Array.isArray(parsed.signals) ? parsed.signals : [],
        };
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify(envelope));
      });
      return;
    }
    if (req.method === 'POST' && url === '/v1/batch') {
      let raw = '';
      req.on('data', (c) => { raw += c; });
      req.on('end', () => {
        const parsed = JSON.parse(raw || '{}');
        batchRequests.push({ url, body: parsed });
        const items = Array.isArray(parsed) ? parsed : (Array.isArray(parsed.items) ? parsed.items : []);
        const p1 = items[1]?.node_id ?? items[0]?.node_id ?? 'p1';
        const p2 = items[2]?.node_id ?? items[1]?.node_id ?? 'p2';
        const results = items.map((item, idx) => {
          const id = item.id ?? item.node_id ?? `b${idx}`;
          /** @type {any[]} */
          const signals = [
            {
              node_id: id,
              level: 'paragraph',
              kind: 'move',
              value: { role: idx === 1 ? 'background' : 'finding' },
              confidence: 0.874,
              method_ref: 'mock/move@v1',
              layer: 'confirmed',
            },
          ];
          if (id === p1 && p2 && p2 !== p1) {
            // Nested val.pair.anchor_b (PR #2045 Minor 2)
            signals.push({
              node_id: p1,
              level: 'paragraph',
              kind: 'cross_section_consistency',
              subkind: 'quantity_conflict',
              value: {
                observation: 'quantity_conflict',
                pair: {
                  anchor_a: {
                    node_id: p1,
                    section_id: 'sec-1',
                    section_heading: 'Methods',
                    sentence_text: 'We measured 12 samples in the control group.',
                    context_text: item.text,
                  },
                  anchor_b: {
                    node_id: p2,
                    section_id: 'sec-2',
                    section_heading: 'Results',
                    sentence_text: 'Results report 18 samples in the control group.',
                    context_text: items[2]?.text ?? 'Results report 18 samples in the control group.',
                  },
                },
              },
              confidence: 0.912,
              method_ref: 'mock/consistency@v2',
              layer: 'confirmed',
            });
            signals.push({
              node_id: p1,
              level: 'paragraph',
              kind: 'redundancy',
              subkind: 'repeated_passage',
              value: {
                observation: 'repeated_passage',
                similarity: 0.914,
                pair: {
                  anchor_a: {
                    node_id: p1,
                    sentence_text: 'We measured 12 samples in the control group.',
                    context_text: item.text,
                  },
                  anchor_b: {
                    node_id: p2,
                    sentence_text: 'Results report 18 samples in the control group.',
                    context_text: items[2]?.text ?? 'Results report 18 samples in the control group.',
                  },
                },
              },
              confidence: 0.914,
              method_ref: 'mock/redundancy@v2',
              layer: 'confirmed',
            });
          }
          if (sourcesAttached && id === p2) {
            signals.push({
              node_id: 'src-fact-1',
              level: 'document',
              kind: 'source_coverage',
              subkind: 'partial_source_coverage',
              value: {
                observation: 'partial_source_coverage',
                fact_id: 'fact-01',
                source_id: 'lab-notes.md',
                heading: 'Control Protocol',
                fact_text: 'Control trials ran at 22 C with calibrated probes.',
                best_match_unit_id: p2,
                best_similarity: 0.8634,
                evidence: {
                  fact_id: 'fact-01',
                  source_id: 'lab-notes.md',
                  best_match_unit_id: p2,
                  best_similarity: 0.8634,
                },
              },
              confidence: 0.8634,
              method_ref: 'mock/source-coverage@v2',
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
        exportRequests,
        close: () => new Promise((r) => server.close(() => r(undefined))),
      });
    });
  });
}

test('D-216 N3 drawers, Mark intentional persistence, Mod+Shift+P diff modal & PR #2045 follow-ups in Chromium', async (t) => {
  const chromeBin = findChrome();
  if (!chromeBin) {
    t.skip('Headless Chromium binary not found');
    return;
  }

  const samplesDir = mkdtempSync(join(tmpdir(), 'd216-n3-samples-'));
  const stateDir = mkdtempSync(join(tmpdir(), 'd216-n3-state-'));
  const profileDir = mkdtempSync(join(tmpdir(), 'd216-n3-chrome-'));
  copyFileSync(join(DATA_DIR, 'legend.json'), join(samplesDir, 'legend.json'));
  copyFileSync(join(DATA_DIR, 'genre.json'), join(samplesDir, 'genre.json'));
  writeFileSync(
    join(samplesDir, 'n3-draft.md'),
    [
      '# Study Overview',
      '',
      'We measured 12 samples in the control group using calibrated sensors.',
      '',
      'Results report 18 samples in the control group across repeated runs.',
      '',
    ].join('\n'),
    'utf8',
  );

  const suppressionStorePath = join(stateDir, 'suppressions.jsonl');
  const editLogFile = join(stateDir, 'edit-log.jsonl');

  const mockNoSources = await startMockAnalysisServer({ sourcesAttached: false });
  const mockWithSources = await startMockAnalysisServer({ sourcesAttached: true });

  const demoNoSources = await startDemoServer({
    dir: samplesDir,
    port: 0,
    host: '127.0.0.1',
    analysisUrl: mockNoSources.url,
    sourcesAttached: false,
  });

  const demoFull = await startDemoServer({
    dir: samplesDir,
    port: 0,
    host: '127.0.0.1',
    analysisUrl: mockWithSources.url,
    sourcesAttached: true,
    suppressionStorePath,
    editLogFile,
    enableProposals: true,
    proposalHandler: () => ({
      generation_run_id: 'run-n3-001',
      candidate: 'We measured twelve calibrated samples in the control group using calibrated sensors.',
    }),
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

    async function waitForEditorReady() {
      for (let i = 0; i < 60; i += 1) {
        const ready = await cdp.eval(`Boolean(document.querySelector('#editor .ProseMirror p'))`);
        if (ready) break;
        await sleep(50);
      }
      await sleep(350);
    }

    // 1. Verify Sources is strictly silent/hidden when no --sources are attached
    await cdp.send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
    await cdp.send('Page.navigate', { url: `${demoNoSources.url}?theme=light` });
    await waitForEditorReady();

    const noSourcesCheck = await cdp.eval(`(() => {
      const btn = document.getElementById('sources-drawer-btn');
      const drawer = document.getElementById('drawer-sources');
      const panel = document.getElementById('source-coverage-panel');
      return {
        btnHidden: btn ? btn.hidden : true,
        drawerHidden: drawer ? drawer.hidden : true,
        panelHidden: panel ? panel.hidden : true,
      };
    })()`);
    assert.equal(noSourcesCheck.btnHidden, true, 'Sources button must be hidden when no --sources attached');
    assert.equal(noSourcesCheck.drawerHidden, true, 'Sources drawer must be hidden when no --sources attached');
    assert.equal(noSourcesCheck.panelHidden, true, 'Source coverage panel must be hidden when no --sources attached');

    // 2. Layout & 0 px added top-bar height across 1440x900 & 390x844 (light & dark) on full N3 server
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
      await cdp.send('Page.navigate', { url: `${demoFull.url}?theme=${cfg.theme}` });
      await waitForEditorReady();

      const layout = await cdp.eval(`(() => {
        const bar = document.querySelector('header.bar, #bar');
        const paper = document.querySelector('#editor, .paper');
        const visibleText = (document.body.innerText || '').trim();
        return {
          barHeight: bar ? bar.getBoundingClientRect().height : 999,
          paperTop: paper ? paper.getBoundingClientRect().top : 999,
          overflowX: Math.max(0, document.documentElement.scrollWidth - window.innerWidth),
          visibleText,
        };
      })()`);
      assert.ok(layout.barHeight <= 56, `[${cfg.label}] top bar height ${layout.barHeight}px > 56px`);
      assert.ok(layout.paperTop <= 110, `[${cfg.label}] paper top y=${layout.paperTop}px > 110px`);
      assert.equal(layout.overflowX, 0, `[${cfg.label}] horizontal overflow ${layout.overflowX}px`);
      assert.ok(!RAW_FLOAT_RE.test(layout.visibleText), `[${cfg.label}] raw float in visible text`);
      assert.ok(!FORBIDDEN_COPY_RE.test(layout.visibleText), `[${cfg.label}] forbidden copy in visible text`);
    }

    // 3. Desktop light interactive checks: Sources drawer, Export drawer, Mark intentional + reload, Mod+Shift+P modal
    await cdp.send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
    await cdp.send('Page.navigate', { url: `${demoFull.url}?theme=light` });
    await waitForEditorReady();

    // 3a. Sources drawer populated cleanly with 0 raw floats & 0 px paper reflow
    const sourcesAudit = await cdp.eval(`(() => {
      const pm = document.querySelector('#editor .ProseMirror');
      const before = pm.getBoundingClientRect();
      const btn = document.getElementById('sources-drawer-btn');
      const btnHidden = btn ? btn.hidden : true;
      btn?.click();
      const drawer = document.getElementById('drawer-sources');
      const after = pm.getBoundingClientRect();
      const text = drawer ? (drawer.innerText || '') : '';
      return {
        btnHidden,
        drawerHidden: drawer ? drawer.hidden : true,
        text,
        reflowDx: Math.abs(before.left - after.left),
        reflowDy: Math.abs(before.top - after.top),
      };
    })()`);
    assert.equal(sourcesAudit.btnHidden, false, 'Sources button must be visible when sources are attached');
    assert.equal(sourcesAudit.drawerHidden, false, 'Sources drawer must open on click');
    assert.ok(sourcesAudit.text.includes('Control trials ran at 22 C'), 'Sources drawer must show attached source fact');
    assert.ok(sourcesAudit.text.includes('86% overlap'), 'Sources drawer must format similarity as rounded percent');
    assert.ok(!RAW_FLOAT_RE.test(sourcesAudit.text), `raw float found in Sources drawer: ${sourcesAudit.text}`);
    assert.ok(!FORBIDDEN_COPY_RE.test(sourcesAudit.text), 'forbidden copy in Sources drawer');
    assert.equal(sourcesAudit.reflowDx, 0, 'Sources drawer caused horizontal paper reflow');
    assert.equal(sourcesAudit.reflowDy, 0, 'Sources drawer caused vertical paper reflow');

    // 3b. Export drawer calls POST /api/analysis/export-context, renders valid JSON with Copy + Download
    await cdp.eval(`document.getElementById('export-context-btn')?.click()`);
    for (let i = 0; i < 40; i += 1) {
      const hasPre = await cdp.eval(`Boolean(document.querySelector('#drawer-export .export-context-json'))`);
      if (hasPre) break;
      await sleep(40);
    }
    const exportAudit = await cdp.eval(`(() => {
      const drawer = document.getElementById('drawer-export');
      const pre = drawer?.querySelector('.export-context-json');
      const copyBtn = drawer?.querySelector('.export-context-copy-btn');
      const dlBtn = drawer?.querySelector('.export-context-download-btn');
      if (dlBtn) dlBtn.click();
      const statusText = drawer?.querySelector('.export-context-status')?.textContent || '';
      return {
        drawerHidden: drawer ? drawer.hidden : true,
        jsonText: pre ? (pre.textContent || '') : '',
        hasCopy: Boolean(copyBtn),
        hasDownload: Boolean(dlBtn),
        statusText,
      };
    })()`);
    assert.equal(exportAudit.drawerHidden, false, 'Export drawer must be open');
    assert.equal(exportAudit.hasCopy, true, 'Export drawer must include Copy JSON button');
    assert.equal(exportAudit.hasDownload, true, 'Export drawer must include Download .json button');
    assert.ok(mockWithSources.exportRequests.length >= 1, 'POST /api/analysis/export-context must be called');
    const parsedExport = JSON.parse(exportAudit.jsonText);
    assert.equal(parsedExport.format, 'format_signals_for_llm_context');
    assert.ok(exportAudit.statusText.includes('Downloaded'), `expected download status, got: ${exportAudit.statusText}`);
    await cdp.eval(`document.querySelector('#drawer-export .export-context-close-btn')?.click()`);

    // 3c. Nested val.pair.anchor_b.sentence_text in popover + 0 <del> tags + Mark intentional (0 px reflow + reload persistence)
    const popoverAudit = await cdp.eval(`(() => {
      const pill = document.querySelector('.para-note-pill[data-note-kind="cross_section_consistency"]');
      if (!pill) return { found: false };
      const targetNodeId = pill.dataset.nodeId;
      pill.click();
      const pop = document.querySelector('.para-note-popover:not([hidden])');
      const delCount = pop ? pop.querySelectorAll('del').length : -1;
      const text = pop ? (pop.innerText || '') : '';
      const pm = document.querySelector('#editor .ProseMirror');
      const before = pm.getBoundingClientRect();
      const markBtn = pop?.querySelector('.para-note-btn');
      markBtn?.click();
      const after = pm.getBoundingClientRect();
      const stillPresent = Boolean(document.querySelector('.para-note-pill[data-node-id="' + targetNodeId + '"][data-note-kind="cross_section_consistency"]'));
      return {
        found: true,
        targetNodeId,
        delCount,
        text,
        stillPresent,
        reflowDx: Math.abs(before.left - after.left),
        reflowDy: Math.abs(before.top - after.top),
      };
    })()`);
    assert.equal(popoverAudit.found, true, 'cross_section_consistency pill must be present');
    assert.equal(popoverAudit.delCount, 0, 'D-213: zero <del> tags in peer-comparison popover');
    assert.ok(
      popoverAudit.text.includes('Results report 18 samples in the control group.'),
      `PR #2045 Minor 2: expected anchor_b.sentence_text in popover, got: ${popoverAudit.text}`,
    );
    assert.equal(popoverAudit.stillPresent, false, 'Mark intentional must immediately suppress the guiding-note pill');
    assert.equal(popoverAudit.reflowDx, 0, 'Mark intentional caused horizontal paper reflow');
    assert.equal(popoverAudit.reflowDy, 0, 'Mark intentional caused vertical paper reflow');

    // Wait for POST /api/suppressions to flush, then reload and verify persistence
    await sleep(250);
    await cdp.send('Page.navigate', { url: `${demoFull.url}?theme=light` });
    await waitForEditorReady();

    const afterReload = await cdp.eval(`(() => {
      return Boolean(document.querySelector('.para-note-pill[data-node-id="' + ${JSON.stringify(popoverAudit.targetNodeId)} + '"][data-note-kind="cross_section_consistency"]'));
    })()`);
    assert.equal(afterReload, false, 'Mark intentional must persist across page reload');

    // 3d. Selection-only Mod+Shift+P word-diff proposal modal (non-mutating until Accept + I7 edit-log provenance)
    // First: collapsed selection -> Mod+Shift+P must NOT open modal
    await cdp.eval(`(() => {
      const p = document.querySelector('#editor .ProseMirror p');
      p.focus();
      const range = document.createRange();
      range.setStart(p.firstChild, 0);
      range.collapse(true);
      const sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
      p.dispatchEvent(new KeyboardEvent('keydown', { key: 'P', code: 'KeyP', keyCode: 80, ctrlKey: true, shiftKey: true, bubbles: true, cancelable: true }));
    })()`);
    await sleep(150);
    const collapsedModalOpen = await cdp.eval(`Boolean(document.querySelector('.proposal-mount:not([hidden])'))`);
    assert.equal(collapsedModalOpen, false, 'Mod+Shift+P must NOT open modal without selected text');

    // Now select text in first paragraph and press Mod+Shift+P
    const beforeModalText = await cdp.eval(`document.querySelector('#editor .ProseMirror p').textContent`);
    await cdp.eval(`(() => {
      const pm = document.querySelector('#editor .ProseMirror');
      const p = pm.querySelector('p');
      pm.focus();
      const range = document.createRange();
      range.selectNodeContents(p);
      const sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
      document.dispatchEvent(new Event('selectionchange'));
    })()`);
    await sleep(100);
    await cdp.send('Input.dispatchKeyEvent', {
      type: 'keyDown',
      key: 'P',
      code: 'KeyP',
      windowsVirtualKeyCode: 80,
      nativeVirtualKeyCode: 80,
      modifiers: 10, // Ctrl (2) + Shift (8)
    });
    await cdp.send('Input.dispatchKeyEvent', {
      type: 'keyUp',
      key: 'P',
      code: 'KeyP',
      windowsVirtualKeyCode: 80,
      nativeVirtualKeyCode: 80,
      modifiers: 10,
    });

    for (let i = 0; i < 60; i += 1) {
      const open = await cdp.eval(`Boolean(document.querySelector('.proposal-mount:not([hidden]) .proposal:not(.proposal-streaming)'))`);
      if (open) break;
      await sleep(50);
    }

    const modalAudit = await cdp.eval(`(() => {
      const mount = document.querySelector('.proposal-mount:not([hidden])');
      const panel = mount?.querySelector('.proposal:not(.proposal-streaming)');
      const pTextWhileOpen = document.querySelector('#editor .ProseMirror p')?.textContent || '';
      return {
        isOpen: Boolean(panel),
        role: mount?.getAttribute('role') || '',
        ariaModal: mount?.getAttribute('aria-modal') || '',
        hasDiffDel: Boolean(panel?.querySelector('.diff del')),
        hasDiffIns: Boolean(panel?.querySelector('.diff ins')),
        pTextWhileOpen,
      };
    })()`);
    assert.equal(modalAudit.isOpen, true, 'Mod+Shift+P with selection must open proposal modal');
    assert.equal(modalAudit.role, 'dialog', 'proposal modal must have role="dialog"');
    assert.equal(modalAudit.ariaModal, 'true', 'proposal modal must have aria-modal="true"');
    assert.equal(modalAudit.hasDiffDel, true, 'proposal modal must render word-level diff deletions');
    assert.equal(modalAudit.hasDiffIns, true, 'proposal modal must render word-level diff insertions');
    assert.equal(modalAudit.pTextWhileOpen, beforeModalText, 'I5: document must not mutate while proposal modal is open');

    // Accept the proposal and verify document updates + I7 edit-log provenance persisted
    await cdp.eval(`document.querySelector('.proposal button[data-action="accept"]')?.click()`);
    await sleep(300);
    const afterAcceptText = await cdp.eval(`document.querySelector('#editor .ProseMirror p')?.textContent || ''`);
    assert.ok(
      afterAcceptText.includes('twelve calibrated samples'),
      `Accept must apply rewrite to selected passage, got: ${afterAcceptText}`,
    );

    const logLines = readFileSync(editLogFile, 'utf8').trim().split(/\r?\n/).filter(Boolean).map((l) => JSON.parse(l));
    assert.ok(logLines.length >= 1, 'I7: POST /api/edit-log must persist proposal provenance');
    const acceptEntry = logLines.find((e) => e.action === 'accept');
    assert.ok(acceptEntry, 'edit-log must contain accept entry');
    assert.equal(acceptEntry.generation_run_id, 'run-n3-001');
    assert.equal(acceptEntry.panel_values?.proposal_id, 'run-n3-001');
    assert.equal(acceptEntry.panel_values?.outcome, 'accept');

    assert.deepEqual(consoleErrors, [], `console errors: ${consoleErrors.join('; ')}`);
    assert.deepEqual(pageErrors, [], `page errors: ${pageErrors.join('; ')}`);
    assert.deepEqual(externalRequests, [], `external requests (I9): ${externalRequests.join(', ')}`);
  } finally {
    try { ws?.close(); } catch { /* ignore */ }
    await stopChrome(chromeProc);
    await demoNoSources.close();
    await demoFull.close();
    await mockNoSources.close();
    await mockWithSources.close();
    removeDir(profileDir);
    removeDir(samplesDir);
    removeDir(stateDir);
  }
});
