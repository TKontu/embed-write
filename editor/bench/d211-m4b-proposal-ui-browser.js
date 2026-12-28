// @ts-check
// R313/A947 (D211-M4b-ui: GE-05, UX-01..04, VF-01..08, EL-02, I3, I5, I6, I7, I8, I9, DE-17, D-197):
// Real Headless Chromium E2E verification for live SSE proposal streaming, mid-stream cancellation,
// 6-axis VF-07 verification panel, EL-02 I7 edit-log provenance, and exact SHA-256 Undo across
// default-OFF (I6) + 4/4 viewport/theme combinations (1440x900 & 390x844, light & dark) against
// local llama-swap ($GQ_MODEL, unloaded inside the gq lease).
// Provenance: LLM-built / synthetic live-LLM browser verification (provisional),
// expert_count = 0, $0.00 USD, offline_local_only = true (I9), g02_gate_verdict = false.
// Developer bench, unwired by design; CI has no browser or local GPU LLM.
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { copyFileSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { DEFAULT_DIR, REPO_DIR, startDemoServer } from '../demo/server.js';

export const DEFAULT_OUT = join(REPO_DIR, 'experiments', 'results', 'D211-M4b-proposal-ui-browser.json');
export const VIEWPORTS = Object.freeze([
  Object.freeze({ name: 'desktop', width: 1440, height: 900, mobile: false }),
  Object.freeze({ name: 'mobile', width: 390, height: 844, mobile: true }),
]);
export const THEMES = Object.freeze(['light', 'dark']);
export const EXPECTED_AXIS_ORDER = Object.freeze([
  'Move preserved',
  'Meaning preserved',
  'Support preserved',
  'Register fit',
  'Grammar',
  'Length delta',
]);

const SAMPLE_MD = [
  '# Synthetic Sensor Study',
  '',
  'Prior calibration runs established baseline drift across repeated laboratory temperature sweeps.',
  '',
  'Thermal drift in capacitive pressure sensors introduces systematic bias of 0.14 mV across 4 heating cycles (Table 1).',
  '',
  'Compensating for this drift requires paired reference measurements at each thermal plateau.',
  '',
].join('\n');
const TARGET_TEXT = 'Thermal drift in capacitive pressure sensors introduces systematic bias of 0.14 mV across 4 heating cycles (Table 1).';
const FORBIDDEN_I8_KEY_RE = /quality_score|overall_score|combined_score|aggregate_score|composite_score|total_score|weighted_sum|score_mean/i;

const sha256 = (text) => createHash('sha256').update(Buffer.from(text, 'utf8')).digest('hex');

/** @param {string} flag */
function argValue(flag) {
  const idx = process.argv.indexOf(flag);
  return idx >= 0 ? process.argv[idx + 1] : undefined;
}

/**
 * Normalize a local gateway URL so bare host:port targets `/v1`.
 * @param {string} rawUrl
 * @returns {string}
 */
export function normalizeLlmUrl(rawUrl) {
  try {
    const parsed = new URL(rawUrl);
    if (!parsed.pathname || parsed.pathname === '/') {
      parsed.pathname = '/v1';
      return parsed.toString().replace(/\/$/, '');
    }
    return rawUrl.replace(/\/$/, '');
  } catch {
    return rawUrl;
  }
}

/**
 * Return true iff `rawUrl` is a local/loopback or non-network URL (I9).
 * @param {unknown} rawUrl
 * @returns {boolean}
 */
export function isLoopbackOrLocalUrl(rawUrl) {
  if (typeof rawUrl !== 'string') return true;
  if (rawUrl.startsWith('data:') || rawUrl.startsWith('blob:') || rawUrl.startsWith('about:')) return true;
  try {
    const parsed = new URL(rawUrl);
    return parsed.hostname === '127.0.0.1' || parsed.hostname === 'localhost' || parsed.hostname === '[::1]';
  } catch {
    return false;
  }
}

/**
 * Count any lingering `service.proposal_bridge` child processes owned by this process.
 * @returns {number}
 */
export function countOrphanedProposalBridgePids() {
  try {
    const out = execFileSync('pgrep', ['-P', String(process.pid), '-f', 'service\\.proposal_bridge'], {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
    }).trim();
    if (!out) return 0;
    return out.split(/\r?\n/).filter(Boolean).length;
  } catch {
    return 0;
  }
}

/**
 * Validate a `D211-M4b-proposal-ui-browser.json` artifact against the acceptance contract.
 * @param {unknown} artifact
 * @returns {{ ok: boolean, errors: string[] }}
 */
export function validateResultArtifact(artifact) {
  /** @type {string[]} */
  const errs = [];
  if (!artifact || typeof artifact !== 'object' || Array.isArray(artifact)) {
    return { ok: false, errors: ['artifact must be a JSON object'] };
  }
  const a = /** @type {Record<string, any>} */ (artifact);
  if (a.item !== 'D211-M4b-ui-proposal-streaming-vf-panel-and-chromium-e2e') {
    errs.push('item mismatch');
  }
  if (a.offline_local_only !== true) errs.push('offline_local_only must be true');
  if (a.expert_count !== 0) errs.push('expert_count must be 0');
  if (a.all_passed !== true) errs.push('all_passed must be true');
  if (a.default_off_i6?.passed !== true) errs.push('default_off_i6.passed must be true');
  if (!Array.isArray(a.cases) || a.cases.length !== 4) {
    errs.push('cases must have exactly 4 viewport/theme entries');
  } else {
    const seenKeys = new Set();
    for (const c of a.cases) {
      seenKeys.add(`${c.viewport}:${c.theme}`);
      if (c.passed !== true) errs.push(`case ${c.viewport}:${c.theme} failed`);
      if (c.console_or_page_errors_count !== 0) errs.push(`case ${c.viewport}:${c.theme} had console/page errors`);
      if (c.horizontal_overflow_px !== 0) errs.push(`case ${c.viewport}:${c.theme} had horizontal overflow`);
      if (c.inline_style_nodes_count !== 0) errs.push(`case ${c.viewport}:${c.theme} had inline styles (I3)`);
      if (c.banned_i8_strings_count !== 0) errs.push(`case ${c.viewport}:${c.theme} had banned I8/D-197 strings`);
      if (c.external_requests_count !== 0) errs.push(`case ${c.viewport}:${c.theme} had external requests (I9)`);
      if (c.orphaned_bridge_pids !== 0) errs.push(`case ${c.viewport}:${c.theme} left orphaned proposal_bridge PIDs`);
      if (c.cancel_zero_doc_mutations !== true) errs.push(`case ${c.viewport}:${c.theme} cancel mutated doc`);
      if (c.verification_axes_count !== 6) errs.push(`case ${c.viewport}:${c.theme} axes count != 6`);
      if (c.el02_provenance_complete !== true) errs.push(`case ${c.viewport}:${c.theme} EL-02 provenance incomplete`);
      if (c.undo_restored_exact_hash !== true) errs.push(`case ${c.viewport}:${c.theme} undo hash mismatch`);
    }
    for (const vp of VIEWPORTS) {
      for (const theme of THEMES) {
        const key = `${vp.width}x${vp.height}:${theme}`;
        if (!seenKeys.has(key)) errs.push(`missing required case ${key}`);
      }
    }
  }
  if (FORBIDDEN_I8_KEY_RE.test(JSON.stringify(a))) {
    errs.push('artifact contains forbidden I8 aggregate key');
  }
  return { ok: errs.length === 0, errors: errs };
}

function isExpectedNoise(error) {
  return /^log: Failed to load resource: the server responded with a status of (404|503) .*\/api\/(sections|placement|moves|support|register|suppressions|settings|genre-selection|analysis\/status|sidecar|recent-files|edit-log)/.test(error);
}

function prepareCaseFixtures(root, tag) {
  const caseDir = join(root, tag);
  const samplesDir = join(caseDir, 'samples');
  mkdirSync(samplesDir, { recursive: true });
  writeFileSync(join(samplesDir, 'sample-a.md'), SAMPLE_MD, 'utf8');
  copyFileSync(join(DEFAULT_DIR, 'genre.json'), join(samplesDir, 'genre.json'));
  copyFileSync(join(DEFAULT_DIR, 'legend.json'), join(samplesDir, 'legend.json'));
  return {
    caseDir,
    samplesDir,
    editLogFile: join(caseDir, 'edit-log.jsonl'),
  };
}

async function stopBrowser() {
  const { chrome, profile, ws } = res;
  res.ws = null;
  res.chrome = null;
  res.profile = null;
  try { ws?.close(); } catch { /* closed */ }
  await stopChrome(chrome);
  if (profile) removeDir(profile);
}

/**
 * Verify I6 default-OFF: without --enable-proposals, status reports enabled=false, streaming=false,
 * POST /api/proposals/stream returns 403, and Mod+Shift+P sends 0 requests with 0 doc mutations.
 * @param {import('../demo/cdp.js').Cdp} cdp
 * @param {string[]} errors
 * @param {Array<{ url: string, method: string }>} networkLog
 * @param {string} root
 */
async function runDefaultOffCheck(cdp, errors, networkLog, root) {
  const fixtures = prepareCaseFixtures(root, 'default-off-i6');
  await cdp.send('Emulation.setDeviceMetricsOverride', {
    width: 1440,
    height: 900,
    deviceScaleFactor: 1,
    mobile: false,
  });
  await cdp.send('Emulation.setEmulatedMedia', {
    features: [{ name: 'prefers-color-scheme', value: 'light' }],
  });

  const errStart = errors.length;
  const netStart = networkLog.length;

  const server = await startDemoServer({
    dir: fixtures.samplesDir,
    port: 0,
    editLogFile: fixtures.editLogFile,
    correctionsDir: join(fixtures.caseDir, 'corr'),
    sectionCorrectionsDir: join(fixtures.caseDir, 'sec'),
  });

  try {
    const statusBody = await (await fetch(`${server.url}api/proposals/status`)).json();
    const statusOff = statusBody?.enabled === false && statusBody?.mode === 'disabled' && statusBody?.streaming === false;

    const streamRes = await fetch(`${server.url}api/proposals/stream`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ from: 1, to: 10, text: 'Thermal drift' }),
    });
    const stream403 = streamRes.status === 403;

    await cdp.send('Page.navigate', { url: `${server.url}?theme=light&watch=0&autosave=0&proposals=1` });
    await cdp.send('Page.bringToFront');
    await waitFor(cdp, async () => Boolean(await cdp.eval(`
      (async () => {
        if (document.readyState !== 'complete') return false;
        const m = await import('/@app/demo/app.js');
        return Boolean(m.demoState?.editor?.view && m.demoState.sample === 'sample-a.md');
      })()
    `)), 'default-OFF workbench ready');

    const uiCheck = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const { TextSelection } = await import('@milkdown/prose/state');
        const view = m.demoState.editor.view;
        const beforeMd = m.demoState.editor.getMarkdown();
        let range = null;
        view.state.doc.descendants((node, pos) => {
          if (!range && node.isTextblock) {
            const idx = node.textContent.indexOf(${JSON.stringify(TARGET_TEXT)});
            if (idx >= 0) range = { from: pos + 1 + idx, to: pos + 1 + idx + ${TARGET_TEXT.length} };
          }
        });
        view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, range.from, range.to)));
        const ev = new KeyboardEvent('keydown', { key: 'P', code: 'KeyP', keyCode: 80, shiftKey: true, ctrlKey: true, bubbles: true, cancelable: true });
        view.someProp('handleKeyDown', (f) => f(view, ev));
        await new Promise((r) => setTimeout(r, 150));
        return {
          proposalsEnabled: m.demoState.proposalsEnabled,
          proposalsStreaming: m.demoState.proposalsStreaming,
          panelPresent: Boolean(document.querySelector('.proposal')),
          docUnchanged: m.demoState.editor.getMarkdown() === beforeMd,
        };
      })()
    `);

    const caseErrors = errors.slice(errStart).filter((e) => !isExpectedNoise(e));
    const caseRequests = networkLog.slice(netStart);
    const proposalPostCount = caseRequests.filter((r) => r.method === 'POST' && r.url.includes('/api/proposals')).length;
    const externalRequestsCount = caseRequests.filter((r) => !isLoopbackOrLocalUrl(r.url)).length;

    const passed = statusOff
      && stream403
      && uiCheck.proposalsEnabled === false
      && uiCheck.proposalsStreaming === false
      && uiCheck.panelPresent === false
      && uiCheck.docUnchanged === true
      && proposalPostCount === 0
      && caseErrors.length === 0
      && externalRequestsCount === 0;

    return {
      passed,
      status_disabled_and_streaming_false: statusOff,
      stream_endpoint_returns_403: stream403,
      browser_proposal_posts_count: proposalPostCount,
      doc_unchanged: uiCheck.docUnchanged,
      console_or_page_errors_count: caseErrors.length,
      external_requests_count: externalRequestsCount,
    };
  } finally {
    await server.close();
  }
}

/**
 * Run one (viewport, theme) live SSE streaming + mid-stream Cancel + completion + VF-07 + EL-02 + Undo case.
 * @param {import('../demo/cdp.js').Cdp} cdp
 * @param {string[]} errors
 * @param {Array<{ url: string, method: string }>} networkLog
 * @param {string} root
 * @param {{ name: string, width: number, height: number, mobile: boolean }} viewport
 * @param {string} theme
 * @param {{ llmUrl: string, llmModel: string, allowLan: boolean, candidates: number, timeoutMs: number }} llmCfg
 */
async function runStreamingCase(cdp, errors, networkLog, root, viewport, theme, llmCfg) {
  const tag = `stream-${viewport.name}-${theme}`;
  const fixtures = prepareCaseFixtures(root, tag);

  await cdp.send('Emulation.setDeviceMetricsOverride', {
    width: viewport.width,
    height: viewport.height,
    deviceScaleFactor: 1,
    mobile: viewport.mobile,
  });
  await cdp.send('Emulation.setEmulatedMedia', {
    features: [{ name: 'prefers-color-scheme', value: theme }],
  });

  const errStart = errors.length;
  const netStart = networkLog.length;

  const server = await startDemoServer({
    dir: fixtures.samplesDir,
    port: 0,
    enableProposals: true,
    proposalLlmUrl: llmCfg.llmUrl,
    proposalLlmModel: llmCfg.llmModel,
    proposalAllowLan: llmCfg.allowLan,
    proposalCandidates: llmCfg.candidates,
    proposalTimeoutMs: llmCfg.timeoutMs,
    editLogFile: fixtures.editLogFile,
    correctionsDir: join(fixtures.caseDir, 'corr'),
    sectionCorrectionsDir: join(fixtures.caseDir, 'sec'),
  });

  try {
    const statusBody = await (await fetch(`${server.url}api/proposals/status`)).json();
    const statusOk = statusBody?.enabled === true
      && statusBody?.mode === 'local-llm'
      && statusBody?.streaming === true;

    await cdp.send('Page.navigate', { url: `${server.url}?theme=${theme}&watch=0&autosave=0&proposals=1` });
    await cdp.send('Page.bringToFront');
    await waitFor(cdp, async () => Boolean(await cdp.eval(`
      (async () => {
        if (document.readyState !== 'complete') return false;
        const m = await import('/@app/demo/app.js');
        return Boolean(
          m.demoState?.editor?.view
          && m.demoState.sample === 'sample-a.md'
          && m.demoState.proposalsEnabled === true
          && m.demoState.proposalsStreaming === true
        );
      })()
    `)), `streaming workbench ready (${tag})`);

    const origMd = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        return m.demoState.editor.getMarkdown();
      })()
    `);
    const origHash = sha256(origMd);

    // Install lightweight DOM observer to count live streaming preview token updates
    await cdp.eval(`
      (() => {
        window.__streamPreviewUpdates = 0;
        const obs = new MutationObserver(() => {
          const preview = document.querySelector('.proposal-stream-preview');
          if (preview && preview.textContent && preview.textContent !== 'Waiting for local model…') {
            window.__streamPreviewUpdates += 1;
          }
        });
        obs.observe(document.body, { childList: true, subtree: true, characterData: true });
      })()
    `);

    const triggerModShiftP = `
      (async () => {
        const m = await import('/@app/demo/app.js');
        const { TextSelection } = await import('@milkdown/prose/state');
        const view = m.demoState.editor.view;
        let range = null;
        view.state.doc.descendants((node, pos) => {
          if (!range && node.isTextblock) {
            const idx = node.textContent.indexOf(${JSON.stringify(TARGET_TEXT)});
            if (idx >= 0) range = { from: pos + 1 + idx, to: pos + 1 + idx + ${TARGET_TEXT.length} };
          }
        });
        view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, range.from, range.to)));
        const ev = new KeyboardEvent('keydown', { key: 'P', code: 'KeyP', keyCode: 80, shiftKey: true, ctrlKey: true, bubbles: true, cancelable: true });
        view.someProp('handleKeyDown', (f) => f(view, ev));
      })()
    `;

    // 1. Pass 1: Trigger Mod+Shift+P -> wait for streaming preview + first live token -> click Cancel (GE-05)
    await cdp.eval(triggerModShiftP);
    await waitFor(
      cdp,
      async () => Boolean(await cdp.eval(`
        Boolean(
          document.querySelector('.proposal-streaming [data-proposal-cancel]')
          && window.__streamPreviewUpdates > 0
        )
      `)),
      `streaming preview with live token visible before cancel (${tag})`,
      Math.max(90_000, llmCfg.timeoutMs + 10_000),
    );

    const cancelCheck = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const { undo } = await import('/@app/src/index.js');
        const box = document.querySelector('.proposal-streaming');
        const inlineStyledStreaming = box
          ? [box, ...box.querySelectorAll('*')].filter((el) => Boolean(el.getAttribute('style'))).length
          : -1;
        const streamingOverflowPx = Math.max(0, document.documentElement.scrollWidth - window.innerWidth);
        const tokenUpdatesBeforeCancel = window.__streamPreviewUpdates;
        const cancelBtn = box?.querySelector('[data-proposal-cancel]');
        cancelBtn?.click();
        await new Promise((r) => setTimeout(r, 250));
        return {
          tokenUpdatesBeforeCancel,
          inlineStyledStreaming,
          streamingOverflowPx,
          previewRemovedAfterCancel: !document.querySelector('.proposal-streaming') && !document.querySelector('.proposal'),
          mdUnchangedAfterCancel: m.demoState.editor.getMarkdown() === ${JSON.stringify(origMd)},
          zeroUndoStepsAfterCancel: undo(m.demoState.editor) === false,
        };
      })()
    `);

    // Allow SIGTERM cleanup of cancelled child to complete
    await new Promise((r) => setTimeout(r, 400));
    const orphansAfterCancel = countOrphanedProposalBridgePids();

    // 2. Pass 2: Trigger Mod+Shift+P -> stream to completion -> diff + 6-axis VF-07 panel
    await cdp.eval('window.__streamPreviewUpdates = 0;');
    const t0 = Date.now();
    await cdp.eval(triggerModShiftP);

    await waitFor(
      cdp,
      async () => Boolean(await cdp.eval(`
        Boolean(
          document.querySelector('.proposal .diff')
          && (document.querySelector('.proposal .diff del') || document.querySelector('.proposal .diff ins'))
          && document.querySelector('.proposal .proposal-verification-panel')
        )
      `)),
      `streamed proposal diff + 6-axis VF-07 panel visible (${tag})`,
      Math.max(120_000, llmCfg.timeoutMs + 15_000),
    );
    const streamLatencyMs = Date.now() - t0;

    const completeCheck = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const { undo } = await import('/@app/src/index.js');
        const forbiddenI8Re = /quality_score|overall_score|combined_score|aggregate_score|composite_score|total_score|weighted_sum|score_mean/i;
        const hex64Re = /^[0-9a-f]{64}$/;

        const panel = document.querySelector('.proposal');
        const vp = panel?.querySelector('.proposal-verification-panel');
        const axisNodes = vp ? [...vp.querySelectorAll('.proposal-axis')] : [];
        const axisNames = axisNodes.map((n) => n.getAttribute('data-axis'));
        const okAxes = axisNodes
          .filter((n) => n.getAttribute('data-status') === 'ok')
          .map((n) => n.getAttribute('data-axis'));
        const notAvailableCount = axisNodes.filter((n) => n.getAttribute('data-status') === 'not_available').length;
        const methodsText = vp?.querySelector('.proposal-verification-methods')?.textContent ?? '';
        const vf11MethodsVisible = methodsText.includes('llm-not-final-judge.md');
        const delCount = panel?.querySelectorAll('.diff del').length ?? 0;
        const insCount = panel?.querySelectorAll('.diff ins').length ?? 0;
        const inlineStyledPanel = panel
          ? [panel, ...panel.querySelectorAll('*')].filter((el) => Boolean(el.getAttribute('style'))).length
          : -1;
        const panelText = panel?.textContent ?? '';
        const hasBannedI8 = /quality|score|coherence|correct/i.test(panelText);
        const hasUndefined = /\\bundefined\\b/.test(panelText);
        const overflowOnPanelPx = Math.max(0, document.documentElement.scrollWidth - window.innerWidth);
        const mdUnchangedOnOpen = m.demoState.editor.getMarkdown() === ${JSON.stringify(origMd)};
        const zeroStepsOnOpen = undo(m.demoState.editor) === false;
        const streamUpdatesToComplete = window.__streamPreviewUpdates;

        // Accept -> flush EL-02 edit log -> verify provenance -> Undo
        panel?.querySelector('button[data-action="accept"]')?.click();
        await m.demoState.flushEditLog();
        const afterAcceptMd = m.demoState.editor.getMarkdown();
        const provAfterAccept = m.demoState.provenance();
        const logData = await (await fetch('/api/edit-log')).json();
        const entry = logData.entries?.[0] ?? null;

        const el02FieldsPresent = Boolean(
          entry
          && typeof entry.generation_run_id === 'string' && hex64Re.test(entry.generation_run_id)
          && typeof entry.original_text === 'string' && entry.original_text.length > 0
          && typeof entry.candidate === 'string' && entry.candidate.length > 0
          && typeof entry.final_text === 'string' && entry.final_text === entry.candidate
          && entry.action === 'accept'
          && typeof entry.genre === 'string' && entry.genre.length > 0
          && typeof entry.section_type === 'string' && entry.section_type.length > 0
          && typeof entry.move === 'string' && entry.move.length > 0
          && typeof entry.timestamp === 'string' && entry.timestamp.endsWith('Z')
          && entry.panel_values && typeof entry.panel_values === 'object'
          && entry.panel_values['Support preserved']?.status === 'ok'
          && entry.panel_values['Length delta']?.status === 'ok'
          && !forbiddenI8Re.test(JSON.stringify(entry.panel_values))
        );

        const undoOk = undo(m.demoState.editor);
        const afterUndoMd = m.demoState.editor.getMarkdown();
        await m.demoState.flushEditLog();
        const overflowAfterAcceptPx = Math.max(0, document.documentElement.scrollWidth - window.innerWidth);

        return {
          streamUpdatesToComplete,
          delCount,
          insCount,
          verificationAxesCount: axisNodes.length,
          axisNames,
          okAxes,
          notAvailableCount,
          vf11MethodsVisible,
          inlineStyledPanel,
          hasBannedI8,
          hasUndefined,
          overflowOnPanelPx,
          overflowAfterAcceptPx,
          mdUnchangedOnOpen,
          zeroStepsOnOpen,
          mutatedOnAccept: afterAcceptMd !== ${JSON.stringify(origMd)},
          provMachineOk: Array.isArray(provAfterAccept)
            && provAfterAccept.length === 1
            && provAfterAccept[0].kind === 'machine'
            && provAfterAccept[0].run === entry?.generation_run_id,
          editLogCount: logData.count,
          el02FieldsPresent,
          generationRunId: entry?.generation_run_id ?? null,
          undoOk,
          afterUndoMd,
        };
      })()
    `);

    const orphansAfterComplete = countOrphanedProposalBridgePids();
    const undoExactMatch = completeCheck.afterUndoMd === origMd && sha256(completeCheck.afterUndoMd) === origHash;
    const caseErrors = errors.slice(errStart).filter((e) => !isExpectedNoise(e));
    const caseRequests = networkLog.slice(netStart);
    const streamPostCount = caseRequests.filter((r) => r.method === 'POST' && r.url.includes('/api/proposals/stream')).length;
    const externalRequestsCount = caseRequests.filter((r) => !isLoopbackOrLocalUrl(r.url)).length;
    const maxOverflowPx = Math.max(
      cancelCheck.streamingOverflowPx,
      completeCheck.overflowOnPanelPx,
      completeCheck.overflowAfterAcceptPx,
    );
    const totalInlineStyled = Math.max(0, cancelCheck.inlineStyledStreaming) + Math.max(0, completeCheck.inlineStyledPanel);
    const axisOrderOk = Array.isArray(completeCheck.axisNames)
      && completeCheck.axisNames.length === EXPECTED_AXIS_ORDER.length
      && EXPECTED_AXIS_ORDER.every((name, idx) => completeCheck.axisNames[idx] === name);
    const okAxesMatch = Array.isArray(completeCheck.okAxes)
      && completeCheck.okAxes.length === 2
      && completeCheck.okAxes[0] === 'Support preserved'
      && completeCheck.okAxes[1] === 'Length delta';

    const passed = statusOk
      && streamPostCount >= 2
      && cancelCheck.tokenUpdatesBeforeCancel > 0
      && cancelCheck.previewRemovedAfterCancel
      && cancelCheck.mdUnchangedAfterCancel
      && cancelCheck.zeroUndoStepsAfterCancel
      && orphansAfterCancel === 0
      && orphansAfterComplete === 0
      && completeCheck.streamUpdatesToComplete > 0
      && (completeCheck.delCount > 0 || completeCheck.insCount > 0)
      && completeCheck.verificationAxesCount === 6
      && axisOrderOk
      && okAxesMatch
      && completeCheck.notAvailableCount === 4
      && completeCheck.vf11MethodsVisible
      && completeCheck.mdUnchangedOnOpen
      && completeCheck.zeroStepsOnOpen
      && completeCheck.mutatedOnAccept
      && completeCheck.provMachineOk
      && completeCheck.editLogCount === 1
      && completeCheck.el02FieldsPresent
      && completeCheck.undoOk
      && undoExactMatch
      && totalInlineStyled === 0
      && !completeCheck.hasBannedI8
      && !completeCheck.hasUndefined
      && maxOverflowPx === 0
      && caseErrors.length === 0
      && externalRequestsCount === 0;

    if (!passed) {
      console.error(`[${tag}] FAILED:`, {
        statusOk,
        streamPostCount,
        cancelCheck,
        orphansAfterCancel,
        orphansAfterComplete,
        completeCheck: { ...completeCheck, afterUndoMd: undefined },
        undoExactMatch,
        caseErrors,
        externalRequestsCount,
      });
    }

    return {
      viewport: `${viewport.width}x${viewport.height}`,
      theme,
      passed,
      status_streaming_true: statusOk,
      stream_posts_count: streamPostCount,
      cancel_tokens_seen: cancelCheck.tokenUpdatesBeforeCancel,
      cancel_zero_doc_mutations: cancelCheck.mdUnchangedAfterCancel && cancelCheck.zeroUndoStepsAfterCancel,
      orphaned_bridge_pids: Math.max(orphansAfterCancel, orphansAfterComplete),
      complete_tokens_seen: completeCheck.streamUpdatesToComplete,
      stream_latency_ms: streamLatencyMs,
      del_count: completeCheck.delCount,
      ins_count: completeCheck.insCount,
      verification_axes_count: completeCheck.verificationAxesCount,
      verification_axes_ok: completeCheck.okAxes,
      verification_axes_not_available_count: completeCheck.notAvailableCount,
      vf11_methods_visible: completeCheck.vf11MethodsVisible,
      zero_doc_steps_on_open: completeCheck.mdUnchangedOnOpen && completeCheck.zeroStepsOnOpen,
      accept_mutated_doc: completeCheck.mutatedOnAccept,
      el02_provenance_complete: completeCheck.el02FieldsPresent && completeCheck.provMachineOk && completeCheck.editLogCount === 1,
      generation_run_id: completeCheck.generationRunId,
      undo_restored_exact_hash: undoExactMatch,
      inline_style_nodes_count: totalInlineStyled,
      banned_i8_strings_count: completeCheck.hasBannedI8 ? 1 : 0,
      undefined_strings_count: completeCheck.hasUndefined ? 1 : 0,
      horizontal_overflow_px: maxOverflowPx,
      console_or_page_errors_count: caseErrors.length,
      external_requests_count: externalRequestsCount,
    };
  } finally {
    await server.close();
  }
}

async function main() {
  const rawLlmUrl = argValue('--llm-url') ?? process.env.PROPOSAL_LLM_URL ?? 'http://192.168.0.94:9292/v1';
  const llmUrl = normalizeLlmUrl(rawLlmUrl);
  const llmModel = argValue('--llm-model') ?? process.env.GQ_MODEL ?? process.env.PROPOSAL_LLM_MODEL ?? '';
  const allowLan = process.argv.includes('--allow-lan') || !/127\.0\.0\.1|localhost|\[::1\]/.test(llmUrl);
  const candidates = Number(argValue('--llm-candidates') ?? 2);
  const timeoutMs = Number(argValue('--timeout-ms') ?? 90_000);
  const outPath = resolve(argValue('--out') ?? DEFAULT_OUT);

  if (!llmModel.trim()) {
    console.error('error: --llm-model (or $GQ_MODEL) is required for live proposal streaming E2E');
    process.exit(2);
  }
  const chromePath = findChrome();
  if (!chromePath) {
    console.error('error: Headless Chromium binary not found');
    process.exit(2);
  }

  const root = mkdtempSync(join(tmpdir(), 'd211-m4b-e2e-'));
  /** @type {Array<{ url: string, method: string }>} */
  const networkLog = [];

  try {
    const { cdp, errors } = await connect(chromePath, 'd211-m4b-proposal-chrome-');
    await cdp.send('Network.enable');
    cdp.listeners.push((method, params) => {
      if (method === 'Network.requestWillBeSent' && params?.request?.url) {
        networkLog.push({
          url: String(params.request.url),
          method: String(params.request.method ?? 'GET').toUpperCase(),
        });
      }
    });

    const defaultOff = await runDefaultOffCheck(cdp, errors, networkLog, root);
    const cases = [];
    for (const vp of VIEWPORTS) {
      for (const theme of THEMES) {
        cases.push(await runStreamingCase(cdp, errors, networkLog, root, vp, theme, {
          llmUrl,
          llmModel: llmModel.trim(),
          allowLan,
          candidates,
          timeoutMs,
        }));
      }
    }

    const allPassed = defaultOff.passed && cases.every((c) => c.passed);
    const artifact = {
      schema_version: 1,
      item: 'D211-M4b-ui-proposal-streaming-vf-panel-and-chromium-e2e',
      assignment: 'R313/A947',
      provenance: 'LLM-built / synthetic live-LLM Chromium E2E verification (provisional)',
      expert_count: 0,
      cost_usd: 0.0,
      offline_local_only: true,
      g02_gate_verdict: false,
      g08_gate_verdict: false,
      llm_model: llmModel.trim(),
      llm_gateway_url: llmUrl,
      allow_lan: allowLan,
      llm_candidates_requested: candidates,
      gq_lease_id: process.env.GQ_LEASE ?? process.env.GQ_LEASE_ID ?? null,
      unload_result: null,
      timestamp_utc: new Date().toISOString(),
      all_passed: allPassed,
      default_off_i6: defaultOff,
      cases,
    };

    const validation = validateResultArtifact(artifact);
    if (!validation.ok) {
      console.error('Artifact validation failed:', validation.errors);
    }

    mkdirSync(dirname(outPath), { recursive: true });
    writeFileSync(outPath, JSON.stringify(artifact, null, 2) + '\n', 'utf8');
    console.log(`Wrote ${outPath} (all_passed=${allPassed}, cases=${cases.filter((c) => c.passed).length}/${cases.length})`);

    if (!allPassed || !validation.ok) {
      process.exitCode = 1;
    }
  } finally {
    await stopBrowser();
    rmSync(root, { recursive: true, force: true });
  }
}

const isEntrypoint = Boolean(process.argv[1]) && resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isEntrypoint) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
