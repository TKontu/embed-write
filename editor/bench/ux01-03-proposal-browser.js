// @ts-check
// R313/A911 (EL-02, EL-01, UX-01..05, VF-03, VF-06, VF-07, VF-10, VF-11, I3, I5, I6, I7, I8, I9, D-197):
// Real 4/4 Headless Chromium E2E verification for Stage-1 proposal panel + 6-axis verification panel
// + EL-02 provenance tagging, VF-07 panel_values, and subsequent manual-edit capture:
// Matrix: 1440x900 & 390x844 x light & dark themes (4/4 PASS).
// Provenance: LLM-built / synthetic browser verification (provisional), expert_count = 0, $0.00 USD, offline I9.
// Developer bench, unwired by design; CI has no browser.
import { createHash } from 'node:crypto';
import { copyFileSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { DEFAULT_DIR, REPO_DIR, startDemoServer } from '../demo/server.js';

const DEFAULT_OUT = join(REPO_DIR, 'experiments', 'results', 'UX-01-03-proposal-browser.json');
const VIEWPORTS = [
  { name: 'desktop', width: 1440, height: 900 },
  { name: 'mobile', width: 390, height: 844 },
];
const THEMES = ['light', 'dark'];

const SAMPLE_MD = '# Synthetic Proposal Draft\n\nInitial synthetic paragraph for browser proposal verification.\n';
const TARGET_TEXT = 'Initial synthetic paragraph';

const sha256 = (text) => createHash('sha256').update(Buffer.from(text, 'utf8')).digest('hex');

/** @param {string} flag */
function argValue(flag) {
  const idx = process.argv.indexOf(flag);
  return idx >= 0 ? process.argv[idx + 1] : undefined;
}

function isLoopbackOrLocalUrl(rawUrl) {
  if (typeof rawUrl !== 'string') return true;
  if (rawUrl.startsWith('data:') || rawUrl.startsWith('blob:') || rawUrl.startsWith('about:')) return true;
  try {
    const parsed = new URL(rawUrl);
    return parsed.hostname === '127.0.0.1' || parsed.hostname === 'localhost' || parsed.hostname === '[::1]';
  } catch {
    return false;
  }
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
 * Run one (viewport, theme) case in real Headless Chromium:
 * Phase A: Default-OFF (I6) server -> 0 proposal requests, 0 proposal UI.
 * Phase B: Opt-in (--enable-proposals + --edit-log) -> Mod-Shift-P diff panel (<del>/<ins>, 0 doc steps) ->
 *          Escape reject (0 doc steps) -> second Mod-Shift-P -> Accept -> Undo exact hash restore.
 * @param {import('../demo/cdp.js').Cdp} cdp
 * @param {string[]} errors
 * @param {Array<{ url: string, method: string }>} networkLog
 * @param {string} root
 * @param {{ name: string, width: number, height: number }} vp
 * @param {string} theme
 */
async function runCase(cdp, errors, networkLog, root, vp, theme) {
  const tag = `${vp.name}-${theme}`;
  const fixtures = prepareCaseFixtures(root, tag);

  // Configure viewport and theme
  await cdp.send('Emulation.setDeviceMetricsOverride', {
    width: vp.width,
    height: vp.height,
    deviceScaleFactor: 1,
    mobile: vp.width <= 480,
  });
  await cdp.send('Emulation.setEmulatedMedia', {
    features: [{ name: 'prefers-color-scheme', value: theme }],
  });

  const errStart = errors.length;
  const netStart = networkLog.length;

  // --- Phase A: Default-OFF (I6) ---
  const serverOff = await startDemoServer({
    dir: fixtures.samplesDir,
    port: 0,
    correctionsDir: join(fixtures.caseDir, 'corr-off'),
    sectionCorrectionsDir: join(fixtures.caseDir, 'sec-off'),
  });
  let defaultOffOk = false;
  let defaultOffProposalRequests = 0;
  try {
    const netPhaseA = networkLog.length;
    await cdp.send('Page.navigate', { url: `${serverOff.url}?theme=${theme}&watch=0&autosave=0&proposals=1` });
    await cdp.send('Page.bringToFront');
    await waitFor(cdp, async () => Boolean(await cdp.eval(`
      (async () => {
        if (document.readyState !== 'complete') return false;
        const m = await import('/@app/demo/app.js');
        return Boolean(m.demoState?.editor?.view && m.demoState.sample === 'sample-a.md');
      })()
    `)), `default-OFF ready (${tag})`);

    const offCheck = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const { TextSelection } = await import('@milkdown/prose/state');
        const view = m.demoState.editor.view;
        const before = m.demoState.editor.getMarkdown();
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
        await new Promise((r) => setTimeout(r, 120));
        return {
          proposalsEnabled: m.demoState.proposalsEnabled,
          hasPanel: Boolean(m.demoState.activeProposalPanel || document.querySelector('.proposal')),
          unchanged: m.demoState.editor.getMarkdown() === before,
        };
      })()
    `);
    defaultOffProposalRequests = networkLog
      .slice(netPhaseA)
      .filter((r) => r.method === 'POST' && r.url.includes('/api/proposals')).length;
    defaultOffOk = offCheck.proposalsEnabled === false
      && offCheck.hasPanel === false
      && offCheck.unchanged === true
      && defaultOffProposalRequests === 0;
  } finally {
    await serverOff.close();
  }

  // --- Phase B: Opt-in (--enable-proposals + --edit-log) ---
  const serverOn = await startDemoServer({
    dir: fixtures.samplesDir,
    port: 0,
    enableProposals: true,
    editLogFile: fixtures.editLogFile,
    correctionsDir: join(fixtures.caseDir, 'corr-on'),
    sectionCorrectionsDir: join(fixtures.caseDir, 'sec-on'),
  });
  try {
    await cdp.send('Page.navigate', { url: `${serverOn.url}?theme=${theme}&watch=0&autosave=0&proposals=1` });
    await cdp.send('Page.bringToFront');
    await waitFor(cdp, async () => Boolean(await cdp.eval(`
      (async () => {
        if (document.readyState !== 'complete') return false;
        const m = await import('/@app/demo/app.js');
        return Boolean(m.demoState?.editor?.view && m.demoState.sample === 'sample-a.md' && m.demoState.proposalsEnabled === true);
      })()
    `)), `opt-in ready (${tag})`);

    const origMd = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        return m.demoState.editor.getMarkdown();
      })()
    `);
    const origHash = sha256(origMd);

    // Trigger first Mod-Shift-P
    await cdp.eval(`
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
    `);

    await waitFor(cdp, async () => Boolean(await cdp.eval(`
      Boolean(
        document.querySelector('.proposal .diff del')
        && document.querySelector('.proposal .diff ins')
        && document.querySelector('.proposal .proposal-verification-panel')
      )
    `)), `proposal diff + verification panel visible (${tag})`);

    const openCheck = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const { undo } = await import('/@app/src/index.js');
        const panel = document.querySelector('.proposal');
        const vp = panel?.querySelector('.proposal-verification-panel');
        const axisNodes = vp ? [...vp.querySelectorAll('.proposal-axis')] : [];
        const axisNames = axisNodes.map((n) => n.getAttribute('data-axis'));
        const okAxes = axisNodes
          .filter((n) => n.getAttribute('data-status') === 'ok')
          .map((n) => n.getAttribute('data-axis'));
        const notAvailableCount = axisNodes.filter((n) => n.getAttribute('data-status') === 'not_available').length;
        const vpRect = vp ? vp.getBoundingClientRect() : null;
        const vpNonZeroBbox = Boolean(vpRect && vpRect.width > 0 && vpRect.height > 0);
        const allAxesNonZeroBbox = axisNodes.length === 6 && axisNodes.every((n) => {
          const r = n.getBoundingClientRect();
          return r.width > 0 && r.height > 0;
        });
        const methodsText = vp?.querySelector('.proposal-verification-methods')?.textContent ?? '';
        const vf11MethodsVisible = methodsText.includes('llm-not-final-judge.md');
        const delCount = panel?.querySelectorAll('.diff del').length ?? 0;
        const insCount = panel?.querySelectorAll('.diff ins').length ?? 0;
        const inlineStyled = panel
          ? [panel, ...panel.querySelectorAll('*')].filter((el) => Boolean(el.getAttribute('style'))).length
          : -1;
        const panelText = panel?.textContent ?? '';
        const hasBannedI8 = /quality|score|coherence|correct/i.test(panelText);
        const hasUndefined = /\\bundefined\\b/.test(panelText);
        return {
          delCount,
          insCount,
          verificationAxesCount: axisNodes.length,
          axisNames,
          okAxes,
          notAvailableCount,
          vf11MethodsVisible,
          vpNonZeroBbox,
          allAxesNonZeroBbox,
          inlineStyled,
          hasBannedI8,
          hasUndefined,
          mdUnchangedOnOpen: m.demoState.editor.getMarkdown() === ${JSON.stringify(origMd)},
          zeroStepsOnOpen: undo(m.demoState.editor) === false,
          overflowPx: Math.max(0, document.documentElement.scrollWidth - window.innerWidth),
        };
      })()
    `);

    // Escape rejects in 1 keystroke (0 doc steps)
    await cdp.eval(`
      (() => {
        const panel = document.querySelector('.proposal');
        panel.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
      })()
    `);
    await waitFor(cdp, async () => Boolean(await cdp.eval(`!document.querySelector('.proposal')`)), `Escape dismissed panel (${tag})`);

    const rejectCheck = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const { undo } = await import('/@app/src/index.js');
        await m.demoState.flushEditLog();
        return {
          mdUnchangedOnReject: m.demoState.editor.getMarkdown() === ${JSON.stringify(origMd)},
          zeroStepsOnReject: undo(m.demoState.editor) === false,
          overflowPx: Math.max(0, document.documentElement.scrollWidth - window.innerWidth),
        };
      })()
    `);

    // Second Mod-Shift-P -> Accept -> Undo restores exact original Markdown
    await cdp.eval(`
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
    `);
    await waitFor(cdp, async () => Boolean(await cdp.eval(`Boolean(document.querySelector('.proposal button[data-action="accept"]'))`)), `second proposal panel visible (${tag})`);

    const acceptUndoCheck = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const { undo } = await import('/@app/src/index.js');
        const forbiddenI8Re = /quality_score|overall_score|combined_score|aggregate_score|composite_score|total_score|weighted_sum|score_mean/i;
        const hasVf07PanelValues = (pv) => (
          Boolean(pv && typeof pv === 'object' && !Array.isArray(pv))
          && 'Support preserved' in pv
          && 'Length delta' in pv
          && pv['Support preserved']?.status === 'ok'
          && pv['Length delta']?.status === 'ok'
          && !forbiddenI8Re.test(JSON.stringify(pv))
        );

        document.querySelector('.proposal button[data-action="accept"]').click();
        await m.demoState.flushEditLog();
        const afterAcceptMd = m.demoState.editor.getMarkdown();
        const provAfterAccept = m.demoState.provenance();
        const acceptLogResp = await (await fetch('/api/edit-log')).json();
        const acceptEntry = acceptLogResp.entries?.[1] ?? null;
        const rejectEntry = acceptLogResp.entries?.[0] ?? null;

        // UX-04: undo after accept restores original Markdown exactly
        const undoOk = undo(m.demoState.editor);
        await m.demoState.flushEditLog();
        const afterUndoMd = m.demoState.editor.getMarkdown();

        // Trigger a third proposal -> Accept -> subsequent manual edit in accepted machine paragraph (EL-02 / I7)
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
        for (let i = 0; i < 200 && !document.querySelector('.proposal button[data-action="accept"]'); i += 1) {
          await new Promise((r) => setTimeout(r, 15));
        }
        document.querySelector('.proposal button[data-action="accept"]').click();
        await m.demoState.flushEditLog();
        const provAfterSecondAccept = m.demoState.provenance();
        const logBeforeManualEdit = await (await fetch('/api/edit-log')).json();

        // Subsequent manual edit inside the accepted machine paragraph
        let endPos = null;
        const acceptedNodeId = provAfterSecondAccept[0]?.node ?? null;
        view.state.doc.descendants((node, pos) => {
          if (endPos === null && node.isTextblock && node.attrs?.id === acceptedNodeId) {
            endPos = pos + 1 + node.content.size;
          }
        });
        view.dispatch(view.state.tr.insertText(' (manual edit)', endPos));
        await m.demoState.flushEditLog();
        const provAfterManualEdit = m.demoState.provenance();
        const finalLogResp = await (await fetch('/api/edit-log')).json();
        const manualEditEntry = finalLogResp.entries?.[finalLogResp.entries.length - 1] ?? null;

        const pageText = document.body.textContent ?? '';
        return {
          panelRemoved: !document.querySelector('.proposal'),
          mutatedOnAccept: afterAcceptMd !== ${JSON.stringify(origMd)},
          acceptProvenanceMachine: provAfterAccept.length === 1 && provAfterAccept[0].kind === 'machine' && Boolean(provAfterAccept[0].run),
          acceptLogCountExact: acceptLogResp.count === 2 && acceptEntry?.action === 'accept',
          rejectPanelValuesOk: rejectEntry?.action === 'reject' && hasVf07PanelValues(rejectEntry?.panel_values),
          acceptPanelValuesOk: hasVf07PanelValues(acceptEntry?.panel_values),
          undoOk,
          afterUndoMd,
          manualEditCountIncremented: finalLogResp.count === logBeforeManualEdit.count + 1,
          manualEditProvenanceTransition: provAfterManualEdit.length === 1
            && provAfterManualEdit[0].kind === 'machine-edited'
            && provAfterManualEdit[0].run === provAfterSecondAccept[0]?.run,
          manualEditEntryOk: manualEditEntry?.action === 'edit'
            && typeof manualEditEntry?.final_text === 'string'
            && manualEditEntry.final_text.includes('(manual edit)')
            && manualEditEntry.generation_run_id === provAfterSecondAccept[0]?.run
            && hasVf07PanelValues(manualEditEntry?.panel_values),
          editLogCount: finalLogResp.count,
          hasAcceptanceStats: Boolean(m.demoState.lastAcceptanceStats && m.demoState.lastAcceptanceStats.total === finalLogResp.count),
          hasUndefinedInBody: /\\bundefined\\b/.test(pageText),
          overflowPx: Math.max(0, document.documentElement.scrollWidth - window.innerWidth),
        };
      })()
    `);

    const undoExactMatch = acceptUndoCheck.afterUndoMd === origMd && sha256(acceptUndoCheck.afterUndoMd) === origHash;

    const expectedNoise = (error) => (
      /^log: Failed to load resource: the server responded with a status of (404|503) .*\/api\/(sections|placement|moves|support|register|suppressions|settings|genre-selection|analysis\/status|sidecar|recent-files|edit-log)/.test(error)
    );
    const caseErrors = errors.slice(errStart).filter((e) => !expectedNoise(e));
    const caseRequests = networkLog.slice(netStart);
    const externalRequestsCount = caseRequests.filter((r) => !isLoopbackOrLocalUrl(r.url)).length;
    const maxOverflowPx = Math.max(openCheck.overflowPx, rejectCheck.overflowPx, acceptUndoCheck.overflowPx);

    const expectedAxisOrder = [
      'Move preserved',
      'Meaning preserved',
      'Support preserved',
      'Register fit',
      'Grammar',
      'Length delta',
    ];
    const axisOrderOk = Array.isArray(openCheck.axisNames)
      && openCheck.axisNames.length === expectedAxisOrder.length
      && expectedAxisOrder.every((name, idx) => openCheck.axisNames[idx] === name);
    const okAxesMatch = Array.isArray(openCheck.okAxes)
      && openCheck.okAxes.length === 2
      && openCheck.okAxes[0] === 'Support preserved'
      && openCheck.okAxes[1] === 'Length delta';

    const passed = defaultOffOk
      && openCheck.delCount > 0
      && openCheck.insCount > 0
      && openCheck.verificationAxesCount === 6
      && axisOrderOk
      && okAxesMatch
      && openCheck.notAvailableCount === 4
      && openCheck.vf11MethodsVisible
      && openCheck.vpNonZeroBbox
      && openCheck.allAxesNonZeroBbox
      && openCheck.mdUnchangedOnOpen
      && openCheck.zeroStepsOnOpen
      && openCheck.inlineStyled === 0
      && !openCheck.hasBannedI8
      && !openCheck.hasUndefined
      && rejectCheck.mdUnchangedOnReject
      && rejectCheck.zeroStepsOnReject
      && acceptUndoCheck.panelRemoved
      && acceptUndoCheck.mutatedOnAccept
      && acceptUndoCheck.acceptProvenanceMachine
      && acceptUndoCheck.acceptLogCountExact
      && acceptUndoCheck.rejectPanelValuesOk
      && acceptUndoCheck.acceptPanelValuesOk
      && acceptUndoCheck.undoOk
      && undoExactMatch
      && acceptUndoCheck.manualEditCountIncremented
      && acceptUndoCheck.manualEditProvenanceTransition
      && acceptUndoCheck.manualEditEntryOk
      && acceptUndoCheck.editLogCount === 5
      && acceptUndoCheck.hasAcceptanceStats
      && !acceptUndoCheck.hasUndefinedInBody
      && maxOverflowPx === 0
      && caseErrors.length === 0
      && externalRequestsCount === 0;

    if (!passed) {
      console.error(`[${tag}] FAILED:`, {
        defaultOffOk,
        defaultOffProposalRequests,
        openCheck,
        rejectCheck,
        acceptUndoCheck: { ...acceptUndoCheck, afterUndoMd: undefined },
        undoExactMatch,
        caseErrors,
        externalRequestsCount,
      });
    }

    return {
      viewport: `${vp.width}x${vp.height}`,
      theme,
      passed,
      default_off_zero_requests: defaultOffOk && defaultOffProposalRequests === 0,
      del_count: openCheck.delCount,
      ins_count: openCheck.insCount,
      verification_axes_count: openCheck.verificationAxesCount,
      verification_axes_ok: openCheck.okAxes,
      verification_axes_not_available_count: openCheck.notAvailableCount,
      vf11_methods_visible: openCheck.vf11MethodsVisible,
      verification_panel_non_zero_bbox: openCheck.vpNonZeroBbox && openCheck.allAxesNonZeroBbox,
      zero_doc_steps_on_open: openCheck.mdUnchangedOnOpen && openCheck.zeroStepsOnOpen,
      zero_doc_steps_on_escape_reject: rejectCheck.mdUnchangedOnReject && rejectCheck.zeroStepsOnReject,
      accept_mutated_doc: acceptUndoCheck.mutatedOnAccept,
      accept_provenance_machine: acceptUndoCheck.acceptProvenanceMachine,
      accept_log_count_exact: acceptUndoCheck.acceptLogCountExact,
      reject_panel_values_ok: acceptUndoCheck.rejectPanelValuesOk,
      accept_panel_values_ok: acceptUndoCheck.acceptPanelValuesOk,
      undo_restored_exact_hash: undoExactMatch,
      manual_edit_logged_el02: acceptUndoCheck.manualEditCountIncremented
        && acceptUndoCheck.manualEditProvenanceTransition
        && acceptUndoCheck.manualEditEntryOk,
      edit_log_entries_count: acceptUndoCheck.editLogCount,
      acceptance_stats_refreshed: acceptUndoCheck.hasAcceptanceStats,
      inline_style_nodes_count: openCheck.inlineStyled,
      banned_i8_strings_count: openCheck.hasBannedI8 ? 1 : 0,
      undefined_strings_count: (openCheck.hasUndefined || acceptUndoCheck.hasUndefinedInBody) ? 1 : 0,
      horizontal_overflow_px: maxOverflowPx,
      console_or_page_errors_count: caseErrors.length,
      external_requests_count: externalRequestsCount,
    };
  } finally {
    await serverOn.close();
  }
}

async function main() {
  const outPath = resolve(argValue('--out') ?? DEFAULT_OUT);
  const chromeBin = findChrome();
  if (!chromeBin) throw new Error('Chromium binary not found (set CHROME_BIN or install playwright chromium)');

  const root = mkdtempSync(join(tmpdir(), 'ux01-03-proposal-browser-'));
  const cases = [];
  /** @type {Array<{ url: string, method: string }>} */
  const networkLog = [];
  try {
    const { cdp, errors } = await connect(chromeBin, 'ux01-03-proposal-chrome-');
    await cdp.send('Network.enable');
    cdp.listeners.push((method, params) => {
      if (method === 'Network.requestWillBeSent' && params?.request?.url) {
        networkLog.push({ url: String(params.request.url), method: String(params.request.method ?? 'GET').toUpperCase() });
      }
    });
    for (const vp of VIEWPORTS) {
      for (const theme of THEMES) {
        cases.push(await runCase(cdp, errors, networkLog, root, vp, theme));
      }
    }
  } finally {
    await stopBrowser();
    rmSync(root, { recursive: true, force: true });
  }

  const allPassed = cases.length === 4 && cases.every((c) => c.passed);
  const record = {
    check: 'UX-01-03-proposal-browser',
    assignment: 'R313/A911',
    provenance: {
      basis: 'LLM-built / synthetic browser verification (provisional)',
      expert_count: 0,
      cost_usd: 0.0,
      offline_i9: true,
      note: 'Provisional synthetic Headless Chromium E2E verification; not a G-02/G-08 gate verdict.',
    },
    all_passed: allPassed,
    cases_total: cases.length,
    cases_passed: cases.filter((c) => c.passed).length,
    cases,
  };

  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, `${JSON.stringify(record, null, 2)}\n`);
  console.log(`UX-01-03 proposal browser check: ${record.cases_passed}/${record.cases_total} passed -> ${outPath}`);
  if (!allPassed) {
    console.error(JSON.stringify(cases.filter((c) => !c.passed), null, 2));
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
