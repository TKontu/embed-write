// @ts-check
// R313/A916 (GE-01..06, VF-07, VF-08, VF-09, VF-10, UX-01..04, EL-02, I3, I5, I6, I7, I8, I9, DE-17, D-197):
// Real Headless Chromium E2E verification for:
//   (A) Opt-in live local-LLM multi-candidate proposal bridge (`--llm-candidates 3`)
//       against local `llama-swap` (`$GQ_MODEL`, never hard-coded card prefix): 1440x900 light & dark (2/2 PASS).
//   (B) Deterministic multi-candidate + VF-08 hidden-candidate reveal browser E2E
//       via injectable `proposalHandler` on `startDemoServer`: 1440x900 light & dark (2/2 PASS).
// Provenance: LLM-built / synthetic live-LLM + deterministic multi-candidate browser verification (provisional),
// expert_count = 0, $0.00 USD, offline_local_only = true (I9), g02_gate_verdict = false, g08_gate_verdict = false.
// Developer bench, unwired by design; CI has no browser or local GPU LLM.
import { createHash } from 'node:crypto';
import { copyFileSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { DEFAULT_DIR, REPO_DIR, startDemoServer } from '../demo/server.js';

const DEFAULT_OUT = join(REPO_DIR, 'experiments', 'results', 'GE-03-live-proposal-browser.json');
const VIEWPORT = { name: 'desktop', width: 1440, height: 900 };
const THEMES = ['light', 'dark'];
const EXPECTED_ORDERING_NOTE = 'Default order by move and register fit, not a verdict.';
const EXPECTED_AXIS_ORDER = [
  'Move preserved',
  'Meaning preserved',
  'Support preserved',
  'Register fit',
  'Grammar',
  'Length delta',
];

const SAMPLE_MD = [
  '# Synthetic Sensor Study',
  '',
  'Thermal drift in capacitive pressure sensors introduces systematic bias of 0.14 mV across 4 heating cycles (Table 1).',
  '',
].join('\n');
const TARGET_TEXT = 'Thermal drift in capacitive pressure sensors introduces systematic bias of 0.14 mV across 4 heating cycles (Table 1).';

const sha256 = (text) => createHash('sha256').update(Buffer.from(text, 'utf8')).digest('hex');

/** @param {string} flag */
function argValue(flag) {
  const idx = process.argv.indexOf(flag);
  return idx >= 0 ? process.argv[idx + 1] : undefined;
}

/**
 * Normalize a local gateway URL so bare host:port (e.g. http://127.0.0.1:9292)
 * targets the OpenAI-compatible `/v1` API root expected by `generation.llm_client.LLMClient`.
 * @param {string} rawUrl
 * @returns {string}
 */
function normalizeLlmUrl(rawUrl) {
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
 * Build a valid 6-axis VF-07 panel for deterministic multi-candidate E2E cases.
 * @param {number} wordDelta
 * @param {number} charDelta
 * @param {boolean} supportPreserved
 */
function makeDeterministicPanel(wordDelta, charDelta, supportPreserved = true) {
  return {
    axes: [
      {
        axis: 'Move preserved',
        status: 'not_available',
        value: null,
        confidence: null,
        method_link: 'docs/architecture.md#59-proposals-and-verification',
        implementation: null,
        note: 'Gated behind G-02 (I6 default-OFF).',
      },
      {
        axis: 'Meaning preserved',
        status: 'not_available',
        value: null,
        confidence: null,
        method_link: 'docs/architecture.md#59-proposals-and-verification',
        implementation: null,
        note: 'Gated behind G-08 (I6 default-OFF).',
      },
      {
        axis: 'Support preserved',
        status: 'ok',
        value: {
          preserved: supportPreserved,
          missing: supportPreserved ? {} : { 'Table 1': 1 },
          added: {},
        },
        confidence: 'deterministic-literal',
        method_link: 'docs/architecture.md#59-proposals-and-verification',
        implementation: 'deterministic',
        note: '',
      },
      {
        axis: 'Register fit',
        status: 'not_available',
        value: null,
        confidence: null,
        method_link: 'docs/architecture.md#59-proposals-and-verification',
        implementation: null,
        note: 'Gated behind G-03 (I6 default-OFF).',
      },
      {
        axis: 'Grammar',
        status: 'not_available',
        value: null,
        confidence: null,
        method_link: 'docs/architecture.md#59-proposals-and-verification',
        implementation: null,
        note: 'Optional local checker not configured.',
      },
      {
        axis: 'Length delta',
        status: 'ok',
        value: {
          original_words: 19,
          candidate_words: 19 + wordDelta,
          word_delta: wordDelta,
          original_chars: TARGET_TEXT.length,
          candidate_chars: TARGET_TEXT.length + charDelta,
          char_delta: charDelta,
        },
        confidence: 'deterministic',
        method_link: 'docs/architecture.md#59-proposals-and-verification',
        implementation: 'deterministic',
        note: '',
      },
    ],
    methods: ['docs/methods/llm-not-final-judge.md'],
  };
}

/**
 * (A) Run one (1440x900, theme) live local-LLM multi-candidate proposal E2E case in Headless Chromium.
 * @param {import('../demo/cdp.js').Cdp} cdp
 * @param {string[]} errors
 * @param {Array<{ url: string, method: string }>} networkLog
 * @param {string} root
 * @param {string} theme
 * @param {{ llmUrl: string, llmModel: string, allowLan: boolean, candidates: number, timeoutMs: number }} llmCfg
 */
async function runLiveCase(cdp, errors, networkLog, root, theme, llmCfg) {
  const tag = `live-${VIEWPORT.name}-${theme}`;
  const fixtures = prepareCaseFixtures(root, tag);

  await cdp.send('Emulation.setDeviceMetricsOverride', {
    width: VIEWPORT.width,
    height: VIEWPORT.height,
    deviceScaleFactor: 1,
    mobile: false,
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
    // 1. Verify GET /api/proposals/status reports enabled: true, mode: "local-llm"
    const statusBody = await (await fetch(`${server.url}api/proposals/status`)).json();
    const statusModeOk = statusBody?.enabled === true && statusBody?.mode === 'local-llm';

    await cdp.send('Page.navigate', { url: `${server.url}?theme=${theme}&watch=0&autosave=0&proposals=1` });
    await cdp.send('Page.bringToFront');
    await waitFor(cdp, async () => Boolean(await cdp.eval(`
      (async () => {
        if (document.readyState !== 'complete') return false;
        const m = await import('/@app/demo/app.js');
        return Boolean(m.demoState?.editor?.view && m.demoState.sample === 'sample-a.md' && m.demoState.proposalsEnabled === true);
      })()
    `)), `live-LLM workbench ready (${tag})`);

    const origMd = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        return m.demoState.editor.getMarkdown();
      })()
    `);
    const origHash = sha256(origMd);

    // Capture the exact POST /api/proposals response without making a second LLM call.
    await cdp.eval(`
      (() => {
        window.__lastProposalApiResponse = null;
        const origFetch = window.fetch.bind(window);
        window.fetch = async (...args) => {
          const response = await origFetch(...args);
          const urlStr = typeof args[0] === 'string' ? args[0] : (args[0]?.url ?? '');
          if (urlStr.includes('/api/proposals') && !urlStr.includes('/status')) {
            try { window.__lastProposalApiResponse = await response.clone().json(); } catch {}
          }
          return response;
        };
      })()
    `);

    // 2. Trigger Mod-Shift-P to invoke live $GQ_MODEL with --llm-candidates 3
    const t0 = Date.now();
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

    await waitFor(
      cdp,
      async () => Boolean(await cdp.eval(`
        Boolean(
          document.querySelector('.proposal .diff')
          && (document.querySelector('.proposal .diff del') || document.querySelector('.proposal .diff ins'))
          && document.querySelector('.proposal .proposal-verification-panel')
        )
      `)),
      `live LLM proposal diff + verification panel visible (${tag})`,
      Math.max(120_000, llmCfg.timeoutMs + 15_000),
    );
    const llmLatencyMs = Date.now() - t0;

    const openCheck = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const { undo } = await import('/@app/src/index.js');
        const apiResp = window.__lastProposalApiResponse ?? null;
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
        const noteEl = panel?.querySelector('.proposal-ordering-note');
        const noteRect = noteEl ? noteEl.getBoundingClientRect() : null;
        const noteText = noteEl?.textContent?.trim() ?? '';
        const noteVisible = Boolean(noteRect && noteRect.width > 0 && noteRect.height > 0);
        const noteHasBannedD197 = /quality|score|coherence|correct|should|must|recommend|best|fix|wrong/i.test(noteText);
        const candBtns = panel ? [...panel.querySelectorAll('.proposal-candidate-btn')] : [];
        const delCount = panel?.querySelectorAll('.diff del').length ?? 0;
        const insCount = panel?.querySelectorAll('.diff ins').length ?? 0;
        const inlineStyled = panel
          ? [panel, ...panel.querySelectorAll('*')].filter((el) => Boolean(el.getAttribute('style'))).length
          : -1;
        const panelText = panel?.textContent ?? '';
        const hasBannedI8 = /quality|score|coherence|correct/i.test(panelText);
        const hasUndefined = /\\bundefined\\b/.test(panelText);
        return {
          apiHasCandidatesArray: Array.isArray(apiResp?.candidates),
          liveCandidatesReturned: Array.isArray(apiResp?.candidates) ? apiResp.candidates.length : 0,
          apiHiddenCount: apiResp?.hidden_count ?? null,
          apiOrderingNote: apiResp?.ordering_note ?? null,
          candidate2Text: Array.isArray(apiResp?.candidates) && apiResp.candidates.length >= 2
            ? apiResp.candidates[1]?.text ?? null
            : null,
          candidate1Text: Array.isArray(apiResp?.candidates) && apiResp.candidates.length >= 1
            ? apiResp.candidates[0]?.text ?? null
            : null,
          candidateButtonsCount: candBtns.length,
          noteVisible,
          noteText,
          noteHasBannedD197,
          delCount,
          insCount,
          verificationAxesCount: axisNodes.length,
          axisNames,
          okAxes,
          notAvailableCount,
          vf11MethodsVisible,
          inlineStyled,
          hasBannedI8,
          hasUndefined,
          mdUnchangedOnOpen: m.demoState.editor.getMarkdown() === ${JSON.stringify(origMd)},
          zeroStepsOnOpen: undo(m.demoState.editor) === false,
          overflowPx: Math.max(0, document.documentElement.scrollWidth - window.innerWidth),
        };
      })()
    `);

    // 3. If live LLM returned >= 2 distinct candidates, switch to Candidate 2 (0 doc steps),
    //    verify diff + 6-axis panel + textarea update in place, and accept Candidate 2.
    const switchAndAcceptCheck = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const { undo } = await import('/@app/src/index.js');
        const forbiddenI8Re = /quality_score|overall_score|combined_score|aggregate_score|composite_score|total_score|weighted_sum|score_mean/i;
        const hex64Re = /^[0-9a-f]{64}$/;
        const hasVf07PanelValues = (pv) => (
          Boolean(pv && typeof pv === 'object' && !Array.isArray(pv))
          && 'Support preserved' in pv
          && 'Length delta' in pv
          && pv['Support preserved']?.status === 'ok'
          && pv['Length delta']?.status === 'ok'
          && !forbiddenI8Re.test(JSON.stringify(pv))
        );

        const panel = document.querySelector('.proposal');
        const apiResp = window.__lastProposalApiResponse ?? null;
        const multiCandidate = Array.isArray(apiResp?.candidates) && apiResp.candidates.length >= 2;
        let switchedToCandidate2 = false;
        let zeroStepsOnSwitch = true;
        let candidate2PanelAxesCount = 0;
        let candidate2TextareaMatches = false;
        let expectedAcceptedText = apiResp?.candidates?.[0]?.text ?? apiResp?.candidate ?? '';

        if (multiCandidate) {
          const cand2Btn = panel?.querySelector('.proposal-candidate-btn[data-candidate-index="1"]')
            ?? panel?.querySelectorAll('.proposal-candidate-btn')?.[1];
          if (cand2Btn) {
            cand2Btn.click();
            switchedToCandidate2 = cand2Btn.getAttribute('aria-pressed') === 'true';
            zeroStepsOnSwitch = m.demoState.editor.getMarkdown() === ${JSON.stringify(origMd)}
              && undo(m.demoState.editor) === false;
            candidate2PanelAxesCount = panel?.querySelectorAll('.proposal-verification-panel .proposal-axis').length ?? 0;
            expectedAcceptedText = apiResp.candidates[1].text;
            const taVal = panel?.querySelector('textarea')?.value ?? '';
            candidate2TextareaMatches = taVal === expectedAcceptedText;
          }
        }

        // Accept active candidate (Candidate 2 when >=2 returned, else Candidate 1)
        document.querySelector('.proposal button[data-action="accept"]').click();
        await m.demoState.flushEditLog();
        const afterAcceptMd = m.demoState.editor.getMarkdown();
        const afterAcceptDocText = m.demoState.editor.view.state.doc.textContent;
        const provAfterAccept = m.demoState.provenance();
        const logAfterAccept = await (await fetch('/api/edit-log')).json();
        const acceptEntry = logAfterAccept.entries?.[0] ?? null;

        // UX-04: single undo immediately after accept restores exact original Markdown
        const undoAfterAcceptOk = undo(m.demoState.editor);
        const afterUndoAfterAcceptMd = m.demoState.editor.getMarkdown();
        await m.demoState.flushEditLog();

        return {
          multiCandidate,
          switchedToCandidate2,
          zeroStepsOnSwitch,
          candidate2PanelAxesCount,
          candidate2TextareaMatches,
          expectedAcceptedText,
          acceptedExactCandidateText: Boolean(expectedAcceptedText)
            && afterAcceptDocText.includes(expectedAcceptedText)
            && acceptEntry?.candidate === expectedAcceptedText
            && acceptEntry?.final_text === expectedAcceptedText,
          panelRemoved: !document.querySelector('.proposal'),
          mutatedOnAccept: afterAcceptMd !== ${JSON.stringify(origMd)},
          provAfterAccept,
          acceptLogCount: logAfterAccept.count,
          acceptEntry,
          acceptEntryRunIdValid: typeof acceptEntry?.generation_run_id === 'string' && hex64Re.test(acceptEntry.generation_run_id),
          acceptPanelValuesOk: hasVf07PanelValues(acceptEntry?.panel_values),
          undoAfterAcceptOk,
          afterUndoAfterAcceptMd,
          overflowPx: Math.max(0, document.documentElement.scrollWidth - window.innerWidth),
        };
      })()
    `);

    const undoExactMatch = switchAndAcceptCheck.afterUndoAfterAcceptMd === origMd
      && sha256(switchAndAcceptCheck.afterUndoAfterAcceptMd) === origHash;

    // 4. Re-apply via redo and append manual follow-up edit -> verify EL-02 machine-edited provenance
    const manualEditCheck = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const { redo } = await import('@milkdown/prose/history');
        const view = m.demoState.editor.view;
        const redone = redo(view.state, view.dispatch);
        await m.demoState.flushEditLog();
        const provBeforeManual = m.demoState.provenance();
        const logBeforeManual = await (await fetch('/api/edit-log')).json();

        let endPos = null;
        const acceptedNodeId = provBeforeManual[0]?.node ?? null;
        view.state.doc.descendants((node, pos) => {
          if (endPos === null && node.isTextblock && node.attrs?.id === acceptedNodeId) {
            endPos = pos + 1 + node.content.size;
          }
        });
        view.dispatch(view.state.tr.insertText(' (manual follow-up)', endPos));
        await m.demoState.flushEditLog();

        const provAfterManual = m.demoState.provenance();
        const logAfterManual = await (await fetch('/api/edit-log')).json();
        const lastEntry = logAfterManual.entries?.[logAfterManual.entries.length - 1] ?? null;
        const pageText = document.body.textContent ?? '';
        return {
          redone,
          manualEditLogged: logAfterManual.count === logBeforeManual.count + 1 && lastEntry?.action === 'edit',
          manualEditRunIdMatches: Boolean(lastEntry?.generation_run_id) && lastEntry.generation_run_id === provBeforeManual[0]?.run,
          manualEditProvenanceTransition: provAfterManual.length === 1
            && provAfterManual[0].kind === 'machine-edited'
            && provAfterManual[0].run === provBeforeManual[0]?.run,
          hasUndefinedInBody: /\\bundefined\\b/.test(pageText),
          overflowPx: Math.max(0, document.documentElement.scrollWidth - window.innerWidth),
        };
      })()
    `);

    const caseErrors = errors.slice(errStart).filter((e) => !isExpectedNoise(e));
    const caseRequests = networkLog.slice(netStart);
    const externalRequestsCount = caseRequests.filter((r) => !isLoopbackOrLocalUrl(r.url)).length;
    const maxOverflowPx = Math.max(openCheck.overflowPx, switchAndAcceptCheck.overflowPx, manualEditCheck.overflowPx);

    const axisOrderOk = Array.isArray(openCheck.axisNames)
      && openCheck.axisNames.length === EXPECTED_AXIS_ORDER.length
      && EXPECTED_AXIS_ORDER.every((name, idx) => openCheck.axisNames[idx] === name);
    const okAxesMatch = Array.isArray(openCheck.okAxes)
      && openCheck.okAxes.length === 2
      && openCheck.okAxes[0] === 'Support preserved'
      && openCheck.okAxes[1] === 'Length delta';
    const acceptProvOk = Array.isArray(switchAndAcceptCheck.provAfterAccept)
      && switchAndAcceptCheck.provAfterAccept.length === 1
      && switchAndAcceptCheck.provAfterAccept[0].kind === 'machine'
      && switchAndAcceptCheck.provAfterAccept[0].run === switchAndAcceptCheck.acceptEntry?.generation_run_id;

    const multiCandidateOk = switchAndAcceptCheck.multiCandidate
      ? (switchAndAcceptCheck.switchedToCandidate2
        && switchAndAcceptCheck.zeroStepsOnSwitch
        && switchAndAcceptCheck.candidate2PanelAxesCount === 6
        && switchAndAcceptCheck.candidate2TextareaMatches)
      : true;

    const passed = statusModeOk
      && openCheck.apiHasCandidatesArray
      && openCheck.liveCandidatesReturned >= 1
      && openCheck.apiHiddenCount === 0
      && openCheck.apiOrderingNote === EXPECTED_ORDERING_NOTE
      && openCheck.noteVisible
      && openCheck.noteText === EXPECTED_ORDERING_NOTE
      && !openCheck.noteHasBannedD197
      && (openCheck.delCount > 0 || openCheck.insCount > 0)
      && openCheck.verificationAxesCount === 6
      && axisOrderOk
      && okAxesMatch
      && openCheck.notAvailableCount === 4
      && openCheck.vf11MethodsVisible
      && openCheck.mdUnchangedOnOpen
      && openCheck.zeroStepsOnOpen
      && openCheck.inlineStyled === 0
      && !openCheck.hasBannedI8
      && !openCheck.hasUndefined
      && multiCandidateOk
      && switchAndAcceptCheck.acceptedExactCandidateText
      && switchAndAcceptCheck.panelRemoved
      && switchAndAcceptCheck.mutatedOnAccept
      && acceptProvOk
      && switchAndAcceptCheck.acceptLogCount === 1
      && switchAndAcceptCheck.acceptEntry?.action === 'accept'
      && switchAndAcceptCheck.acceptEntryRunIdValid
      && switchAndAcceptCheck.acceptPanelValuesOk
      && switchAndAcceptCheck.undoAfterAcceptOk
      && undoExactMatch
      && manualEditCheck.manualEditLogged
      && manualEditCheck.manualEditRunIdMatches
      && manualEditCheck.manualEditProvenanceTransition
      && !manualEditCheck.hasUndefinedInBody
      && maxOverflowPx === 0
      && caseErrors.length === 0
      && externalRequestsCount === 0;

    if (!passed) {
      console.error(`[${tag}] FAILED:`, {
        statusModeOk,
        openCheck,
        switchAndAcceptCheck: { ...switchAndAcceptCheck, afterUndoAfterAcceptMd: undefined },
        acceptProvOk,
        multiCandidateOk,
        undoExactMatch,
        manualEditCheck,
        caseErrors,
        externalRequestsCount,
      });
    }

    return {
      case_kind: 'live-local-llm-multi-candidate',
      viewport: `${VIEWPORT.width}x${VIEWPORT.height}`,
      theme,
      passed,
      status_mode_local_llm: statusModeOk,
      llm_latency_ms: llmLatencyMs,
      llm_candidates_requested: llmCfg.candidates,
      live_candidates_returned: openCheck.liveCandidatesReturned,
      hidden_count_default_off: openCheck.apiHiddenCount === 0,
      ordering_note_visible: openCheck.noteVisible && openCheck.noteText === EXPECTED_ORDERING_NOTE,
      ordering_note_zero_banned_d197: !openCheck.noteHasBannedD197,
      switched_to_candidate_2: switchAndAcceptCheck.switchedToCandidate2,
      zero_doc_steps_on_switch: switchAndAcceptCheck.zeroStepsOnSwitch,
      accepted_exact_candidate_text: switchAndAcceptCheck.acceptedExactCandidateText,
      generation_run_id: switchAndAcceptCheck.acceptEntry?.generation_run_id ?? null,
      del_count: openCheck.delCount,
      ins_count: openCheck.insCount,
      verification_axes_count: openCheck.verificationAxesCount,
      verification_axes_ok: openCheck.okAxes,
      verification_axes_not_available_count: openCheck.notAvailableCount,
      vf11_methods_visible: openCheck.vf11MethodsVisible,
      zero_doc_steps_on_open: openCheck.mdUnchangedOnOpen && openCheck.zeroStepsOnOpen,
      accept_mutated_doc: switchAndAcceptCheck.mutatedOnAccept,
      accept_provenance_machine: acceptProvOk,
      accept_log_count_exact: switchAndAcceptCheck.acceptLogCount === 1 && switchAndAcceptCheck.acceptEntry?.action === 'accept',
      accept_run_id_hex64: switchAndAcceptCheck.acceptEntryRunIdValid,
      accept_panel_values_ok: switchAndAcceptCheck.acceptPanelValuesOk,
      undo_restored_exact_hash: undoExactMatch,
      manual_edit_logged_el02: manualEditCheck.manualEditLogged
        && manualEditCheck.manualEditRunIdMatches
        && manualEditCheck.manualEditProvenanceTransition,
      inline_style_nodes_count: openCheck.inlineStyled,
      banned_i8_strings_count: (openCheck.hasBannedI8 || openCheck.noteHasBannedD197) ? 1 : 0,
      undefined_strings_count: (openCheck.hasUndefined || manualEditCheck.hasUndefinedInBody) ? 1 : 0,
      horizontal_overflow_px: maxOverflowPx,
      console_or_page_errors_count: caseErrors.length,
      external_requests_count: externalRequestsCount,
    };
  } finally {
    await server.close();
  }
}

/**
 * (B) Run one (1440x900, theme) deterministic multi-candidate + VF-08 hidden-candidate reveal
 * browser E2E case in real Headless Chromium via injectable `proposalHandler`.
 * @param {import('../demo/cdp.js').Cdp} cdp
 * @param {string[]} errors
 * @param {Array<{ url: string, method: string }>} networkLog
 * @param {string} root
 * @param {string} theme
 */
async function runDeterministicVf08Case(cdp, errors, networkLog, root, theme) {
  const tag = `det-vf08-${VIEWPORT.name}-${theme}`;
  const fixtures = prepareCaseFixtures(root, tag);

  const cand1Text = 'Thermal drift in capacitive pressure sensors causes a 0.14 mV bias over 4 heating cycles (Table 1).';
  const cand2Text = 'Across 4 heating cycles, thermal drift in capacitive pressure sensors produces 0.14 mV systematic bias (Table 1).';
  const hiddenText = 'Capacitive sensors fluctuate slightly during repeated thermal cycles.';
  const deterministicRunId = sha256(`r313-a916-vf08-det-${theme}`);

  const panel1 = makeDeterministicPanel(-1, cand1Text.length - TARGET_TEXT.length, true);
  const panel2 = makeDeterministicPanel(2, cand2Text.length - TARGET_TEXT.length, true);
  const panelHidden = makeDeterministicPanel(-11, hiddenText.length - TARGET_TEXT.length, false);

  await cdp.send('Emulation.setDeviceMetricsOverride', {
    width: VIEWPORT.width,
    height: VIEWPORT.height,
    deviceScaleFactor: 1,
    mobile: false,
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
    editLogFile: fixtures.editLogFile,
    correctionsDir: join(fixtures.caseDir, 'corr'),
    sectionCorrectionsDir: join(fixtures.caseDir, 'sec'),
    proposalHandler: ({ text }) => ({
      candidate: cand1Text,
      ops: [{ kind: 'replace', original_text: text, candidate_text: cand1Text }],
      panel: panel1,
      generation_run_id: deterministicRunId,
      hidden_count: 1,
      ordering_note: EXPECTED_ORDERING_NOTE,
      candidates: [
        {
          index: 0,
          text: cand1Text,
          ops: [{ kind: 'replace', original_text: text, candidate_text: cand1Text }],
          panel: panel1,
          hidden: false,
          filterReason: null,
        },
        {
          index: 1,
          text: cand2Text,
          ops: [{ kind: 'replace', original_text: text, candidate_text: cand2Text }],
          panel: panel2,
          hidden: false,
          filterReason: null,
        },
        {
          index: 2,
          text: hiddenText,
          ops: [{ kind: 'replace', original_text: text, candidate_text: hiddenText }],
          panel: panelHidden,
          hidden: true,
          filterReason: 'meaning_preservation_below_threshold',
        },
      ],
    }),
  });

  try {
    await cdp.send('Page.navigate', { url: `${server.url}?theme=${theme}&watch=0&autosave=0&proposals=1` });
    await cdp.send('Page.bringToFront');
    await waitFor(cdp, async () => Boolean(await cdp.eval(`
      (async () => {
        if (document.readyState !== 'complete') return false;
        const m = await import('/@app/demo/app.js');
        return Boolean(m.demoState?.editor?.view && m.demoState.sample === 'sample-a.md' && m.demoState.proposalsEnabled === true);
      })()
    `)), `deterministic VF-08 workbench ready (${tag})`);

    const origMd = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        return m.demoState.editor.getMarkdown();
      })()
    `);
    const origHash = sha256(origMd);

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

    await waitFor(
      cdp,
      async () => Boolean(await cdp.eval(`
        Boolean(
          document.querySelector('.proposal .proposal-candidates-bar')
          && document.querySelector('.proposal .proposal-hidden-toggle')
          && document.querySelector('.proposal .proposal-verification-panel')
        )
      `)),
      `deterministic VF-08 multi-candidate proposal visible (${tag})`,
      15_000,
    );

    const flowCheck = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const { undo } = await import('/@app/src/index.js');
        const forbiddenI8Re = /quality_score|overall_score|combined_score|aggregate_score|composite_score|total_score|weighted_sum|score_mean/i;
        const panel = document.querySelector('.proposal');
        const bar = panel?.querySelector('.proposal-candidates-bar');
        const noteEl = bar?.querySelector('.proposal-ordering-note');
        const noteRect = noteEl ? noteEl.getBoundingClientRect() : null;
        const noteVisible = Boolean(noteRect && noteRect.width > 0 && noteRect.height > 0);
        const noteText = noteEl?.textContent?.trim() ?? '';
        const noteHasBannedD197 = /quality|score|coherence|correct|should|must|recommend|best|fix|wrong/i.test(noteText);
        const counterText = bar?.querySelector('.proposal-hidden-counter')?.textContent?.trim() ?? '';
        const toggleBtn = bar?.querySelector('.proposal-hidden-toggle');
        const initialToggleText = toggleBtn?.textContent?.trim() ?? '';
        const initialAriaExpanded = toggleBtn?.getAttribute('aria-expanded') ?? '';

        // 1. Switch Candidate 1 -> Candidate 2 (0 doc steps I5)
        const cand2Btn = bar?.querySelector('.proposal-candidate-btn[data-candidate-index="1"]');
        cand2Btn?.click();
        const switchedToCand2 = cand2Btn?.getAttribute('aria-pressed') === 'true'
          && (panel?.querySelector('textarea')?.value ?? '') === ${JSON.stringify(cand2Text)};
        const zeroStepsAfterSwitch = m.demoState.editor.getMarkdown() === ${JSON.stringify(origMd)}
          && undo(m.demoState.editor) === false;

        // 2. Click "Show hidden" -> "Hide filtered" (aria-expanded="true")
        toggleBtn?.click();
        const revealedToggleText = toggleBtn?.textContent?.trim() ?? '';
        const revealedAriaExpanded = toggleBtn?.getAttribute('aria-expanded') ?? '';
        const hiddenGroup = bar?.querySelector('.proposal-hidden-group');
        const hiddenBtn = hiddenGroup?.querySelector('.proposal-candidate-btn[data-hidden="true"]');

        // 3. Inspect hidden candidate (0 doc steps I5)
        hiddenBtn?.click();
        const inspectedHidden = hiddenBtn?.getAttribute('aria-pressed') === 'true'
          && (panel?.querySelector('textarea')?.value ?? '') === ${JSON.stringify(hiddenText)};
        const zeroStepsAfterHiddenInspect = m.demoState.editor.getMarkdown() === ${JSON.stringify(origMd)}
          && undo(m.demoState.editor) === false;

        const inlineStyled = panel
          ? [panel, ...panel.querySelectorAll('*')].filter((el) => Boolean(el.getAttribute('style'))).length
          : -1;
        const panelText = panel?.textContent ?? '';
        const hasBannedI8 = /quality|score|coherence|correct/i.test(panelText);
        const hasUndefined = /\\bundefined\\b/.test(panelText);
        const overflowDuringInspect = Math.max(0, document.documentElement.scrollWidth - window.innerWidth);

        // 4. Switch back to Candidate 2 and accept
        cand2Btn?.click();
        panel?.querySelector('button[data-action="accept"]')?.click();
        await m.demoState.flushEditLog();

        const afterAcceptMd = m.demoState.editor.getMarkdown();
        const provAfterAccept = m.demoState.provenance();
        const logAfterAccept = await (await fetch('/api/edit-log')).json();
        const acceptEntry = logAfterAccept.entries?.[0] ?? null;

        // 5. UX-04 exact SHA-256 Undo
        const undoOk = undo(m.demoState.editor);
        const afterUndoMd = m.demoState.editor.getMarkdown();
        await m.demoState.flushEditLog();

        const pageText = document.body.textContent ?? '';
        return {
          barPresent: Boolean(bar),
          noteVisible,
          noteText,
          noteHasBannedD197,
          counterText,
          initialToggleText,
          initialAriaExpanded,
          switchedToCand2,
          zeroStepsAfterSwitch,
          revealedToggleText,
          revealedAriaExpanded,
          hiddenBtnPresent: Boolean(hiddenBtn),
          inspectedHidden,
          zeroStepsAfterHiddenInspect,
          inlineStyled,
          hasBannedI8,
          hasUndefined: hasUndefined || /\\bundefined\\b/.test(pageText),
          panelRemoved: !document.querySelector('.proposal'),
          acceptedCand2Text: afterAcceptMd.includes(${JSON.stringify(cand2Text)})
            && acceptEntry?.candidate === ${JSON.stringify(cand2Text)}
            && acceptEntry?.final_text === ${JSON.stringify(cand2Text)},
          provAfterAccept,
          acceptLogCount: logAfterAccept.count,
          acceptEntryAction: acceptEntry?.action ?? null,
          acceptRunIdMatches: acceptEntry?.generation_run_id === ${JSON.stringify(deterministicRunId)},
          acceptPanelValuesWordDelta: acceptEntry?.panel_values?.['Length delta']?.value?.word_delta ?? null,
          acceptPanelValuesNoI8: !forbiddenI8Re.test(JSON.stringify(acceptEntry?.panel_values ?? {})),
          undoOk,
          afterUndoMd,
          overflowPx: Math.max(overflowDuringInspect, Math.max(0, document.documentElement.scrollWidth - window.innerWidth)),
        };
      })()
    `);

    const undoExactMatch = flowCheck.afterUndoMd === origMd && sha256(flowCheck.afterUndoMd) === origHash;
    const caseErrors = errors.slice(errStart).filter((e) => !isExpectedNoise(e));
    const caseRequests = networkLog.slice(netStart);
    const externalRequestsCount = caseRequests.filter((r) => !isLoopbackOrLocalUrl(r.url)).length;
    const acceptProvOk = Array.isArray(flowCheck.provAfterAccept)
      && flowCheck.provAfterAccept.length === 1
      && flowCheck.provAfterAccept[0].kind === 'machine'
      && flowCheck.provAfterAccept[0].run === deterministicRunId;

    const passed = flowCheck.barPresent
      && flowCheck.noteVisible
      && flowCheck.noteText === EXPECTED_ORDERING_NOTE
      && !flowCheck.noteHasBannedD197
      && flowCheck.counterText === '1 hidden (meaning preservation)'
      && flowCheck.initialToggleText === 'Show hidden'
      && flowCheck.initialAriaExpanded === 'false'
      && flowCheck.switchedToCand2
      && flowCheck.zeroStepsAfterSwitch
      && flowCheck.revealedToggleText === 'Hide filtered'
      && flowCheck.revealedAriaExpanded === 'true'
      && flowCheck.hiddenBtnPresent
      && flowCheck.inspectedHidden
      && flowCheck.zeroStepsAfterHiddenInspect
      && flowCheck.inlineStyled === 0
      && !flowCheck.hasBannedI8
      && !flowCheck.hasUndefined
      && flowCheck.panelRemoved
      && flowCheck.acceptedCand2Text
      && acceptProvOk
      && flowCheck.acceptLogCount === 1
      && flowCheck.acceptEntryAction === 'accept'
      && flowCheck.acceptRunIdMatches
      && flowCheck.acceptPanelValuesWordDelta === 2
      && flowCheck.acceptPanelValuesNoI8
      && flowCheck.undoOk
      && undoExactMatch
      && flowCheck.overflowPx === 0
      && caseErrors.length === 0
      && externalRequestsCount === 0;

    if (!passed) {
      console.error(`[${tag}] FAILED:`, {
        flowCheck: { ...flowCheck, afterUndoMd: undefined },
        acceptProvOk,
        undoExactMatch,
        caseErrors,
        externalRequestsCount,
      });
    }

    return {
      case_kind: 'deterministic-vf08-hidden-reveal',
      viewport: `${VIEWPORT.width}x${VIEWPORT.height}`,
      theme,
      passed,
      candidates_bar_present: flowCheck.barPresent,
      ordering_note_visible: flowCheck.noteVisible && flowCheck.noteText === EXPECTED_ORDERING_NOTE,
      ordering_note_zero_banned_d197: !flowCheck.noteHasBannedD197,
      switched_candidate_1_to_2_zero_steps: flowCheck.switchedToCand2 && flowCheck.zeroStepsAfterSwitch,
      hidden_counter_text: flowCheck.counterText,
      hidden_toggle_show_to_hide_filtered: flowCheck.initialToggleText === 'Show hidden'
        && flowCheck.revealedToggleText === 'Hide filtered'
        && flowCheck.revealedAriaExpanded === 'true',
      hidden_candidate_inspected_zero_steps: flowCheck.inspectedHidden && flowCheck.zeroStepsAfterHiddenInspect,
      accepted_candidate_2_exact: flowCheck.acceptedCand2Text,
      accept_provenance_machine: acceptProvOk,
      accept_panel_values_word_delta: flowCheck.acceptPanelValuesWordDelta,
      undo_restored_exact_hash: undoExactMatch,
      inline_style_nodes_count: flowCheck.inlineStyled,
      banned_i8_strings_count: (flowCheck.hasBannedI8 || flowCheck.noteHasBannedD197) ? 1 : 0,
      undefined_strings_count: flowCheck.hasUndefined ? 1 : 0,
      horizontal_overflow_px: flowCheck.overflowPx,
      console_or_page_errors_count: caseErrors.length,
      external_requests_count: externalRequestsCount,
    };
  } finally {
    await server.close();
  }
}

async function main() {
  const outPath = resolve(argValue('--out') ?? DEFAULT_OUT);
  const rawLlmUrl = argValue('--llm-url') ?? process.env.PROPOSAL_LLM_URL ?? 'http://192.168.0.94:9292/v1';
  const llmUrl = normalizeLlmUrl(rawLlmUrl);
  const llmModel = argValue('--llm-model') ?? process.env.GQ_MODEL ?? '';
  const allowLan = process.argv.includes('--allow-lan') || !/127\.0\.0\.1|localhost|\[::1\]/.test(llmUrl);
  const candidates = Number(argValue('--llm-candidates') ?? argValue('--candidates') ?? 3);
  const timeoutMs = Number(argValue('--timeout-ms') ?? 90000);
  const leaseId = argValue('--lease-id') ?? process.env.GQ_LEASE_ID ?? null;

  if (!llmModel) {
    throw new Error('LLM model is required: pass --llm-model <id> or run inside gq with $GQ_MODEL');
  }

  const chromeBin = findChrome();
  if (!chromeBin) throw new Error('Chromium binary not found (set CHROME_BIN or install playwright chromium)');

  const root = mkdtempSync(join(tmpdir(), 'ge03-live-proposal-browser-'));
  const liveCases = [];
  const deterministicCases = [];
  /** @type {Array<{ url: string, method: string }>} */
  const networkLog = [];
  try {
    const { cdp, errors } = await connect(chromeBin, 'ge03-live-proposal-chrome-');
    await cdp.send('Network.enable');
    cdp.listeners.push((method, params) => {
      if (method === 'Network.requestWillBeSent' && params?.request?.url) {
        networkLog.push({ url: String(params.request.url), method: String(params.request.method ?? 'GET').toUpperCase() });
      }
    });
    for (const theme of THEMES) {
      liveCases.push(await runLiveCase(cdp, errors, networkLog, root, theme, {
        llmUrl,
        llmModel,
        allowLan,
        candidates,
        timeoutMs,
      }));
    }
    for (const theme of THEMES) {
      deterministicCases.push(await runDeterministicVf08Case(cdp, errors, networkLog, root, theme));
    }
  } finally {
    await stopBrowser();
    rmSync(root, { recursive: true, force: true });
  }

  const livePassed = liveCases.length === 2 && liveCases.every((c) => c.passed);
  const deterministicPassed = deterministicCases.length === 2 && deterministicCases.every((c) => c.passed);
  const allPassed = livePassed && deterministicPassed;
  const record = {
    check: 'GE-03-live-proposal-browser',
    assignment: 'R313/A916',
    model: llmModel,
    llm_gateway_url: llmUrl,
    llm_candidates_requested: candidates,
    allow_lan: allowLan,
    gq_lease_id: leaseId,
    unload_result: null,
    provenance: {
      basis: 'LLM-built / synthetic live-LLM + deterministic VF-08 multi-candidate browser verification (provisional)',
      expert_count: 0,
      cost_usd: 0.0,
      offline_local_only: true,
      g02_gate_verdict: false,
      g08_gate_verdict: false,
      note: 'Provisional live local-LLM + deterministic VF-08 hidden-candidate Headless Chromium E2E verification on synthetic text only; not a G-02 or G-08 gate verdict.',
    },
    all_passed: allPassed,
    cases_total: liveCases.length + deterministicCases.length,
    cases_passed: liveCases.filter((c) => c.passed).length + deterministicCases.filter((c) => c.passed).length,
    live_cases_total: liveCases.length,
    live_cases_passed: liveCases.filter((c) => c.passed).length,
    deterministic_vf08_cases_total: deterministicCases.length,
    deterministic_vf08_cases_passed: deterministicCases.filter((c) => c.passed).length,
    cases: liveCases,
    deterministic_vf08_cases: deterministicCases,
  };

  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, `${JSON.stringify(record, null, 2)}\n`);
  console.log(
    `GE-03 live+deterministic VF-08 proposal browser check: `
    + `live ${record.live_cases_passed}/${record.live_cases_total}, `
    + `deterministic ${record.deterministic_vf08_cases_passed}/${record.deterministic_vf08_cases_total} `
    + `(${record.cases_passed}/${record.cases_total}) -> ${outPath}`,
  );
  if (!allPassed) {
    console.error(JSON.stringify([
      ...liveCases.filter((c) => !c.passed),
      ...deterministicCases.filter((c) => !c.passed),
    ], null, 2));
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
