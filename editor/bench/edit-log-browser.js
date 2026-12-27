// @ts-check
// IA-05 edit-log hook live wiring browser verification (R313/A878):
// Verifies in real Headless Chromium across 1440x900 and 390x844 in light and dark themes:
// 1. Load live demo with --edit-log <temp>.
// 2. Verify pure human edit emits 0 edit-log entries.
// 3. Dispatch accept on a machine-generated paragraph -> verify POST /api/edit-log persists
//    action: "accept" via GET /api/edit-log.
// 4. Manually type an edit in that machine paragraph -> verify POST /api/edit-log persists
//    action: "edit" with updated final_text.
// 5. Dispatch reject on a second machine paragraph -> verify POST /api/edit-log persists
//    action: "reject".
// 6. Verify 503 opt-in disabled mode (separate server without --edit-log) degrades with
//    0 unexpected console/page errors and 0 POST /api/edit-log requests.
// 7. Dynamically verify 0 console/page errors, 0 px horizontal overflow, I6/I7/I8/I9 clean,
//    and write counts-only JSON (no raw corpus text, no secrets).
// Developer bench, unwired by design; CI has no browser.
import { copyFileSync, mkdirSync, mkdtempSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { DEFAULT_DIR, REPO_DIR, startDemoServer } from '../demo/server.js';

const DEFAULT_OUT = join(REPO_DIR, 'experiments', 'results', 'IA-05-edit-log-browser.json');
const VIEWPORTS = [
  { name: 'desktop', width: 1440, height: 900 },
  { name: 'mobile', width: 390, height: 844 },
];
const THEMES = ['light', 'dark'];

const SAMPLE_MD = [
  '# Synthetic Edit-Log Sample',
  '',
  'Pure human synthetic paragraph.',
  '',
  'Machine synthetic paragraph one.',
  '',
  'Machine synthetic paragraph two.',
  '',
].join('\n');

const EL01_FIELDS = [
  'action',
  'candidate',
  'final_text',
  'generation_run_id',
  'genre',
  'move',
  'original_text',
  'panel_values',
  'section_type',
  'timestamp',
];
const FORBIDDEN_I8_KEY_RE = /overall_score|quality_score|combined_score|weighted_sum|score_mean/i;

/** @param {string} flag */
function argValue(flag) {
  const idx = process.argv.indexOf(flag);
  return idx >= 0 ? process.argv[idx + 1] : undefined;
}

/** @param {unknown} obj @returns {boolean} */
function hasForbiddenI8Key(obj) {
  if (!obj || typeof obj !== 'object') return false;
  if (Array.isArray(obj)) return obj.some((v) => hasForbiddenI8Key(v));
  for (const [k, v] of Object.entries(obj)) {
    if (FORBIDDEN_I8_KEY_RE.test(k)) return true;
    if (hasForbiddenI8Key(v)) return true;
  }
  return false;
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
 * Run one (viewport, theme) IA-05 edit-log live wiring E2E case in real Headless Chromium.
 * @param {import('../demo/cdp.js').Cdp} cdp
 * @param {string[]} errors
 * @param {string} root
 * @param {{ name: string, width: number, height: number }} vp
 * @param {string} theme
 */
async function runCase(cdp, errors, root, vp, theme) {
  const tag = `${vp.name}-${theme}`;
  const fixtures = prepareCaseFixtures(root, tag);

  const enabledServer = await startDemoServer({
    dir: fixtures.samplesDir,
    port: 0,
    editLogFile: fixtures.editLogFile,
    correctionsDir: join(fixtures.caseDir, 'corr-enabled'),
    sectionCorrectionsDir: join(fixtures.caseDir, 'sec-enabled'),
  });
  const disabledServer = await startDemoServer({
    dir: fixtures.samplesDir,
    port: 0,
    correctionsDir: join(fixtures.caseDir, 'corr-disabled'),
    sectionCorrectionsDir: join(fixtures.caseDir, 'sec-disabled'),
  });

  /** @type {string[]} */
  const requestedUrls = [];
  const onNetwork = (method, params) => {
    if (method === 'Network.requestWillBeSent' && params?.request?.url) {
      requestedUrls.push(String(params.request.url));
    }
  };
  cdp.listeners.push(onNetwork);
  await cdp.send('Network.enable');

  try {
    const errStart = errors.length;
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: vp.width,
      height: vp.height,
      deviceScaleFactor: 1,
      mobile: vp.width <= 480,
    });
    await cdp.send('Emulation.setEmulatedMedia', {
      features: [{ name: 'prefers-color-scheme', value: theme }],
    });

    // --- Part A: Live demo WITH --edit-log <temp> ---
    await cdp.send('Page.navigate', { url: `${enabledServer.url}?theme=${theme}&watch=0&autosave=0` });
    await cdp.send('Page.bringToFront');

    await waitFor(cdp, async () => Boolean(await cdp.eval(`
      (async () => {
        if (document.readyState !== 'complete') return false;
        const m = await import('/@app/demo/app.js');
        return Boolean(m.demoState?.editor?.view && m.demoState.sample === 'sample-a.md');
      })()
    `)), `enabled demo ready (${tag})`);

    const overflowInitialPx = await cdp.eval('Math.max(0, document.documentElement.scrollWidth - window.innerWidth)');

    // 1. Pure human edit -> 0 edit-log entries
    await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        await m.demoState.flushEditLog();
        const view = m.demoState.editor.view;
        let human = null;
        view.state.doc.descendants((node, pos) => {
          if (!human && node.isTextblock && node.textContent === 'Pure human synthetic paragraph.') {
            human = { pos, node };
          }
        });
        if (!human) throw new Error('human paragraph not found');
        view.dispatch(view.state.tr.insertText(' Edited by human.', human.pos + 1 + human.node.content.size));
        await m.demoState.flushEditLog();
      })()
    `);
    const afterHuman = await (await fetch(`${enabledServer.url}api/edit-log`)).json();
    const humanEditEntriesCount = afterHuman.count;

    // 2. Mark two paragraphs as machine, accept first, manually edit first, reject second
    const flow = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const view = m.demoState.editor.view;
        const find = (text) => {
          let found = null;
          view.state.doc.descendants((node, pos) => {
            if (!found && node.isTextblock && node.textContent === text) found = { id: node.attrs.id, pos, node };
          });
          return found;
        };
        const p1 = find('Machine synthetic paragraph one.');
        const p2 = find('Machine synthetic paragraph two.');
        if (!p1 || !p2) throw new Error('machine paragraphs not found');

        m.demoState.markMachine('run-browser-ia05', [p1.id, p2.id]);
        m.demoState.acceptMachine([p1.id]);

        // Manual edit of machine paragraph one
        const p1After = find('Machine synthetic paragraph one.');
        view.dispatch(view.state.tr.insertText(' Typed edit.', p1After.pos + 1 + p1After.node.content.size));

        // Reject machine paragraph two
        m.demoState.rejectMachine([p2.id]);

        await m.demoState.flushEditLog();
        return {
          sessionEntriesCount: m.demoState.editLogEntries.length,
          sessionErrorsCount: m.demoState.editLogErrors.length,
          overflowPx: Math.max(0, document.documentElement.scrollWidth - window.innerWidth),
        };
      })()
    `);

    const getRes = await fetch(`${enabledServer.url}api/edit-log`);
    const persisted = await getRes.json();
    const fileMode = statSync(fixtures.editLogFile).mode & 0o777;
    const deleteRes = await fetch(`${enabledServer.url}api/edit-log`, { method: 'DELETE' });

    const actions = persisted.entries.map((e) => e.action);
    const acceptPersisted = actions[0] === 'accept';
    const editPersisted = actions[1] === 'edit' && persisted.entries[1]?.final_text === 'Machine synthetic paragraph one. Typed edit.';
    const rejectPersisted = actions[2] === 'reject';
    const allEl01Valid = persisted.entries.length === 3 && persisted.entries.every((e) => (
      JSON.stringify(Object.keys(e).sort()) === JSON.stringify(EL01_FIELDS)
      && typeof e.panel_values === 'object'
      && e.panel_values !== null
      && !Array.isArray(e.panel_values)
    ));
    const i8Clean = persisted.entries.every((e) => !hasForbiddenI8Key(e.panel_values));
    const i7Clean = humanEditEntriesCount === 0
      && persisted.count === 3
      && acceptPersisted
      && editPersisted
      && rejectPersisted
      && allEl01Valid
      && fileMode === 0o600
      && deleteRes.status === 405;

    // --- Part B: Separate server WITHOUT --edit-log (503 opt-in disabled mode) ---
    const disabledErrStart = errors.length;
    const disabledReqStart = requestedUrls.length;
    const disabledProbe = await fetch(`${disabledServer.url}api/edit-log`);
    const disabledStatus = disabledProbe.status;

    await cdp.send('Page.navigate', { url: `${disabledServer.url}?theme=${theme}&watch=0&autosave=0` });
    await waitFor(cdp, async () => Boolean(await cdp.eval(`
      (async () => {
        if (document.readyState !== 'complete') return false;
        const m = await import('/@app/demo/app.js');
        return Boolean(m.demoState?.editor?.view && m.demoState.sample === 'sample-a.md');
      })()
    `)), `disabled demo ready (${tag})`);

    const disabledFlow = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        await m.demoState.flushEditLog();
        const view = m.demoState.editor.view;
        let p1 = null;
        view.state.doc.descendants((node, pos) => {
          if (!p1 && node.isTextblock && node.textContent === 'Machine synthetic paragraph one.') {
            p1 = { id: node.attrs.id, pos, node };
          }
        });
        if (!p1) throw new Error('disabled mode paragraph not found');
        m.demoState.markMachine('run-browser-disabled', [p1.id]);
        m.demoState.acceptMachine([p1.id]);
        await m.demoState.flushEditLog();
        return {
          sessionErrorsCount: m.demoState.editLogErrors.length,
          overflowPx: Math.max(0, document.documentElement.scrollWidth - window.innerWidth),
        };
      })()
    `);

    const disabledEditLogUrls = requestedUrls.slice(disabledReqStart).filter((u) => u.includes('/api/edit-log'));
    const expectedNoise = (error) => (
      /^log: Failed to load resource: the server responded with a status of (404|503) .*\/api\/(sections|placement|moves|support|register|suppressions|settings|genre-selection|analysis\/status|sidecar|recent-files)/.test(error)
      || /^log: Failed to load resource: the server responded with a status of 503 .*\/api\/edit-log/.test(error)
    );
    const caseErrors = errors.slice(errStart).filter((e) => !expectedNoise(e));
    const disabledErrors = errors.slice(disabledErrStart).filter((e) => !expectedNoise(e));
    if (caseErrors.length > 0) {
      console.error(`[${tag}] unexpected errors:`, caseErrors);
    }

    const i6Clean = disabledStatus === 503
      && disabledFlow.sessionErrorsCount === 0
      && disabledErrors.length === 0
      && disabledEditLogUrls.length <= 1; // at most the single startup GET probe; 0 POSTs

    const externalUrls = requestedUrls.filter((u) => {
      if (u.startsWith('data:') || u.startsWith('blob:') || u.startsWith('about:')) return false;
      try {
        const parsed = new URL(u);
        return parsed.hostname !== '127.0.0.1' && parsed.hostname !== 'localhost';
      } catch {
        return true;
      }
    });
    const i9Clean = externalUrls.length === 0;

    const maxOverflowPx = Math.max(overflowInitialPx, flow.overflowPx, disabledFlow.overflowPx);
    const passed = caseErrors.length === 0
      && maxOverflowPx === 0
      && flow.sessionEntriesCount === 3
      && flow.sessionErrorsCount === 0
      && i6Clean
      && i7Clean
      && i8Clean
      && i9Clean;

    return {
      viewport: `${vp.width}x${vp.height}`,
      theme,
      passed,
      console_or_page_errors_count: caseErrors.length,
      horizontal_overflow_px: maxOverflowPx,
      human_edit_entries_count: humanEditEntriesCount,
      persisted_entries_count: persisted.count,
      accept_persisted: acceptPersisted,
      edit_persisted: editPersisted,
      reject_persisted: rejectPersisted,
      disabled_503_errors_count: disabledErrors.length + disabledFlow.sessionErrorsCount,
      external_requests_count: externalUrls.length,
      i6_clean: i6Clean,
      i7_clean: i7Clean,
      i8_clean: i8Clean,
      i9_clean: i9Clean,
    };
  } finally {
    const idx = cdp.listeners.indexOf(onNetwork);
    if (idx >= 0) cdp.listeners.splice(idx, 1);
    await enabledServer.close();
    await disabledServer.close();
  }
}

async function main() {
  const outPath = resolve(argValue('--out') ?? DEFAULT_OUT);
  const chromeBin = findChrome();
  if (!chromeBin) throw new Error('Chromium binary not found (set CHROME_BIN or install playwright chromium)');

  const root = mkdtempSync(join(tmpdir(), 'ia05-edit-log-browser-'));
  const cases = [];
  try {
    const { cdp, errors } = await connect(chromeBin, 'ia05-edit-log-chrome-');
    for (const vp of VIEWPORTS) {
      for (const theme of THEMES) {
        cases.push(await runCase(cdp, errors, root, vp, theme));
      }
    }
  } finally {
    await stopBrowser();
    rmSync(root, { recursive: true, force: true });
  }

  const allPassed = cases.length === 4 && cases.every((c) => c.passed);
  const record = {
    check: 'IA-05-edit-log-browser',
    assignment: 'R313/A878',
    all_passed: allPassed,
    cases_total: cases.length,
    cases_passed: cases.filter((c) => c.passed).length,
    cases,
  };

  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, `${JSON.stringify(record, null, 2)}\n`);
  console.log(`IA-05 edit-log browser check: ${record.cases_passed}/${record.cases_total} passed -> ${outPath}`);
  if (!allPassed) {
    console.error(JSON.stringify(cases.filter((c) => !c.passed), null, 2));
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
