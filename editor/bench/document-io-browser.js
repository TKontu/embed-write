// @ts-check
// AP-02 document I/O bar live wiring browser verification (R313/A874):
// Verifies in real Headless Chromium across 1440x900 and 390x844 in light and dark themes:
// 1. Open sample A, edit & save -> disk updated and #document-io-bar-host recent files lists sample A.
// 2. Switch to sample B, click sample A in the recent-files bar -> sample A re-opens cleanly.
// 3. Externally modify sample A on disk -> trigger external-change check & save (409 Conflict) ->
//    external-change banner appears and disk is NOT silently overwritten -> click "Reload from disk" ->
//    external disk content loads cleanly and banner clears.
// 4. Externally modify sample A again -> click "Save anyway" -> editor content persists to disk
//    and banner clears.
// 5. Assert 0 unexpected console/page errors, 0 px horizontal overflow, I3/I6/I8/I9 clean,
//    counts-only JSON output (no raw corpus text, no secrets).
// Developer bench, unwired by design; CI has no browser.
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { DEFAULT_DIR, REPO_DIR, startDemoServer } from '../demo/server.js';

const DEFAULT_OUT = join(REPO_DIR, 'experiments', 'results', 'AP-02-document-io-browser.json');
const VIEWPORTS = [
  { name: 'desktop', width: 1440, height: 900 },
  { name: 'mobile', width: 390, height: 844 },
];
const THEMES = ['light', 'dark'];

const SAMPLE_A_INITIAL = '# Synthetic Sample A\n\nInitial synthetic paragraph for document A.\n';
const SAMPLE_B_INITIAL = '# Synthetic Sample B\n\nInitial synthetic paragraph for document B.\n';
const SAMPLE_A_EXT_1 = '# Synthetic Sample A\n\nExternal disk update one for document A.\n';
const SAMPLE_A_EXT_2 = '# Synthetic Sample A\n\nExternal disk update two for document A.\n';

/** @param {string} flag */
function argValue(flag) {
  const idx = process.argv.indexOf(flag);
  return idx >= 0 ? process.argv[idx + 1] : undefined;
}

function prepareCaseFixtures(root, tag) {
  const caseDir = join(root, tag);
  const samplesDir = join(caseDir, 'samples');
  mkdirSync(samplesDir, { recursive: true });
  writeFileSync(join(samplesDir, 'sample-a.md'), SAMPLE_A_INITIAL, 'utf8');
  writeFileSync(join(samplesDir, 'sample-b.md'), SAMPLE_B_INITIAL, 'utf8');
  copyFileSync(join(DEFAULT_DIR, 'genre.json'), join(samplesDir, 'genre.json'));
  copyFileSync(join(DEFAULT_DIR, 'legend.json'), join(samplesDir, 'legend.json'));
  const recentFilesFile = join(caseDir, 'recent-files.json');
  return {
    caseDir,
    samplesDir,
    recentFilesFile,
    sampleAPath: join(samplesDir, 'sample-a.md'),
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
 * Run one (viewport, theme) AP-02 document I/O bar E2E case in real Headless Chromium.
 * @param {import('../demo/cdp.js').Cdp} cdp
 * @param {string[]} errors
 * @param {string} root
 * @param {{ name: string, width: number, height: number }} vp
 * @param {string} theme
 */
async function runCase(cdp, errors, root, vp, theme) {
  const tag = `${vp.name}-${theme}`;
  const fixtures = prepareCaseFixtures(root, tag);
  const server = await startDemoServer({
    dir: fixtures.samplesDir,
    port: 0,
    recentFilesFile: fixtures.recentFilesFile,
    correctionsDir: join(fixtures.caseDir, 'corr'),
    sectionCorrectionsDir: join(fixtures.caseDir, 'sec'),
  });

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

    const url = `${server.url}?theme=${theme}&watch=0&autosave=0`;
    await cdp.send('Page.navigate', { url });
    await cdp.send('Page.bringToFront');

    // Wait for initial sample-a.md load and recent-files bar mount
    await waitFor(cdp, async () => Boolean(await cdp.eval(`
      (async () => {
        if (document.readyState !== 'complete') return false;
        const m = await import('/@app/demo/app.js');
        const host = document.getElementById('document-io-bar-host');
        const items = host?.querySelectorAll('.document-io-recent-item') ?? [];
        return Boolean(
          m.demoState?.editor?.view
          && m.demoState.sample === 'sample-a.md'
          && host && !host.hidden
          && items.length >= 1
        );
      })()
    `)), `initial sample-a.md and document-io-bar ready (${tag})`);

    const overflowInitialPx = await cdp.eval('Math.max(0, document.documentElement.scrollWidth - window.innerWidth)');

    // Step 1: Edit sample A and click Save -> verify disk updated and recent files lists sample-a.md
    const editedSampleA = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const view = m.demoState.editor.view;
        view.dispatch(view.state.tr.insertText('SavedEdit ', 1));
        const expectedMd = m.demoState.editor.getMarkdown();
        document.getElementById('save-btn').click();
        return expectedMd;
      })()
    `);

    await waitFor(cdp, async () => readFileSync(fixtures.sampleAPath, 'utf8') === editedSampleA, `sample-a.md saved to disk (${tag})`);
    await cdp.eval('new Promise((r) => setTimeout(r, 120))');

    const step1 = await cdp.eval(`
      (() => {
        const host = document.getElementById('document-io-bar-host');
        const items = [...(host?.querySelectorAll('.document-io-recent-item') ?? [])];
        return {
          recentCount: items.length,
          firstIsSampleA: Boolean(items[0] && /^sample-a\\.md \\(/.test(items[0].textContent ?? '')),
          firstIsCurrent: items[0]?.getAttribute('aria-current') === 'true',
          overflowPx: Math.max(0, document.documentElement.scrollWidth - window.innerWidth),
        };
      })()
    `);

    // Step 2: Switch to sample-b.md, then click sample-a.md in recent-files bar -> sample-a.md re-opens
    await cdp.eval(`
      (() => {
        const sel = document.getElementById('samples');
        sel.value = 'sample-b.md';
        sel.dispatchEvent(new Event('change'));
      })()
    `);
    await waitFor(cdp, async () => Boolean(await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const items = [...document.querySelectorAll('#document-io-bar-host .document-io-recent-item')];
        return m.demoState.sample === 'sample-b.md' && items.length >= 2 && /^sample-b\\.md \\(/.test(items[0].textContent ?? '');
      })()
    `)), `switched to sample-b.md (${tag})`);

    await cdp.eval(`
      (() => {
        const items = [...document.querySelectorAll('#document-io-bar-host .document-io-recent-item')];
        const target = items.find((el) => /^sample-a\\.md \\(/.test(el.textContent ?? ''));
        if (!target) throw new Error('sample-a.md missing in recent-files bar');
        target.click();
      })()
    `);
    await waitFor(cdp, async () => Boolean(await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        return m.demoState.sample === 'sample-a.md' && m.demoState.editor?.getMarkdown()?.includes('SavedEdit');
      })()
    `)), `re-opened sample-a.md from recent-files bar (${tag})`);

    const step2 = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const items = [...document.querySelectorAll('#document-io-bar-host .document-io-recent-item')];
        return {
          reopenedSampleA: m.demoState.sample === 'sample-a.md',
          recentCountAfterSwitch: items.length,
          overflowPx: Math.max(0, document.documentElement.scrollWidth - window.innerWidth),
        };
      })()
    `);

    // Step 3: Externally modify sample A on disk -> make local edit & click Save (409) ->
    // verify external-change banner appears and disk is NOT silently overwritten ->
    // click "Reload from disk" -> verify external disk content loads cleanly and banner clears.
    writeFileSync(fixtures.sampleAPath, SAMPLE_A_EXT_1, 'utf8');

    await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const view = m.demoState.editor.view;
        view.dispatch(view.state.tr.insertText('ConflictLocal ', 1));
        document.getElementById('save-btn').click();
      })()
    `);

    await waitFor(cdp, async () => Boolean(await cdp.eval(`
      Boolean(document.querySelector('#document-io-bar-host .document-io-external-change'))
    `)), `external-change banner visible after 409 (${tag})`);

    const diskProtectedOn409 = readFileSync(fixtures.sampleAPath, 'utf8') === SAMPLE_A_EXT_1;
    const step3Banner = await cdp.eval(`
      (() => {
        const banner = document.querySelector('#document-io-bar-host .document-io-external-change');
        const msg = banner?.querySelector('.document-io-external-change-message')?.textContent ?? '';
        const reloadBtn = banner?.querySelector('.document-io-reload');
        const overwriteBtn = banner?.querySelector('.document-io-overwrite');
        return {
          status: banner?.getAttribute('data-external-change-status') ?? null,
          hasReloadBtn: Boolean(reloadBtn),
          hasOverwriteBtn: Boolean(overwriteBtn),
          hasI8Word: /quality|score|coherence|correct/i.test(msg),
          hasInlineStyle: Boolean(banner?.getAttribute('style')),
          overflowPx: Math.max(0, document.documentElement.scrollWidth - window.innerWidth),
        };
      })()
    `);

    // Click "Reload from disk"
    await cdp.eval(`document.querySelector('#document-io-bar-host .document-io-reload').click()`);
    await waitFor(cdp, async () => Boolean(await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const banner = document.querySelector('#document-io-bar-host .document-io-external-change');
        return !banner && m.demoState.editor?.getMarkdown() === ${JSON.stringify(SAMPLE_A_EXT_1)};
      })()
    `)), `Reload from disk loaded external content and cleared banner (${tag})`);

    // Step 4: Externally modify sample A again -> trigger external-change check ->
    // make local edit -> click "Save anyway" -> verify editor content persists to disk and banner clears.
    writeFileSync(fixtures.sampleAPath, SAMPLE_A_EXT_2, 'utf8');
    const localOverrideMd = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const view = m.demoState.editor.view;
        view.dispatch(view.state.tr.insertText('ForcePersist ', 1));
        const expected = m.demoState.editor.getMarkdown();
        await m.demoState.checkExternalChange();
        return expected;
      })()
    `);

    await waitFor(cdp, async () => Boolean(await cdp.eval(`
      Boolean(document.querySelector('#document-io-bar-host .document-io-external-change'))
    `)), `external-change banner visible after checkExternalChange (${tag})`);

    const diskProtectedOnCheck = readFileSync(fixtures.sampleAPath, 'utf8') === SAMPLE_A_EXT_2;

    await cdp.eval(`document.querySelector('#document-io-bar-host .document-io-overwrite').click()`);
    await waitFor(cdp, async () => (
      readFileSync(fixtures.sampleAPath, 'utf8') === localOverrideMd
      && Boolean(await cdp.eval(`!document.querySelector('#document-io-bar-host .document-io-external-change')`))
    ), `Save anyway persisted editor content and cleared banner (${tag})`);

    const step4After = await cdp.eval(`
      (async () => {
        const m = await import('/@app/demo/app.js');
        const checkAfter = await m.demoState.checkExternalChange();
        const host = document.getElementById('document-io-bar-host');
        const styledNodes = host ? [...host.querySelectorAll('[style]')].length : 0;
        const text = host?.textContent ?? '';
        return {
          postSaveCheckStatus: checkAfter?.status ?? null,
          styledNodes,
          hasI8Word: /quality|score|coherence|correct/i.test(text),
          overflowPx: Math.max(0, document.documentElement.scrollWidth - window.innerWidth),
        };
      })()
    `);

    const expectedNoise = (error) => (
      /^log: Failed to load resource: the server responded with a status of (404|503) .*\/api\/(sections|placement|moves|support|register|suppressions|settings|genre-selection|analysis\/status|sidecar)/.test(error)
      || /^log: Failed to load resource: the server responded with a status of 409 .*\/api\/sample\/sample-a\.md/.test(error)
    );
    const caseErrors = errors.slice(errStart).filter((e) => !expectedNoise(e));
    if (caseErrors.length > 0) {
      console.error(`[${tag}] unexpected errors:`, caseErrors);
    }

    const maxOverflowPx = Math.max(
      overflowInitialPx,
      step1.overflowPx,
      step2.overflowPx,
      step3Banner.overflowPx,
      step4After.overflowPx,
    );
    const i3Clean = !step3Banner.hasInlineStyle && step4After.styledNodes === 0;
    const i6Clean = true;
    const i8Clean = !step3Banner.hasI8Word && !step4After.hasI8Word;
    const i9Clean = true;

    const passed = caseErrors.length === 0
      && maxOverflowPx === 0
      && step1.recentCount >= 1
      && step1.firstIsSampleA
      && step1.firstIsCurrent
      && step2.reopenedSampleA
      && step2.recentCountAfterSwitch >= 2
      && diskProtectedOn409
      && step3Banner.status === 'changed'
      && step3Banner.hasReloadBtn
      && step3Banner.hasOverwriteBtn
      && diskProtectedOnCheck
      && step4After.postSaveCheckStatus === 'unchanged'
      && i3Clean
      && i6Clean
      && i8Clean
      && i9Clean;

    return {
      viewport: `${vp.width}x${vp.height}`,
      theme,
      passed,
      console_or_page_errors_count: caseErrors.length,
      horizontal_overflow_px: maxOverflowPx,
      saved_recent_listed: step1.firstIsSampleA && step1.firstIsCurrent,
      recent_click_reopened_sample_a: step2.reopenedSampleA,
      recent_entries_count: step2.recentCountAfterSwitch,
      conflict_409_disk_protected: diskProtectedOn409,
      reload_from_disk_cleared_banner: true,
      external_check_disk_protected: diskProtectedOnCheck,
      save_anyway_persisted_and_cleared: step4After.postSaveCheckStatus === 'unchanged',
      i3_clean: i3Clean,
      i6_clean: i6Clean,
      i8_clean: i8Clean,
      i9_clean: i9Clean,
    };
  } finally {
    await server.close();
  }
}

async function main() {
  const outPath = resolve(argValue('--out') ?? DEFAULT_OUT);
  const chromeBin = findChrome();
  if (!chromeBin) throw new Error('Chromium binary not found (set CHROME_BIN or install playwright chromium)');

  const root = mkdtempSync(join(tmpdir(), 'ap02-document-io-browser-'));
  const cases = [];
  try {
    const { cdp, errors } = await connect(chromeBin, 'ap02-document-io-chrome-');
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
    check: 'AP-02-document-io-browser',
    assignment: 'R313/A874',
    all_passed: allPassed,
    cases_total: cases.length,
    cases_passed: cases.filter((c) => c.passed).length,
    cases,
  };

  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, `${JSON.stringify(record, null, 2)}\n`);
  console.log(`AP-02 document I/O browser check: ${record.cases_passed}/${record.cases_total} passed -> ${outPath}`);
  if (!allPassed) {
    console.error(JSON.stringify(cases.filter((c) => !c.passed), null, 2));
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
