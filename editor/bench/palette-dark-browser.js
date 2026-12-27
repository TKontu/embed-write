#!/usr/bin/env node
// @ts-check
// LG-03 / LG-04 / LG-05 real Headless Chromium light/dark palette verification:
// Verifies across 4 cases (light/dark x 1440x900 & 390x844) on the live demo page:
// 1. Injected <style id="legend-css"> applies the exact stored legend (light) and
//    legend.dark (dark) --signal-color values from examples/demo/genre.json (I3).
// 2. Computed text-vs-tinted-background WCAG contrast ratio on rendered move signals
//    (context, gap, method, finding) is >= 4.5 in both light and dark themes (LG-04, LG-05),
//    checked both on the live rendered tint and at 18% / 20% sRGB tint over the page surface.
// 3. 0 console/page errors, 0 px horizontal overflow, 0 ProseMirror doc steps, I3/I6/I8/I9 clean.
// Writes counts/ratios-only JSON (no raw corpus text, no secrets).
// Developer bench, unwired by design; CI has no browser.
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { connect, findChrome, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { DEFAULT_DIR, REPO_DIR, startServer } from '../demo/server.js';

const DEFAULT_OUT = join(REPO_DIR, 'experiments', 'results', 'LG-05-dark-palette-browser.json');
const MIN_CONTRAST = 4.5;
const VIEWPORTS = [
  { name: 'desktop', width: 1440, height: 900 },
  { name: 'mobile', width: 390, height: 844 },
];
const THEMES = ['light', 'dark'];

/** @param {string[]} argv */
function parseOutArg(argv) {
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === '--out' && argv[i + 1]) return resolve(argv[i + 1]);
  }
  return DEFAULT_OUT;
}

/**
 * Prepare a temporary sample directory with synthetic markdown covering all 4 demo moves
 * and the real shipped examples/demo/genre.json + examples/demo/legend.json.
 */
function prepareSampleDir() {
  const root = mkdtempSync(join(tmpdir(), 'lg05-palette-browser-'));
  const dir = join(root, 'samples');
  const genresDir = join(root, 'genres');
  mkdirSync(dir, { recursive: true });
  mkdirSync(genresDir, { recursive: true });
  const md = [
    '# Synthetic Palette Verification',
    '',
    'Synthetic context paragraph describing baseline observations in neutral prose.',
    '',
    'Synthetic gap paragraph identifying an open question in the synthetic fixture.',
    '',
    'Synthetic method paragraph describing the synthetic sampling procedure.',
    '',
    'Synthetic finding paragraph reporting the synthetic outcome without claims.',
    '',
  ].join('\n');
  writeFileSync(join(dir, 'palette-sample.md'), md, 'utf8');
  const moves = [
    { block: 1, move: 'context' },
    { block: 2, move: 'gap' },
    { block: 3, move: 'method' },
    { block: 4, move: 'finding' },
  ];
  writeFileSync(join(dir, 'palette-sample.moves.json'), JSON.stringify(moves, null, 2) + '\n', 'utf8');
  copyFileSync(join(DEFAULT_DIR, 'genre.json'), join(dir, 'genre.json'));
  copyFileSync(join(DEFAULT_DIR, 'genre.json'), join(genresDir, 'demo-synthetic.json'));
  copyFileSync(join(DEFAULT_DIR, 'legend.json'), join(dir, 'legend.json'));
  return {
    root,
    dir,
    genresDir,
    settingsFile: join(root, 'settings.json'),
    genreStoreFile: join(root, 'genre-selections.json'),
  };
}

/** @param {string} hex */
function parseHex(hex) {
  const clean = hex.trim().toLowerCase();
  if (!/^#[0-9a-f]{6}$/.test(clean)) throw new Error(`malformed hex colour: ${hex}`);
  return [
    parseInt(clean.slice(1, 3), 16),
    parseInt(clean.slice(3, 5), 16),
    parseInt(clean.slice(5, 7), 16),
  ];
}

/**
 * Parse Chromium getComputedStyle colour strings: rgb(...), rgba(...), color(srgb ...).
 * Returns [r, g, b, a] with r/g/b in 0..255 and a in 0..1.
 * @param {string} str
 * @returns {[number, number, number, number]}
 */
function parseCssColor(str) {
  const s = String(str ?? '').trim();
  const rgbMatch = /^rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)$/.exec(s);
  if (rgbMatch) {
    return [
      Number(rgbMatch[1]),
      Number(rgbMatch[2]),
      Number(rgbMatch[3]),
      rgbMatch[4] === undefined ? 1 : Number(rgbMatch[4]),
    ];
  }
  const srgbMatch = /^color\(srgb\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)(?:\s*\/\s*([\d.]+))?\s*\)$/.exec(s);
  if (srgbMatch) {
    return [
      Math.round(Number(srgbMatch[1]) * 255),
      Math.round(Number(srgbMatch[2]) * 255),
      Math.round(Number(srgbMatch[3]) * 255),
      srgbMatch[4] === undefined ? 1 : Number(srgbMatch[4]),
    ];
  }
  throw new Error(`unsupported computed CSS color: ${s}`);
}

/** @param {number} c */
function toLinear(c) {
  const x = c / 255;
  return x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4;
}

/** @param {[number, number, number]} rgb */
function relativeLuminance([r, g, b]) {
  return 0.2126 * toLinear(r) + 0.7152 * toLinear(g) + 0.0722 * toLinear(b);
}

/** @param {[number, number, number]} fg @param {[number, number, number]} bg */
function contrastRatio(fg, bg) {
  const a = relativeLuminance(fg);
  const b = relativeLuminance(bg);
  const hi = Math.max(a, b);
  const lo = Math.min(a, b);
  return (hi + 0.05) / (lo + 0.05);
}

/**
 * Composite foreground [r,g,b] over background [r,g,b] at alpha in [0, 1].
 * @param {[number, number, number]} fg
 * @param {[number, number, number]} bg
 * @param {number} alpha
 * @returns {[number, number, number]}
 */
function blend(fg, bg, alpha) {
  return [
    Math.round(alpha * fg[0] + (1 - alpha) * bg[0]),
    Math.round(alpha * fg[1] + (1 - alpha) * bg[1]),
    Math.round(alpha * fg[2] + (1 - alpha) * bg[2]),
  ];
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

async function main() {
  const outPath = parseOutArg(process.argv.slice(2));
  const chromeBin = findChrome();
  if (!chromeBin) throw new Error('Headless Chromium binary not found (set CHROME_BIN or install Playwright Chromium)');

  const genre = JSON.parse(readFileSync(join(DEFAULT_DIR, 'genre.json'), 'utf8'));
  const expectedByTheme = {
    light: { ...genre.legend.colors, other: genre.legend.other },
    dark: { ...genre.legend.dark.colors, other: genre.legend.dark.other },
  };
  const { root: tempRoot, dir: sampleDir, genresDir, settingsFile, genreStoreFile } = prepareSampleDir();
  const server = await startServer({ dir: sampleDir, port: 0, genresDir, settingsFile, genreStoreFile });
  const baseUrl = server.url;
  const cases = [];
  let allPassed = true;

  try {
    const { cdp, errors } = await connect(chromeBin, 'lg05-palette-chrome-');

    for (const theme of THEMES) {
      for (const vp of VIEWPORTS) {
        const errorsBefore = errors.length;
        await cdp.send('Emulation.setDeviceMetricsOverride', {
          width: vp.width,
          height: vp.height,
          deviceScaleFactor: 1,
          mobile: vp.name === 'mobile',
        });
        await cdp.send('Emulation.setEmulatedMedia', {
          features: [{ name: 'prefers-color-scheme', value: theme }],
        });

        await cdp.send('Page.navigate', { url: baseUrl });
        await waitFor(
          cdp,
          async () => {
            const count = await cdp.eval(`document.querySelectorAll('.ProseMirror [data-signal-kind]').length`);
            return Number(count) >= 4;
          },
          `rendered move signals for ${theme}/${vp.name}`,
          15000,
        );

        // Capture initial editor text hash and verify zero doc steps occur during inspection.
        const initialTextLen = await cdp.eval(`document.querySelector('.ProseMirror')?.textContent?.length ?? 0`);

        const reading = await cdp.eval(`(() => {
          const styleEl = document.getElementById('legend-css');
          const bodyStyle = getComputedStyle(document.body);
          const editorEl = document.querySelector('.ProseMirror');
          const editorStyle = editorEl ? getComputedStyle(editorEl) : bodyStyle;
          const nodes = [...document.querySelectorAll('.ProseMirror [data-signal-kind]')];
          const signals = nodes.map((el) => {
            const cs = getComputedStyle(el);
            return {
              kind: el.getAttribute('data-signal-kind'),
              signalColor: cs.getPropertyValue('--signal-color').trim().toLowerCase(),
              color: cs.color,
              backgroundColor: cs.backgroundColor,
              inlineStyle: el.getAttribute('style'),
            };
          });
          // Non-document probe outside ProseMirror to read the live computed --signal-color for "other".
          const probe = document.createElement('div');
          probe.className = 'signal';
          probe.setAttribute('data-signal-kind', 'other');
          probe.setAttribute('data-signal-level', 'paragraph');
          probe.style.display = 'none';
          document.body.appendChild(probe);
          const probeCs = getComputedStyle(probe);
          const otherSignal = {
            kind: 'other',
            signalColor: probeCs.getPropertyValue('--signal-color').trim().toLowerCase(),
            color: probeCs.color,
            backgroundColor: probeCs.backgroundColor,
          };
          probe.remove();

          const overflowPx = Math.max(0, document.documentElement.scrollWidth - document.documentElement.clientWidth);
          return {
            mediaMatchesDark: window.matchMedia('(prefers-color-scheme: dark)').matches,
            legendStylePresent: Boolean(styleEl && styleEl.textContent && styleEl.textContent.includes('@media (prefers-color-scheme: dark)')),
            bodyBg: bodyStyle.backgroundColor,
            bodyColor: bodyStyle.color,
            editorColor: editorStyle.color,
            overflowPx,
            signals,
            otherSignal,
            finalTextLen: editorEl ? editorEl.textContent.length : 0,
          };
        })()`);

        const expectedOptionalSidecar404 = (/** @type {string} */ error) =>
          /^log: Failed to load resource: the server responded with a status of 404 .*\/api\/(support|corrections|register|sections|placement|order)\/palette-sample\.md$/.test(
            error,
          );
        const rawErrors = errors.slice(errorsBefore);
        const expectedOptional404Count = rawErrors.filter(expectedOptionalSidecar404).length;
        const newErrors = rawErrors.filter((e) => !expectedOptionalSidecar404(e));
        if (newErrors.length > 0) {
          console.error(`  [${theme}/${vp.name}] unexpected console/page errors:`, newErrors);
        }
        const bodyBgRgba = parseCssColor(reading.bodyBg);
        // When body background is transparent in Chromium light/dark mode, resolve system Canvas fallback.
        /** @type {[number, number, number]} */
        const surfaceRgb = bodyBgRgba[3] === 0
          ? (theme === 'dark' ? [18, 18, 18] : [255, 255, 255])
          : [bodyBgRgba[0], bodyBgRgba[1], bodyBgRgba[2]];

        const expected = expectedByTheme[theme];
        const perKind = {};
        let minLiveRatio = Infinity;
        let minTint18Ratio = Infinity;
        let minTint20Ratio = Infinity;
        let exactColorMatches = 0;
        const checkedSignals = [...reading.signals, reading.otherSignal];

        for (const sig of checkedSignals) {
          const expectedHex = expected[sig.kind].toLowerCase();
          const colorMatch = sig.signalColor === expectedHex;
          if (colorMatch) exactColorMatches += 1;

          const fgRgba = parseCssColor(sig.color);
          /** @type {[number, number, number]} */
          const fgRgb = [fgRgba[0], fgRgba[1], fgRgba[2]];
          const bgRgba = parseCssColor(sig.backgroundColor);
          const liveBgRgb = bgRgba[3] === 0
            ? surfaceRgb
            : blend([bgRgba[0], bgRgba[1], bgRgba[2]], surfaceRgb, bgRgba[3]);
          const liveRatio = contrastRatio(fgRgb, liveBgRgb);

          const signalRgb = parseHex(sig.signalColor);
          const ratioAt18 = contrastRatio(fgRgb, blend(signalRgb, surfaceRgb, 0.18));
          const ratioAt20 = contrastRatio(fgRgb, blend(signalRgb, surfaceRgb, 0.20));

          minLiveRatio = Math.min(minLiveRatio, liveRatio);
          minTint18Ratio = Math.min(minTint18Ratio, ratioAt18);
          minTint20Ratio = Math.min(minTint20Ratio, ratioAt20);

          perKind[sig.kind] = {
            expected_hex: expectedHex,
            computed_signal_color: sig.signalColor,
            exact_match: colorMatch,
            live_contrast_ratio: Number(liveRatio.toFixed(2)),
            tint_18pct_contrast_ratio: Number(ratioAt18.toFixed(2)),
            tint_20pct_contrast_ratio: Number(ratioAt20.toFixed(2)),
          };
        }

        const docSteps = reading.finalTextLen === initialTextLen ? 0 : 1;
        const themeMatch = reading.mediaMatchesDark === (theme === 'dark');
        const casePassed = (
          themeMatch
          && reading.legendStylePresent
          && exactColorMatches === 5
          && reading.signals.length === 4
          && reading.signals.every((/** @type {any} */ s) => s.inlineStyle === null)
          && minLiveRatio >= MIN_CONTRAST
          && minTint18Ratio >= MIN_CONTRAST
          && minTint20Ratio >= MIN_CONTRAST
          && newErrors.length === 0
          && reading.overflowPx === 0
          && docSteps === 0
        );
        if (!casePassed) allPassed = false;

        cases.push({
          case_id: `${theme}_${vp.name}`,
          theme,
          viewport: { width: vp.width, height: vp.height },
          media_matches_dark: reading.mediaMatchesDark,
          legend_style_has_dark_media: reading.legendStylePresent,
          rendered_move_signal_count: reading.signals.length,
          exact_signal_color_matches: exactColorMatches,
          expected_signal_color_count: 5,
          min_live_contrast_ratio: Number(minLiveRatio.toFixed(2)),
          min_tint_18pct_contrast_ratio: Number(minTint18Ratio.toFixed(2)),
          min_tint_20pct_contrast_ratio: Number(minTint20Ratio.toFixed(2)),
          min_contrast_threshold: MIN_CONTRAST,
          console_and_page_error_count: newErrors.length,
          expected_optional_404_count: expectedOptional404Count,
          horizontal_overflow_px: reading.overflowPx,
          doc_steps: docSteps,
          per_kind: perKind,
          passed: casePassed,
        });
      }
    }
  } finally {
    await stopBrowser();
    await server.close();
    removeDir(tempRoot);
  }

  const report = {
    schema_version: 1,
    item: 'LG-03-04-05-genre-palette-dark-and-gate',
    assignment: 'R313/A877',
    invariants_checked: ['I3', 'I6', 'I8', 'I9'],
    min_contrast_threshold: MIN_CONTRAST,
    case_count: cases.length,
    passed_count: cases.filter((c) => c.passed).length,
    all_passed: allPassed,
    cases,
  };

  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, JSON.stringify(report, null, 2) + '\n', 'utf8');
  console.log(`LG-05 palette browser check: ${report.passed_count}/${report.case_count} cases passed -> ${outPath}`);
  if (!allPassed) {
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
