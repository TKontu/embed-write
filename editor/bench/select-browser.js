// RE-11. Run npm run bench:select under cpu:2 at a clean commit. --shots DIR saves six
// representative screenshots outside the repository. --trial exercises the same checks without a record.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve, sep } from 'node:path';
import { CTRL, SHIFT, connect, findChrome, press, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { REPO_DIR, startServer } from '../demo/server.js';
import { syntheticMarkdown } from './fp03-profile.js';
import { THEMES } from './weak-rule.js';
import { decodePng, fillPoints } from './state-rule.js';
import { controlsCaught, judgeDocument, judgeFill, judgePlace, judgeSelection, reading } from './select-rule.js';

const overlays = ['moves', 'register', 'support', 'redundancy', 'topic'];
const levels = ['section', 'paragraph', 'sentence'];
const blockOf = (overlay, level) => overlays.indexOf(overlay) * 3 + levels.indexOf(level);
const viewport = [1366, 768, 1];
const trial = process.argv.includes('--trial');
const shotsAt = process.argv.indexOf('--shots');
const shots = shotsAt < 0 ? null : resolve(process.argv[shotsAt + 1]);
const outFile = join(REPO_DIR, 'experiments/results/RE-11-selection-browser.json');
const record = { item: 'RE-11 with RE-09 and RE-10', reading: 'not finished' };
const git = (...args) => execFileSync('git', args, { cwd: REPO_DIR, encoding: 'utf8' }).trim();

// Fixture and loopback serving adapted from weak-browser.js. Use the actual bench styles and colours.
function fixture() {
  const words = syntheticMarkdown(300).markdown.split('\n\n').filter(b => !/^[#`]/.test(b))
    .join(' ').replace(/\./g, '').toLowerCase().split(/\s+/).slice(0, 100);
  return Array(16).fill(words.join(' ') + '.').join('\n\n') + '\n';
}
async function serve(markdown) {
  const run = await startServer();
  res.server = run;
  const html = readFileSync(new URL('typing-page.html', import.meta.url), 'utf8')
    .replace('<!--IMPORTMAP-->', () => '<script type="importmap">' + JSON.stringify(run.importMap).replace(/</g, '\\u003c') + '</script>')
    .replace('/bench/typing-page.js', '/bench/select-page.js');
  const [demo] = run.server.listeners('request');
  run.server.removeAllListeners('request');
  run.server.on('request', (req, reply) => {
    const { pathname, search } = new URL(req.url, run.url);
    if (pathname !== '/bench' && pathname !== '/bench-document.md') return demo.call(run.server, req, reply);
    const page = pathname === '/bench';
    reply.writeHead(200, { 'content-type': (page ? 'text/html' : 'text/markdown') + '; charset=utf-8', 'cache-control': 'no-store' });
    const withBorder = search === '?border' ? html.replace('</head>', '<style>[data-signal-level] { border-left: 3px solid; }</style></head>') : html;
    reply.end(page ? withBorder : markdown);
  });
  return run.url;
}
const call = (cdp, fn, ...args) => cdp.eval('window.bench.' + fn + '(' + args.map(a => JSON.stringify(a)).join(',') + ')');
async function open(cdp, errors, url, theme, scenario) {
  await cdp.send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: theme }] });
  await cdp.send('Page.navigate', { url: 'about:blank' });
  const href = url + 'bench?' + scenario;
  await cdp.send('Page.navigate', { url: href });
  await waitFor(cdp, async () => errors.length || await cdp.eval('location.href === ' + JSON.stringify(href) + ' && !!window.bench'), 'selection bench', 60_000);
  assert.deepEqual(errors, []);
  const info = await call(cdp, 'info');
  assert.deepEqual(info.viewport, viewport);
  assert.equal(info.theme, theme);
  assert.ok(info.identical && info.lines.length === 16 && info.lines.every(n => n >= 3), '16 identical multi-line paragraphs');
  return info;
}

async function capture(cdp, theme, want, example) {
  const blocks = [];
  let groups = 0;
  const selected = blockOf(want.overlay, want.level);
  while (blocks.length < 16) {
    const from = blocks.length;
    const group = await call(cdp, 'group', from);
    const file = Buffer.from((await cdp.send('Page.captureScreenshot', { format: 'png' })).data, 'base64');
    const shot = decodePng(file);
    assert.deepEqual([shot.width, shot.height], viewport.slice(0, 2));
    const background = shot.at(...group.page);
    for (const { box, lines } of group.blocks) {
      const i = blocks.length;
      const kind = want.on && selected === i && want.level !== 'section' ? 'm' + overlays.indexOf(want.overlay) : null;
      const points = fillPoints(box, lines);
      blocks.push({ background, ...judgeFill(kind, background, points.map(([x, y]) => shot.at(x, y))) });
      if (shots && example && selected === i) writeFileSync(join(shots, theme + '-' + want.level + '.png'), file);
    }
    groups++;
  }
  await call(cdp, 'atTop');
  return { groups, blocks, faults: blocks.flatMap((b, i) => b.fault ? [i] : []) };
}

async function scenario(cdp, theme, name, info, markdown, result) {
  // Start with the unmodified Markdown. Derive the exact permitted edit at the fifth
  // character of the register/paragraph block, independently of what the page reports.
  let expected = markdown;
  const typedBlock = blockOf('register', 'paragraph');
  const paragraphs = markdown.split('\n\n');
  paragraphs[typedBlock] = paragraphs[typedBlock].slice(0, 5) + 'x' + paragraphs[typedBlock].slice(5);
  const edited = paragraphs.join('\n\n');
  assert.equal((await call(cdp, 'state')).markdown, markdown);
  let previousId = null;
  const key = name === 'shortcut' ? 'u' : 'o';
  const actions = [
    ['start', 'store', 'moves', 'paragraph'],
    ...overlays.flatMap(overlay => levels.map(level => ['selection', 'pair', overlay, level])),
    ['selection', 'overlay', 'register', 'sentence'],
    ['selection', 'level', 'register', 'paragraph'],
    ['off', 'cursor', 'register', 'paragraph'],
    ['off', 'off', 'register', 'paragraph'],
    ['off', 'type', 'register', 'paragraph'],
    ['off', 'on again', 'register', 'paragraph'],
  ];
  for (const [part, action, overlay, level] of actions) {
    const before = await call(cdp, 'measure');
    await call(cdp, 'steps');
    switch (action) {
      case 'pair': await call(cdp, 'pair', overlay, level); break;
      case 'overlay': await call(cdp, 'overlay', overlay); break;
      case 'level': await call(cdp, 'level', level); break;
      case 'cursor': await call(cdp, 'cursor', typedBlock); break;
      case 'off': case 'on again': await press(cdp, key, CTRL | SHIFT); break;
      case 'type': await press(cdp, 'x'); expected = edited; break;
      default: await call(cdp, 'store');
    }
    const after = await call(cdp, 'measure');
    const state = await call(cdp, 'state');
    const transactions = await call(cdp, 'steps');
    const on = action !== 'off' && action !== 'type';
    const want = { overlay, level, on, id: info.ids[blockOf(overlay, level)] };
    const { marks, other, markdown: actual, ...plugin } = state;
    const selection = judgeSelection(want, plugin, marks, other);
    const documentFaults = judgeDocument(expected, actual, action === 'type' ? [] : transactions);
    if (action !== 'type' && transactions.length !== 1) documentFaults.push('dispatch count');
    const place = action === 'type' ? null : judgePlace(before, after);
    const example = name === 'baseline' && action === 'pair' && overlay === 'moves';
    const fill = await capture(cdp, theme, want, example);
    const id = on ? want.id : null;
    const changed = previousId !== id;
    result.steps.push({ part, action, want, plugin, marks, other, selection, fill, place, changed,
      document: { transactions, serialized_length: actual.length, equals_expected: actual === expected, faults: documentFaults } });
    previousId = id;
  }
  result.observer_entries = await call(cdp, 'observerAlive');
}

function summarize(scenarios) {
  const { baseline, duplicate, border, shortcut } = scenarios;
  const counts = { start: 0, selection: 0, off: 0, place: Number(!baseline.observer_entries.length), document: 0 };
  for (const s of baseline.steps) {
    counts[s.part] += s.selection.length + s.fill.faults.length;
    counts.place += s.place?.faults.length ?? 0;
    counts.document += s.document.faults.length;
  }
  const duplicates = duplicate.steps.filter(s => s.part === 'start' || s.part === 'selection').map(s => {
    const target = s.want.overlay === 'moves' && s.want.level === 'paragraph';
    const expected = target ? [s.want.id, duplicate.info.ids[15]] : [s.want.id];
    return { target, expected, marked: s.marks.map(m => m.id), faults: s.selection, fillFaultIds: s.fill.faults.map(i => duplicate.info.ids[i]) };
  });
  const moved = border.steps.filter(s => s.place).map(s => ({ changed: s.changed, faults: s.place.faults }));
  const off = shortcut.steps.find(s => s.action === 'off');
  const controls = controlsCaught({ duplicate: duplicates, border: moved, shortcut: { on: off.plugin.on, faults: off.selection } });
  return { counts, faults: Object.values(counts).reduce((a, b) => a + b, 0), controls };
}

// The save/cleanup pattern is copied from provenance-browser.js. Preserve any failed full run.
function save() {
  let path = outFile;
  for (let i = 1; record.reading !== 'all parts pass' && (path === outFile || existsSync(path)); i++) {
    path = outFile.replace(/\.json$/, '-failed-' + i + '.json');
  }
  writeFileSync(path, JSON.stringify(record, null, 1) + '\n', { flag: 'wx' });
  console.log(path);
}
async function cleanup() {
  res.ws?.close();
  await stopChrome(res.chrome);
  if (res.profile) {
    removeDir(res.profile);
    assert.ok(!existsSync(res.profile), 'profile directory left');
  }
  if (res.server) {
    res.server.server.closeAllConnections();
    await res.server.close();
  }
}

async function run() {
  if (shots) {
    assert.ok(shots !== REPO_DIR && !shots.startsWith(REPO_DIR + sep), 'screenshots belong outside the repository');
    mkdirSync(shots, { recursive: true });
  }
  if (!trial) {
    assert.equal(git('status', '--porcelain'), '', 'the full run needs a clean commit');
    assert.ok(!existsSync(outFile), 'a full record already exists');
  }
  const markdown = fixture();
  Object.assign(record, { commit: git('rev-parse', 'HEAD'),
    started: new Date().toISOString(), viewport, environment: 'Headless Chromium, synthetic LLM-built text, made-up signals. No person judged anything (G-09).',
    fixture: '16 identical 100-word paragraphs; first 15 carry confirmed signals at 0.9, one per overlay then level; block 16 is plain.',
    overlays, levels, fill: 'Worst of nine text-free pixels against the unrounded 18% mix or page background; tolerance 2/255 per channel.',
    place: 'Per block in document order: maximum box and line displacement (CSS px), threshold 0.01; DOM identity, scroll size and all layout-shift entries.',
    math_threads: Object.fromEntries(['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'].map(k => [k, process.env[k]])), runs: [] });
  const url = await serve(markdown);
  const { cdp, errors } = await connect(findChrome(), 'r313-a246-select-');
  record.browser = (await cdp.send('Browser.getVersion')).product;
  console.log('Lane browser PID and profile:', res.chrome.pid, res.profile);
  await cdp.send('Emulation.setDeviceMetricsOverride', { width: viewport[0], height: viewport[1], deviceScaleFactor: 1, mobile: false });
  await cdp.send('Emulation.setFocusEmulationEnabled', { enabled: true });
  for (const theme of THEMES) {
    const result = { theme, scenarios: {} };
    record.runs.push(result);
    for (const name of ['baseline','duplicate','border','shortcut']) {
      const info = await open(cdp, errors, url, theme, name);
      const detail = { info, steps: [] };
      result.scenarios[name] = detail;
      await scenario(cdp, theme, name, info, markdown, detail);
      assert.deepEqual(errors, []);
      console.log(theme, name, detail.steps.length, 'steps');
    }
    Object.assign(result, summarize(result.scenarios));
    console.log(theme, result.counts, result.controls);
  }
  record.reading = reading(record.runs);
}

// A crashed target can leave a CDP call pending. Stop only this run's browser and server.
let abort;
const aborted = new Promise((_, reject) => { abort = reason => reject(Error(reason)); });
const timeout = setTimeout(() => abort('bench timed out'), 12 * 60_000);
for (const sig of ['SIGINT','SIGTERM']) process.once(sig, () => abort(sig));
try {
  await Promise.race([run(), aborted]);
} catch (error) {
  record.reading = 'not finished: ' + error.message;
  console.error(error);
} finally {
  clearTimeout(timeout);
  try { await cleanup(); } catch (error) {
    record.reading = 'cleanup failed: ' + error.message;
    console.error(error);
  }
}
record.ended = new Date().toISOString();
if (!trial && record.commit) save();
if (trial && shots) writeFileSync(join(shots, 'trial.json'), JSON.stringify(record) + '\n', { flag: 'wx' });
console.log(record.reading);
process.exitCode = Number(record.reading !== 'all parts pass');
