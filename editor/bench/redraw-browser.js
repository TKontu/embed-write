// EP-02 developer bench, unwired by design. Run npm run bench:redraw in editor/ under cpu:2.
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { connect, findChrome, press, removeDir, res, stopChrome, waitFor } from '../demo/cdp.js';
import { REPO_DIR, startServer } from '../demo/server.js';
import { syntheticMarkdown } from './fp03-profile.js';
import { kindOf, reading } from './redraw-rule.js';

async function serve(doc) {
  const run = await startServer();
  const html = readFileSync(new URL('typing-page.html', import.meta.url), 'utf8')
    .replace('<!--IMPORTMAP-->', () => '<script type="importmap">' + JSON.stringify(run.importMap).replace(/</g, '\\u003c') + '</script>')
    .replace('/bench/typing-page.js', '/bench/redraw-page.js');
  const [demo] = run.server.listeners('request');
  run.server.removeAllListeners('request');
  run.server.on('request', (req, reply) => {
    if (req.url !== '/bench' && req.url !== '/bench-document.md') return demo(req, reply);
    const page = req.url === '/bench';
    reply.writeHead(200, { 'content-type': (page ? 'text/html' : 'text/markdown') + '; charset=utf-8', 'cache-control': 'no-store' });
    reply.end(page ? html : doc.markdown);
  });
  return run;
}

async function exercise(cdp, errors, url, arm, control) {
  const call = (fn, ...args) => cdp.eval('window.bench.' + fn + '(' + args.map(v => JSON.stringify(v)).join(',') + ')');
  await cdp.send('Emulation.setFocusEmulationEnabled', { enabled: true });
  await cdp.send('Page.navigate', { url: url + 'bench' });
  await waitFor(cdp, async () => errors.length || await cdp.eval('!!window.bench'), 'redraw page', 120000);
  const checkPage = () => { if (errors.length) throw new Error(errors.join('\n')); };
  checkPage();
  arm.page = await call('info');
  const { sites } = arm.page;
  const keys = { letter: 'x', backspace: 'Backspace', enter: 'Enter', join: 'Backspace' };
  async function action(name, site = null) {
    await call('begin', name, site?.index ?? null);
    if (keys[name]) await press(cdp, keys[name]);
    const r = await call('end', control);
    checkPage();
    const counts = arm.actions[name] ??= { repetitions: 0, exceptions: [], records: {}, viewUpdates: {} };
    counts.repetitions++;
    for (const [k,v] of Object.entries(r.records)) counts.records[k] = (counts.records[k] ?? 0) + v;
    counts.viewUpdates[r.updates] = (counts.viewUpdates[r.updates] ?? 0) + 1;
    if (r.targets?.length === 1) (counts.targetIndices ??= []).push(r.targets[0].index);
    if (r.faults.length) counts.exceptions.push({
      repetition: counts.repetitions, site: site ?? r.targets, changes: r.faults,
    });
    if (name === 'enter') {
      counts.tintedBefore = (counts.tintedBefore ?? 0) + Number(r.splitWasTinted);
      counts.lostTint = (counts.lostTint ?? 0) + Number(r.splitTintLost);
    }
    if (r.lost) throw new Error('lost key: ' + name + ' at block ' + site.index + ', repetition ' + counts.repetitions);
  }
  if (control) {
    for (const site of sites.slice(0,5)) {
      await call('place', site.index, false);
      await action('letter', site);
      await action('backspace', site);
    }
  } else {
    for (const site of sites) {
      await call('place', site.index, false);
      for (const name of ['letter','backspace']) for (let i=0; i<200; i++) await action(name, site);
    }
  }
  for (let i=0; i<(control ? 5 : 20); i++) {
    const site = sites[i % sites.length];
    await call('place', site.index, true);
    await action('enter', site);
    await action('join', site);
  }
  // Restore the starting signal set after the final join, outside the action windows.
  await call('place', sites[0].index, true);
  const sets = control ? ['one','all','combined','one','all'] :
    [...Array(50).fill('one'), ...Array(5).fill('all'), ...Array(5).fill('combined')];
  for (const name of sets) await action(name);
  for (let i=0; i<(control ? 5 : 10); i++) {
    await action('off');
    await action('on');
  }
  arm.outsideWindow = await call('finish');
  checkPage();
}

const git = (...args) => execFileSync('git', args, { cwd: REPO_DIR, encoding: 'utf8' }).trim();
if (git('status','--porcelain')) throw new Error('the full run requires a clean commit');
const file = join(REPO_DIR, 'experiments/results/EP-02-redraw-browser.json');
if (existsSync(file)) throw new Error('a run record already exists');
const doc = syntheticMarkdown(10000);
const report = { commit: git('rev-parse','HEAD'), started: new Date().toISOString(), words: doc.words,
  environment: 'headless Chromium, synthetic LLM-built text, made-up signals and no real analysis',
  mathThreads: Object.fromEntries(['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'].map(k => [k, process.env[k]])),
  attempts: [] };
const server = await serve(doc);
try {
  for (let attempt = 1; attempt <= 2; attempt++) {
    const run = { void: false, main: { actions: {} }, control: { actions: {} }, reading: null };
    report.attempts.push(run);
    let timer;
    try {
      const { cdp, errors } = await connect(findChrome(), 'ep02-redraw-chrome-');
      run.browser = (await cdp.send('Browser.getVersion')).product;
      const failure = new Promise((_, reject) => {
        cdp.listeners.push(method => { if (method === 'Inspector.targetCrashed') reject(new Error('page crashed')); });
        res.ws.addEventListener('close', () => reject(new Error('browser connection closed')), { once: true });
        timer = setTimeout(() => reject(new Error('browser failed to finish in 15 minutes')), 900000);
      });
      await cdp.send('Inspector.enable');
      await Promise.race([(async () => {
        await exercise(cdp, errors, server.url, run.main, false);
        await exercise(cdp, errors, server.url, run.control, true);
      })(), failure]);
      run.controlFailures = {};
      for (const [name, s] of Object.entries(run.control.actions)) {
        const kind = kindOf[name];
        run.controlFailures[kind] = (run.controlFailures[kind] ?? 0) + s.exceptions.length;
      }
      const exceptions = Object.values(run.main.actions).reduce((sum, s) => sum + s.exceptions.length, 0);
      run.reading = reading(false, run.controlFailures, exceptions);
    } catch (error) {
      run.void = true;
      run.reason = error.message;
    } finally {
      clearTimeout(timer);
      res.ws?.close();
      await stopChrome(res.chrome);
      if (res.profile) {
        removeDir(res.profile);
        if (existsSync(res.profile)) throw new Error('profile cleanup failed: ' + res.profile);
      }
    }
    console.log(run.void ? 'VOID: ' + run.reason : run.reading);
    if (!run.void) break;
  }
} finally {
  await server.close();
  report.finished = new Date().toISOString();
  writeFileSync(file, JSON.stringify(report, null, 2) + '\n', { flag: 'wx' });
}
if (report.attempts.at(-1)?.void) process.exitCode = 1;
