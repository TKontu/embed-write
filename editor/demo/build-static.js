#!/usr/bin/env node
// @ts-check
// DE-11 (reach): write one self-contained HTML file of the placement page, for a page of the review
// server. `node editor/demo/build-static.js --report R --placement P --out FILE`.
// Inlined: every browser module the page imports (each a data: URL in the import map, its imports
// rewritten to the map's keys), the stylesheets, the report's text and the placement sidecar. The page
// makes no request to any address; it has no Save button and no write path (app.js answers its own
// reads from the inlined data and refuses anything but a read). Edits live only in the open page.
// A sidecar whose report_sha256 is not the report's is refused (exit 2) and nothing is written.
// DE-12: `--characterisation C` (optional) inlines the zone and score sidecar of
// service/demo_characterisation.py; refused the same way when its report_sha256 is not the report's.
// DE-19: `--order O` (optional) inlines the zone-order sidecar of experiments/demo_order.py; refused the
// same way when its report_sha256 is absent or not the report's (DE-20).
// DE-22: `--order-test O` is the only way the page draws the order marks (test only, ZP-14: noise on real
// text); `--order O` still inlines and checks the sidecar but the page draws no mark, line or legend sentence.
import { createHash } from 'node:crypto';
import { readFile, realpath } from 'node:fs/promises';
import { basename, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { atomicWrite } from '../src/autosave.js';
import { BANNER_LINE, BANNER_MORE } from './banner.js';
import { DEFAULT_DIR, EDITOR_DIR, EMPTY_URL, ORDER_MISMATCH, PLACEMENT_MISMATCH, REPORT_LEGEND, SYNTHETIC_LEGEND, matchingPlacement,
  packageEntries, resolveBrowserSpecifier, resolvePlacementFile, resolveReport, specifiers, wrapCommonJs } from './server.js';

export { BANNER_LINE, BANNER_MORE };

const SPEC_RE = /(\b(?:import|export)\s+(?:[^'"]*?\bfrom\s*)?|\bimport\s*\(\s*)(['"])([^'"]+)\2/g;

/** @param {string} js */
const dataUrl = (js) => `data:text/javascript;base64,${Buffer.from(js, 'utf8').toString('base64')}`;

/**
 * Every module reachable from demo/app.js, as the import map of a page with no server: key
 * `@static/<n>`, value a data: URL of the module's source with each import rewritten to its key.
 * @returns {Promise<{ entry: string, imports: Record<string, string> }>}
 */
export async function bundleModules() {
  const packages = await packageEntries(join(EDITOR_DIR, 'node_modules'));
  const packageByName = new Map(packages.map((pkg) => [pkg.logical, pkg.real]));
  /** @type {Map<string, string>} file (real path) -> key */
  const keys = new Map();
  /** @type {Record<string, string>} */
  const imports = {};
  const keyOf = (/** @type {string} */ file) => {
    let key = keys.get(file);
    if (!key) { key = `@static/${keys.size}`; keys.set(file, key); queue.push(file); }
    return key;
  };
  /** @type {string[]} */
  const queue = [];
  const entry = keyOf(await realpath(join(EDITOR_DIR, 'demo', 'app.js')));
  while (queue.length) {
    const file = /** @type {string} */ (queue.shift());
    const key = /** @type {string} */ (keys.get(file));
    if (file === EMPTY_URL) { imports[key] = dataUrl('export {};\n'); continue; }
    const raw = await readFile(file, 'utf8');
    const source = (await wrapCommonJs(file, raw)) ?? raw;
    /** @type {Map<string, string>} */
    const resolved = new Map();
    for (const spec of specifiers(source)) {
      if (resolved.has(spec)) continue;
      if (/^(?:node|https?|data):/.test(spec)) throw new Error(`module ${file} imports ${spec}, which this page cannot load`);
      const target = spec.startsWith('.') || spec.startsWith('/')
        ? fileURLToPath(new URL(spec, pathToFileURL(file)))
        : await resolveBrowserSpecifier(spec, packageByName, file);
      resolved.set(spec, keyOf(target === EMPTY_URL ? EMPTY_URL : await realpath(target)));
    }
    // Only specifiers found outside comments are rewritten; one inside a comment that names the same
    // module is rewritten too, which changes nothing.
    imports[key] = dataUrl(source.replace(SPEC_RE, (all, head, q, spec) =>
      resolved.has(spec) ? `${head}${q}${resolved.get(spec)}${q}` : all));
  }
  return { entry, imports };
}

/** The stylesheet a `<link>` of index.html names, read from the folder the demo server maps it to. @param {string} href */
function stylesheetFile(href) {
  if (href.startsWith('/@nm/e/')) return join(EDITOR_DIR, 'node_modules', href.slice('/@nm/e/'.length));
  if (href.startsWith('/@app/')) return join(EDITOR_DIR, href.slice('/@app/'.length));
  throw new Error(`stylesheet ${href} is not in a served folder`);
}

/** @param {string} text */
const scriptJson = (text) => text.replace(/</g, '\\u003c');

/**
 * The whole page as one HTML string. The placement file must match the report (report_sha256).
 * @param {{ report: string, placement: string, characterisation?: string, order?: string, orderTest?: string }} opts @returns {Promise<string>}
 */
export async function buildStaticPage(opts) {
  const report = await resolveReport(opts.report);
  const placementFile = await resolvePlacementFile(opts.placement);
  const placement = await matchingPlacement(report.file, placementFile);
  if (placement === null) throw Object.assign(new Error(PLACEMENT_MISMATCH), { exitCode: 2 });
  let characterisation = null;
  if (opts.characterisation) {
    characterisation = await readFile(opts.characterisation, 'utf8');
    const sha = createHash('sha256').update(await readFile(report.file)).digest('hex');
    if (JSON.parse(characterisation).report_sha256 !== sha) throw Object.assign(new Error('the characterisation file was built for a different text of this report'), { exitCode: 2 });
  }
  let order = null;
  const orderFile = opts.orderTest ?? opts.order;
  if (orderFile) {
    // DE-20: refused unless its report_sha256 is the report's (absent counts as another text).
    order = await matchingPlacement(report.file, orderFile);
    if (order === null) throw Object.assign(new Error(ORDER_MISMATCH), { exitCode: 2 });
  }
  const { entry, imports } = await bundleModules();
  const data = {
    name: report.name,
    report: await readFile(report.file, 'utf8'),
    placement,
    characterisation,
    order,
    // DE-22: the page draws order marks only when built with --order-test; --order inlines but draws none.
    orderTest: Boolean(opts.orderTest),
    legend: JSON.parse(await readFile(join(DEFAULT_DIR, 'legend.json'), 'utf8')),
    genre: JSON.parse(await readFile(join(DEFAULT_DIR, 'genre.json'), 'utf8')),
  };
  let html = await readFile(join(EDITOR_DIR, 'demo', 'index.html'), 'utf8');
  /** @type {string[]} */
  const css = [];
  for (const m of html.matchAll(/<link rel="stylesheet" href="([^"]+)">/g)) {
    css.push(`/* ${m[1]} */\n${await readFile(stylesheetFile(m[1]), 'utf8')}`);
  }
  html = html
    .replace(/[ \t]*<link rel="stylesheet" href="[^"]+">\n/g, '')
    .replace('<style id="legend-css">', () => `<link rel="icon" href="data:,">\n  <style>\n${css.join('\n').replace(/<\/style/gi, '<\\/style')}\n  </style>\n  <style id="legend-css">`)
    .replace(SYNTHETIC_LEGEND, REPORT_LEGEND)
    .replace(/[ \t]*<button id="save-btn"[^>]*>Save<\/button>\n/, '')
    .replace('<!--IMPORTMAP-->', () => `<script type="importmap">${scriptJson(JSON.stringify({ imports }))}</script>`)
    .replace(/<script type="module" src="[^"]+"><\/script>/, () => `<script type="application/json" id="demo-static">${scriptJson(JSON.stringify(data))}</script>\n  `
      + `<script type="module">import ${JSON.stringify(entry)};</script>`);
  if (/id="save-btn"/.test(html)) throw new Error('the Save button is still in the page');
  return html;
}

/** @param {string} flag */
function argValue(flag) {
  const k = process.argv.indexOf(flag);
  return k >= 0 ? process.argv[k + 1] : undefined;
}

async function main() {
  const report = argValue('--report'), placement = argValue('--placement'), out = argValue('--out');
  const characterisation = argValue('--characterisation');
  const order = argValue('--order'), orderTest = argValue('--order-test');
  if (!report || !placement || !out) {
    console.error('usage: node editor/demo/build-static.js --report R --placement P [--characterisation C] [--order O | --order-test O] --out FILE');
    return 2;
  }
  try {
    const html = await buildStaticPage({ report, placement, characterisation, order, orderTest });
    await atomicWrite(out, html);
    console.log(`wrote ${basename(out)} (${Buffer.byteLength(html)} bytes)`);
    return 0;
  } catch (err) {
    console.error(`build-static: ${err instanceof Error ? err.message : String(err)}`);
    return /** @type {any} */ (err)?.exitCode ?? 1;
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(await realpath(process.argv[1])).href) {
  process.exitCode = await main();
}
