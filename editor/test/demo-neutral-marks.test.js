// RE-14: real demo decorations, in the cascade order of the served demo.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, before, test } from 'node:test';
import { buildStaticPage } from '../demo/build-static.js';
import { legendCss } from '../src/legend.js';
import { setupDom } from './dom.js';

setupDom();
const { createEditor } = await import('../src/index.js');
const { moveDecorations } = await import('../demo/overlay.js');
const read = (file) => readFileSync(new URL(file, import.meta.url), 'utf8');
const genre = JSON.parse(read('../../examples/demo/genre.json'));
const cssPath = '../demo/neutral-marks.css';
const neutralCss = existsSync(new URL(cssPath, import.meta.url)) ? read(cssPath) : '';
const overlays = ['register', 'support', 'redundancy'];
const selectors = overlays.map((name) => `.editor .signal[data-signal-overlay="${name}"]`).sort();
const source = '## Heading\n\nOne sentence. Another sentence.\n';
let editor;
before(async () => {
  for (const css of [read('../src/signals.css'), read('../demo/demo.css'), neutralCss, legendCss(genre)]) {
    document.head.appendChild(document.createElement('style')).textContent = css;
  }
  const root = document.body.appendChild(document.createElement('section'));
  root.className = 'editor';
  editor = await createEditor({ root, markdown: source });
});
after(async () => { await editor.destroy(); });

function colours(overlay, level, kind) {
  const entry = { overlay, level, block: level === 'section' ? 0 : 1,
    ...(level === 'sentence' ? { sentence: 1 } : {}), ...(overlay === 'moves' ? { move: kind } : { kind }) };
  editor.view.setProps({ decorations: ({ doc }) => moveDecorations(doc, [entry], genre, level, overlay) });
  const marks = [...editor.view.dom.querySelectorAll('.signal')];
  assert.equal(marks.length, level === 'section' ? 2 : 1, `${overlay}/${level} fixture`);
  return marks.map((mark) => getComputedStyle(mark).getPropertyValue('--signal-color').trim());
}

test('each of the three overlays uses the text colour at each level', () => {
  for (const overlay of overlays) for (const level of ['section', 'paragraph', 'sentence']) {
    assert.deepEqual([...new Set(colours(overlay, level, 'example'))], ['currentColor'], `${overlay}/${level}`);
  }
});

test('a register kind named finding uses the text colour even with the genre sheet last', () => {
  assert.deepEqual(colours('register', 'paragraph', 'finding'), ['currentColor']);
});

test('every genre move keeps its own stored colour', () => {
  for (const { id } of genre.moves) assert.deepEqual(colours('moves', 'paragraph', id), [genre.legend.colors[id]]);
});

function links(file) {
  const doc = new DOMParser().parseFromString(read(file), 'text/html');
  return [...doc.querySelectorAll('link[rel="stylesheet"]')].map((link) => link.getAttribute('href'));
}
test('only the demo links the neutral sheet, once and after demo.css', () => {
  const demo = links('../demo/index.html');
  const href = '/@app/demo/neutral-marks.css';
  assert.equal(demo.filter((link) => link === href).length, 1);
  assert.ok(demo.includes('/@app/demo/demo.css') && demo.indexOf(href) > demo.indexOf('/@app/demo/demo.css'));
  assert.ok(!links('../bench/typing-page.html').some((link) => link.endsWith('/neutral-marks.css')));
});

const uncomment = (css) => css.replace(/\/\*[\s\S]*?\*\//g, '').trim();
test('the neutral stylesheet has exactly three scoped selectors and one declaration', () => {
  const rule = /^([^{}]+)\{\s*--signal-color\s*:\s*currentColor\s*;?\s*\}$/.exec(uncomment(neutralCss));
  assert.ok(rule, 'one rule setting --signal-color to currentColor');
  assert.deepEqual(rule[1].split(',').map((selector) => selector.trim()).sort(), selectors);
});

test('buildStaticPage embeds the neutral mark rule in a stylesheet', async () => {
  const dir = mkdtempSync(join(tmpdir(), 're14-static-'));
  try {
    const report = join(dir, 'report.md');
    const placement = join(dir, 'placement.json');
    writeFileSync(report, source);
    writeFileSync(placement, JSON.stringify({ schema: 1, report_sha256: createHash('sha256').update(source).digest('hex'), items: [] }));
    const doc = new DOMParser().parseFromString(await buildStaticPage({ report, placement }), 'text/html');
    const rule = uncomment(neutralCss);
    assert.ok(rule && [...doc.querySelectorAll('style')].some((style) => uncomment(style.textContent).includes(rule)),
      'the built page contains the neutral rule');
  } finally { rmSync(dir, { recursive: true, force: true }); }
});
