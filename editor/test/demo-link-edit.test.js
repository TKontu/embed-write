// BH-04 (A188): the demo's link dialog edits and removes an existing link. Ctrl+K with the caret in
// a link opens the dialog in edit mode (title says so, href in the field, selected); OK with a new
// address sets it, "Remove link" or an emptied field removes it, Cancel/Escape/outside press and an
// unchanged address leave the document (and the undo history) unchanged.
// Drives the real demo page: index.html markup, app.js, synthetic examples/demo samples.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { setupDom } from './dom.js';

const w = setupDom();
// jsdom has no layout; the demo scrolls the caret into view after an undo (as demo-insert-bar.test.js).
w.Range.prototype.getClientRects = () => [];
w.Range.prototype.getBoundingClientRect = () => ({ left: 0, top: 0, right: 0, bottom: 0, width: 0, height: 0 });
const demoDir = fileURLToPath(new URL('../demo/', import.meta.url));
const dataDir = fileURLToPath(new URL('../../examples/demo/', import.meta.url));
const html = readFileSync(join(demoDir, 'index.html'), 'utf8');
document.head.innerHTML = '<style id="legend-css"></style>';
document.body.innerHTML = /<body>([\s\S]*)<\/body>/.exec(html)[1].replace(/<script[\s\S]*?<\/script>/g, '');

const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
globalThis.fetch = async (url) => {
  const u = String(url);
  if (u === '/api/legend') return json(JSON.parse(readFileSync(join(dataDir, 'legend.json'), 'utf8')));
  if (u === '/api/genre') return json(JSON.parse(readFileSync(join(dataDir, 'genre.json'), 'utf8')));
  if (u === '/api/samples') return json({ samples: ['synthetic-sample-1.md'] });
  if (u === '/api/sample/synthetic-sample-1.md') return new Response(readFileSync(join(dataDir, 'synthetic-sample-1.md'), 'utf8'));
  if (u === '/api/corrections/synthetic-sample-1.md') return json([]);
  return json({ error: 'not found' }, 404);
};
let prompted = 0;
w.prompt = globalThis.prompt = () => { prompted += 1; return 'https://wrong.example'; };

const { demoState } = await import('../demo/app.js');
for (let i = 0; i < 300 && !demoState.editor; i += 1) await new Promise((r) => setTimeout(r, 10));
const { undo } = await import('../src/index.js');
const { TextSelection } = await import('@milkdown/prose/state');

const tick = () => new Promise((r) => setTimeout(r, 0));
const $ = (id) => /** @type {any} */ (document.getElementById(id));
const dialog = () => $('link-dialog');
const input = () => $('link-href');
const removeBtn = () => $('link-remove');
/** @param {Element} el @param {string} key @param {boolean} [shift] */
const press = (el, key, shift = false) => {
  const ev = new w.KeyboardEvent('keydown', { key, shiftKey: shift, bubbles: true, cancelable: true });
  el.dispatchEvent(ev);
  return ev;
};
const modK = async () => {
  const { view } = demoState.editor;
  view.dom.dispatchEvent(new w.KeyboardEvent('keydown', { key: 'k', code: 'KeyK', keyCode: 75, ctrlKey: true, bubbles: true, cancelable: true }));
  await tick();
};
/** A control is reachable when it is in the page and not hidden (itself or by an ancestor). */
const visible = (el) => !!el && !el.closest('[hidden]') && el.style.display !== 'none';

let word = '';
let linkFrom = -1;
/** Ensure the first unmarked word is a link to `href` (created through the dialog), caret inside it. */
async function caretInLink(href = 'https://example.org/one') {
  const { view } = demoState.editor;
  if (linkFrom < 0) {
    let from = -1, to = -1;
    view.state.doc.descendants((n, pos) => {
      if (from < 0 && n.isText && !n.marks.length && /^[A-Za-z]{3,}/.test(n.text)) {
        from = pos; to = pos + /^[A-Za-z]+/.exec(n.text)[0].length;
      }
    });
    assert.ok(from >= 0, 'fixture has an unmarked word');
    linkFrom = from;
    word = view.state.doc.textBetween(from, to);
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, from, to)));
    await modK();
    input().value = href;
    $('link-ok').click();
    await tick();
    assert.ok(demoState.editor.getMarkdown().includes(`[${word}](${href})`), 'link created');
  }
  view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, linkFrom + 1)));
}

test('a new link opens as before: no Remove link, empty field, wrap input<->Cancel', async () => {
  const { view } = demoState.editor;
  let from = -1, to = -1;
  view.state.doc.descendants((n, pos) => {
    if (from < 0 && n.isText && !n.marks.length && /^[A-Za-z]{3,}/.test(n.text)) { from = pos; to = pos + 3; }
  });
  view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, from, to)));
  await modK();
  assert.equal(dialog().hidden, false);
  assert.equal(input().value, '');
  assert.ok(!visible(removeBtn()), 'Remove link not shown for a new link');
  $('link-cancel').focus();
  assert.equal(press($('link-cancel'), 'Tab').defaultPrevented, true);
  assert.equal(document.activeElement, input());
  press(input(), 'Escape');
  await tick();
});

test('caret in a link: edit title, current href in the field and selected, Remove link shown', async () => {
  await caretInLink();
  await modK();
  assert.equal(dialog().hidden, false);
  assert.match($('link-title').textContent, /edit/i);
  assert.equal(input().value, 'https://example.org/one');
  assert.equal(document.activeElement, input());
  assert.equal(input().selectionStart, 0);
  assert.equal(input().selectionEnd, input().value.length);
  assert.ok(visible(removeBtn()), 'Remove link shown while editing');
  press(input(), 'Escape');
  await tick();
});

test('edit mode focus trap wraps over href, OK, Remove link, Cancel', async () => {
  await caretInLink();
  await modK();
  const last = $('link-cancel');
  last.focus();
  assert.equal(press(last, 'Tab').defaultPrevented, true);
  assert.equal(document.activeElement, input());
  assert.equal(press(input(), 'Tab', true).defaultPrevented, true);
  assert.equal(document.activeElement, last);
  removeBtn().focus();
  assert.equal(press(removeBtn(), 'Tab').defaultPrevented, false, 'inner Tab left to the browser');
  press(input(), 'Escape');
  await tick();
});

for (const [name, act] of [
  ['Escape', () => press(input(), 'Escape')],
  ['Cancel', () => $('link-cancel').click()],
  ['outside press', () => document.body.dispatchEvent(new w.MouseEvent('mousedown', { bubbles: true }))],
  ['OK with the address unchanged', () => $('link-ok').click()],
  ['Enter with the address unchanged', () => press(input(), 'Enter')],
]) {
  test(`${name} leaves the link and the undo history unchanged`, async () => {
    await caretInLink();
    const before = demoState.editor.getMarkdown();
    const docBefore = demoState.editor.view.state.doc;
    await modK();
    input().value = name.includes('unchanged') ? 'https://example.org/one' : 'https://example.org/zzz';
    act();
    await tick();
    assert.equal(dialog().hidden, true);
    assert.equal(demoState.editor.view.state.doc, docBefore, 'no transaction changed the document');
    assert.equal(demoState.editor.getMarkdown(), before);
  });
}

test('a new address + Enter sets it; one undo restores the old link', async () => {
  await caretInLink();
  const before = demoState.editor.getMarkdown();
  await modK();
  input().value = 'https://example.org/two';
  press(input(), 'Enter');
  await tick();
  assert.equal(dialog().hidden, true);
  const md = demoState.editor.getMarkdown();
  assert.ok(md.includes(`[${word}](https://example.org/two)`), md);
  assert.equal(undo(demoState.editor), true);
  assert.equal(demoState.editor.getMarkdown(), before);
});

test('Remove link removes it; one undo restores it', async () => {
  await caretInLink();
  const before = demoState.editor.getMarkdown();
  await modK();
  removeBtn().click();
  await tick();
  assert.equal(dialog().hidden, true);
  const md = demoState.editor.getMarkdown();
  assert.ok(!md.includes(`[${word}](`), md);
  assert.equal(undo(demoState.editor), true);
  assert.equal(demoState.editor.getMarkdown(), before);
});

test('OK with the field emptied removes the link', async () => {
  await caretInLink();
  const before = demoState.editor.getMarkdown();
  await modK();
  input().value = '';
  $('link-ok').click();
  await tick();
  assert.ok(!demoState.editor.getMarkdown().includes(`[${word}](`));
  assert.equal(undo(demoState.editor), true);
  assert.equal(demoState.editor.getMarkdown(), before);
});

test('after editing, a new link opens without Remove link and with the plain title', async () => {
  const { view } = demoState.editor;
  let from = -1;
  view.state.doc.descendants((n, pos) => { if (from < 0 && n.isText && !n.marks.length && /^[A-Za-z]{3,}/.test(n.text)) from = pos; });
  view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, from, from + 3)));
  await modK();
  assert.doesNotMatch($('link-title').textContent, /edit/i);
  assert.equal(input().value, '');
  assert.ok(!visible(removeBtn()));
  press(input(), 'Escape');
  await tick();
  assert.equal(prompted, 0);
});

test('teardown', async () => { await demoState.editor.destroy(); });
