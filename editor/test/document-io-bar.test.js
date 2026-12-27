// AP-02: Unit tests for browser-safe document-io-bar component (recent files & external change notice).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { JSDOM } from 'jsdom';
import {
  RECENT_FILES_SCHEMA_VERSION,
  EXTERNAL_CHANGE_STATUSES,
  validateRecentFiles,
  validateExternalChange,
  renderDocumentIoBar,
  mountDocumentIoBar,
} from '../src/document-io-bar.js';
import * as indexExports from '../src/index.js';

const SHA_A = 'a'.repeat(64);
const SHA_B = 'b'.repeat(64);

function makeDoc() {
  return new JSDOM('<!doctype html><html><body></body></html>').window.document;
}

test('constants and re-exports from editor/src/index.js match AP-02 contract', () => {
  assert.equal(RECENT_FILES_SCHEMA_VERSION, 1);
  assert.deepEqual(EXTERNAL_CHANGE_STATUSES, ['unchanged', 'changed', 'missing']);
  assert.ok(Object.isFrozen(EXTERNAL_CHANGE_STATUSES));

  assert.equal(indexExports.RECENT_FILES_SCHEMA_VERSION, RECENT_FILES_SCHEMA_VERSION);
  assert.equal(indexExports.EXTERNAL_CHANGE_STATUSES, EXTERNAL_CHANGE_STATUSES);
  assert.equal(indexExports.validateRecentFiles, validateRecentFiles);
  assert.equal(indexExports.validateExternalChange, validateExternalChange);
  assert.equal(indexExports.renderDocumentIoBar, renderDocumentIoBar);
  assert.equal(indexExports.mountDocumentIoBar, mountDocumentIoBar);
});

test('source enforces I9 offline-only and zero innerHTML / outerHTML / insertAdjacentHTML', () => {
  const srcPath = fileURLToPath(new URL('../src/document-io-bar.js', import.meta.url));
  const src = readFileSync(srcPath, 'utf8')
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .replace(/^\s*\/\/.*$/gm, '');
  assert.ok(!/\binnerHTML\b|\bouterHTML\b|\binsertAdjacentHTML\b/.test(src));
  assert.ok(!/\bfetch\s*\(|\bXMLHttpRequest\b|\bWebSocket\b|\bnode:/.test(src));
});

test('validateRecentFiles validates schema v1, returns defensive copy, and rejects invalid/I8 payloads', () => {
  const raw = {
    schema_version: 1,
    entries: [
      { path: '/tmp/alpha.md', opened_at: '2026-12-27T09:00:00Z', content_sha256: SHA_A },
      { path: '/tmp/beta.md', opened_at: '2026-12-27T08:00:00Z', content_sha256: null },
    ],
  };
  const validated = validateRecentFiles(raw);
  assert.equal(validated.schema_version, 1);
  assert.equal(validated.entries.length, 2);
  assert.deepEqual(validated.entries[0], raw.entries[0]);
  assert.deepEqual(validated.entries[1], raw.entries[1]);
  // Defensive copy: mutating input does not mutate validated output.
  raw.entries[0].path = '/tmp/mutated.md';
  assert.equal(validated.entries[0].path, '/tmp/alpha.md');

  // Invalid shapes & versions
  for (const bad of [
    null,
    [],
    'str',
    { schema_version: 2, entries: [] },
    { schema_version: 1.5, entries: [] },
    { schema_version: '1', entries: [] },
    { schema_version: true, entries: [] },
    { schema_version: 1, entries: {} },
    { schema_version: 1, entries: ['bad'] },
    { schema_version: 1, entries: [{ path: '', opened_at: '2026-12-27T00:00:00Z' }] },
    { schema_version: 1, entries: [{ path: '/tmp/a\0b.md', opened_at: '2026-12-27T00:00:00Z' }] },
    { schema_version: 1, entries: [{ path: '/tmp/a.md', opened_at: '   ' }] },
    { schema_version: 1, entries: [{ path: '/tmp/a.md', opened_at: '2026-12-27T00:00:00Z', content_sha256: '' }] },
    { schema_version: 1, entries: [{ path: '/tmp/a.md', opened_at: '2026-12-27T00:00:00Z', content_sha256: 42 }] },
  ]) {
    assert.throws(() => validateRecentFiles(bad), `expected throw for ${JSON.stringify(bad)}`);
  }

  // Recursive case-insensitive I8 rejection
  assert.throws(
    () => validateRecentFiles({ schema_version: 1, entries: [], Quality_Score: 0.8 }),
    /I8|Quality_Score/i,
  );
  assert.throws(
    () => validateRecentFiles({
      schema_version: 1,
      entries: [{ path: '/tmp/a.md', opened_at: '2026-12-27T00:00:00Z', nested: { OVERALL_SCORE: 99 } }],
    }),
    /I8|OVERALL_SCORE/i,
  );
});

test('validateExternalChange validates all 3 statuses and rejects inconsistent or I8 payloads', () => {
  const unchanged = validateExternalChange({
    name: 'sample.md',
    status: 'unchanged',
    expected_sha256: SHA_A.toUpperCase(),
    current_sha256: SHA_A,
    mtime_ns: 1700000000000,
  });
  assert.equal(unchanged.status, 'unchanged');
  assert.equal(unchanged.expected_sha256, SHA_A);
  assert.equal(unchanged.current_sha256, SHA_A);

  const changed = validateExternalChange({
    name: 'sample.md',
    status: 'changed',
    expected_sha256: SHA_A,
    current_sha256: SHA_B,
    mtime_ns: 1700000000001,
  });
  assert.equal(changed.status, 'changed');

  const missing = validateExternalChange({
    name: 'sample.md',
    status: 'missing',
    expected_sha256: SHA_A,
    current_sha256: null,
    mtime_ns: null,
  });
  assert.equal(missing.status, 'missing');
  assert.equal(missing.current_sha256, null);
  assert.equal(missing.mtime_ns, null);

  for (const bad of [
    null,
    { name: '', status: 'unchanged', expected_sha256: SHA_A, current_sha256: SHA_A, mtime_ns: 1 },
    { name: 'a\0b.md', status: 'unchanged', expected_sha256: SHA_A, current_sha256: SHA_A, mtime_ns: 1 },
    { name: 'a.md', status: 'unknown', expected_sha256: SHA_A, current_sha256: SHA_A, mtime_ns: 1 },
    { name: 'a.md', status: 'unchanged', expected_sha256: 'short', current_sha256: 'short', mtime_ns: 1 },
    { name: 'a.md', status: 'unchanged', expected_sha256: SHA_A, current_sha256: SHA_B, mtime_ns: 1 },
    { name: 'a.md', status: 'changed', expected_sha256: SHA_A, current_sha256: SHA_A, mtime_ns: 1 },
    { name: 'a.md', status: 'changed', expected_sha256: SHA_A, current_sha256: null, mtime_ns: 1 },
    { name: 'a.md', status: 'missing', expected_sha256: SHA_A, current_sha256: SHA_A, mtime_ns: null },
    { name: 'a.md', status: 'missing', expected_sha256: SHA_A, current_sha256: null, mtime_ns: 123 },
    { name: 'a.md', status: 'changed', expected_sha256: SHA_A, current_sha256: SHA_B, mtime_ns: -1 },
    { name: 'a.md', status: 'changed', expected_sha256: SHA_A, current_sha256: SHA_B, mtime_ns: 1, aggregate_score: 0.5 },
  ]) {
    assert.throws(() => validateExternalChange(bad), `expected throw for ${JSON.stringify(bad)}`);
  }
});

test('renderDocumentIoBar renders empty state cleanly, recent list with onOpen, and XSS-safe text', () => {
  const doc = makeDoc();
  const emptyEl = renderDocumentIoBar({ recentFiles: { schema_version: 1, entries: [] } }, { document: doc });
  assert.equal(emptyEl.tagName, 'SECTION');
  assert.equal(emptyEl.className, 'document-io-bar');
  assert.match(emptyEl.textContent ?? '', /No recent files/i);
  assert.equal(emptyEl.querySelector('.document-io-external-change'), null);

  const opened = [];
  const xssPath = '/tmp/<img src=x onerror=alert(1)>.md';
  const el = renderDocumentIoBar(
    {
      recentFiles: {
        schema_version: 1,
        entries: [
          { path: xssPath, opened_at: '2026-12-27T09:10:00Z', content_sha256: SHA_A },
          { path: '/tmp/notes.md', opened_at: '2026-12-27T09:00:00Z', content_sha256: null },
        ],
      },
      activePath: xssPath,
      externalChange: {
        name: 'notes.md',
        status: 'unchanged',
        expected_sha256: SHA_A,
        current_sha256: SHA_A,
        mtime_ns: 1000,
      },
    },
    { document: doc, onOpen: (entry) => opened.push(entry) },
  );

  // Zero injected <img> tags (XSS-safe textContent)
  assert.equal(el.querySelectorAll('img').length, 0);
  // Unchanged status renders no external-change banner
  assert.equal(el.querySelector('.document-io-external-change'), null);

  const buttons = el.querySelectorAll('button.document-io-recent-item');
  assert.equal(buttons.length, 2);
  assert.equal(buttons[0].getAttribute('aria-current'), 'true');
  assert.ok((buttons[0].textContent ?? '').includes('<img src=x onerror=alert(1)>.md'));

  buttons[1].click();
  assert.equal(opened.length, 1);
  assert.equal(opened[0].path, '/tmp/notes.md');
});

test('renderDocumentIoBar renders external-change banner for changed and missing with Reload and Save anyway callbacks', () => {
  const doc = makeDoc();
  const reloads = [];
  const overwrites = [];

  for (const status of ['changed', 'missing']) {
    const change = status === 'changed'
      ? { name: 'report.md', status: 'changed', expected_sha256: SHA_A, current_sha256: SHA_B, mtime_ns: 2000 }
      : { name: 'report.md', status: 'missing', expected_sha256: SHA_A, current_sha256: null, mtime_ns: null };

    const el = renderDocumentIoBar(
      { recentFiles: { schema_version: 1, entries: [] }, externalChange: change },
      {
        document: doc,
        onReload: (c) => reloads.push(c),
        onOverwrite: (c) => overwrites.push(c),
      },
    );
    const banner = el.querySelector('.document-io-external-change');
    assert.ok(banner, `banner must render for status=${status}`);
    assert.ok(['status', 'alert'].includes(banner.getAttribute('role') ?? ''));
    assert.equal(banner.getAttribute('data-external-change-status'), status);

    const reloadBtn = banner.querySelector('button.document-io-reload');
    const overwriteBtn = banner.querySelector('button.document-io-overwrite');
    assert.ok(reloadBtn);
    assert.ok(overwriteBtn);
    assert.equal(reloadBtn.textContent, 'Reload from disk');
    assert.equal(overwriteBtn.textContent, 'Save anyway');

    reloadBtn.click();
    overwriteBtn.click();
  }

  assert.equal(reloads.length, 2);
  assert.equal(reloads[0].status, 'changed');
  assert.equal(reloads[1].status, 'missing');
  assert.equal(overwrites.length, 2);
  assert.equal(overwrites[0].status, 'changed');
  assert.equal(overwrites[1].status, 'missing');
});

test('mountDocumentIoBar supports update(), fail-closed validation, and idempotent destroy()', () => {
  const doc = makeDoc();
  const host = doc.createElement('div');
  const opened = [];

  const mounted = mountDocumentIoBar(host, {
    document: doc,
    recentFiles: { schema_version: 1, entries: [] },
    onOpen: (entry) => opened.push(entry),
  });
  assert.equal(host.querySelectorAll('.document-io-bar').length, 1);
  assert.match(host.textContent ?? '', /No recent files/i);

  // Invalid update fails closed without wiping existing DOM
  assert.throws(() => mounted.update({ recentFiles: { schema_version: 99, entries: [] } }));
  assert.equal(host.querySelectorAll('.document-io-bar').length, 1);

  // Valid update replaces DOM and binds fresh callbacks
  mounted.update({
    recentFiles: {
      schema_version: 1,
      entries: [{ path: '/tmp/doc1.md', opened_at: '2026-12-27T09:15:00Z', content_sha256: SHA_A }],
    },
    externalChange: {
      name: 'doc1.md',
      status: 'changed',
      expected_sha256: SHA_A,
      current_sha256: SHA_B,
      mtime_ns: 3000,
    },
  });
  assert.ok(host.querySelector('.document-io-external-change'));
  host.querySelector('button.document-io-recent-item').click();
  assert.equal(opened.length, 1);
  assert.equal(opened[0].path, '/tmp/doc1.md');

  // Destroy clears host and makes subsequent update a safe no-op
  mounted.destroy();
  assert.equal(host.children.length, 0);
  mounted.destroy();
  mounted.update({ recentFiles: { schema_version: 1, entries: [] } });
  assert.equal(host.children.length, 0);
});
