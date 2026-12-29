// D-216 Milestone N2: Headless Chromium CM6 harness verifying the real bundled
// CM6 extension + WorkbenchSidePanelRenderer + styles.css in both light and dark modes.

import { describe, expect, it } from 'vitest';
import http from 'node:http';
import { spawn, type ChildProcess } from 'node:child_process';
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { join } from 'node:path';
import type { AddressInfo } from 'node:net';
import esbuild from 'esbuild';

const RAW_FLOAT_RE = /\b0\.\d{3,}/;
const FORBIDDEN_COPY_RE =
  /\b(?:Unlabeled passage|synthetic samples|fillers?|fluff|cuttable|must[- ]fix|should[- ](?:cut|trim|delete|remove|rewrite))\b/i;

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

function findChrome(): string | null {
  if (process.env.CHROME_BIN) {
    return existsSync(process.env.CHROME_BIN) ? process.env.CHROME_BIN : null;
  }
  const base = join(homedir(), '.cache', 'ms-playwright');
  if (!existsSync(base)) return null;
  const revs = readdirSync(base)
    .map((d) => /^chromium-(\d+)$/.exec(d))
    .filter((m): m is RegExpExecArray => m !== null)
    .map((m) => ({ rev: Number(m[1]), bin: join(base, m[0], 'chrome-linux', 'chrome') }))
    .filter((c) => existsSync(c.bin))
    .sort((a, b) => b.rev - a.rev);
  return revs[0]?.bin ?? null;
}

async function launchChrome(bin: string, profileDir: string): Promise<{ proc: ChildProcess; port: number }> {
  const trySpawn = (noSandbox: boolean): Promise<{ proc: ChildProcess; port: number }> => {
    const args = [
      '--headless=new',
      '--remote-debugging-port=0',
      `--user-data-dir=${profileDir}`,
      '--remote-debugging-address=127.0.0.1',
      '--no-first-run',
      '--no-default-browser-check',
      '--disable-extensions',
      '--disable-background-networking',
      '--disable-sync',
      '--disable-component-update',
      '--window-size=1280,900',
      'about:blank',
    ];
    if (noSandbox) args.unshift('--no-sandbox');
    const proc = spawn(bin, args, { stdio: ['ignore', 'ignore', 'pipe'], detached: true });
    return new Promise((resolve, reject) => {
      let err = '';
      proc.stderr?.on('data', (chunk) => {
        err += chunk.toString();
        const m = /DevTools listening on ws:\/\/127\.0\.0\.1:(\d+)\//.exec(err);
        if (m) resolve({ proc, port: Number(m[1]) });
      });
      proc.once('exit', (code) =>
        reject(new Error(`Chromium exited (${code}) before DevTools ready:\n${err.slice(-1500)}`)),
      );
    });
  };
  try {
    return await trySpawn(false);
  } catch (err) {
    if (!/No usable sandbox/.test(String(err))) throw err;
    return trySpawn(true);
  }
}

async function stopChrome(proc: ChildProcess | null): Promise<void> {
  if (!proc?.pid) return;
  const pgid = proc.pid;
  const signalGroup = (sig: NodeJS.Signals | 0): boolean => {
    try {
      process.kill(-pgid, sig);
      return true;
    } catch {
      return false;
    }
  };
  const waitGone = async (ms: number): Promise<boolean> => {
    for (const end = Date.now() + ms; Date.now() < end; ) {
      if (!signalGroup(0)) return true;
      await sleep(50);
    }
    return !signalGroup(0);
  };
  signalGroup('SIGTERM');
  if (!(await waitGone(3000))) {
    signalGroup('SIGKILL');
    await waitGone(2000);
  }
}

class CdpSession {
  private id = 0;
  private readonly pending = new Map<number, { resolve: (v: any) => void; reject: (e: Error) => void }>();
  readonly listeners: Array<(method: string, params: any) => void> = [];

  constructor(private readonly ws: WebSocket) {
    ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(String(ev.data));
      if (msg.id !== undefined) {
        const entry = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) entry?.reject(new Error(String(msg.error.message)));
        else entry?.resolve(msg.result);
      } else {
        for (const fn of this.listeners) fn(msg.method, msg.params);
      }
    });
  }

  send(method: string, params: Record<string, unknown> = {}): Promise<any> {
    const id = ++this.id;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  async eval<T = any>(expression: string): Promise<T> {
    const res = await this.send('Runtime.evaluate', {
      expression,
      awaitPromise: true,
      returnByValue: true,
    });
    if (res.exceptionDetails) {
      throw new Error(
        `page eval failed: ${res.exceptionDetails.exception?.description ?? res.exceptionDetails.text}`,
      );
    }
    return res.result.value as T;
  }
}

async function startHarnessServer(bundleJs: string, stylesCss: string) {
  const batchRequests: Array<{ body: any; at: number }> = [];
  const html = `<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Obsidian Plugin CM6 Harness</title>
  <link rel="stylesheet" href="/styles.css" />
  <style>
    body { margin: 0; font-family: system-ui, sans-serif; background: var(--stw-surface); color: var(--stw-ink); }
    .layout { display: grid; grid-template-columns: 1fr 340px; min-height: 100vh; }
    #editor-host { position: relative; padding: 24px 32px; border-right: 1px solid var(--stw-border); }
    #editor-host .cm-editor { font-size: 15px; line-height: 1.65; }
    #editor-host .cm-content { white-space: pre-wrap; }
    #side-host { overflow-y: auto; }
  </style>
</head>
<body>
  <div class="layout">
    <main id="editor-host"></main>
    <aside id="side-host"></aside>
  </div>
  <script src="/harness.js"></script>
</body>
</html>`;

  const server = http.createServer((req, res) => {
    const urlPath = (req.url ?? '/').split('?')[0];
    if (req.method === 'GET' && urlPath === '/') {
      res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
      res.end(html);
      return;
    }
    if (req.method === 'GET' && urlPath === '/styles.css') {
      res.writeHead(200, { 'content-type': 'text/css; charset=utf-8' });
      res.end(stylesCss);
      return;
    }
    if (req.method === 'GET' && urlPath === '/harness.js') {
      res.writeHead(200, { 'content-type': 'application/javascript; charset=utf-8' });
      res.end(bundleJs);
      return;
    }
    if (req.method === 'POST' && urlPath === '/v1/batch') {
      let raw = '';
      req.on('data', (c) => {
        raw += c;
      });
      req.on('end', () => {
        const parsed = JSON.parse(raw || '{}');
        batchRequests.push({ body: parsed, at: Date.now() });
        const items = Array.isArray(parsed.items) ? parsed.items : [];
        const p2 = items[1]?.node_id ?? 'p2';
        const results = items.map((item: any, idx: number) => {
          const id = item.node_id ?? `p${idx + 1}`;
          const signals: any[] = [
            {
              node_id: id,
              level: 'paragraph',
              kind: 'move',
              value: { role: idx === 0 ? 'background' : 'finding', confidence: 0.874 },
              confidence: 0.874,
            },
          ];
          if (idx === 0 && items.length >= 2) {
            signals.push({
              node_id: id,
              level: 'paragraph',
              kind: 'redundancy',
              value: {
                peer_node_id: p2,
                similarity: 0.912,
                text_a: item.text,
                text_b: items[1].text,
              },
              confidence: 0.912,
            });
            signals.push({
              node_id: id,
              level: 'paragraph',
              kind: 'section_pacing',
              value: { observed: 140, low_bound: 40, high_bound: 110 },
              confidence: 0.841,
            });
          }
          return { node_id: id, signals };
        });
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ results, sources_attached: false }));
      });
      return;
    }
    res.writeHead(404);
    res.end('Not found');
  });

  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
  const addr = server.address() as AddressInfo;
  return {
    origin: `http://127.0.0.1:${addr.port}`,
    batchRequests,
    close: () => new Promise<void>((resolve) => server.close(() => resolve())),
  };
}

describe('Headless Chromium CM6 Harness (light & dark parity, D-216/D-213/D-197/I9)', () => {
  it('verifies real bundled CM6 extension + WorkbenchSideView + styles.css in light and dark modes', async () => {
    const chromeBin = findChrome();
    if (!chromeBin) {
      throw new Error('Local Headless Chromium binary not found');
    }

    // Bundle browser harness with esbuild in memory
    const built = await esbuild.build({
      entryPoints: [join(process.cwd(), 'test/harness-entry.ts')],
      bundle: true,
      write: false,
      format: 'iife',
      target: 'es2020',
      // Stub obsidian import so side-view.ts WorkbenchSidePanelRenderer runs cleanly in browser
      plugins: [
        {
          name: 'stub-obsidian',
          setup(build) {
            build.onResolve({ filter: /^obsidian$/ }, () => ({
              path: 'obsidian',
              namespace: 'stub-obsidian',
            }));
            build.onLoad({ filter: /.*/, namespace: 'stub-obsidian' }, () => ({
              contents: 'export class ItemView {} export class WorkspaceLeaf {}',
              loader: 'js',
            }));
          },
        },
      ],
    });
    const bundleJs = built.outputFiles[0].text;
    const stylesCss = readFileSync(join(process.cwd(), 'styles.css'), 'utf8');

    const profileDir = mkdtempSync(join(tmpdir(), 'stw-obsidian-chrome-'));
    const server = await startHarnessServer(bundleJs, stylesCss);

    let chromeProc: ChildProcess | null = null;
    let ws: WebSocket | null = null;

    try {
      const launched = await launchChrome(chromeBin, profileDir);
      chromeProc = launched.proc;

      const targets = (await fetch(`http://127.0.0.1:${launched.port}/json/list`).then((r) =>
        r.json(),
      )) as Array<{ type: string; webSocketDebuggerUrl?: string }>;
      const pageTarget = targets.find((x) => x.type === 'page') ?? targets[0];
      expect(pageTarget?.webSocketDebuggerUrl).toBeTruthy();

      ws = new WebSocket(pageTarget.webSocketDebuggerUrl!);
      await new Promise((resolve, reject) => {
        ws!.addEventListener('open', resolve, { once: true });
        ws!.addEventListener('error', reject, { once: true });
      });

      const cdp = new CdpSession(ws);
      const consoleErrors: string[] = [];
      const pageErrors: string[] = [];
      const externalRequests: string[] = [];

      cdp.listeners.push((method, params) => {
        if (method === 'Runtime.consoleAPICalled' && params.type === 'error') {
          consoleErrors.push(JSON.stringify(params.args));
        }
        if (method === 'Runtime.exceptionThrown') {
          pageErrors.push(params.exceptionDetails?.text ?? 'exception');
        }
        if (method === 'Network.requestWillBeSent') {
          const reqUrl = String(params.request?.url ?? '');
          if (
            /^https?:\/\//i.test(reqUrl) &&
            !/^https?:\/\/(127\.0\.0\.1|localhost|\[::1\])(:\d+)?\//i.test(reqUrl)
          ) {
            externalRequests.push(reqUrl);
          }
        }
      });

      await cdp.send('Page.enable');
      await cdp.send('Runtime.enable');
      await cdp.send('Network.enable');

      for (const theme of ['light', 'dark'] as const) {
        const pageUrl = `${server.origin}/?theme=${theme}&backend=${encodeURIComponent(server.origin)}`;
        await cdp.send('Page.navigate', { url: pageUrl });

        // Wait for initial batch to complete and decorations to render
        for (let i = 0; i < 60; i += 1) {
          const ready = await cdp.eval<boolean>('Boolean(window.__STW_HARNESS__?.ready)');
          if (ready) break;
          await sleep(50);
        }
        await sleep(150);

        const audit = await cdp.eval(`(() => {
          const pills = [...document.querySelectorAll('.stw-para-note-pill')];
          const byPara = {};
          for (const p of pills) {
            const id = p.dataset.nodeId || 'unknown';
            byPara[id] = (byPara[id] || 0) + 1;
          }
          const maxPillsPerPara = Object.values(byPara).reduce((a, b) => Math.max(a, b), 0);

          // Click the first margin pill to open the peer-context popover
          let delInPopover = 0;
          let popoverText = '';
          if (pills[0]) {
            pills[0].click();
            const pop = document.querySelector('.stw-para-note-popover:not([hidden])');
            if (pop) {
              delInPopover = pop.querySelectorAll('del').length;
              popoverText = pop.innerText || '';
            }
          }

          // Check Issues tab in sidebar
          const delInSidebar = document.querySelectorAll('#side-host del').length;
          const sourcesTabPresent = Boolean(document.querySelector('.stw-side-tab[data-tab="sources"]'));
          const issuesText = document.body.innerText || '';

          // Switch to Legend tab and verify zero raw floats / forbidden copy
          const legendBtn = document.querySelector('.stw-side-tab[data-tab="legend"]');
          if (legendBtn) legendBtn.click();
          const legendText = document.getElementById('side-host')?.innerText || '';
          const legendItems = document.querySelectorAll('.stw-legend-item').length;

          // Switch back to Issues tab
          const issuesBtn = document.querySelector('.stw-side-tab[data-tab="issues"]');
          if (issuesBtn) issuesBtn.click();

          // Move caret inside paragraph p1 and verify both its margin pill and open popover hide
          const docText = window.__STW_HARNESS__.view.state.doc.toString();
          const p1Offset = docText.indexOf('Thermal conductivity');
          window.__STW_HARNESS__.setCaret(p1Offset + 5);
          const p1PillWhileCaretInside = document.querySelectorAll('.stw-para-note-pill[data-node-id="p1"]').length;
          const popoverOpenWhileCaretInside = Boolean(
            document.querySelector('.stw-para-note-popover:not([hidden])'),
          );

          return {
            pillCount: pills.length,
            maxPillsPerPara,
            delInPopover,
            delInSidebar,
            popoverText,
            issuesText,
            legendText,
            legendItems,
            sourcesTabPresent,
            p1PillWhileCaretInside,
            popoverOpenWhileCaretInside,
            roleTintCount: document.querySelectorAll('.stw-role-tint').length,
          };
        })()`);

        expect(audit.pillCount, `[${theme}] expected >= 1 margin pill when caret outside p1`).toBeGreaterThanOrEqual(1);
        expect(audit.maxPillsPerPara, `[${theme}] <= 1 pill per paragraph`).toBeLessThanOrEqual(1);
        expect(audit.p1PillWhileCaretInside, `[${theme}] pill must hide when caret enters p1`).toBe(0);
        expect(
          audit.popoverOpenWhileCaretInside,
          `[${theme}] open peer-context popover must close when caret enters p1`,
        ).toBe(false);
        expect(audit.delInPopover, `[${theme}] zero <del> in peer popover (D-213)`).toBe(0);
        expect(audit.delInSidebar, `[${theme}] zero <del> in sidebar peer comparison (D-213)`).toBe(0);
        expect(audit.sourcesTabPresent, `[${theme}] Sources tab silent when no sources attached`).toBe(false);
        expect(audit.legendItems, `[${theme}] D-208 legend items rendered`).toBeGreaterThanOrEqual(9);
        expect(audit.roleTintCount, `[${theme}] scored sentences have role tints`).toBeGreaterThanOrEqual(1);

        for (const textSample of [audit.issuesText, audit.popoverText, audit.legendText]) {
          expect(RAW_FLOAT_RE.test(textSample), `[${theme}] raw float found`).toBe(false);
          expect(FORBIDDEN_COPY_RE.test(textSample), `[${theme}] forbidden D-197/I8 copy found`).toBe(false);
        }
      }

      // Live typing test in light mode: 0 mid-sentence fetches & 0 active-sentence decoration churn,
      // then 1 sealed batch after completing the sentence with ". " + debounce.
      await cdp.send('Page.navigate', {
        url: `${server.origin}/?theme=light&backend=${encodeURIComponent(server.origin)}`,
      });
      for (let i = 0; i < 60; i += 1) {
        const ready = await cdp.eval<boolean>('Boolean(window.__STW_HARNESS__?.ready)');
        if (ready) break;
        await sleep(50);
      }
      await sleep(150);

      const batchCountBeforeTyping = server.batchRequests.length;
      await cdp.eval(`(() => {
        const view = window.__STW_HARNESS__.view;
        const text = view.state.doc.toString();
        const endOfP2 = text.length;
        view.focus();
        view.dispatch({ selection: { anchor: endOfP2 } });
      })()`);

      await cdp.send('Input.insertText', { text: ' Typing an incomplete clause without punctuation' });
      await sleep(250);

      expect(server.batchRequests.length).toBe(batchCountBeforeTyping);

      // Verify active incomplete sentence has 0 role-tint marks while untouched p1 still has its tint
      const midSentenceAudit = await cdp.eval(`(() => {
        const p1Tints = document.querySelectorAll('.stw-role-tint[data-stw-node-id="p1"]').length;
        const lastLine = [...document.querySelectorAll('.cm-line')].pop();
        const lastLineText = lastLine?.innerText || '';
        const tintedInIncomplete = [...(lastLine?.querySelectorAll('.stw-role-tint') ?? [])]
          .some((el) => (el.textContent || '').includes('Typing an incomplete'));
        return { p1Tints, lastLineText, tintedInIncomplete };
      })()`);
      expect(midSentenceAudit.p1Tints).toBeGreaterThanOrEqual(1);
      expect(midSentenceAudit.tintedInIncomplete).toBe(false);

      // Complete sentence with ". " -> 1 sealed batch after 120ms debounce
      await cdp.send('Input.insertText', { text: '. ' });
      await sleep(300);
      expect(server.batchRequests.length).toBe(batchCountBeforeTyping + 1);

      // RD-03: Clicking ".stw-btn-intentional" in the sidebar must immediately remove the
      // suppressed issue card without waiting for a new /v1/batch response.
      const batchCountBeforeIntentional = server.batchRequests.length;
      const intentionalAudit = await cdp.eval(`(() => {
        const beforeCards = document.querySelectorAll('#side-host .stw-issue-card').length;
        const btn = document.querySelector('#side-host .stw-btn-intentional');
        if (!btn) return { beforeCards, clicked: false, afterCards: beforeCards };
        btn.click();
        const afterCards = document.querySelectorAll('#side-host .stw-issue-card').length;
        return { beforeCards, clicked: true, afterCards };
      })()`);
      expect(intentionalAudit.beforeCards).toBeGreaterThanOrEqual(1);
      expect(intentionalAudit.clicked).toBe(true);
      expect(intentionalAudit.afterCards).toBe(intentionalAudit.beforeCards - 1);
      expect(server.batchRequests.length).toBe(batchCountBeforeIntentional);

      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);
      expect(externalRequests).toEqual([]);
    } finally {
      try {
        ws?.close();
      } catch {
        // ignore
      }
      await stopChrome(chromeProc);
      await server.close();
      try {
        rmSync(profileDir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 });
      } catch {
        // ignore
      }
    }
  }, 30000);
});
