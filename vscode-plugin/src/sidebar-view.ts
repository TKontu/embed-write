// D-219 / D-218 / D-217 / D-213 / D-208 / RD-03 / I8 / I9:
// Calm VS Code Sidebar WebviewViewProvider with 4 compact tabs:
// - Issues (D-213 zero-<del> peer comparison, non-directive D-197/I8, RD-03 "Mark intentional")
// - Sources (strictly hidden/silent when no sources are attached)
// - Legend (clean 2-section D-208 Legend from getLegendSpec(), zero <table>, zero internal IDs)
// - Export (clean stw.signal/v2 LLM context JSON, zero I8 aggregate scores)
// Strict CSP: zero external network requests, fonts, or CDNs (I9).

import * as vscode from 'vscode';
import {
  extractAllIssues,
  extractSourceItems,
  getLegendSpec,
  makePairKey,
  sanitizeObjectiveText,
  type StwSignal,
} from '../../editor/src/ux-core.js';

export const SIDEBAR_VIEW_ID = 'semanticTextWorkbench.sidebar';
export const SUPPRESSION_STORAGE_KEY = 'semanticTextWorkbench.suppressedPairs.v1';

export type SidebarTab = 'issues' | 'sources' | 'legend' | 'export';

export interface SidebarData {
  signals: StwSignal[];
  sourcesAttached: boolean;
  textById: ReadonlyMap<string, string>;
  sectionTitleById?: ReadonlyMap<string, string>;
  suppressedPairKeys: ReadonlySet<string>;
  statusMessage?: string | null;
  activeTab?: SidebarTab;
  documentLabel?: string;
}

export interface WorkspaceMementoLike {
  get<T>(key: string, defaultValue: T): T;
  update(key: string, value: unknown): Thenable<void> | Promise<void> | void;
}

/**
 * RD-03 suppression store backed by `ExtensionContext.workspaceState`.
 */
export class SuppressionStore {
  private readonly keys = new Set<string>();

  constructor(private readonly state: WorkspaceMementoLike) {
    const saved = this.state.get<string[]>(SUPPRESSION_STORAGE_KEY, []);
    if (Array.isArray(saved)) {
      for (const k of saved) {
        if (typeof k === 'string' && k) this.keys.add(k);
      }
    }
  }

  getAll(): ReadonlySet<string> {
    return new Set(this.keys);
  }

  hasPair(first: string, second: string): boolean {
    const key = makePairKey(first, second);
    return key ? this.keys.has(key) : false;
  }

  async markIntentional(first: string, second: string): Promise<string | null> {
    const key = makePairKey(first, second);
    if (!key) return null;
    this.keys.add(key);
    await this.state.update(SUPPRESSION_STORAGE_KEY, Array.from(this.keys));
    return key;
  }

  async clearAll(): Promise<void> {
    this.keys.clear();
    await this.state.update(SUPPRESSION_STORAGE_KEY, []);
  }
}

export interface LlmContextExportEnvelope {
  schema: 'stw.signal/v2';
  exported_at: string;
  document: string;
  sources_attached: boolean;
  provenance: {
    basis: string;
    expert_count: number;
  };
  issues: Array<{
    kind: string;
    node_id: string;
    title: string;
    tier: string;
    summary: string;
    passage: string;
    peer_label: string;
    peer_text: string;
  }>;
  sources: Array<{
    fact_id: string;
    node_id: string;
    tier: string;
    overlap: string;
    fact_text: string;
  }>;
}

/**
 * Build a clean `stw.signal/v2` LLM context JSON envelope with zero `I8` aggregate scores
 * and zero raw 3+ decimal floats.
 */
export function buildLlmContextExport(data: SidebarData): LlmContextExportEnvelope {
  const issues = extractAllIssues(data.signals, {
    sourcesAttached: data.sourcesAttached,
    suppressedPairKeys: data.suppressedPairKeys,
    textById: data.textById,
    sectionTitleById: data.sectionTitleById,
  });
  const sources = extractSourceItems(data.signals, data.sourcesAttached);

  return {
    schema: 'stw.signal/v2',
    exported_at: new Date().toISOString(),
    document: data.documentLabel ?? 'active-document',
    sources_attached: data.sourcesAttached,
    provenance: {
      basis: 'LLM-built provisional',
      expert_count: 0,
    },
    issues: issues.map((item) => ({
      kind: item.kind,
      node_id: item.nodeId,
      title: sanitizeObjectiveText(item.title) || item.title,
      tier: item.tier,
      summary: sanitizeObjectiveText(item.summary) || item.summary,
      passage: item.currentText,
      peer_label: item.peerLabel,
      peer_text: item.peerText,
    })),
    sources: sources.map((src) => ({
      fact_id: src.factId,
      node_id: src.nodeId,
      tier: src.tier,
      overlap: src.overlapLabel,
      fact_text: src.factText,
    })),
  };
}

function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

/**
 * Render the complete offline-safe HTML for the VS Code sidebar Webview.
 * Strictly zero external URLs/fonts/CDNs (`I9`), zero `<del>` tags (`D-213`),
 * zero `<table>` in Legend (`D-208`), zero raw floats (`/\b0\.\d{3,}/`).
 */
export function renderSidebarHtml(data: SidebarData, nonce: string): string {
  const issues = extractAllIssues(data.signals, {
    sourcesAttached: data.sourcesAttached,
    suppressedPairKeys: data.suppressedPairKeys,
    textById: data.textById,
    sectionTitleById: data.sectionTitleById,
  });
  const sources = extractSourceItems(data.signals, data.sourcesAttached);
  const legend = getLegendSpec();
  const exportPayload = JSON.stringify(buildLlmContextExport(data), null, 2);

  let activeTab: SidebarTab = data.activeTab ?? 'issues';
  if (activeTab === 'sources' && !data.sourcesAttached) {
    activeTab = 'issues';
  }

  const tabsHtml = [
    `<button type="button" class="stw-tab${activeTab === 'issues' ? ' is-active' : ''}" data-tab="issues" role="tab" aria-selected="${activeTab === 'issues'}">${issues.length > 0 ? `Issues (${issues.length})` : 'Issues'}</button>`,
    data.sourcesAttached
      ? `<button type="button" class="stw-tab${activeTab === 'sources' ? ' is-active' : ''}" data-tab="sources" role="tab" aria-selected="${activeTab === 'sources'}">${sources.length > 0 ? `Sources (${sources.length})` : 'Sources'}</button>`
      : '',
    `<button type="button" class="stw-tab${activeTab === 'legend' ? ' is-active' : ''}" data-tab="legend" role="tab" aria-selected="${activeTab === 'legend'}">Legend</button>`,
    `<button type="button" class="stw-tab${activeTab === 'export' ? ' is-active' : ''}" data-tab="export" role="tab" aria-selected="${activeTab === 'export'}">Export</button>`,
  ]
    .filter(Boolean)
    .join('\n');

  const issuesBody = issues.length === 0
    ? '<p class="stw-empty">No notes for completed paragraphs in this document.</p>'
    : issues
        .map(
          (item) => `
      <article class="stw-card" data-node-id="${escapeHtml(item.nodeId)}" data-note-kind="${escapeHtml(item.kind)}">
        <div class="stw-card-head">
          <span class="stw-card-title">${escapeHtml(item.title)}</span>
          <span class="stw-tier">${escapeHtml(item.tier)}</span>
        </div>
        <p class="stw-summary">${escapeHtml(item.summary)}</p>
        <div class="stw-peer-grid">
          ${
            item.currentText
              ? `<div class="stw-peer-box"><div class="stw-peer-label">This passage</div><p class="stw-peer-text">${escapeHtml(item.currentText)}</p></div>`
              : ''
          }
          <div class="stw-peer-box">
            <div class="stw-peer-label">${escapeHtml(item.peerLabel)}</div>
            <p class="stw-peer-text">${escapeHtml(item.peerText)}</p>
          </div>
        </div>
        <div class="stw-actions">
          <button type="button" class="stw-btn" data-action="mark-intentional" data-first="${escapeHtml(item.suppressionPair.first)}" data-second="${escapeHtml(item.suppressionPair.second)}">Mark intentional</button>
        </div>
      </article>`,
        )
        .join('\n');

  const sourcesBody = !data.sourcesAttached
    ? ''
    : sources.length === 0
      ? '<p class="stw-empty">Attached sources are active; no source notes apply yet.</p>'
      : sources
          .map(
            (src) => `
      <article class="stw-card" data-fact-id="${escapeHtml(src.factId)}">
        <div class="stw-card-head">
          <span class="stw-card-title">${escapeHtml(src.factId)}</span>
          <span class="stw-tier">${escapeHtml(src.overlapLabel)}</span>
        </div>
        <p class="stw-summary">${escapeHtml(src.summary)}</p>
        <p class="stw-peer-text">${escapeHtml(src.factText)}</p>
      </article>`,
          )
          .join('\n');

  const legendRolesHtml = legend.roles
    .map(
      (role) => `
      <li class="stw-legend-item" data-role="${escapeHtml(role.cssSlug)}">
        <span class="stw-swatch" style="background:${escapeHtml(role.color)};" aria-hidden="true"></span>
        <div class="stw-legend-copy">
          <span class="stw-legend-name">${escapeHtml(role.short)}</span>
          <span class="stw-legend-desc">${escapeHtml(role.description)}</span>
        </div>
      </li>`,
    )
    .join('\n');

  const legendMarksHtml = legend.marks
    .map(
      (mark) => `
      <li class="stw-legend-item">
        <span class="stw-mark-tag">${escapeHtml(mark.label)}</span>
        <span class="stw-legend-desc">${escapeHtml(mark.description)}</span>
      </li>`,
    )
    .join('\n');

  const confKeyHtml = legend.confidenceKey
    .map((c) => `<span class="stw-conf-note">${escapeHtml(c.text)}</span>`)
    .join('\n');

  const legendBody = `
    <section class="stw-legend-section">
      <h4 class="stw-legend-heading">${escapeHtml(legend.rolesTitle)}</h4>
      <div class="stw-conf-key">${confKeyHtml}</div>
      <ul class="stw-legend-list">${legendRolesHtml}</ul>
    </section>
    <section class="stw-legend-section">
      <h4 class="stw-legend-heading">${escapeHtml(legend.marksTitle)}</h4>
      <ul class="stw-legend-list">${legendMarksHtml}</ul>
    </section>`;

  const exportBody = `
    <div class="stw-export-panel">
      <p class="stw-summary">Structured stw.signal/v2 context for local LLM workflows.</p>
      <div class="stw-actions">
        <button type="button" class="stw-btn" data-action="copy-export">Copy JSON</button>
        <button type="button" class="stw-btn" data-action="save-export">Save JSON</button>
      </div>
      <pre class="stw-export-pre">${escapeHtml(exportPayload)}</pre>
    </div>`;

  const statusHtml = data.statusMessage
    ? `<div class="stw-status">${escapeHtml(data.statusMessage)}</div>`
    : '';

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'nonce-${escapeHtml(nonce)}';" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Semantic Text Workbench</title>
  <style>
    body {
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      font-size: 13px;
      line-height: 1.45;
      color: var(--vscode-foreground);
      background: var(--vscode-sideBar-background);
      margin: 0;
      padding: 10px 12px;
    }
    .stw-header { display: flex; flex-direction: column; gap: 6px; margin-bottom: 10px; }
    .stw-title { margin: 0; font-size: 13px; font-weight: 600; letter-spacing: 0.01em; }
    .stw-status { font-size: 12px; color: var(--vscode-descriptionForeground); }
    .stw-tabs { display: flex; gap: 4px; flex-wrap: wrap; border-bottom: 1px solid var(--vscode-panel-border); padding-bottom: 6px; margin-bottom: 10px; }
    .stw-tab {
      background: transparent;
      color: var(--vscode-foreground);
      border: 1px solid transparent;
      border-radius: 4px;
      padding: 4px 8px;
      font-size: 12px;
      cursor: pointer;
    }
    .stw-tab.is-active {
      background: var(--vscode-button-secondaryBackground);
      color: var(--vscode-button-secondaryForeground);
      font-weight: 600;
    }
    .stw-panel { display: none; }
    .stw-panel.is-active { display: block; }
    .stw-empty { color: var(--vscode-descriptionForeground); font-size: 12px; margin: 8px 0; }
    .stw-card {
      border: 1px solid var(--vscode-panel-border);
      border-radius: 6px;
      padding: 10px;
      margin-bottom: 10px;
      background: var(--vscode-editor-background);
    }
    .stw-card-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 6px; }
    .stw-card-title { font-weight: 600; font-size: 12.5px; }
    .stw-tier { font-size: 11px; color: var(--vscode-descriptionForeground); padding: 1px 6px; border-radius: 10px; border: 1px solid var(--vscode-panel-border); }
    .stw-summary { margin: 0 0 8px 0; font-size: 12px; color: var(--vscode-foreground); }
    .stw-peer-grid { display: flex; flex-direction: column; gap: 6px; margin-bottom: 8px; }
    .stw-peer-box { background: var(--vscode-sideBar-background); border-radius: 4px; padding: 6px 8px; }
    .stw-peer-label { font-size: 11px; font-weight: 600; color: var(--vscode-descriptionForeground); margin-bottom: 2px; }
    .stw-peer-text { margin: 0; font-size: 12px; }
    .stw-actions { display: flex; gap: 6px; flex-wrap: wrap; }
    .stw-btn {
      background: var(--vscode-button-secondaryBackground);
      color: var(--vscode-button-secondaryForeground);
      border: none;
      border-radius: 4px;
      padding: 4px 10px;
      font-size: 12px;
      cursor: pointer;
    }
    .stw-legend-section { margin-bottom: 14px; }
    .stw-legend-heading { margin: 0 0 6px 0; font-size: 12px; font-weight: 600; }
    .stw-conf-key { display: flex; flex-direction: column; gap: 2px; margin-bottom: 8px; font-size: 11.5px; color: var(--vscode-descriptionForeground); }
    .stw-legend-list { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 6px; }
    .stw-legend-item { display: flex; align-items: flex-start; gap: 8px; font-size: 12px; }
    .stw-swatch { width: 10px; height: 10px; border-radius: 3px; flex: 0 0 auto; margin-top: 4px; }
    .stw-legend-copy { display: flex; flex-direction: column; gap: 1px; }
    .stw-legend-name { font-weight: 600; }
    .stw-legend-desc { color: var(--vscode-descriptionForeground); font-size: 11.5px; }
    .stw-mark-tag { font-size: 11px; padding: 1px 6px; border-radius: 3px; border: 1px solid var(--vscode-panel-border); white-space: nowrap; }
    .stw-export-pre {
      margin: 8px 0 0 0;
      padding: 8px;
      border-radius: 4px;
      background: var(--vscode-editor-background);
      border: 1px solid var(--vscode-panel-border);
      font-size: 11px;
      overflow-x: auto;
      max-height: 360px;
      white-space: pre-wrap;
      word-break: break-word;
    }
  </style>
</head>
<body>
  <header class="stw-header">
    <h3 class="stw-title">Workbench</h3>
    ${statusHtml}
  </header>
  <nav class="stw-tabs" role="tablist">${tabsHtml}</nav>
  <main>
    <section class="stw-panel${activeTab === 'issues' ? ' is-active' : ''}" data-panel="issues" role="tabpanel">${issuesBody}</section>
    ${data.sourcesAttached ? `<section class="stw-panel${activeTab === 'sources' ? ' is-active' : ''}" data-panel="sources" role="tabpanel">${sourcesBody}</section>` : ''}
    <section class="stw-panel${activeTab === 'legend' ? ' is-active' : ''}" data-panel="legend" role="tabpanel">${legendBody}</section>
    <section class="stw-panel${activeTab === 'export' ? ' is-active' : ''}" data-panel="export" role="tabpanel">${exportBody}</section>
  </main>
  <script nonce="${escapeHtml(nonce)}">
    (function () {
      const vscode = acquireVsCodeApi();
      document.addEventListener('click', (ev) => {
        const target = ev.target && ev.target.closest ? ev.target.closest('[data-tab], [data-action]') : null;
        if (!target) return;
        const tab = target.getAttribute('data-tab');
        if (tab) {
          vscode.postMessage({ type: 'selectTab', tab });
          return;
        }
        const action = target.getAttribute('data-action');
        if (action === 'mark-intentional') {
          vscode.postMessage({
            type: 'markIntentional',
            first: target.getAttribute('data-first') || '',
            second: target.getAttribute('data-second') || '',
          });
        } else if (action === 'copy-export') {
          vscode.postMessage({ type: 'copyExport' });
        } else if (action === 'save-export') {
          vscode.postMessage({ type: 'saveExport' });
        }
      });
    })();
  </script>
</body>
</html>`;
}

function createNonce(): string {
  const chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789';
  let out = '';
  for (let i = 0; i < 24; i += 1) {
    out += chars[Math.floor(Math.random() * chars.length)];
  }
  return out;
}

export interface SidebarProviderHandlers {
  onMarkIntentional: (first: string, second: string) => Promise<void> | void;
  onCopyExport: (jsonText: string) => Promise<void> | void;
  onSaveExport: (jsonText: string) => Promise<void> | void;
}

/**
 * VS Code `WebviewViewProvider` for the calm Workbench sidebar.
 */
export class WorkbenchSidebarProvider implements vscode.WebviewViewProvider {
  private view: vscode.WebviewView | null = null;
  private activeTab: SidebarTab = 'issues';
  private data: SidebarData = {
    signals: [],
    sourcesAttached: false,
    textById: new Map(),
    sectionTitleById: new Map(),
    suppressedPairKeys: new Set(),
    statusMessage: null,
  };

  constructor(private readonly handlers: SidebarProviderHandlers) {}

  resolveWebviewView(webviewView: vscode.WebviewView): void {
    this.view = webviewView;
    webviewView.webview.options = {
      enableScripts: true,
    };
    webviewView.webview.onDidReceiveMessage(async (msg: Record<string, unknown>) => {
      if (!msg || typeof msg !== 'object') return;
      if (msg.type === 'selectTab' && typeof msg.tab === 'string') {
        const next = msg.tab as SidebarTab;
        if (next === 'issues' || next === 'sources' || next === 'legend' || next === 'export') {
          this.activeTab = next === 'sources' && !this.data.sourcesAttached ? 'issues' : next;
          this.render();
        }
      } else if (msg.type === 'markIntentional') {
        const first = typeof msg.first === 'string' ? msg.first : '';
        const second = typeof msg.second === 'string' ? msg.second : '';
        if (first && second) {
          await this.handlers.onMarkIntentional(first, second);
        }
      } else if (msg.type === 'copyExport') {
        const jsonText = JSON.stringify(buildLlmContextExport(this.data), null, 2);
        await this.handlers.onCopyExport(jsonText);
      } else if (msg.type === 'saveExport') {
        const jsonText = JSON.stringify(buildLlmContextExport(this.data), null, 2);
        await this.handlers.onSaveExport(jsonText);
      }
    });
    this.render();
  }

  update(next: Partial<SidebarData>): void {
    this.data = {
      ...this.data,
      ...next,
    };
    if (this.activeTab === 'sources' && !this.data.sourcesAttached) {
      this.activeTab = 'issues';
    }
    this.render();
  }

  getExportJson(): string {
    return JSON.stringify(buildLlmContextExport(this.data), null, 2);
  }

  private render(): void {
    if (!this.view) return;
    this.view.webview.html = renderSidebarHtml(
      { ...this.data, activeTab: this.activeTab },
      createNonce(),
    );
  }
}
