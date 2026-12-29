// D-216 Milestone N2: Right-sidebar WorkbenchSideView (Issues, Sources, Legend).
// Strictly non-directive (D-197/I8), D-213 peer comparison (zero strikethrough deletion tags),
// Sources tab strictly hidden/silent when no sources are attached, D-208 Legend.

import { ItemView, WorkspaceLeaf } from 'obsidian';
import {
  extractAllIssues,
  extractSourceItems,
  getLegendSpec,
  type StwSignal,
} from './signals';

export const WORKBENCH_VIEW_TYPE = 'semantic-text-workbench-side-view';

export type SideViewTab = 'issues' | 'sources' | 'legend';

export interface SideViewData {
  signals: StwSignal[];
  sourcesAttached: boolean;
  textById: ReadonlyMap<string, string>;
  suppressedPairKeys: ReadonlySet<string>;
  statusMessage?: string | null;
}

export interface SideViewRendererOptions {
  onMarkIntentional?: (pair: { first: string; second: string }) => void;
}

/**
 * Pure DOM renderer for the Workbench sidebar, shared by Obsidian's `WorkbenchSideView`
 * and the Headless Chromium verification harness.
 */
export class WorkbenchSidePanelRenderer {
  private activeTab: SideViewTab = 'issues';
  private data: SideViewData = {
    signals: [],
    sourcesAttached: false,
    textById: new Map(),
    suppressedPairKeys: new Set(),
    statusMessage: null,
  };

  constructor(
    private readonly containerEl: HTMLElement,
    private readonly opts: SideViewRendererOptions = {},
  ) {
    this.containerEl.classList.add('stw-side-view');
    this.render();
  }

  getActiveTab(): SideViewTab {
    return this.activeTab;
  }

  setActiveTab(tab: SideViewTab): void {
    if (tab === 'sources' && !this.data.sourcesAttached) {
      this.activeTab = 'issues';
    } else {
      this.activeTab = tab;
    }
    this.render();
  }

  update(next: Partial<SideViewData>): void {
    this.data = {
      ...this.data,
      ...next,
    };
    if (this.activeTab === 'sources' && !this.data.sourcesAttached) {
      this.activeTab = 'issues';
    }
    this.render();
  }

  render(): void {
    const root = this.containerEl;
    root.replaceChildren();

    const header = document.createElement('div');
    header.className = 'stw-side-header';
    const heading = document.createElement('h3');
    heading.className = 'stw-side-title';
    heading.textContent = 'Workbench';
    header.append(heading);

    if (this.data.statusMessage) {
      const status = document.createElement('div');
      status.className = 'stw-side-status';
      status.textContent = this.data.statusMessage;
      header.append(status);
    }

    const tabs = document.createElement('div');
    tabs.className = 'stw-side-tabs';
    tabs.setAttribute('role', 'tablist');

    const issues = extractAllIssues(this.data.signals, {
      sourcesAttached: this.data.sourcesAttached,
      suppressedPairKeys: this.data.suppressedPairKeys,
      textById: this.data.textById,
    });
    const sources = extractSourceItems(this.data.signals, this.data.sourcesAttached);

    const tabDefs: Array<{ id: SideViewTab; label: string; hidden?: boolean }> = [
      { id: 'issues', label: issues.length > 0 ? `Issues (${issues.length})` : 'Issues' },
      {
        id: 'sources',
        label: sources.length > 0 ? `Sources (${sources.length})` : 'Sources',
        hidden: !this.data.sourcesAttached,
      },
      { id: 'legend', label: 'Legend' },
    ];

    for (const def of tabDefs) {
      if (def.hidden) continue;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'stw-side-tab';
      btn.dataset.tab = def.id;
      btn.setAttribute('role', 'tab');
      const isSelected = this.activeTab === def.id;
      btn.setAttribute('aria-selected', String(isSelected));
      if (isSelected) btn.classList.add('is-active');
      btn.textContent = def.label;
      btn.addEventListener('click', () => this.setActiveTab(def.id));
      tabs.append(btn);
    }

    const body = document.createElement('div');
    body.className = 'stw-side-body';
    body.setAttribute('role', 'tabpanel');

    if (this.activeTab === 'issues') {
      this.renderIssues(body, issues);
    } else if (this.activeTab === 'sources' && this.data.sourcesAttached) {
      this.renderSources(body, sources);
    } else {
      this.renderLegend(body);
    }

    root.append(header, tabs, body);
  }

  private renderIssues(container: HTMLElement, issues: ReturnType<typeof extractAllIssues>): void {
    if (issues.length === 0) {
      const empty = document.createElement('p');
      empty.className = 'stw-empty-state';
      empty.textContent = 'No notes for completed paragraphs in this document.';
      container.append(empty);
      return;
    }

    const list = document.createElement('div');
    list.className = 'stw-issue-list';

    for (const item of issues) {
      const card = document.createElement('article');
      card.className = 'stw-issue-card';
      card.dataset.nodeId = item.nodeId;
      card.dataset.noteKind = item.kind;

      const cardHead = document.createElement('div');
      cardHead.className = 'stw-issue-head';

      const title = document.createElement('span');
      title.className = 'stw-issue-title';
      title.textContent = item.title;

      const tier = document.createElement('span');
      tier.className = 'stw-issue-tier';
      tier.textContent = item.tier;

      cardHead.append(title, tier);

      const summary = document.createElement('p');
      summary.className = 'stw-issue-summary';
      summary.textContent = item.summary;

      // D-213: Side-by-side / stacked peer comparison, never strikethrough version diffs
      const peerGrid = document.createElement('div');
      peerGrid.className = 'stw-peer-comparison';

      if (item.currentText) {
        const curBox = document.createElement('div');
        curBox.className = 'stw-peer-card';
        const curLabel = document.createElement('div');
        curLabel.className = 'stw-peer-label';
        curLabel.textContent = 'This passage';
        const curText = document.createElement('p');
        curText.className = 'stw-peer-text';
        curText.textContent = item.currentText;
        curBox.append(curLabel, curText);
        peerGrid.append(curBox);
      }

      const peerBox = document.createElement('div');
      peerBox.className = 'stw-peer-card';
      const peerLabel = document.createElement('div');
      peerLabel.className = 'stw-peer-label';
      peerLabel.textContent = item.peerLabel;
      const peerText = document.createElement('p');
      peerText.className = 'stw-peer-text';
      peerText.textContent = item.peerText;
      peerBox.append(peerLabel, peerText);
      peerGrid.append(peerBox);

      const actions = document.createElement('div');
      actions.className = 'stw-issue-actions';
      const intentionalBtn = document.createElement('button');
      intentionalBtn.type = 'button';
      intentionalBtn.className = 'stw-btn-intentional';
      intentionalBtn.textContent = 'Mark intentional';
      intentionalBtn.addEventListener('click', () => {
        this.opts.onMarkIntentional?.(item.suppressionPair);
      });
      actions.append(intentionalBtn);

      card.append(cardHead, summary, peerGrid, actions);
      list.append(card);
    }

    container.append(list);
  }

  private renderSources(
    container: HTMLElement,
    sources: ReturnType<typeof extractSourceItems>,
  ): void {
    if (sources.length === 0) {
      const empty = document.createElement('p');
      empty.className = 'stw-empty-state';
      empty.textContent = 'Attached sources are active; no source notes apply yet.';
      container.append(empty);
      return;
    }

    const list = document.createElement('div');
    list.className = 'stw-source-list';
    for (const src of sources) {
      const card = document.createElement('article');
      card.className = 'stw-source-card';
      card.dataset.factId = src.factId;

      const head = document.createElement('div');
      head.className = 'stw-issue-head';
      const title = document.createElement('span');
      title.className = 'stw-issue-title';
      title.textContent = src.factId;
      const badge = document.createElement('span');
      badge.className = 'stw-issue-tier';
      badge.textContent = src.overlapLabel;
      head.append(title, badge);

      const summary = document.createElement('p');
      summary.className = 'stw-issue-summary';
      summary.textContent = src.summary;

      const quote = document.createElement('p');
      quote.className = 'stw-peer-text';
      quote.textContent = src.factText;

      card.append(head, summary, quote);
      list.append(card);
    }
    container.append(list);
  }

  private renderLegend(container: HTMLElement): void {
    const spec = getLegendSpec();
    const rolesSection = document.createElement('section');
    rolesSection.className = 'stw-legend-section';

    const rolesTitle = document.createElement('h4');
    rolesTitle.className = 'stw-legend-heading';
    rolesTitle.textContent = spec.rolesTitle;
    rolesSection.append(rolesTitle);

    const confKey = document.createElement('div');
    confKey.className = 'stw-legend-conf-key';
    for (const item of spec.confidenceKey) {
      const span = document.createElement('span');
      span.className = 'stw-legend-conf-item';
      span.textContent = item.text;
      confKey.append(span);
    }
    rolesSection.append(confKey);

    const roleList = document.createElement('ul');
    roleList.className = 'stw-legend-list';
    for (const role of spec.roles) {
      const li = document.createElement('li');
      li.className = 'stw-legend-item';
      li.dataset.role = role.cssSlug;

      const swatch = document.createElement('span');
      swatch.className = `stw-legend-swatch stw-swatch-${role.cssSlug}`;
      swatch.setAttribute('aria-hidden', 'true');

      const textWrap = document.createElement('div');
      textWrap.className = 'stw-legend-text';
      const name = document.createElement('span');
      name.className = 'stw-legend-name';
      name.textContent = role.short;
      const desc = document.createElement('span');
      desc.className = 'stw-legend-desc';
      desc.textContent = role.description;
      textWrap.append(name, desc);

      li.append(swatch, textWrap);
      roleList.append(li);
    }
    rolesSection.append(roleList);

    const marksSection = document.createElement('section');
    marksSection.className = 'stw-legend-section';

    const marksTitle = document.createElement('h4');
    marksTitle.className = 'stw-legend-heading';
    marksTitle.textContent = spec.marksTitle;
    marksSection.append(marksTitle);

    const markList = document.createElement('ul');
    markList.className = 'stw-legend-list';
    for (const mark of spec.marks) {
      const li = document.createElement('li');
      li.className = 'stw-legend-item';
      const pill = document.createElement('span');
      pill.className = 'stw-mark-tag';
      pill.textContent = mark.label;
      const desc = document.createElement('span');
      desc.className = 'stw-legend-desc';
      desc.textContent = mark.description;
      li.append(pill, desc);
      markList.append(li);
    }
    marksSection.append(markList);

    container.append(rolesSection, marksSection);
  }
}

/**
 * Native Obsidian right-sidebar ItemView wrapping `WorkbenchSidePanelRenderer`.
 */
export class WorkbenchSideView extends ItemView {
  private renderer: WorkbenchSidePanelRenderer | null = null;
  private pendingData: Partial<SideViewData> | null = null;
  private readonly onMarkIntentional: (pair: { first: string; second: string }) => void;

  constructor(
    leaf: WorkspaceLeaf,
    opts: { onMarkIntentional: (pair: { first: string; second: string }) => void },
  ) {
    super(leaf);
    this.onMarkIntentional = opts.onMarkIntentional;
  }

  getViewType(): string {
    return WORKBENCH_VIEW_TYPE;
  }

  getDisplayText(): string {
    return 'Semantic Text Workbench';
  }

  getIcon(): string {
    return 'book-open';
  }

  async onOpen(): Promise<void> {
    this.contentEl.empty();
    this.renderer = new WorkbenchSidePanelRenderer(this.contentEl, {
      onMarkIntentional: this.onMarkIntentional,
    });
    if (this.pendingData) {
      this.renderer.update(this.pendingData);
    }
  }

  async onClose(): Promise<void> {
    this.renderer = null;
    this.contentEl.empty();
  }

  updateData(next: Partial<SideViewData>): void {
    this.pendingData = { ...(this.pendingData ?? {}), ...next };
    this.renderer?.update(next);
  }
}
