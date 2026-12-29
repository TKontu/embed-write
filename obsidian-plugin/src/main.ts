// D-216 Milestone N2: Native Obsidian Plugin entrypoint.
// Registers CM6 completed-sentence-only extension, WorkbenchSideView, WorkbenchSettingTab,
// and commands (toggle overlays Mod+Shift+O, open sidebar, force analyze active note).

import { MarkdownView, Notice, Plugin, requestUrl } from 'obsidian';
import type { EditorView } from '@codemirror/view';
import {
  assertLoopbackUrl,
  createObsidianTransport,
  DEFAULT_BACKEND_URL,
  LoopbackAnalysisClient,
} from './client';
import {
  createWorkbenchCM6Extension,
  type BatchSyncHandle,
} from './cm6-extension';
import {
  DEFAULT_SETTINGS,
  WorkbenchSettingTab,
  type WorkbenchSettings,
} from './settings';
import {
  WORKBENCH_VIEW_TYPE,
  WorkbenchSideView,
  type SideViewData,
} from './side-view';

function extractCM6View(mdView: MarkdownView | null | undefined): EditorView | null {
  if (!mdView) return null;
  const cm = (mdView.editor as unknown as { cm?: EditorView })?.cm;
  return cm ?? null;
}

export default class SemanticTextWorkbenchPlugin extends Plugin {
  settings: WorkbenchSettings = { ...DEFAULT_SETTINGS };
  private client!: LoopbackAnalysisClient;
  private cm6Handle!: BatchSyncHandle;
  private lastActiveMarkdownView: MarkdownView | null = null;
  private lastSideData: SideViewData = {
    signals: [],
    sourcesAttached: false,
    textById: new Map(),
    suppressedPairKeys: new Set(),
    statusMessage: null,
  };

  async onload(): Promise<void> {
    await this.loadSettings();

    const transport = createObsidianTransport(requestUrl);
    this.client = new LoopbackAnalysisClient(this.settings.backendUrl, transport);

    const { extension, handle } = createWorkbenchCM6Extension({
      getClient: () => this.client,
      getInitialConfig: () => ({
        overlaysEnabled: this.settings.overlaysEnabled,
        showRoleTints: this.settings.showRoleTints,
        showMarginNotes: this.settings.showMarginNotes,
      }),
      onAnalysisUpdate: (snapshot) => {
        this.lastSideData = {
          signals: snapshot.signals,
          sourcesAttached: snapshot.sourcesAttached,
          textById: snapshot.textById,
          suppressedPairKeys: snapshot.suppressedPairKeys,
          statusMessage: null,
        };
        this.refreshSideViews();
      },
      onError: (err) => {
        this.lastSideData = {
          ...this.lastSideData,
          statusMessage: `Local analysis server unavailable (${err.message}).`,
        };
        this.refreshSideViews();
      },
    });
    this.cm6Handle = handle;

    this.registerEditorExtension(extension);

    this.lastActiveMarkdownView = this.app.workspace.getActiveViewOfType(MarkdownView);
    this.registerEvent(
      this.app.workspace.on('active-leaf-change', (leaf) => {
        if (leaf && leaf.view instanceof MarkdownView) {
          this.lastActiveMarkdownView = leaf.view;
        }
      }),
    );

    this.registerView(
      WORKBENCH_VIEW_TYPE,
      (leaf) =>
        new WorkbenchSideView(leaf, {
          onMarkIntentional: (pair) => {
            const cm = this.getTargetCM6View();
            if (cm) {
              this.cm6Handle.markIntentional(cm, pair);
            }
          },
        }),
    );

    this.addSettingTab(new WorkbenchSettingTab(this.app, this));

    // Command 1: Toggle overlays (Mod+Shift+O default hotkey)
    this.addCommand({
      id: 'toggle-overlays',
      name: 'Toggle calm writing overlays',
      hotkeys: [{ modifiers: ['Mod', 'Shift'], key: 'O' }],
      callback: async () => {
        this.settings.overlaysEnabled = !this.settings.overlaysEnabled;
        await this.saveSettings();
        this.applySettingsChange();
        new Notice(
          this.settings.overlaysEnabled
            ? 'Semantic Text Workbench overlays enabled.'
            : 'Semantic Text Workbench overlays paused (clean mode).',
        );
      },
    });

    // Command 2: Open Workbench sidebar
    this.addCommand({
      id: 'open-sidebar',
      name: 'Open Workbench sidebar',
      callback: () => {
        void this.activateSideView();
      },
    });

    // Command 3: Force analyze active note
    this.addCommand({
      id: 'force-analyze-note',
      name: 'Analyze active note now',
      callback: async () => {
        const cm = this.getTargetCM6View();
        if (!cm) {
          new Notice('Open a Markdown note to run Semantic Text Workbench analysis.');
          return;
        }
        await this.cm6Handle.forceAnalyze(cm);
      },
    });
  }

  onunload(): void {
    this.lastActiveMarkdownView = null;
    this.app.workspace.detachLeavesOfType(WORKBENCH_VIEW_TYPE);
  }

  getTargetCM6View(): EditorView | null {
    const active = this.app.workspace.getActiveViewOfType(MarkdownView);
    if (active) {
      this.lastActiveMarkdownView = active;
      const cm = extractCM6View(active);
      if (cm) return cm;
    }

    const markdownLeaves = this.app.workspace.getLeavesOfType('markdown');
    if (this.lastActiveMarkdownView) {
      const stillOpen = markdownLeaves.some((leaf) => leaf.view === this.lastActiveMarkdownView);
      if (stillOpen) {
        const cm = extractCM6View(this.lastActiveMarkdownView);
        if (cm) return cm;
      } else {
        this.lastActiveMarkdownView = null;
      }
    }

    for (const leaf of markdownLeaves) {
      if (leaf.view instanceof MarkdownView) {
        const cm = extractCM6View(leaf.view);
        if (cm) {
          this.lastActiveMarkdownView = leaf.view;
          return cm;
        }
      }
    }

    return null;
  }

  async loadSettings(): Promise<void> {
    const raw = (await this.loadData()) as Partial<WorkbenchSettings> | null;
    const merged: WorkbenchSettings = {
      ...DEFAULT_SETTINGS,
      ...(raw ?? {}),
    };
    try {
      merged.backendUrl = assertLoopbackUrl(merged.backendUrl);
    } catch {
      merged.backendUrl = DEFAULT_BACKEND_URL;
    }
    this.settings = merged;
  }

  async saveSettings(): Promise<void> {
    await this.saveData(this.settings);
  }

  applySettingsChange(): void {
    try {
      this.client.setBackendUrl(this.settings.backendUrl);
    } catch {
      // Guarded in settings tab; keep previous valid loopback URL
    }
    const cfg = {
      overlaysEnabled: this.settings.overlaysEnabled,
      showRoleTints: this.settings.showRoleTints,
      showMarginNotes: this.settings.showMarginNotes,
    };
    const seen = new Set<EditorView>();
    for (const leaf of this.app.workspace.getLeavesOfType('markdown')) {
      if (leaf.view instanceof MarkdownView) {
        const cm = extractCM6View(leaf.view);
        if (cm && !seen.has(cm)) {
          seen.add(cm);
          this.cm6Handle.setConfig(cm, cfg);
        }
      }
    }
  }

  private refreshSideViews(): void {
    for (const leaf of this.app.workspace.getLeavesOfType(WORKBENCH_VIEW_TYPE)) {
      const view = leaf.view;
      if (view instanceof WorkbenchSideView) {
        view.updateData(this.lastSideData);
      }
    }
  }

  async activateSideView(): Promise<void> {
    const { workspace } = this.app;
    let leaf = workspace.getLeavesOfType(WORKBENCH_VIEW_TYPE)[0];
    if (!leaf) {
      const rightLeaf = workspace.getRightLeaf(false);
      if (!rightLeaf) return;
      leaf = rightLeaf;
      await leaf.setViewState({ type: WORKBENCH_VIEW_TYPE, active: true });
    }
    workspace.revealLeaf(leaf);
    this.refreshSideViews();
  }
}
