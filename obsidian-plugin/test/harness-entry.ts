// Browser entry point for the Headless Chromium CM6 verification harness.
// Bundles the real CM6 extension + WorkbenchSidePanelRenderer + LoopbackAnalysisClient.

import { EditorState } from '@codemirror/state';
import { EditorView } from '@codemirror/view';
import { createFetchTransport, LoopbackAnalysisClient } from '../src/client';
import { createWorkbenchCM6Extension } from '../src/cm6-extension';
import { WorkbenchSidePanelRenderer } from '../src/side-view';

declare global {
  interface Window {
    __STW_HARNESS__?: {
      view: EditorView;
      sidePanel: WorkbenchSidePanelRenderer;
      ready: boolean;
      setCaret: (pos: number) => void;
      forceAnalyze: () => Promise<void>;
    };
  }
}

const params = new URLSearchParams(window.location.search);
const theme = params.get('theme') === 'dark' ? 'dark' : 'light';
const backendUrl = params.get('backend') ?? 'http://127.0.0.1:8765';

document.documentElement.setAttribute('data-theme', theme);
if (theme === 'dark') {
  document.body.classList.add('theme-dark');
} else {
  document.body.classList.add('theme-light');
}

const initialDoc = [
  '---',
  'title: Calm Draft',
  '---',
  '',
  '# Overview',
  '',
  'Thermal conductivity remained stable across all twenty trials in Fig. 1. Measurements used calibrated sensors.',
  '',
  '```python',
  'print("ignored code block")',
  '```',
  '',
  'Thermal conductivity remained stable across all twenty trials in Fig. 1. Independent checks agreed closely.',
].join('\n');

const editorHost = document.getElementById('editor-host')!;
const sideHost = document.getElementById('side-host')!;

const client = new LoopbackAnalysisClient(backendUrl, createFetchTransport(window.fetch.bind(window)));

let view!: EditorView;
let handle!: ReturnType<typeof createWorkbenchCM6Extension>['handle'];

const sidePanel = new WorkbenchSidePanelRenderer(sideHost, {
  onMarkIntentional: (pair) => {
    handle.markIntentional(view, pair);
  },
});

const built = createWorkbenchCM6Extension({
  getClient: () => client,
  timings: {
    punctuationSpaceMs: 120,
    cursorExitDwellMs: 150,
    cursorExitMinWords: 3,
    pasteUndoMs: 100,
    saveBlurMs: 0,
  },
  onAnalysisUpdate: (snapshot) => {
    sidePanel.update({
      signals: snapshot.signals,
      sourcesAttached: snapshot.sourcesAttached,
      textById: snapshot.textById,
      suppressedPairKeys: snapshot.suppressedPairKeys,
      statusMessage: null,
    });
    if (window.__STW_HARNESS__) {
      window.__STW_HARNESS__.ready = true;
    }
  },
});
handle = built.handle;

const state = EditorState.create({
  doc: initialDoc,
  selection: { anchor: 0 },
  extensions: [built.extension],
});

view = new EditorView({
  state,
  parent: editorHost,
});

window.__STW_HARNESS__ = {
  view,
  sidePanel,
  ready: false,
  setCaret(pos: number) {
    view.dispatch({ selection: { anchor: pos } });
  },
  async forceAnalyze() {
    await handle.forceAnalyze(view);
  },
};
