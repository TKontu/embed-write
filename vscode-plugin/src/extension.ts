// D-219 / D-217 / D-216 / I9: VS Code Extension entrypoint for Semantic Text Workbench.
// Thin adapter over editor/src/ux-core.js and editor/src/writing-mode.js supporting .tex (LaTeX Workshop) and .md.

import * as vscode from 'vscode';
import {
  assertLoopbackUrl,
  DEFAULT_BACKEND_URL,
  LoopbackAnalysisClient,
} from './client';
import {
  computeDecorationPlan,
  WorkbenchDecorationManager,
} from './decorations';
import type { SupportedLanguageId } from './latex-mapper';
import {
  PROPOSAL_PREVIEW_SCHEME,
  ProposalDiffContentProvider,
  runProposeRewriteCommand,
} from './proposals';
import {
  SIDEBAR_VIEW_ID,
  SuppressionStore,
  WorkbenchSidebarProvider,
} from './sidebar-view';
import { DocumentWritingSession } from './writing-mode';

function isSupportedLanguage(langId: string): langId is SupportedLanguageId {
  return langId === 'latex' || langId === 'markdown';
}

function readConfig(): {
  backendUrl: string;
  overlaysEnabled: boolean;
  proposalsEnabled: boolean;
  invalidUrlWarning: string | null;
} {
  const cfg = vscode.workspace.getConfiguration('semanticTextWorkbench');
  const rawUrl = cfg.get<string>('backendUrl', DEFAULT_BACKEND_URL);
  const overlaysEnabled = cfg.get<boolean>('overlaysEnabled', true);
  const proposalsEnabled = cfg.get<boolean>('proposalsEnabled', false);

  try {
    return {
      backendUrl: assertLoopbackUrl(rawUrl),
      overlaysEnabled,
      proposalsEnabled,
      invalidUrlWarning: null,
    };
  } catch (err) {
    return {
      backendUrl: DEFAULT_BACKEND_URL,
      overlaysEnabled,
      proposalsEnabled,
      invalidUrlWarning: err instanceof Error ? err.message : String(err),
    };
  }
}

export function activate(context: vscode.ExtensionContext): void {
  const initialCfg = readConfig();
  if (initialCfg.invalidUrlWarning) {
    void vscode.window.showWarningMessage(
      `Semantic Text Workbench: ${initialCfg.invalidUrlWarning} Falling back to ${DEFAULT_BACKEND_URL}.`,
    );
  }

  let overlaysEnabled = initialCfg.overlaysEnabled;
  let proposalsEnabled = initialCfg.proposalsEnabled;

  const client = new LoopbackAnalysisClient(initialCfg.backendUrl);
  const decorations = new WorkbenchDecorationManager();
  const suppressions = new SuppressionStore(context.workspaceState);
  const diffProvider = new ProposalDiffContentProvider();
  const sessions = new Map<string, DocumentWritingSession>();

  const applyForEditor = (editor: vscode.TextEditor | undefined): void => {
    if (!editor || !isSupportedLanguage(editor.document.languageId)) return;
    const session = sessions.get(editor.document.uri.toString());
    if (!session) return;
    const snapshot = session.getSnapshot();
    const plan = computeDecorationPlan(snapshot, {
      overlaysEnabled,
      suppressedPairKeys: suppressions.getAll(),
    });
    decorations.apply(editor, plan);
    sidebarProvider.update({
      signals: snapshot.signals,
      sourcesAttached: snapshot.sourcesAttached,
      textById: snapshot.mapped.textById,
      sectionTitleById: snapshot.mapped.sectionTitleById,
      suppressedPairKeys: suppressions.getAll(),
      statusMessage: snapshot.statusMessage,
      documentLabel: editor.document.fileName || editor.document.uri.toString(),
    });
  };

  const sidebarProvider = new WorkbenchSidebarProvider({
    onMarkIntentional: async (first, second) => {
      await suppressions.markIntentional(first, second);
      applyForEditor(vscode.window.activeTextEditor);
    },
    onCopyExport: async (jsonText) => {
      await vscode.env.clipboard.writeText(jsonText);
      void vscode.window.showInformationMessage('Copied stw.signal/v2 LLM context JSON to clipboard.');
    },
    onSaveExport: async (jsonText) => {
      const target = await vscode.window.showSaveDialog({
        filters: { JSON: ['json'] },
        saveLabel: 'Save LLM Context JSON',
      });
      if (!target) return;
      await vscode.workspace.fs.writeFile(target, Buffer.from(jsonText, 'utf8'));
      void vscode.window.showInformationMessage(`Saved LLM context JSON to ${target.fsPath}.`);
    },
  });

  const getOrCreateSession = (doc: vscode.TextDocument): DocumentWritingSession | null => {
    if (!isSupportedLanguage(doc.languageId)) return null;
    const key = doc.uri.toString();
    const existing = sessions.get(key);
    if (existing) return existing;

    const session = new DocumentWritingSession({
      languageId: doc.languageId,
      client,
      onSnapshot: () => {
        const active = vscode.window.activeTextEditor;
        if (active && active.document.uri.toString() === key) {
          applyForEditor(active);
        }
      },
    });
    sessions.set(key, session);
    return session;
  };

  context.subscriptions.push(
    decorations,
    diffProvider,
    vscode.workspace.registerTextDocumentContentProvider(PROPOSAL_PREVIEW_SCHEME, diffProvider),
    vscode.window.registerWebviewViewProvider(SIDEBAR_VIEW_ID, sidebarProvider),
    {
      dispose: () => {
        for (const s of sessions.values()) s.dispose();
        sessions.clear();
      },
    },
  );

  // Document change listener (completed-sentence-only writing mode)
  context.subscriptions.push(
    vscode.workspace.onDidChangeTextDocument((event) => {
      if (!isSupportedLanguage(event.document.languageId)) return;
      const session = getOrCreateSession(event.document);
      if (!session) return;

      const active = vscode.window.activeTextEditor;
      const cursorOffset = active && active.document.uri.toString() === event.document.uri.toString()
        ? event.document.offsetAt(active.selection.active)
        : null;

      let kind: 'typing' | 'paste' | 'undo' = 'typing';
      if (
        event.reason === vscode.TextDocumentChangeReason.Undo
        || event.reason === vscode.TextDocumentChangeReason.Redo
      ) {
        kind = 'undo';
      } else if (event.contentChanges.some((c) => c.text.length > 20 || c.text.includes('\n\n'))) {
        kind = 'paste';
      }

      session.onTextChange(event.document.getText(), cursorOffset, kind);
    }),
  );

  // Cursor / selection movement listener
  context.subscriptions.push(
    vscode.window.onDidChangeTextEditorSelection((event) => {
      const doc = event.textEditor.document;
      if (!isSupportedLanguage(doc.languageId)) return;
      const session = getOrCreateSession(doc);
      if (!session) return;
      const offset = doc.offsetAt(event.selections[0]?.active ?? event.textEditor.selection.active);
      session.onSelectionChange(offset);
    }),
  );

  // Immediate sealed dispatch on Save
  context.subscriptions.push(
    vscode.workspace.onDidSaveTextDocument((doc) => {
      if (!isSupportedLanguage(doc.languageId)) return;
      const session = getOrCreateSession(doc);
      if (!session) return;
      void session.onSave(doc.getText());
    }),
  );

  // Active editor change: trigger initial analysis if unseen, otherwise refresh overlays
  context.subscriptions.push(
    vscode.window.onDidChangeActiveTextEditor((editor) => {
      if (!editor || !isSupportedLanguage(editor.document.languageId)) return;
      const key = editor.document.uri.toString();
      const existed = sessions.has(key);
      const session = getOrCreateSession(editor.document);
      if (!session) return;
      if (!existed) {
        void session.analyzeInitial(editor.document.getText());
      } else {
        applyForEditor(editor);
      }
    }),
  );

  // Clean up closed documents
  context.subscriptions.push(
    vscode.workspace.onDidCloseTextDocument((doc) => {
      const key = doc.uri.toString();
      const session = sessions.get(key);
      if (session) {
        session.dispose();
        sessions.delete(key);
      }
    }),
  );

  // Configuration changes (strict I9 guard)
  context.subscriptions.push(
    vscode.workspace.onDidChangeConfiguration((event) => {
      if (!event.affectsConfiguration('semanticTextWorkbench')) return;
      const next = readConfig();
      if (next.invalidUrlWarning) {
        void vscode.window.showWarningMessage(`Semantic Text Workbench: ${next.invalidUrlWarning}`);
      } else {
        client.setBackendUrl(next.backendUrl);
      }
      overlaysEnabled = next.overlaysEnabled;
      proposalsEnabled = next.proposalsEnabled;
      applyForEditor(vscode.window.activeTextEditor);
    }),
  );

  // Commands
  context.subscriptions.push(
    vscode.commands.registerCommand('semanticTextWorkbench.toggleOverlays', async () => {
      overlaysEnabled = !overlaysEnabled;
      const cfg = vscode.workspace.getConfiguration('semanticTextWorkbench');
      await cfg.update('overlaysEnabled', overlaysEnabled, vscode.ConfigurationTarget.Global);
      const active = vscode.window.activeTextEditor;
      if (active) {
        if (overlaysEnabled) {
          applyForEditor(active);
        } else {
          decorations.clear(active);
        }
      }
      void vscode.window.showInformationMessage(
        overlaysEnabled
          ? 'Semantic Text Workbench overlays enabled.'
          : 'Semantic Text Workbench overlays paused (clean mode).',
      );
    }),
    vscode.commands.registerCommand('semanticTextWorkbench.analyzeNow', async () => {
      const active = vscode.window.activeTextEditor;
      if (!active || !isSupportedLanguage(active.document.languageId)) {
        void vscode.window.showInformationMessage(
          'Open a LaTeX (.tex) or Markdown (.md) document to run Semantic Text Workbench analysis.',
        );
        return;
      }
      const session = getOrCreateSession(active.document);
      if (!session) return;
      await session.onSave(active.document.getText());
      applyForEditor(active);
    }),
    vscode.commands.registerCommand('semanticTextWorkbench.openSidebar', async () => {
      await vscode.commands.executeCommand('workbench.view.extension.semanticTextWorkbench');
    }),
    vscode.commands.registerCommand('semanticTextWorkbench.exportContext', async () => {
      const jsonText = sidebarProvider.getExportJson();
      await vscode.env.clipboard.writeText(jsonText);
      void vscode.window.showInformationMessage('Copied stw.signal/v2 LLM context JSON to clipboard.');
    }),
    vscode.commands.registerCommand('semanticTextWorkbench.proposeRewrite', async () => {
      await runProposeRewriteCommand({
        editor: vscode.window.activeTextEditor,
        proposalsEnabled,
        client,
        diffProvider,
      });
    }),
  );

  // Kick off initial analysis if a supported editor is already open on activation
  const active = vscode.window.activeTextEditor;
  if (active && isSupportedLanguage(active.document.languageId)) {
    const session = getOrCreateSession(active.document);
    if (session) {
      void session.analyzeInitial(active.document.getText());
    }
  }
}

export function deactivate(): void {
  // All resources are registered in context.subscriptions and disposed automatically.
}
