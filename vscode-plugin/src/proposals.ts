// D-219 / I3 / I5 / I6 / I9: Opt-in selection-only rewrite proposal flow (Mod+Shift+P).
// - Strictly no-op when there is no non-empty editor selection.
// - Talks strictly to loopback endpoint via LoopbackAnalysisClient (assertLoopbackUrl).
// - Shows a non-mutating VS Code diff preview first (never silently edits the buffer).
// - Applies the candidate ONLY on explicit user acceptance.

import * as vscode from 'vscode';
import { LoopbackAnalysisClient, type ProposalCandidate } from './client';
import { mapDocumentText, mapSourceOffsetToCaret, type SupportedLanguageId } from './latex-mapper';

export const PROPOSAL_PREVIEW_SCHEME = 'stw-proposal-preview';

export interface SelectionProposalInput {
  selectedText: string;
  contextText: string;
  nodeId: string;
  languageId: SupportedLanguageId;
}

export type ProposalFlowOutcome =
  | { status: 'disabled' }
  | { status: 'no_selection' }
  | { status: 'no_candidates' }
  | { status: 'preview_ready'; originalText: string; candidate: ProposalCandidate; applied: false }
  | { status: 'applied'; originalText: string; candidate: ProposalCandidate; applied: true }
  | { status: 'dismissed'; originalText: string; candidate: ProposalCandidate; applied: false };

/**
 * Pure non-mutating proposal request guard.
 * Guarantees:
 * - Returns `{ status: 'disabled' }` when `proposalsEnabled` is false (opt-in I6).
 * - Returns `{ status: 'no_selection' }` without touching the client when selection is empty.
 * - Calls `client.requestProposals` (loopback-guarded by `assertLoopbackUrl`).
 * - Never mutates any document buffer (`applied: false`).
 */
export async function prepareSelectionProposal(params: {
  proposalsEnabled: boolean;
  selection: SelectionProposalInput | null;
  client: LoopbackAnalysisClient;
  signal?: AbortSignal;
}): Promise<ProposalFlowOutcome> {
  if (!params.proposalsEnabled) {
    return { status: 'disabled' };
  }
  if (!params.selection || !params.selection.selectedText.trim()) {
    return { status: 'no_selection' };
  }

  const res = await params.client.requestProposals(
    {
      node_id: params.selection.nodeId,
      selected_text: params.selection.selectedText,
      context_text: params.selection.contextText,
      language_id: params.selection.languageId,
    },
    params.signal,
  );

  if (res.candidates.length === 0) {
    return { status: 'no_candidates' };
  }

  return {
    status: 'preview_ready',
    originalText: params.selection.selectedText,
    candidate: res.candidates[0],
    applied: false,
  };
}

/**
 * Read-only virtual document provider for non-mutating side-by-side diff previews (`I3`/`I5`).
 */
export class ProposalDiffContentProvider implements vscode.TextDocumentContentProvider {
  private readonly contents = new Map<string, string>();
  private readonly emitter = new vscode.EventEmitter<vscode.Uri>();
  readonly onDidChange = this.emitter.event;

  setContent(uri: vscode.Uri, text: string): void {
    this.contents.set(uri.toString(), text);
    this.emitter.fire(uri);
  }

  provideTextDocumentContent(uri: vscode.Uri): string {
    return this.contents.get(uri.toString()) ?? '';
  }

  dispose(): void {
    this.contents.clear();
    this.emitter.dispose();
  }
}

/**
 * Execute the opt-in `Mod+Shift+P` selection-only diff proposal command on the active editor.
 */
export async function runProposeRewriteCommand(params: {
  editor: vscode.TextEditor | undefined;
  proposalsEnabled: boolean;
  client: LoopbackAnalysisClient;
  diffProvider: ProposalDiffContentProvider;
}): Promise<ProposalFlowOutcome> {
  const { editor, proposalsEnabled, client, diffProvider } = params;

  if (!proposalsEnabled) {
    void vscode.window.showInformationMessage(
      'Rewrite proposals are opt-in and currently off. Enable "semanticTextWorkbench.proposalsEnabled" in Settings to use Mod+Shift+P.',
    );
    return { status: 'disabled' };
  }

  if (!editor || editor.selection.isEmpty) {
    void vscode.window.showInformationMessage(
      'Select a passage in a .tex or .md file before requesting a rewrite proposal.',
    );
    return { status: 'no_selection' };
  }

  const lang = editor.document.languageId;
  if (lang !== 'latex' && lang !== 'markdown') {
    return { status: 'no_selection' };
  }

  const targetSelection = editor.selection;
  const selectedText = editor.document.getText(targetSelection);
  if (!selectedText.trim()) {
    return { status: 'no_selection' };
  }

  const fullText = editor.document.getText();
  const mapped = mapDocumentText(fullText, lang);
  const startOffset = editor.document.offsetAt(targetSelection.start);
  const caret = mapSourceOffsetToCaret(mapped.paragraphs, startOffset);
  const nodeId = caret?.nodeId ?? 'p-0';
  const contextText = mapped.textById.get(nodeId) ?? selectedText;

  const outcome = await prepareSelectionProposal({
    proposalsEnabled,
    selection: {
      selectedText,
      contextText,
      nodeId,
      languageId: lang,
    },
    client,
  });

  if (outcome.status !== 'preview_ready') {
    if (outcome.status === 'no_candidates') {
      void vscode.window.showInformationMessage('No rewrite candidates returned by the local server.');
    }
    return outcome;
  }

  // Show non-mutating side-by-side diff preview (I3/I5)
  const stamp = Date.now();
  const origUri = vscode.Uri.parse(`${PROPOSAL_PREVIEW_SCHEME}:/original-${stamp}.txt`);
  const propUri = vscode.Uri.parse(`${PROPOSAL_PREVIEW_SCHEME}:/proposed-${stamp}.txt`);
  diffProvider.setContent(origUri, outcome.originalText);
  diffProvider.setContent(propUri, outcome.candidate.text);

  await vscode.commands.executeCommand(
    'vscode.diff',
    origUri,
    propUri,
    'Semantic Text Workbench: Proposed Rewrite (Preview)',
  );

  // Explicit user acceptance required before mutating the buffer
  const choice = await vscode.window.showInformationMessage(
    'Apply proposed rewrite to the selected passage?',
    { modal: false },
    'Apply Proposal',
    'Dismiss',
  );

  if (choice === 'Apply Proposal') {
    const ok = await editor.edit((editBuilder) => {
      editBuilder.replace(targetSelection, outcome.candidate.text);
    });
    if (ok) {
      return {
        status: 'applied',
        originalText: outcome.originalText,
        candidate: outcome.candidate,
        applied: true,
      };
    }
  }

  return {
    status: 'dismissed',
    originalText: outcome.originalText,
    candidate: outcome.candidate,
    applied: false,
  };
}
