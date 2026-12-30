// D-216 / D-217 / D-218: Calm VS Code TextEditorDecorationType manager.
// Translucent Paul Tol tints from ROLE_SPECS (ux-core.js) on completed SCORED sentences only
// (0 px reflow, zero dashed borders/outlines), plus <= 1 quiet paragraph guiding note marker
// per completed paragraph (suppressed while cursor is inside the active paragraph).

import * as vscode from 'vscode';
import {
  ROLE_SPECS,
  extractParagraphRole,
  getRoleSpec,
  selectParagraphGuidingNote,
  formatConfidenceTier,
  type ParagraphGuidingNote,
  type RoleSpec,
  type StwSignal,
} from '../../editor/src/ux-core.js';
import { SENTENCE_STATES } from '../../editor/src/writing-mode.js';
import { mapCleanRangeToSource, type MappedParagraph } from './latex-mapper';
import type { DocumentSessionSnapshot } from './writing-mode';

export interface RoleDecorationSpan {
  roleSlug: string;
  roleLabel: string;
  sourceStart: number;
  sourceEnd: number;
  hoverText: string;
}

export interface GuidingNoteMarker {
  nodeId: string;
  sourceStart: number;
  sourceEnd: number;
  pillLabel: string;
  hoverText: string;
  note: ParagraphGuidingNote;
}

export interface DecorationPlan {
  roleSpansBySlug: Map<string, RoleDecorationSpan[]>;
  guidingNotes: GuidingNoteMarker[];
}

export interface ComputeDecorationPlanOptions {
  overlaysEnabled: boolean;
  suppressedPairKeys: ReadonlySet<string>;
}

/**
 * Convert a `#RRGGBB` Paul Tol hex color from `ROLE_SPECS` to a calm translucent `rgba(...)`.
 */
export function hexToTranslucentRgba(hex: string, alpha = 0.14): string {
  const clean = hex.replace(/^#/, '');
  if (!/^[0-9a-fA-F]{6}$/.test(clean)) {
    return `rgba(119, 119, 119, ${alpha})`;
  }
  const r = Number.parseInt(clean.slice(0, 2), 16);
  const g = Number.parseInt(clean.slice(2, 4), 16);
  const b = Number.parseInt(clean.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

/**
 * Resolve the rhetorical role for a specific sentence (`nodeId::sN`) or fall back to its paragraph role.
 */
function resolveSentenceRole(
  paragraph: MappedParagraph,
  sentenceIndex: number,
  signals: readonly StwSignal[],
): { role: RoleSpec; tier: string } | null {
  const sentNodeId = `${paragraph.nodeId}::s${sentenceIndex}`;
  for (const sig of signals) {
    if (!sig || sig.kind !== 'move' || sig.node_id !== sentNodeId) continue;
    const val = sig.value && typeof sig.value === 'object' && !Array.isArray(sig.value)
      ? (sig.value as Record<string, unknown>)
      : null;
    const rawRole = val ? (val.role ?? val.move ?? val.label) : sig.value;
    const role = getRoleSpec(rawRole);
    if (role) {
      return { role, tier: formatConfidenceTier(sig.confidence) };
    }
  }
  const paraRole = extractParagraphRole(paragraph.nodeId, signals);
  if (!paraRole) return null;
  const paraSig = signals.find((s) => s && s.kind === 'move' && s.node_id === paragraph.nodeId);
  return { role: paraRole, tier: formatConfidenceTier(paraSig?.confidence) };
}

/**
 * Pure, VS Code-independent decoration planner.
 * Guarantees:
 * - Zero decorations when `overlaysEnabled` is false.
 * - Zero decorations on `COMPOSING` or `EDITING_MUTED` sentences (0 mid-sentence flicker).
 * - At most 1 guiding-note marker per completed paragraph, suppressed when cursor is inside it.
 */
export function computeDecorationPlan(
  snapshot: DocumentSessionSnapshot,
  opts: ComputeDecorationPlanOptions,
): DecorationPlan {
  const roleSpansBySlug = new Map<string, RoleDecorationSpan[]>();
  for (const spec of ROLE_SPECS) {
    roleSpansBySlug.set(spec.cssSlug, []);
  }
  const guidingNotes: GuidingNoteMarker[] = [];

  if (!opts.overlaysEnabled || snapshot.signals.length === 0) {
    return { roleSpansBySlug, guidingNotes };
  }

  const { mapped, signals, sourcesAttached, activeParagraphId, sentenceStatesByNode } = snapshot;

  for (const paragraph of mapped.paragraphs) {
    const states = sentenceStatesByNode.get(paragraph.nodeId) ?? [];

    // 1. Completed SCORED sentence tints only
    for (const st of states) {
      if (!st.completed || st.state !== SENTENCE_STATES.SCORED) continue;
      const resolved = resolveSentenceRole(paragraph, st.index, signals);
      if (!resolved) continue;
      const range = mapCleanRangeToSource(paragraph, st.start, st.end);
      if (range.sourceEnd <= range.sourceStart) continue;
      const bucket = roleSpansBySlug.get(resolved.role.cssSlug);
      if (!bucket) continue;
      bucket.push({
        roleSlug: resolved.role.cssSlug,
        roleLabel: resolved.role.short,
        sourceStart: range.sourceStart,
        sourceEnd: range.sourceEnd,
        hoverText: `${resolved.role.label} (${resolved.tier} confidence) — ${resolved.role.description}`,
      });
    }

    // 2. Quiet paragraph guiding note (<= 1 per completed paragraph, suppressed while cursor is inside)
    if (activeParagraphId && paragraph.nodeId === activeParagraphId) {
      continue;
    }
    const hasCompletedSentence = states.some((st) => st.completed && st.state === SENTENCE_STATES.SCORED);
    if (!hasCompletedSentence) {
      continue;
    }

    const note = selectParagraphGuidingNote(paragraph.nodeId, signals, {
      sourcesAttached,
      suppressedPairKeys: opts.suppressedPairKeys,
      textById: mapped.textById,
      sectionTitleById: mapped.sectionTitleById,
    });
    if (!note) continue;

    guidingNotes.push({
      nodeId: paragraph.nodeId,
      sourceStart: paragraph.sourceEnd,
      sourceEnd: paragraph.sourceEnd,
      pillLabel: `• ${note.pillLabel}`,
      hoverText: `${note.title} (${note.tier})\n\n${note.summary}\n\n${note.peerLabel}: ${note.peerText}`,
      note,
    });
  }

  return { roleSpansBySlug, guidingNotes };
}

/**
 * Manages VS Code `TextEditorDecorationType` instances with zero-reflow translucent tints
 * and clean `.dispose()` teardown.
 */
export class WorkbenchDecorationManager implements vscode.Disposable {
  private readonly roleTypes = new Map<string, vscode.TextEditorDecorationType>();
  private readonly noteMarkerType: vscode.TextEditorDecorationType;

  constructor() {
    for (const spec of ROLE_SPECS) {
      const decType = vscode.window.createTextEditorDecorationType({
        backgroundColor: hexToTranslucentRgba(spec.color, 0.14),
        borderRadius: '2px',
        // Explicitly no border or outline (0 px reflow, D-218 zero dashed boxes)
      });
      this.roleTypes.set(spec.cssSlug, decType);
    }

    this.noteMarkerType = vscode.window.createTextEditorDecorationType({
      isWholeLine: false,
      rangeBehavior: vscode.DecorationRangeBehavior.ClosedClosed,
    });
  }

  apply(editor: vscode.TextEditor, plan: DecorationPlan): void {
    const doc = editor.document;

    for (const [slug, decType] of this.roleTypes.entries()) {
      const spans = plan.roleSpansBySlug.get(slug) ?? [];
      const options: vscode.DecorationOptions[] = spans.map((sp) => ({
        range: new vscode.Range(doc.positionAt(sp.sourceStart), doc.positionAt(sp.sourceEnd)),
        hoverMessage: new vscode.MarkdownString(sp.hoverText),
      }));
      editor.setDecorations(decType, options);
    }

    const noteOptions: vscode.DecorationOptions[] = plan.guidingNotes.map((marker) => {
      const pos = doc.positionAt(marker.sourceEnd);
      return {
        range: new vscode.Range(pos, pos),
        hoverMessage: new vscode.MarkdownString(marker.hoverText),
        renderOptions: {
          after: {
            contentText: `  ${marker.pillLabel}`,
            color: new vscode.ThemeColor('descriptionForeground'),
            margin: '0 0 0 8px',
          },
        },
      };
    });
    editor.setDecorations(this.noteMarkerType, noteOptions);
  }

  clear(editor: vscode.TextEditor): void {
    for (const decType of this.roleTypes.values()) {
      editor.setDecorations(decType, []);
    }
    editor.setDecorations(this.noteMarkerType, []);
  }

  dispose(): void {
    for (const decType of this.roleTypes.values()) {
      decType.dispose();
    }
    this.roleTypes.clear();
    this.noteMarkerType.dispose();
  }
}
