import { describe, expect, it, vi } from 'vitest';
import * as vscode from 'vscode';
import {
  FORBIDDEN_D197_RE,
  FORBIDDEN_I8_RE,
  hasRawFloat,
  type StwSignal,
} from '../../editor/src/ux-core.js';
import { LoopbackAnalysisClient, LoopbackGuardError } from '../src/client';
import {
  prepareSelectionProposal,
  ProposalDiffContentProvider,
  runProposeRewriteCommand,
} from '../src/proposals';
import {
  buildLlmContextExport,
  createNonce,
  renderSidebarHtml,
  SuppressionStore,
  type SidebarData,
  type WorkspaceMementoLike,
} from '../src/sidebar-view';

function createMemoryMemento(): WorkspaceMementoLike {
  const store = new Map<string, unknown>();
  return {
    get<T>(key: string, defaultValue: T): T {
      return store.has(key) ? (store.get(key) as T) : defaultValue;
    },
    update(key: string, value: unknown): void {
      store.set(key, value);
    },
  };
}

const SAMPLE_SIGNALS: StwSignal[] = [
  {
    node_id: 'p-0',
    level: 'block',
    kind: 'cross_section_consistency',
    confidence: 0.9142,
    value: {
      peer_node_id: 'p-2',
      peer_section_heading: 'Results',
      text_a: 'Latency stayed below 12 ms across all runs.',
      text_b: 'Mean latency reached 28 ms under load.',
    },
  },
  {
    node_id: 'p-1',
    level: 'block',
    kind: 'redundancy',
    confidence: 0.8721,
    value: {
      peer_node_id: 'p-3',
      similarity: 0.9123,
      text_a: 'We evaluate three baselines on the same split.',
      text_b: 'Three baselines are evaluated on the same split.',
    },
  },
  {
    node_id: 'src-1',
    level: 'document',
    kind: 'source_coverage',
    confidence: 0.8411,
    value: {
      fact_id: 'fact-7',
      fact_text: 'Dataset contains 1,200 annotated sections.',
      best_match_unit_id: 'p-0',
      best_similarity: 0.8345,
    },
  },
];

describe('sidebar-view (D-213, D-208, D-197, I8, I9, RD-03)', () => {
  it('renders D-213 zero-<del> peer comparison, D-208 2-section Legend (zero <table>), strict CSP, and zero raw floats', () => {
    const data: SidebarData = {
      signals: SAMPLE_SIGNALS,
      sourcesAttached: false,
      textById: new Map([
        ['p-0', 'Latency stayed below 12 ms across all runs.'],
        ['p-1', 'We evaluate three baselines on the same split.'],
        ['p-2', 'Mean latency reached 28 ms under load.'],
        ['p-3', 'Three baselines are evaluated on the same split.'],
      ]),
      suppressedPairKeys: new Set(),
    };

    const html = renderSidebarHtml(data, 'testnonce123');

    // Strict CSP & I9: zero external URLs/fonts/CDNs
    expect(html).toContain("default-src 'none'");
    expect(html).not.toMatch(/https?:\/\//i);

    // D-213: zero <del> tags
    expect(html).not.toMatch(/<del\b/i);

    // D-208: 2-section Legend (Rhetorical Roles + Discourse Marks), zero <table>
    expect(html).toContain('Rhetorical Roles');
    expect(html).toContain('Discourse Marks');
    expect(html).not.toMatch(/<table\b/i);

    // Sources tab strictly hidden when sourcesAttached is false
    expect(html).not.toContain('data-tab="sources"');
    expect(html).not.toContain('fact-7');

    // Strip HTML tags & script/style to inspect rendered copy for raw floats and I8/D-197 words
    const visibleText = html
      .replace(/<style[\s\S]*?<\/style>/gi, ' ')
      .replace(/<script[\s\S]*?<\/script>/gi, ' ')
      .replace(/<pre[\s\S]*?<\/pre>/gi, ' ')
      .replace(/<[^>]+>/g, ' ');

    expect(hasRawFloat(visibleText)).toBe(false);
    expect(FORBIDDEN_I8_RE.test(visibleText)).toBe(false);
    expect(FORBIDDEN_D197_RE.test(visibleText)).toBe(false);
  });

  it('shows Sources tab cleanly when sourcesAttached is true', () => {
    const data: SidebarData = {
      signals: SAMPLE_SIGNALS,
      sourcesAttached: true,
      textById: new Map(),
      suppressedPairKeys: new Set(),
    };

    const html = renderSidebarHtml(data, 'nonce-src');
    expect(html).toContain('data-tab="sources"');
    expect(html).toContain('fact-7');
    expect(html).toContain('83% overlap');
  });

  it('persists RD-03 "Mark intentional" suppressions across workspaceState reloads', async () => {
    const memento = createMemoryMemento();
    const store1 = new SuppressionStore(memento);
    await store1.markIntentional('p-0', 'p-2');

    // Reload from same workspaceState memento
    const store2 = new SuppressionStore(memento);
    expect(store2.hasPair('p-0', 'p-2')).toBe(true);
    expect(store2.hasPair('p-2', 'p-0')).toBe(true);

    const html = renderSidebarHtml(
      {
        signals: SAMPLE_SIGNALS,
        sourcesAttached: false,
        textById: new Map(),
        suppressedPairKeys: store2.getAll(),
      },
      'nonce-rd03',
    );
    expect(html).not.toContain('Consistency vs Results');
    expect(html).toContain('Repeated passage');
  });

  it('builds clean stw.signal/v2 LLM context Export JSON with zero I8 aggregate scores', () => {
    const envelope = buildLlmContextExport({
      signals: SAMPLE_SIGNALS,
      sourcesAttached: true,
      textById: new Map(),
      suppressedPairKeys: new Set(),
      documentLabel: 'paper.tex',
    });

    expect(envelope.schema).toBe('stw.signal/v2');
    expect(envelope.document).toBe('paper.tex');
    expect(envelope.issues.length).toBeGreaterThan(0);
    expect(envelope.sources).toHaveLength(1);

    const serialized = JSON.stringify(envelope);
    expect(FORBIDDEN_I8_RE.test(serialized)).toBe(false);
    expect(hasRawFloat(serialized)).toBe(false);
  });

  it('generates distinct 32-char lowercase hex CSP nonces via node:crypto', () => {
    const nonces = Array.from({ length: 16 }, () => createNonce());
    for (const nonce of nonces) {
      expect(nonce).toMatch(/^[0-9a-f]{32}$/);
    }
    expect(new Set(nonces).size).toBe(nonces.length);
  });
});

describe('selection-only Mod+Shift+P proposals (I3/I5/I6/I9)', () => {
  it('is a no-op when disabled or when selection is empty', async () => {
    let calls = 0;
    const client = new LoopbackAnalysisClient('http://127.0.0.1:8765', async () => {
      calls += 1;
      return { status: 200, json: { candidates: [{ id: 'c1', text: 'Proposed text.' }] } };
    });

    const disabledRes = await prepareSelectionProposal({
      proposalsEnabled: false,
      selection: {
        selectedText: 'Some text.',
        contextText: 'Some text.',
        nodeId: 'p-0',
        languageId: 'latex',
      },
      client,
    });
    expect(disabledRes.status).toBe('disabled');
    expect(calls).toBe(0);

    const emptyRes = await prepareSelectionProposal({
      proposalsEnabled: true,
      selection: {
        selectedText: '   ',
        contextText: 'Some text.',
        nodeId: 'p-0',
        languageId: 'latex',
      },
      client,
    });
    expect(emptyRes.status).toBe('no_selection');
    expect(calls).toBe(0);
  });

  it('returns a non-mutating preview over loopback when enabled with a non-empty selection', async () => {
    const urls: string[] = [];
    const client = new LoopbackAnalysisClient('http://127.0.0.1:8765', async (req) => {
      urls.push(req.url);
      return {
        status: 200,
        json: {
          candidates: [{ id: 'c1', text: 'We evaluate three baselines on the held-out split.' }],
        },
      };
    });

    const res = await prepareSelectionProposal({
      proposalsEnabled: true,
      selection: {
        selectedText: 'We test 3 baselines.',
        contextText: 'We test 3 baselines.',
        nodeId: 'p-0',
        languageId: 'latex',
      },
      client,
    });

    expect(urls).toEqual(['http://127.0.0.1:8765/v1/proposals']);
    expect(res.status).toBe('preview_ready');
    if (res.status === 'preview_ready') {
      expect(res.applied).toBe(false);
      expect(res.originalText).toBe('We test 3 baselines.');
      expect(res.candidate.text).toBe('We evaluate three baselines on the held-out split.');
    }
  });

  it('supports optional loopback proposalsPath while rejecting unsafe path overrides (I9)', async () => {
    const urls: string[] = [];
    const client = new LoopbackAnalysisClient(
      'http://127.0.0.1:8765',
      async (req) => {
        urls.push(req.url);
        return {
          status: 200,
          json: { candidates: [{ id: 'c1', text: 'Rewritten text.' }] },
        };
      },
      { proposalsPath: '/api/proposals' },
    );

    await client.requestProposals({
      node_id: 'p-0',
      selected_text: 'Draft text.',
      context_text: 'Draft text.',
      language_id: 'latex',
    });
    expect(urls).toEqual(['http://127.0.0.1:8765/api/proposals']);

    expect(
      () => new LoopbackAnalysisClient('http://127.0.0.1:8765', undefined, { proposalsPath: '//evil.example/p' }),
    ).toThrow(LoopbackGuardError);
    expect(
      () => new LoopbackAnalysisClient('http://127.0.0.1:8765', undefined, { proposalsPath: '@evil.example/p' }),
    ).toThrow(LoopbackGuardError);
  });

  it('preserves the originally captured targetSelection even if editor.selection mutates during vscode.diff', async () => {
    const docText = '\\begin{document}\nWe test 3 baselines. Other sentence.\n\\end{document}';
    const origStart = new vscode.Position(1, 0);
    const origEnd = new vscode.Position(1, 20);
    const originalSelection = new vscode.Selection(origStart, origEnd);
    const mutatedSelection = new vscode.Selection(new vscode.Position(1, 21), new vscode.Position(1, 36));

    const replaced: Array<{ range: unknown; text: string }> = [];
    const mockEditor = {
      selection: originalSelection,
      document: {
        languageId: 'latex',
        getText: (range?: vscode.Range) => {
          if (!range) return docText;
          if (range === originalSelection) return 'We test 3 baselines.';
          return 'Other sentence.';
        },
        offsetAt: () => docText.indexOf('We test 3 baselines.'),
      },
      edit: async (cb: (builder: { replace: (range: unknown, text: string) => void }) => void) => {
        cb({
          replace: (range, text) => {
            replaced.push({ range, text });
          },
        });
        return true;
      },
    };

    const client = new LoopbackAnalysisClient('http://127.0.0.1:8765', async () => ({
      status: 200,
      json: {
        candidates: [{ id: 'c1', text: 'We evaluate three baselines.' }],
      },
    }));
    const diffProvider = new ProposalDiffContentProvider();

    const diffSpy = vi.spyOn(vscode.commands, 'executeCommand').mockImplementation(async (cmd) => {
      if (cmd === 'vscode.diff') {
        // Simulate focus/selection change while the diff preview is open
        mockEditor.selection = mutatedSelection;
      }
      return undefined;
    });
    const msgSpy = vi
      .spyOn(vscode.window, 'showInformationMessage')
      .mockResolvedValue('Apply Proposal' as never);

    try {
      const outcome = await runProposeRewriteCommand({
        editor: mockEditor as unknown as vscode.TextEditor,
        proposalsEnabled: true,
        client,
        diffProvider,
      });

      expect(outcome.status).toBe('applied');
      expect(mockEditor.selection).toBe(mutatedSelection);
      expect(replaced).toHaveLength(1);
      expect(replaced[0].range).toBe(originalSelection);
      expect(replaced[0].text).toBe('We evaluate three baselines.');
    } finally {
      diffSpy.mockRestore();
      msgSpy.mockRestore();
      diffProvider.dispose();
    }
  });
});
