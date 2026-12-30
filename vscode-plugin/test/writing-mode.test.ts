import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { LoopbackAnalysisClient, type HttpTransportRequest } from '../src/client';
import { computeDecorationPlan } from '../src/decorations';
import { DocumentWritingSession } from '../src/writing-mode';

function makeRoleResponse(nodeId: string, role = 'describe_method_or_procedure') {
  return {
    status: 200,
    json: {
      results: [
        {
          node_id: nodeId,
          signals: [
            {
              node_id: `${nodeId}::s0`,
              level: 'sentence',
              kind: 'move',
              value: { role },
              confidence: 0.88,
            },
            {
              node_id: nodeId,
              level: 'paragraph',
              kind: 'move',
              value: { role },
              confidence: 0.85,
            },
          ],
        },
      ],
    },
  };
}

describe('writing-mode zero-mid-sentence-churn (D-216)', () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('dispatches 0 mid-sentence fetches and produces 0 active-sentence decoration flips while typing', async () => {
    const requests: HttpTransportRequest[] = [];
    const client = new LoopbackAnalysisClient('http://127.0.0.1:8765', async (req) => {
      requests.push(req);
      return makeRoleResponse('p-0');
    });

    const session = new DocumentWritingSession({
      languageId: 'latex',
      client,
      timings: { punctuationSpaceMs: 350, cursorExitDwellMs: 400 },
    });

    // Initial load with one completed sentence
    const initialTex = '\\begin{document}\nWe measure latency across five runs.\n\\end{document}';
    await session.analyzeInitial(initialTex);
    expect(requests).toHaveLength(1);

    // Verify first sentence is decorated as SCORED
    const initialPlan = computeDecorationPlan(session.getSnapshot(), {
      overlaysEnabled: true,
      suppressedPairKeys: new Set(),
    });
    expect(initialPlan.roleSpansBySlug.get('method')).toHaveLength(1);

    // Type a second sentence character by character without terminal punctuation + space
    const typingSteps = [
      'We measure latency across five runs. The',
      'We measure latency across five runs. The median',
      'We measure latency across five runs. The median latency',
      'We measure latency across five runs. The median latency stayed low',
      'We measure latency across five runs. The median latency stayed low.',
    ];

    for (const body of typingSteps) {
      const tex = `\\begin{document}\n${body}\n\\end{document}`;
      const cursor = tex.indexOf(body) + body.length;
      session.onTextChange(tex, cursor, 'typing');
      vi.advanceTimersByTime(500);

      // Zero mid-sentence fetches!
      expect(requests).toHaveLength(1);

      // Active composing sentence is never decorated, while untouched first sentence stays stable!
      const plan = computeDecorationPlan(session.getSnapshot(), {
        overlaysEnabled: true,
        suppressedPairKeys: new Set(),
      });
      const methodSpans = plan.roleSpansBySlug.get('method') ?? [];
      expect(methodSpans).toHaveLength(1);
      expect(tex.slice(methodSpans[0].sourceStart, methodSpans[0].sourceEnd)).toBe(
        'We measure latency across five runs.',
      );
      // Guiding notes suppressed while cursor is inside active paragraph
      expect(plan.guidingNotes).toHaveLength(0);
    }

    // Complete the second sentence with trailing space -> dispatches exactly 1 sealed batch after 350ms
    const completedBody = 'We measure latency across five runs. The median latency stayed low. ';
    const completedTex = `\\begin{document}\n${completedBody}\n\\end{document}`;
    const completedCursor = completedTex.indexOf(completedBody) + completedBody.length;
    session.onTextChange(completedTex, completedCursor, 'typing');

    vi.advanceTimersByTime(349);
    expect(requests).toHaveLength(1);

    await vi.advanceTimersByTimeAsync(10);
    expect(requests).toHaveLength(2);

    session.dispose();
  });
});
