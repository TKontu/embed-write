import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import {
  assertLoopbackUrl,
  LoopbackAnalysisClient,
  LoopbackGuardError,
} from '../src/client';
import {
  extractAllIssues,
  extractSourceItems,
  formatConfidenceTier,
  formatPercent,
  makePairKey,
  selectParagraphGuidingNote,
  type StwSignal,
} from '../src/signals';

const RAW_FLOAT_RE = /\b0\.\d{3,}/;
const FORBIDDEN_COPY_RE =
  /\b(?:Unlabeled passage|synthetic samples|fillers?|fluff|cuttable|must[- ]fix|should[- ](?:cut|trim|delete|remove|rewrite))\b/i;

describe('I9 Loopback Guard (assertLoopbackUrl & LoopbackAnalysisClient)', () => {
  it('permits strictly http://127.0.0.1:<port>, http://localhost:<port>, and http://[::1]:<port>', () => {
    expect(assertLoopbackUrl('http://127.0.0.1:8765')).toBe('http://127.0.0.1:8765');
    expect(assertLoopbackUrl('http://localhost:8765/')).toBe('http://localhost:8765');
    expect(assertLoopbackUrl('http://[::1]:8765')).toBe('http://[::1]:8765');
  });

  it('refuses external URLs, LAN IPs, non-http protocols, credentials, and missing ports', () => {
    const forbidden = [
      'https://api.openai.com/v1/chat',
      'http://192.168.1.5:8765',
      'http://10.0.0.12:8765',
      'http://example.com:8765',
      'https://127.0.0.1:8765',
      'http://127.0.0.1',
      'http://user:pass@127.0.0.1:8765',
      '',
      'not-a-url',
    ];
    for (const url of forbidden) {
      expect(() => assertLoopbackUrl(url), `expected rejection for ${url}`).toThrow(
        LoopbackGuardError,
      );
    }
  });

  it('posts to /v1/batch with req_seq and discards stale responses', async () => {
    let resolveFirst!: (v: { status: number; json: unknown }) => void;
    const calls: Array<{ url: string; body: string }> = [];

    const client = new LoopbackAnalysisClient('http://127.0.0.1:8765', async (req) => {
      calls.push({ url: req.url, body: req.body ?? '' });
      if (calls.length === 1) {
        return new Promise((r) => {
          resolveFirst = r;
        });
      }
      return { status: 200, json: { results: [{ node_id: 'p1', signals: [] }] } };
    });

    const firstPromise = client.postBatch(
      [{ node_id: 'p1', text: 'One.', level: 'paragraph', section_id: 'doc', section_heading: '' }],
      { reqSeq: 1 },
    );
    const secondResult = await client.postBatch(
      [{ node_id: 'p1', text: 'Two.', level: 'paragraph', section_id: 'doc', section_heading: '' }],
      { reqSeq: 2 },
    );
    resolveFirst({ status: 200, json: { results: [{ node_id: 'stale', signals: [] }] } });
    const firstResult = await firstPromise;

    expect(calls[0].url).toBe('http://127.0.0.1:8765/v1/batch');
    expect(firstResult).toBeNull();
    expect(secondResult?.results).toHaveLength(1);
  });
});

describe('D-216 Paragraph Guiding Notes, Priority Order, D-197/I8 & D-213', () => {
  const sampleSignals: StwSignal[] = [
    {
      node_id: 'p1',
      level: 'paragraph',
      kind: 'redundancy',
      value: {
        peer_node_id: 'p2',
        similarity: 0.912,
        text_a: 'Measurements stayed stable.',
        text_b: 'Measurements stayed stable across runs.',
      },
      confidence: 0.912,
    },
    {
      node_id: 'p1',
      level: 'paragraph',
      kind: 'section_pacing',
      value: { observed: 145, low_bound: 40, high_bound: 110 },
      confidence: 0.841,
    },
    {
      node_id: 'p1',
      level: 'paragraph',
      kind: 'source_coverage',
      value: { fact_id: 'src-1', fact_text: 'Source claims 20 trials.', best_similarity: 0.783 },
      confidence: 0.783,
    },
    {
      node_id: 'p1',
      level: 'paragraph',
      kind: 'cross_section_consistency',
      value: {
        peer_node_id: 'p4',
        text_a: 'Twenty trials were logged.',
        text_b: 'Twelve trials were logged in the conclusion.',
      },
      confidence: 0.892,
    },
  ];

  it('follows strict D-216 priority order and suppresses source_coverage when sourcesAttached is false', () => {
    // 1. cross_section_consistency wins first with concrete pillLabel (D-218)
    const n1 = selectParagraphGuidingNote('p1', sampleSignals, {
      sourcesAttached: true,
      sectionTitleById: new Map([['p4', 'Conclusion']]),
    });
    expect(n1?.kind).toBe('cross_section_consistency');
    expect(n1?.pillLabel).toContain('Conflict vs Conclusion');
    expect(n1?.pillLabel).not.toContain('Cross-section note');

    // 2. Without cross_section_consistency: source_coverage wins ONLY when sourcesAttached=true
    const withoutConsistency = sampleSignals.filter((s) => s.kind !== 'cross_section_consistency');
    const n2SourcesOn = selectParagraphGuidingNote('p1', withoutConsistency, { sourcesAttached: true });
    expect(n2SourcesOn?.kind).toBe('source_coverage');
    expect(n2SourcesOn?.pillLabel).toContain('Unaddressed source');
    expect(n2SourcesOn?.pillLabel).not.toContain('Source note');

    const n2SourcesOff = selectParagraphGuidingNote('p1', withoutConsistency, { sourcesAttached: false });
    expect(n2SourcesOff?.kind).toBe('section_pacing');
    expect(n2SourcesOff?.pillLabel).toContain('Long section');
    expect(extractSourceItems(sampleSignals, false)).toEqual([]);
    expect(extractSourceItems(sampleSignals, true)).toHaveLength(1);

    // 3. Without pacing: redundancy renders as "Repeated passage" (D-194/D-197)
    const onlyRedundancy = sampleSignals.filter((s) => s.kind === 'redundancy');
    const n3 = selectParagraphGuidingNote('p1', onlyRedundancy, { sourcesAttached: false });
    expect(n3?.pillLabel).toBe('Repeated passage');
    expect(n3?.title).toBe('Repeated passage');

    // 4. Mark intentional suppresses the pair (RD-03)
    const suppressed = new Set([makePairKey(n3!.suppressionPair.first, n3!.suppressionPair.second)]);
    expect(
      selectParagraphGuidingNote('p1', onlyRedundancy, { suppressedPairKeys: suppressed }),
    ).toBeNull();
  });

  it('formats zero raw floats and passes D-197/I8 non-directive copy + D-213 zero <del> checks', () => {
    expect(formatConfidenceTier(0.912)).toBe('High');
    expect(formatConfidenceTier(0.612)).toBe('Moderate');
    expect(formatConfidenceTier(0.212)).toBe('Low');
    expect(formatPercent(0.912)).toBe('91%');

    const issues = extractAllIssues(sampleSignals, { sourcesAttached: true });
    for (const issue of issues) {
      const combined = `${issue.title} ${issue.pillLabel} ${issue.tier} ${issue.summary} ${issue.peerLabel} ${issue.peerText}`;
      expect(RAW_FLOAT_RE.test(combined), `raw float in: ${combined}`).toBe(false);
      expect(FORBIDDEN_COPY_RE.test(combined), `forbidden copy in: ${combined}`).toBe(false);
    }

    // Static source lint across src/*.ts for <del> tags and forbidden directive copy
    const srcDir = join(process.cwd(), 'src');
    for (const file of ['signals.ts', 'cm6-extension.ts', 'side-view.ts', 'settings.ts', 'main.ts']) {
      const code = readFileSync(join(srcDir, file), 'utf8');
      expect(code.includes('<del'), `found <del> tag in src/${file}`).toBe(false);
      expect(
        FORBIDDEN_COPY_RE.test(code),
        `found forbidden D-197/I8 copy in src/${file}`,
      ).toBe(false);
    }
  });
});
