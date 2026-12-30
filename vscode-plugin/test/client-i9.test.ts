import { describe, expect, it } from 'vitest';
import {
  assertLoopbackUrl,
  LoopbackAnalysisClient,
  LoopbackGuardError,
} from '../src/client';

describe('client I9 strict loopback guard & stale req_seq', () => {
  it('accepts 127.0.0.1, localhost, and [::1] with explicit port', () => {
    expect(assertLoopbackUrl('http://127.0.0.1:8765')).toBe('http://127.0.0.1:8765');
    expect(assertLoopbackUrl('http://localhost:8765/')).toBe('http://localhost:8765');
    expect(assertLoopbackUrl('http://[::1]:8765')).toBe('http://[::1]:8765');
  });

  it('rejects external hosts, LAN IPs, non-http protocols, credentials, and missing ports', () => {
    const forbidden = [
      'https://api.openai.com/v1',
      'https://example.com:8765',
      'http://192.168.1.5:8765',
      'http://10.0.0.2:8765',
      'http://0.0.0.0:8765',
      'https://127.0.0.1:8765',
      'http://user:pass@127.0.0.1:8765',
      'http://127.0.0.1',
      '',
    ];

    for (const bad of forbidden) {
      expect(() => assertLoopbackUrl(bad)).toThrow(LoopbackGuardError);
      expect(() => new LoopbackAnalysisClient(bad)).toThrow(LoopbackGuardError);
    }
  });

  it('never dispatches network calls when setBackendUrl is given a non-loopback URL', () => {
    let called = 0;
    const client = new LoopbackAnalysisClient('http://127.0.0.1:8765', async () => {
      called += 1;
      return { status: 200, json: { results: [] } };
    });

    expect(() => client.setBackendUrl('http://192.168.1.5:8765')).toThrow(LoopbackGuardError);
    expect(client.getBackendUrl()).toBe('http://127.0.0.1:8765');
    expect(called).toBe(0);
  });

  it('discards stale req_seq responses arriving out of order', async () => {
    const resolvers: Array<() => void> = [];
    const client = new LoopbackAnalysisClient('http://127.0.0.1:8765', async (req) => {
      const parsed = JSON.parse(req.body ?? '{}') as { req_seq: number };
      await new Promise<void>((resolve) => {
        resolvers[parsed.req_seq] = resolve;
      });
      return {
        status: 200,
        json: {
          results: [
            {
              node_id: `p-${parsed.req_seq}`,
              signals: [{ node_id: `p-${parsed.req_seq}`, level: 'paragraph', kind: 'move', value: { role: 'finding' }, confidence: 0.9 }],
            },
          ],
        },
      };
    });

    const p1 = client.postBatch(
      [{ node_id: 'p-1', text: 'First.', level: 'paragraph', section_id: 'doc', section_heading: '' }],
      { reqSeq: 1 },
    );
    const p2 = client.postBatch(
      [{ node_id: 'p-2', text: 'Second.', level: 'paragraph', section_id: 'doc', section_heading: '' }],
      { reqSeq: 2 },
    );

    // Resolve newer request first, then older request
    resolvers[2]();
    const res2 = await p2;
    resolvers[1]();
    const res1 = await p1;

    expect(res2).not.toBeNull();
    expect(res2?.signals[0].node_id).toBe('p-2');
    // Stale response for reqSeq=1 is cleanly discarded
    expect(res1).toBeNull();
  });
});
