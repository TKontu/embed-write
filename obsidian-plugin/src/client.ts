// Invariant I9 / D-217: Thin Obsidian/fetch loopback transport adapter over the shared UX core.
// Loopback guard (assertLoopbackUrl, DEFAULT_BACKEND_URL, LoopbackGuardError) lives in editor/src/ux-core.js.

import {
  assertLoopbackUrl,
  DEFAULT_BACKEND_URL,
  LoopbackGuardError,
} from '../../editor/src/ux-core.js';
import type { BatchRequestItem } from './writing-mode';
import type { BatchResponse } from './signals';

export { assertLoopbackUrl, DEFAULT_BACKEND_URL, LoopbackGuardError };

export interface HttpTransportRequest {
  url: string;
  method: 'GET' | 'POST';
  headers?: Record<string, string>;
  body?: string;
  signal?: AbortSignal;
}

export interface HttpTransportResponse {
  status: number;
  json: unknown;
}

export type HttpTransport = (req: HttpTransportRequest) => Promise<HttpTransportResponse>;

export interface ObsidianRequestUrlFn {
  (param: {
    url: string;
    method?: string;
    contentType?: string;
    headers?: Record<string, string>;
    body?: string;
    throw?: boolean;
  }): Promise<{ status: number; json: unknown; text: string }>;
}

/**
 * Wrap Obsidian's `requestUrl` as an `HttpTransport`, honoring AbortSignal where possible
 * and discarding results if aborted before resolution.
 */
export function createObsidianTransport(requestUrlFn: ObsidianRequestUrlFn): HttpTransport {
  return async (req: HttpTransportRequest): Promise<HttpTransportResponse> => {
    if (req.signal?.aborted) {
      const err = new Error('Request aborted');
      err.name = 'AbortError';
      throw err;
    }
    const res = await requestUrlFn({
      url: req.url,
      method: req.method,
      contentType: req.method === 'POST' ? 'application/json' : undefined,
      headers: req.headers,
      body: req.body,
      throw: false,
    });
    if (req.signal?.aborted) {
      const err = new Error('Request aborted');
      err.name = 'AbortError';
      throw err;
    }
    let parsedJson: unknown = res.json;
    if (parsedJson === undefined && typeof res.text === 'string' && res.text.trim()) {
      try {
        parsedJson = JSON.parse(res.text);
      } catch {
        parsedJson = null;
      }
    }
    return { status: res.status, json: parsedJson };
  };
}

/**
 * Browser `fetch` transport for tests and headless Chromium verification harness.
 */
export function createFetchTransport(fetchImpl: typeof fetch = globalThis.fetch): HttpTransport {
  return async (req: HttpTransportRequest): Promise<HttpTransportResponse> => {
    const res = await fetchImpl(req.url, {
      method: req.method,
      headers: req.headers,
      body: req.body,
      signal: req.signal,
    });
    const text = await res.text();
    let json: unknown = null;
    if (text.trim()) {
      try {
        json = JSON.parse(text);
      } catch {
        json = null;
      }
    }
    return { status: res.status, json };
  };
}

export interface HealthStatus {
  ok: boolean;
  sourcesAttached: boolean;
}

/**
 * Loopback-only client for `POST /v1/batch` and `GET /v1/health`.
 * Tracks monotonic `req_seq` and discards stale or aborted responses.
 */
export class LoopbackAnalysisClient {
  private backendUrl: string;
  private readonly transport: HttpTransport;
  private latestReqSeq = 0;

  constructor(backendUrl: string, transport: HttpTransport) {
    this.backendUrl = assertLoopbackUrl(backendUrl);
    this.transport = transport;
  }

  getBackendUrl(): string {
    return this.backendUrl;
  }

  setBackendUrl(nextUrl: string): string {
    const normalized = assertLoopbackUrl(nextUrl);
    this.backendUrl = normalized;
    return normalized;
  }

  async checkHealth(signal?: AbortSignal): Promise<HealthStatus> {
    const base = assertLoopbackUrl(this.backendUrl);
    const res = await this.transport({
      url: `${base}/v1/health`,
      method: 'GET',
      signal,
    });
    if (res.status < 200 || res.status >= 300) {
      return { ok: false, sourcesAttached: false };
    }
    const body = res.json && typeof res.json === 'object' ? (res.json as Record<string, unknown>) : {};
    return {
      ok: body.ok !== false,
      sourcesAttached: body.sources_attached === true,
    };
  }

  async postBatch(
    items: BatchRequestItem[],
    opts: { reqSeq: number; signal?: AbortSignal },
  ): Promise<BatchResponse | null> {
    const base = assertLoopbackUrl(this.backendUrl);
    if (opts.reqSeq < this.latestReqSeq) {
      return null;
    }
    this.latestReqSeq = opts.reqSeq;

    const res = await this.transport({
      url: `${base}/v1/batch`,
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ req_seq: opts.reqSeq, items }),
      signal: opts.signal,
    });

    if (opts.signal?.aborted || opts.reqSeq < this.latestReqSeq) {
      return null;
    }

    if (res.status < 200 || res.status >= 300) {
      throw new Error(`Local analysis server returned HTTP ${res.status}`);
    }

    const payload = res.json;
    if (Array.isArray(payload)) {
      return { results: payload };
    }
    if (payload && typeof payload === 'object') {
      const rec = payload as Record<string, unknown>;
      return {
        results: Array.isArray(rec.results) ? rec.results : [],
        sources_attached: rec.sources_attached === true ? true : undefined,
      };
    }
    return { results: [] };
  }
}
