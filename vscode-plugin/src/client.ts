// D-217 / I9: Thin VS Code loopback HTTP client over the shared UX core.
// Imports assertLoopbackUrl, DEFAULT_BACKEND_URL, LoopbackGuardError, and flattenBatchSignals
// directly from editor/src/ux-core.js with zero duplicated guard logic.

import {
  assertLoopbackUrl,
  DEFAULT_BACKEND_URL,
  LoopbackGuardError,
  flattenBatchSignals,
  type BatchResponse,
  type StwSignal,
} from '../../editor/src/ux-core.js';
import type { BatchRequestItem } from '../../editor/src/writing-mode.js';

export { assertLoopbackUrl, DEFAULT_BACKEND_URL, LoopbackGuardError, flattenBatchSignals };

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

export interface HealthStatus {
  ok: boolean;
  sourcesAttached: boolean;
}

export interface ProposalCandidate {
  id: string;
  text: string;
  rationale?: string;
  checks?: Record<string, unknown>;
}

export interface ProposalRequestPayload {
  node_id: string;
  selected_text: string;
  context_text: string;
  language_id: string;
}

export interface ProposalResponse {
  candidates: ProposalCandidate[];
}

// Default loopback proposal path. Note: `editor/demo/server.js` exposes `/api/proposals` when
// `--enable-proposals` is enabled, while `service/live_analysis_server.py` does not yet expose
// `/v1/proposals` behind `I6`.
export const DEFAULT_PROPOSALS_PATH = '/v1/proposals';

export interface LoopbackClientOptions {
  proposalsPath?: string;
}

function normalizeLoopbackPath(rawPath: string | undefined, fallback: string): string {
  if (rawPath === undefined) return fallback;
  const trimmed = rawPath.trim();
  if (!trimmed) return fallback;
  if (!trimmed.startsWith('/') || trimmed.startsWith('//') || /[\s@\\]/.test(trimmed)) {
    throw new LoopbackGuardError(`Invalid loopback endpoint path: "${rawPath}"`);
  }
  return trimmed;
}

/**
 * Default Node/VS Code fetch transport (strictly called after assertLoopbackUrl).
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

/**
 * Strictly loopback-only (`I9`) client for `stw.signal/v2` (`/v1/batch`, `/v1/health`, `/v1/proposals`).
 * Tracks monotonic `req_seq` and discards stale or aborted responses.
 */
export class LoopbackAnalysisClient {
  private backendUrl: string;
  private readonly transport: HttpTransport;
  private readonly proposalsPath: string;
  private latestReqSeq = 0;

  constructor(
    backendUrl: string = DEFAULT_BACKEND_URL,
    transport: HttpTransport = createFetchTransport(),
    options?: LoopbackClientOptions,
  ) {
    this.backendUrl = assertLoopbackUrl(backendUrl);
    this.transport = transport;
    this.proposalsPath = normalizeLoopbackPath(options?.proposalsPath, DEFAULT_PROPOSALS_PATH);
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
  ): Promise<{ response: BatchResponse; signals: StwSignal[]; sourcesAttached: boolean } | null> {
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
    let normalized: BatchResponse;
    if (Array.isArray(payload)) {
      normalized = { results: payload };
    } else if (payload && typeof payload === 'object') {
      const rec = payload as Record<string, unknown>;
      normalized = {
        results: Array.isArray(rec.results) ? rec.results : [],
        sources_attached: rec.sources_attached === true ? true : undefined,
      };
    } else {
      normalized = { results: [] };
    }

    return {
      response: normalized,
      signals: flattenBatchSignals(normalized),
      sourcesAttached: normalized.sources_attached === true,
    };
  }

  async requestProposals(
    payload: ProposalRequestPayload,
    signal?: AbortSignal,
    proposalsPath?: string,
  ): Promise<ProposalResponse> {
    const base = assertLoopbackUrl(this.backendUrl);
    const path = normalizeLoopbackPath(proposalsPath, this.proposalsPath);
    const targetUrl = `${base}${path}`;
    if (new URL(targetUrl).origin !== new URL(base).origin) {
      throw new LoopbackGuardError(`Proposal endpoint escaped loopback origin: "${path}"`);
    }
    const res = await this.transport({
      url: targetUrl,
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    });
    if (res.status < 200 || res.status >= 300) {
      throw new Error(`Local proposal endpoint returned HTTP ${res.status}`);
    }
    const body = res.json && typeof res.json === 'object' ? (res.json as Record<string, unknown>) : {};
    const rawCandidates = Array.isArray(body.candidates) ? body.candidates : [];
    const candidates: ProposalCandidate[] = [];
    for (let idx = 0; idx < rawCandidates.length; idx += 1) {
      const c = rawCandidates[idx];
      if (!c || typeof c !== 'object') continue;
      const rec = c as Record<string, unknown>;
      const text = typeof rec.text === 'string' ? rec.text : '';
      if (!text.trim()) continue;
      candidates.push({
        id: typeof rec.id === 'string' && rec.id ? rec.id : `cand-${idx + 1}`,
        text,
        rationale: typeof rec.rationale === 'string' ? rec.rationale : undefined,
        checks: rec.checks && typeof rec.checks === 'object' && !Array.isArray(rec.checks)
          ? (rec.checks as Record<string, unknown>)
          : undefined,
      });
    }
    return { candidates };
  }
}
