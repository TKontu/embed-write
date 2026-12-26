# GE-05 Live Public-OOD Streaming & Cancellation Pilot (R313/A781)

- **Basis:** LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD, **not a `G-02` gate verdict**).
- **Date (UTC):** `2026-12-26`
- **Scope:** `GE-05` (`LLMClient.stream`), `GE-04` (`LLMClient.complete`), `GE-06` (`SamplingParams`), invariants `I4`, `I5`, `I6`, `I8`, `I9`, decisions `D-196`, `D-197`.
- **Gate Status (`I6`):** `gate_passed("G-02") is False`; `g02_default_off = true`. Generation streaming remains unwired in the editor shell by design until `G-02` passes.
- **Module & Tests:** `generation/live_streaming_pilot.py`, `tests/test_live_streaming_pilot.py`.

## Compute Leases, Model & Artifact Provenance

| Run | `gq` Lease ID | Claim / `$GQ_MODEL` | Unload Output | Outcome |
| --- | --- | --- | --- | --- |
| Unadapted live run | `13499894e7` | `llm=gemma-26b-gguf` / `gemma-26b-gguf` | `unloaded: c0.gemma-26b-gguf` | `complete()` 5/5 OK; `stream()` 0/15 (chunk-0 `delta.content=null` rejected by GE-05) |
| SSE wire-format probe | `646ed7dfa5` | `llm=gemma-26b-gguf` / `gemma-26b-gguf` | `unloaded: c0.gemma-26b-gguf` | Confirmed chunk 0 `delta: {"role":"assistant","content":null}` |
| Normalized live pilot | `5b7c441488` | `llm=gemma-26b-gguf` / `gemma-26b-gguf` | `unloaded: c0.gemma-26b-gguf` | 15/15 full stream, 5/5 `complete()` parity, 5/5 pre-set cancel, 5/5 mid-stream cancel |

- **Gateway:** Local LAN `llama-swap` (`http://192.168.0.94:9292/v1`), proxy-free, redirect-free, RFC1918/loopback-only transport (`I9`).
- **Dataset:** 20 passages deterministically selected (`seed = 42`) from 20 distinct public open-license OOD-01 documents in `/work/embed-write/output/distill-r313/` (read-only; zero private corpus, zero `test_half`).
  - Area breakdown: `arxiv_cs: 3`, `arxiv_econ_soc: 4`, `arxiv_eess: 1`, `arxiv_physics: 4`, `arxiv_qbio: 1`, `arxiv_stat: 2`, `gutenberg_essays_humanities: 2`, `gutenberg_social_treatises: 3`.
- **Sampling (`GE-06`):** `SamplingParams(seed=42, temperature=0.0, top_p=1.0, max_tokens=128)`.
- **Counts-only artifact (gitignored, `0o600`):** `/work/embed-write/output/ge05-streaming-pilot-r313/summary.json`
  - **SHA-256:** `bfab02544238a204a23de745c483410b80957bf67e9303d975401b1c3c57e09d`
  - Contains zero raw passage text and zero generated text.

## Key Live Discovery: GE-05 SSE `delta.content = null` Wire-Format Incompatibility

During the first unadapted live run (`13499894e7`), all 5 `LLMClient.complete()` calls succeeded (median `244.30 ms`), whereas all 15 `LLMClient.stream()` calls failed immediately on the first SSE event (`~75–100 ms`) with:

```text
ValueError: malformed LLM stream: expected delta content text
```

A single-request wire-format probe (`646ed7dfa5`) confirmed that `llama-swap` (`llama.cpp` OpenAI-compatible server) emits standard OpenAI chunk 0 with JSON `null` content:

```json
{"choices":[{"finish_reason":null,"index":0,"delta":{"role":"assistant","content":null}}]}
```

`generation/llm_client.py` (`LLMClient.stream`, lines 158–160) currently requires `isinstance(delta.get('content', ''), str)` and rejects `None`, and `tests/test_llm_streaming.py` (line 104) explicitly pins `event({'content': None})` as malformed.

To exercise `LLMClient.stream()` end-to-end without modifying `generation/llm_client.py` outside assignment scope, `generation/live_streaming_pilot.py` adds a single-line transport wrapper (`_CloseTrackingResponse`) that normalizes `choices[0].delta.content: null` to `""` one SSE line at a time (20 events normalized across 20 streamed requests in lease `5b7c441488`). A follow-up `GE-05` task is required to accept `delta.content is None` in `generation/llm_client.py` and update `tests/test_llm_streaming.py` before direct unadapted streaming against `llama-swap`.

## Observed Live Metrics (Lease `5b7c441488`, `gemma-26b-gguf`)

All metrics below are **LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD, not a `G-02` gate verdict)**.

### Regime (A): Full Streaming (`15` Passages)

| Metric | Min | Median | p95 | Max | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ttft_ms` | 59.69 | 75.23 | 2612.91 | 8515.16* | 637.51 |
| `total_ms` | 172.41 | 254.06 | 2925.98 | 8667.64* | 838.39 |
| `chars_per_sec` | 12.00* | 455.38 | 655.69 | 705.73 | 454.03 |
| `chunks_per_sec` | 2.42* | 90.53 | 106.55 | 109.41 | 86.01 |
| `chunk_count` | 11 | 23 | 42.7 | 49 | 26.2 |
| `char_count` | 58 | 107 | 256.6 | 258 | 138.3 |

\*Item 0 absorbed the `~8.4 s` `llama-swap` model cold-load into VRAM (`ttft_ms = 8515.16 ms`), which accounts for the `max` latency and `min` throughput outliers; warm requests (items 1–14) achieved `~60–90 ms` TTFT and `~455 chars/s` (`~90.5 chunks/s`).

- **Succeeded:** `15 / 15` (`0` errors, `15 / 15` non-empty).

### `stream()` vs `complete()` Parity (`5` Passages, Indices `0..4`)

| Metric | Value |
| --- | --- |
| `complete()` succeeded | `5 / 5` |
| Non-empty parity (`stream` == `complete`) | `5 / 5` |
| Exact text match (`temperature=0.0, seed=42`) | `5 / 5` |
| `complete_total_ms` (min / median / p95 / max) | `180.17 / 229.49 / 350.06 / 350.17 ms` |
| `stream_total_ms` (min / median / p95 / max) | `183.64 / 361.52 / 7007.23 / 8667.64 ms` |
| `latency_delta_ms` (`stream - complete`, min / median / p95 / max) | `+3.48 / +11.36 / +6753.71 / +8438.15 ms` |

On warm requests, `LLMClient.stream()` added only `~3.5–11.4 ms` total-completion overhead over `LLMClient.complete()` while delivering first-token latency at `~75 ms`.

### Regime (B): Pre-Set Cancellation (`5` Passages, Indices `15..19`)

- **Total HTTP requests sent:** `0` (`all_zero_requests_verified = true`).
- **Total chunks yielded:** `0`.
- Confirms `LLMClient.stream()` checks `cancel.is_set()` before opening any HTTP connection.

### Regime (C): Mid-Stream Cancellation (`5` Passages, Indices `15..19`, `k = 5`)

- **Cancel triggered:** `5 / 5` immediately after the 5th non-empty chunk.
- **Chunks yielded after `cancel.set()`:** `0` (`all_zero_extra_chunks_verified = true`).
- **Response `close()` / `__exit__()` verified:** `5 / 5` (`all_responses_closed_verified = true`, zero leaked sockets).
- **`cancel_to_stop_ms`:** min `0.0969 ms`, median `0.1281 ms`, p95 `2.0370 ms`, max `2.3796 ms`, mean `0.6773 ms`.

## Residuals & Known Limits

1. ~~**Follow-up GE-05 fix needed for `delta.content = null`:**~~ **Closed by R313/A791** (see Unadapted Live Verification below): `generation/llm_client.py` now treats `delta.get("content") is None` as `""`, `tests/test_llm_streaming.py` covers `content: None` alongside non-string rejections, and `generation/live_streaming_pilot.py` runs direct unadapted `LLMClient.stream()` without byte rewriting.
2. **Byte-at-a-time read behavior (`GE-05`):** `LLMClient.stream()` calls `response.read(1)` in a loop to guarantee zero read-ahead past a data line; at `~455–492 chars/s` (~10–25 KB/s SSE wire traffic), warm overhead was small (`~11–30 ms` median), though higher-throughput local models or large responses should be re-measured.
3. **In-flight socket cancellation limit (`GE-05`):** `LLMClient.stream()` checks `cancel.is_set()` before each byte read and yield; it cannot interrupt a blocking `response.read(1)` while waiting for the next server byte (e.g., during cold model load or long prompt prefill).
4. **Provisional basis (`I6`, `I8`, `D-197`):** All metrics are LLM-built on public OOD-01 passages (`expert_count = 0`, `$0.00` USD) and do not constitute a `G-02` gate verdict.

## Unadapted Live Verification After GE-05 Fix (R313/A791)

- **Basis:** LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD, **not a `G-02` gate verdict**).
- **Date (UTC):** `2026-12-26`
- **Lease & Unload (`D-069`, `D-089`, `D-196`):** `gq` lease `f4cbfcb589`, claim `llm=gemma-26b-gguf`, `$GQ_MODEL = gemma-26b-gguf`, unload output `unloaded: c0.gemma-26b-gguf`.
- **Transport Mode:** Direct unadapted `LLMClient.stream()` (`transport_rewriting_enabled = false`); `20` raw chunk-0 `delta.content = null` SSE events observed across the 20 streamed requests and handled natively without error.
- **Counts-only artifacts (gitignored, `0o600`):**
  - `/work/embed-write/output/ge05-streaming-pilot-r313/unadapted/summary.json` (copied to `/work/embed-write/output/ge05-streaming-pilot-r313/summary_unadapted.json`)
  - **SHA-256:** `13075df76f6a2a39e7ae262dd7fcaaea2644824af98889edbbcee4ea2503d4f1`

| Check / Metric | Observed Value (`f4cbfcb589`, unadapted) |
| --- | --- |
| Full streaming (`15` passages) | `15 / 15` succeeded, `15 / 15` non-empty, `0` errors |
| `ttft_ms` (min / median / p95 / max) | `54.29 / 73.19 / 2709.23 / 8827.24* ms` |
| `total_ms` (min / median / p95 / max) | `153.35 / 252.17 / 3007.97 / 8978.67* ms` |
| `chars_per_sec` (min / median / p95 / max) | `11.58* / 492.06 / 654.74 / 679.86` |
| `chunks_per_sec` (min / median / p95 / max) | `2.34* / 94.05 / 106.52 / 109.11` |
| `complete()` parity (`5` passages) | `5 / 5` succeeded, `5 / 5` non-empty parity, `5 / 5` exact text match |
| Pre-set cancellation (`5` passages) | `5 / 5` verified (`0` HTTP requests, `0` chunks) |
| Mid-stream cancellation (`5` passages, `k = 5`) | `5 / 5` triggered, `0` extra chunks, `5 / 5` responses closed; `cancel_to_stop_ms` median `1.6532 ms` (min `0.0798`, max `2.3500`) |

\*Item 0 absorbed the `~8.8 s` `llama-swap` model cold-load into VRAM. Residual #1 is closed.
