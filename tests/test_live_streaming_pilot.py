"""Offline TDD unit tests for GE-05 live streaming & cancellation pilot."""

from __future__ import annotations

import ast
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from generation import live_streaming_pilot as pilot
from generation.run_record import SamplingParams


def _sse_event(content: str) -> bytes:
    payload = json.dumps({"choices": [{"delta": {"content": content}}]}, ensure_ascii=False)
    return f"data: {payload}\n\n".encode("utf-8")


_SSE_DONE = b"data: [DONE]\n\n"


class _TrackingBytesIO(io.BytesIO):
    """BytesIO that records whether close() was invoked."""

    def __init__(self, raw: bytes) -> None:
        super().__init__(raw)
        self.was_closed = False

    def close(self) -> None:
        self.was_closed = True
        super().close()


def _make_fake_distill_dir(base_dir: Path, n_docs: int = 22) -> Path:
    """Create a synthetic public OOD-style distill directory under an output/ folder."""
    distill_dir = base_dir / "output" / "distill-fake"
    distill_dir.mkdir(parents=True, exist_ok=True)
    docs_path = distill_dir / "documents.jsonl"
    with docs_path.open("w", encoding="utf-8") as fh:
        for i in range(n_docs):
            doc_id = f"arxiv_cs__paper_{i:03d}"
            for s in range(3):
                rec = {
                    "document_id": doc_id,
                    "node_id": f"{doc_id}::sec0::p0::s{s}",
                    "text": (
                        f"Synthetic technical sentence {s} in document {i:03d} "
                        f"measuring thermal stability at {20 + i} degrees Celsius "
                        f"across repeated calibration cycles."
                    ),
                }
                fh.write(json.dumps(rec) + "\n")
    return distill_dir


class GatewayAndPathGuardTests(unittest.TestCase):
    def test_validate_gateway_url_accepts_loopback_and_rfc1918(self) -> None:
        for url in (
            "http://127.0.0.1:9292/v1",
            "http://localhost:8000/v1/",
            "http://[::1]:9292/v1",
            "http://192.168.0.94:9292/v1",
            "http://10.0.0.5:9292/v1",
            "http://172.16.4.2:9292/v1",
        ):
            with self.subTest(url=url):
                validated = pilot.validate_gateway_url(url)
                self.assertFalse(validated.endswith("/"))

    def test_validate_gateway_url_rejects_external_and_malformed(self) -> None:
        for bad in (
            "https://api.openai.com/v1",
            "https://api.anthropic.com/v1",
            "http://8.8.8.8:9292/v1",
            "http://1.1.1.1/v1",
            "http://[::ffff:127.0.0.1]:9292/v1",
            "http://user:pass@127.0.0.1:9292/v1",
            "http://127.0.0.1:9292/v1?foo=bar",
            "http://127.0.0.1:9292/v1#frag",
            "ftp://127.0.0.1:9292/v1",
            "http://127.0.0.1:9292/v1\n",
            "",
        ):
            with self.subTest(url=bad):
                with self.assertRaises(ValueError):
                    pilot.validate_gateway_url(bad)

    def test_public_path_guards_reject_private_and_tracked_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Forbidden private tokens in distill_dir
            for bad_name in ("corpus", "test_half", "private_docs", "annotations"):
                bad_dir = tmp_path / "output" / bad_name
                bad_dir.mkdir(parents=True, exist_ok=True)
                (bad_dir / "documents.jsonl").write_text("", encoding="utf-8")
                with self.subTest(bad_name=bad_name):
                    with self.assertRaises(ValueError):
                        pilot.validate_distill_dir(bad_dir)

            # Outside output/ directory
            outside = tmp_path / "not_out" / "distill"
            outside.mkdir(parents=True, exist_ok=True)
            (outside / "documents.jsonl").write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                pilot.validate_distill_dir(outside)

        # Tracked repository paths outside output/ must be refused
        repo_root = Path(__file__).resolve().parents[1]
        for tracked in (
            repo_root / "docs" / "summary.json",
            repo_root / "generation" / "out",
            repo_root / "tests" / "out",
        ):
            with self.subTest(tracked=tracked):
                with self.assertRaises(ValueError):
                    pilot.validate_safe_out_dir(tracked)

        # Repo output/ path is permitted
        ok_out = repo_root / "output" / "ge05-streaming-pilot-test"
        self.assertEqual(pilot.validate_safe_out_dir(ok_out), ok_out.resolve(strict=False))


class G02GateAndInvariantTests(unittest.TestCase):
    def test_g02_gate_is_default_off_and_refuses_without_explicit_opt_in(self) -> None:
        self.assertFalse(pilot.is_g02_passed())
        with self.assertRaisesRegex(RuntimeError, "G-02"):
            pilot.check_g02_gate(offline_pilot=False)
        # Explicit offline pilot opt-in is permitted and reports g02_default_off=True
        status = pilot.check_g02_gate(offline_pilot=True)
        self.assertFalse(status["g02_gate_passed"])
        self.assertTrue(status["g02_default_off"])

    def test_no_top_level_heavy_ml_imports(self) -> None:
        src_path = Path(pilot.__file__).resolve()
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        forbidden = {"numpy", "torch", "transformers", "onnxruntime", "lmdb", "scipy", "sklearn"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertNotIn(top, forbidden, f"Forbidden top-level import: {top}")
            elif isinstance(node, ast.ImportFrom):
                top = (node.module or "").split(".")[0]
                self.assertNotIn(top, forbidden, f"Forbidden top-level from-import: {top}")


class StreamingPilotExecutionTests(unittest.TestCase):
    def test_end_to_end_fake_sse_transport_regimes_and_counts_only_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            distill_dir = _make_fake_distill_dir(tmp_path, n_docs=22)
            out_dir = tmp_path / "pilot_out"

            responses: list[_TrackingBytesIO] = []
            seen_requests: list[dict] = []

            def fake_transport(request):
                body = json.loads(request.data.decode("utf-8"))
                seen_requests.append(body)
                if body.get("stream"):
                    # Include standard llama.cpp chunk 0 with delta.content=null
                    role_chunk = (
                        "data: "
                        + json.dumps(
                            {"choices": [{"delta": {"role": "assistant", "content": None}}]}
                        )
                        + "\n\n"
                    ).encode("utf-8")
                    chunks = [f"tok{i} " for i in range(12)]
                    raw = role_chunk + b"".join(_sse_event(c) for c in chunks) + _SSE_DONE
                else:
                    text = "".join(f"tok{i} " for i in range(12))
                    raw = json.dumps(
                        {"choices": [{"message": {"content": text}}]}
                    ).encode("utf-8")
                resp = _TrackingBytesIO(raw)
                responses.append(resp)
                return resp

            # Default-OFF refusal when offline_pilot is not set
            with self.assertRaisesRegex(RuntimeError, "G-02"):
                pilot.run_streaming_pilot(
                    model="gemma-26b-gguf",
                    distill_dir=distill_dir,
                    out_dir=out_dir,
                    transport=fake_transport,
                )

            summary = pilot.run_streaming_pilot(
                model="gemma-26b-gguf",
                distill_dir=distill_dir,
                out_dir=out_dir,
                transport=fake_transport,
                offline_pilot=True,
                seed=42,
            )

            # Verify G-02 default-OFF metadata and provenance
            self.assertTrue(summary["g02_default_off"])
            self.assertFalse(summary["g02_gate_passed"])
            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(summary["spend_usd"], 0.0)
            self.assertTrue(summary["not_a_gate_verdict"])

            # Verify passage selection: 20 distinct documents
            self.assertEqual(summary["passage_selection"]["selected_count"], 20)
            self.assertEqual(summary["passage_selection"]["distinct_documents"], 20)

            # (A) Full streaming: 15 passages, all non-empty, 12 chunks each
            full = summary["full_stream"]
            self.assertEqual(full["total"], 15)
            self.assertEqual(full["succeeded"], 15)
            self.assertEqual(full["failed"], 0)
            self.assertEqual(full["non_empty_count"], 15)
            self.assertEqual(full["chunk_count"]["median"], 12.0)
            self.assertGreaterEqual(full["ttft_ms"]["median"], 0.0)
            self.assertGreaterEqual(full["chars_per_sec"]["median"], 0.0)
            self.assertGreaterEqual(full["chunks_per_sec"]["median"], 0.0)

            # Complete() parity on 5 passages
            comp = summary["complete_comparison"]
            self.assertEqual(comp["total"], 5)
            self.assertEqual(comp["succeeded"], 5)
            self.assertEqual(comp["non_empty_parity_count"], 5)
            self.assertEqual(comp["exact_text_match_count"], 5)

            # (B) Pre-set cancellation: 5 passages, 0 HTTP requests, 0 chunks
            preset = summary["preset_cancel"]
            self.assertEqual(preset["total"], 5)
            self.assertEqual(preset["total_http_requests"], 0)
            self.assertEqual(preset["total_chunks_yielded"], 0)
            self.assertTrue(preset["all_zero_requests_verified"])

            # (C) Mid-stream cancellation: 5 passages, k=5, 0 extra chunks, all closed
            mid = summary["midstream_cancel"]
            self.assertEqual(mid["total"], 5)
            self.assertEqual(mid["cancel_after_k"], 5)
            self.assertEqual(mid["cancel_triggered_count"], 5)
            self.assertEqual(mid["total_chunks_after_cancel"], 0)
            self.assertTrue(mid["all_zero_extra_chunks_verified"])
            self.assertTrue(mid["all_responses_closed_verified"])
            self.assertGreaterEqual(mid["cancel_to_stop_ms"]["median"], 0.0)

            # Total transport calls: 15 full stream + 5 complete + 0 pre-set + 5 mid-stream = 25
            self.assertEqual(len(seen_requests), 25)
            self.assertTrue(all(r.was_closed for r in responses))
            # Direct unadapted streaming: zero transport rewriting, 20 raw null-content chunk-0 events observed
            self.assertFalse(
                summary["sse_null_content_observation"]["transport_rewriting_enabled"]
            )
            self.assertEqual(
                summary["sse_null_content_observation"]["raw_null_content_events_observed"],
                20,
            )

            # Verify summary.json written atomically with 0o600 and ZERO raw text
            summary_path = out_dir / "summary.json"
            self.assertTrue(summary_path.is_file())
            mode = summary_path.stat().st_mode & 0o777
            self.assertEqual(mode, 0o600)
            raw_json = summary_path.read_text(encoding="utf-8")
            self.assertNotIn("Synthetic technical sentence", raw_json)
            self.assertNotIn("tok0", raw_json)
            self.assertNotIn("tok1", raw_json)

    def test_build_set_cli_writes_counts_only_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            distill_dir = _make_fake_distill_dir(tmp_path, n_docs=25)
            out_dir = tmp_path / "set_out"
            rc = pilot.main(
                [
                    "build-set",
                    "--distill-dir",
                    str(distill_dir),
                    "--out",
                    str(out_dir),
                    "--seed",
                    "42",
                ]
            )
            self.assertEqual(rc, 0)
            manifest_path = out_dir / "passage_set_manifest.json"
            self.assertTrue(manifest_path.is_file())
            raw = manifest_path.read_text(encoding="utf-8")
            self.assertNotIn("Synthetic technical sentence", raw)
            data = json.loads(raw)
            self.assertEqual(data["selected_count"], 20)
            self.assertEqual(data["distinct_documents"], 20)


if __name__ == "__main__":
    unittest.main()
