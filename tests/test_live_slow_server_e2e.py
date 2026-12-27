"""Unit and mock-loopback HTTP tests for analysis/live_slow_server_e2e.py (LY-02..LY-08, DS-01)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import threading
import unittest

from analysis.label_store import CandidateLabelStore
from analysis.signals import BANNED_WORDS, lint_non_directive_label

REPO = Path(__file__).resolve().parents[1]


def _start_mock_gateway(
    *,
    delay_s: float = 0.0,
) -> tuple[ThreadingHTTPServer, threading.Thread, dict[str, int]]:
    """Start a loopback mock OpenAI-compatible gateway returning valid D-161 JSON."""
    node_re = re.compile(r"^- \[([^\]]+)\]", re.MULTILINE)
    lock = threading.Lock()
    stats = {"calls": 0}

    class _MockGatewayHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))
            prompt = req["messages"][0]["content"]
            node_ids = node_re.findall(prompt)
            with lock:
                stats["calls"] += 1
            if delay_s > 0.0:
                threading.Event().wait(delay_s)
            items = [
                {
                    "node_id": nid,
                    "role": "report_finding_or_observation",
                    "confidence": 0.91,
                }
                for nid in node_ids
            ]
            body = json.dumps(
                {"choices": [{"message": {"content": json.dumps(items)}}]}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format: str, *_args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockGatewayHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, stats


class TestLiveSlowServerE2E(unittest.TestCase):
    def test_i9_fresh_subprocess_import_isolation(self) -> None:
        code = (
            "import sys, service.live_analysis_server, analysis.live_slow_server_e2e; "
            "banned = {'torch', 'transformers', 'numpy', 'onnxruntime'}; "
            "found = sorted(banned & set(sys.modules)); "
            "assert not found, f'banned top-level imports: {found}'; "
            "print('I9_IMPORT_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("I9_IMPORT_OK", proc.stdout)

    def test_synthetic_fixture_shape_and_non_directive(self) -> None:
        from analysis.live_slow_server_e2e import SYNTHETIC_SERVER_E2E_SECTIONS

        self.assertEqual(len(SYNTHETIC_SERVER_E2E_SECTIONS), 2)
        total_sentences = sum(len(sec["sentences"]) for sec in SYNTHETIC_SERVER_E2E_SECTIONS)
        self.assertEqual(total_sentences, 8)
        seen_ids: set[str] = set()
        for sec in SYNTHETIC_SERVER_E2E_SECTIONS:
            for sent in sec["sentences"]:
                nid = sent["node_id"]
                self.assertNotIn(nid, seen_ids)
                seen_ids.add(nid)
                self.assertTrue(sent["text"].strip())

    def test_fail_closed_url_and_out_path_guards(self) -> None:
        from analysis.live_slow_server_e2e import run_live_slow_server_e2e

        with tempfile.TemporaryDirectory() as tmp:
            ok_out = Path(tmp) / "summary.json"
            # Refuses remote URL (I9)
            with self.assertRaises(ValueError):
                run_live_slow_server_e2e(
                    slow_llm_url="https://api.openai.com/v1",
                    slow_llm_model="test-model",
                    out_path=ok_out,
                )
            # Refuses tracked repo path outside output/
            with self.assertRaises(ValueError):
                run_live_slow_server_e2e(
                    slow_llm_url="http://127.0.0.1:9292/v1",
                    slow_llm_model="test-model",
                    out_path=REPO / "docs" / "illegal_summary.json",
                )
            # Refuses private/corpus path token
            with self.assertRaises(ValueError):
                run_live_slow_server_e2e(
                    slow_llm_url="http://127.0.0.1:9292/v1",
                    slow_llm_model="test-model",
                    out_path=Path(tmp) / "private" / "summary.json",
                )
            # Refuses empty model
            with self.assertRaises(ValueError):
                run_live_slow_server_e2e(
                    slow_llm_url="http://127.0.0.1:9292/v1",
                    slow_llm_model="   ",
                    out_path=ok_out,
                )

    def test_mock_loopback_end_to_end_cli_and_invariants(self) -> None:
        from analysis.live_slow_server_e2e import main

        mock_server, _thread, stats = _start_mock_gateway(delay_s=0.05)
        port = mock_server.server_address[1]
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                out_path = tmp_path / "e2e-run" / "summary.json"
                rc = main(
                    [
                        "--slow-llm-url",
                        f"http://127.0.0.1:{port}/v1",
                        "--slow-llm-model",
                        "mock-gemma-26b",
                        "--out",
                        str(out_path),
                        "--slow-timeout-s",
                        "15",
                        "--wait-timeout-s",
                        "15",
                    ]
                )
                self.assertEqual(rc, 0)
                self.assertTrue(out_path.is_file())
                self.assertEqual(stat.S_IMODE(out_path.stat().st_mode), 0o600)

                raw_text = out_path.read_text(encoding="utf-8")
                summary = json.loads(raw_text)

                self.assertTrue(summary["all_checks_passed"])
                self.assertTrue(summary["offline"])
                self.assertEqual(summary["expert_count"], 0)
                self.assertEqual(summary["cost_usd"], 0.0)
                self.assertTrue(summary["not_a_gate_verdict"])
                self.assertIn("LLM-built", summary["basis"])

                # I6 default-OFF check
                self.assertTrue(summary["default_off_i6"]["slow_path_is_none"])
                self.assertTrue(summary["default_off_i6"]["triage_is_none"])
                self.assertEqual(summary["default_off_i6"]["http_status"], 200)
                self.assertEqual(summary["default_off_i6"]["slow_calls"], 0)
                self.assertTrue(summary["default_off_i6"]["move_gated_off"])

                # LY-02 fast non-blocking response
                self.assertEqual(summary["fast_path_ly02"]["http_status"], 200)
                self.assertLess(summary["fast_path_ly02"]["fast_path_ms"], 100.0)
                self.assertTrue(summary["fast_path_ly02"]["under_100ms"])

                # LY-03 & LY-04 triage + confirmed reconciliation
                self.assertGreaterEqual(summary["triage_reconcile_ly03_ly04"]["triage_call_count"], 1)
                self.assertEqual(summary["triage_reconcile_ly03_ly04"]["confirmed_count"], 8)
                self.assertEqual(summary["triage_reconcile_ly03_ly04"]["batch_confirmed_count"], 8)
                self.assertTrue(summary["triage_reconcile_ly03_ly04"]["i4_all_valid"])

                # LY-06 cache hit with 0 extra LLM calls
                self.assertEqual(summary["cache_ly06"]["repeat_http_status"], 200)
                self.assertEqual(summary["cache_ly06"]["extra_llm_calls"], 0)
                self.assertTrue(summary["cache_ly06"]["cache_hit_verified"])

                # LY-05 stale discard
                self.assertTrue(summary["staleness_ly05"]["in_flight_observed"])
                self.assertGreaterEqual(summary["staleness_ly05"]["discard_count"], 1)
                self.assertTrue(summary["staleness_ly05"]["updated_revision_confirmed"])

                # LY-08 debug disagreement monitor
                self.assertEqual(summary["debug_disagreement_ly08"]["http_status"], 200)
                self.assertGreaterEqual(summary["debug_disagreement_ly08"]["move_total"], 1)
                self.assertTrue(summary["debug_disagreement_ly08"]["i8_clean"])

                # DS-01 candidate labels file
                labels_path = out_path.parent / "slow-candidate-labels.jsonl"
                self.assertTrue(labels_path.is_file())
                self.assertEqual(stat.S_IMODE(labels_path.stat().st_mode), 0o600)
                self.assertGreaterEqual(summary["candidate_labels_ds01"]["record_count"], 8)
                self.assertEqual(summary["candidate_labels_ds01"]["mode_octal"], "0o600")
                self.assertTrue(summary["candidate_labels_ds01"]["all_slow_layer_source"])
                self.assertTrue(summary["candidate_labels_ds01"]["all_model_version_match"])
                records = list(CandidateLabelStore(labels_path).iter_candidates())
                self.assertEqual(len(records), summary["candidate_labels_ds01"]["record_count"])

                # Actual mock server received >= 2 calls (initial + stale edit)
                self.assertGreaterEqual(stats["calls"], 2)
                self.assertEqual(summary["llm_calls"]["total_calls"], stats["calls"])

                # I8 / D-197 + zero-prose check on summary.json
                lint_non_directive_label(raw_text)
                lowered = raw_text.lower()
                for banned in BANNED_WORDS:
                    self.assertNotIn(banned, lowered)
                self.assertNotIn("cryogenic", lowered)
                self.assertNotIn("piezoelectric", lowered)
        finally:
            mock_server.shutdown()
            mock_server.server_close()


if __name__ == "__main__":
    unittest.main()
