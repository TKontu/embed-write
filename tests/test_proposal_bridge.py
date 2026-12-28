"""Tests for service.proposal_bridge (GE-03/GE-04/GE-06/UX-01/VF-07/I6/I8/I9)."""

from __future__ import annotations

import ast
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
BRIDGE_PATH = REPO_ROOT / "service" / "proposal_bridge.py"
FORBIDDEN_HEAVY_IMPORTS = {"torch", "transformers", "numpy", "onnxruntime"}
FORBIDDEN_I8_KEY_RE = re.compile(
    r"quality_score|overall_score|combined_score|aggregate_score|composite_score|total_score|weighted_sum|score_mean",
    re.IGNORECASE,
)


def _start_fake_openai_server(handler_cls):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}/v1"


class ProposalBridgeTests(unittest.TestCase):
    def test_zero_heavy_top_level_imports_i9(self) -> None:
        source = BRIDGE_PATH.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(BRIDGE_PATH))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertEqual(imported & FORBIDDEN_HEAVY_IMPORTS, set())

    def test_url_policy_loopback_default_and_rfc1918_opt_in(self) -> None:
        from service.proposal_bridge import validate_gateway_url

        # Loopback accepted by default
        self.assertEqual(
            validate_gateway_url("http://127.0.0.1:9292/v1/"),
            "http://127.0.0.1:9292/v1",
        )
        self.assertEqual(
            validate_gateway_url("http://localhost:9292/v1"),
            "http://127.0.0.1:9292/v1",
        )
        self.assertEqual(
            validate_gateway_url("http://[::1]:9292/v1"),
            "http://[::1]:9292/v1",
        )

        # RFC1918 refused by default, accepted with allow_lan=True
        for lan_url in (
            "http://192.168.0.94:9292/v1",
            "http://10.0.0.5:8080/v1",
            "http://172.16.1.2:9292/v1",
        ):
            with self.assertRaises(ValueError):
                validate_gateway_url(lan_url)
            self.assertEqual(
                validate_gateway_url(lan_url, allow_lan=True),
                lan_url,
            )

        # Public hosts, credentials, query/fragment, IPv4-mapped IPv6 always refused
        for bad_url in (
            "https://api.openai.com/v1",
            "http://8.8.8.8:9292/v1",
            "http://1.1.1.1/v1",
            "http://[::ffff:127.0.0.1]:9292/v1",
            "http://user:pass@127.0.0.1:9292/v1",
            "http://127.0.0.1:9292/v1?x=1",
            "http://127.0.0.1:9292/v1#frag",
            "ftp://127.0.0.1:9292/v1",
        ):
            with self.assertRaises(ValueError, msg=bad_url):
                validate_gateway_url(bad_url, allow_lan=False)
            with self.assertRaises(ValueError, msg=bad_url):
                validate_gateway_url(bad_url, allow_lan=True)

    def test_propose_bridge_round_trip_and_reproducible_run_id(self) -> None:
        from service.proposal_bridge import generate_proposal

        seen_auth: list[str | None] = []
        seen_models: list[str] = []
        call_counter = {"n": 0}

        class FakeHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                seen_auth.append(self.headers.get("Authorization"))
                seen_models.append(body.get("model", ""))
                call_counter["n"] += 1
                idx = call_counter["n"]
                # Produce distinct candidates across sampling calls
                candidate = (
                    "Revised synthetic passage retaining 5 kg and 12% change."
                    if idx % 2 == 1
                    else "Alternative rewritten passage retaining 5 kg and 12% change."
                )
                payload = {
                    "id": f"chatcmpl-{idx}",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": candidate}}],
                }
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format, *args):
                return

        server, base_url = _start_fake_openai_server(FakeHandler)
        old_key = os.environ.get("LOCAL_LLM_API_KEY")
        os.environ["LOCAL_LLM_API_KEY"] = "secret-local-token-xyz"
        try:
            original = "Initial synthetic paragraph retaining 5 kg and 12% change."
            res1 = generate_proposal(
                text=original,
                base_url=base_url,
                model="test-local-model",
                n_candidates=2,
                seed=7,
                temperature=0.4,
            )
            res2 = generate_proposal(
                text=original,
                base_url=base_url,
                model="test-local-model",
                n_candidates=2,
                seed=7,
                temperature=0.4,
            )

            self.assertEqual(seen_auth[0], "Bearer secret-local-token-xyz")
            self.assertTrue(all(m == "test-local-model" for m in seen_models))
            self.assertEqual(res1["model"], "test-local-model")
            self.assertEqual(res1["original"], original)
            self.assertEqual(
                res1["candidate"],
                "Revised synthetic passage retaining 5 kg and 12% change.",
            )
            self.assertRegex(res1["generation_run_id"], r"^[0-9a-f]{64}$")
            self.assertEqual(res1["generation_run_id"], res2["generation_run_id"])
            self.assertGreaterEqual(res1["candidates_count"], 1)
            self.assertIsInstance(res1["dropped_count"], int)
            self.assertEqual(
                "".join(op["original_text"] for op in res1["ops"]),
                original,
            )
            self.assertEqual(
                "".join(op["candidate_text"] for op in res1["ops"]),
                res1["candidate"],
            )

            panel = res1["panel"]
            self.assertEqual(len(panel["axes"]), 6)
            self.assertEqual(
                [a["status"] for a in panel["axes"]],
                ["not_available", "not_available", "ok", "not_available", "not_available", "ok"],
            )
            self.assertIn("docs/methods/llm-not-final-judge.md", panel["methods"])
            serialized = json.dumps(res1)
            self.assertIsNone(FORBIDDEN_I8_KEY_RE.search(serialized))
            self.assertNotIn("secret-local-token-xyz", serialized)
        finally:
            if old_key is None:
                os.environ.pop("LOCAL_LLM_API_KEY", None)
            else:
                os.environ["LOCAL_LLM_API_KEY"] = old_key
            server.shutdown()
            server.server_close()

    def test_cli_round_trip_and_sanitized_errors(self) -> None:
        class EmptyHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                raw = json.dumps({"choices": [{"message": {"content": "   "}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format, *args):
                return

        server, base_url = _start_fake_openai_server(EmptyHandler)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        env["LOCAL_LLM_API_KEY"] = "do-not-leak-api-key-999"
        try:
            # 1. Public URL refused without leaking private text or API key
            proc_bad_url = subprocess.run(
                [sys.executable, "-m", "service.proposal_bridge"],
                input=json.dumps({
                    "text": "PRIVATE_CANARY_TEXT_XYZ",
                    "base_url": "https://api.openai.com/v1",
                    "model": "test-model",
                }),
                text=True,
                capture_output=True,
                cwd=str(REPO_ROOT),
                env=env,
                timeout=15,
            )
            self.assertNotEqual(proc_bad_url.returncode, 0)
            self.assertNotIn("PRIVATE_CANARY_TEXT_XYZ", proc_bad_url.stderr)
            self.assertNotIn("do-not-leak-api-key-999", proc_bad_url.stderr)

            # 2. Empty LLM response fails cleanly without leaking private text or API key
            proc_empty = subprocess.run(
                [sys.executable, "-m", "service.proposal_bridge"],
                input=json.dumps({
                    "text": "PRIVATE_CANARY_TEXT_XYZ",
                    "base_url": base_url,
                    "model": "test-model",
                    "n_candidates": 1,
                }),
                text=True,
                capture_output=True,
                cwd=str(REPO_ROOT),
                env=env,
                timeout=15,
            )
            self.assertNotEqual(proc_empty.returncode, 0)
            self.assertNotIn("PRIVATE_CANARY_TEXT_XYZ", proc_empty.stderr)
            self.assertNotIn("do-not-leak-api-key-999", proc_empty.stderr)
        finally:
            server.shutdown()
            server.server_close()

    def test_multi_candidate_vf08_vf09_output(self) -> None:
        from service.proposal_bridge import generate_proposal

        call_counter = {"n": 0}
        distinct_candidates = [
            "Revised synthetic passage retaining 5 kg and 12% change.",
            "Alternative rewritten passage retaining 5 kg and 12% change.",
            "Concise updated paragraph retaining 5 kg and 12% change.",
        ]

        class MultiHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                idx = call_counter["n"]
                call_counter["n"] += 1
                candidate = distinct_candidates[idx % len(distinct_candidates)]
                payload = {
                    "id": f"chatcmpl-multi-{idx}",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": candidate}}],
                }
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format, *args):
                return

        server, base_url = _start_fake_openai_server(MultiHandler)
        try:
            original = "Initial synthetic paragraph retaining 5 kg and 12% change."
            res = generate_proposal(
                text=original,
                base_url=base_url,
                model="test-local-model",
                n_candidates=3,
                seed=7,
                temperature=0.4,
            )

            self.assertIn("candidates", res)
            self.assertIn("hidden_count", res)
            self.assertIn("ordering_note", res)

            candidates = res["candidates"]
            self.assertIsInstance(candidates, list)
            self.assertGreaterEqual(len(candidates), 2)
            self.assertEqual(len(candidates), res["candidates_count"])
            self.assertEqual(res["hidden_count"], 0)
            self.assertIsInstance(res["ordering_note"], str)
            self.assertIn("not a verdict", res["ordering_note"].lower())

            for expected_idx, item in enumerate(candidates):
                self.assertEqual(item["index"], expected_idx)
                self.assertIsInstance(item["text"], str)
                self.assertTrue(item["text"].strip())
                self.assertEqual("".join(op["original_text"] for op in item["ops"]), original)
                self.assertEqual("".join(op["candidate_text"] for op in item["ops"]), item["text"])
                self.assertEqual(len(item["panel"]["axes"]), 6)
                self.assertIs(item["hidden"], False)
                self.assertIsNone(item["filterReason"])

            self.assertEqual(res["candidate"], candidates[0]["text"])
            self.assertEqual(res["ops"], candidates[0]["ops"])
            self.assertEqual(res["panel"], candidates[0]["panel"])
            self.assertIsNone(FORBIDDEN_I8_KEY_RE.search(json.dumps(res)))
        finally:
            server.shutdown()
            server.server_close()

    def test_vf08_hidden_candidate_propagation(self) -> None:
        from service.proposal_bridge import generate_proposal
        from service.proposal_filter import (
            HIDDEN_REASON_MEANING,
            FilteredCandidate,
            FilteredProposal,
        )

        call_counter = {"n": 0}
        distinct_candidates = [
            "First candidate that fails meaning filter with 5 kg.",
            "Second candidate that stays visible with 5 kg.",
        ]

        class TwoCandidateHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                idx = call_counter["n"]
                call_counter["n"] += 1
                candidate = distinct_candidates[idx % len(distinct_candidates)]
                payload = {
                    "id": f"chatcmpl-vf08-{idx}",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": candidate}}],
                }
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format, *args):
                return

        def fake_filter_candidates(candidates, panels, *, threshold=0.8, **kwargs):
            # Mark candidate 0 hidden and candidate 1 visible to verify visible-first ordering
            # and top-level selection of the first visible candidate.
            hidden_item = FilteredCandidate(
                index=0,
                text=candidates[0],
                panel=panels[0],
                hidden=True,
                reason=HIDDEN_REASON_MEANING,
            )
            visible_item = FilteredCandidate(
                index=1,
                text=candidates[1],
                panel=panels[1],
                hidden=False,
                reason=None,
            )
            return FilteredProposal(
                visible=(visible_item,),
                hidden=(hidden_item,),
                hidden_count=1,
                gate_active=True,
                threshold=threshold,
            )

        server, base_url = _start_fake_openai_server(TwoCandidateHandler)
        try:
            original = "Initial synthetic paragraph with 5 kg."
            with mock.patch("service.proposal_bridge.filter_candidates", side_effect=fake_filter_candidates):
                res = generate_proposal(
                    text=original,
                    base_url=base_url,
                    model="test-local-model",
                    n_candidates=2,
                    seed=7,
                    temperature=0.4,
                )

            self.assertEqual(res["hidden_count"], 1)
            candidates = res["candidates"]
            self.assertEqual(len(candidates), 2)
            # Visible candidate comes first, hidden candidate follows
            self.assertEqual(candidates[0]["index"], 0)
            self.assertEqual(candidates[0]["text"], distinct_candidates[1])
            self.assertIs(candidates[0]["hidden"], False)
            self.assertIsNone(candidates[0]["filterReason"])

            self.assertEqual(candidates[1]["index"], 1)
            self.assertEqual(candidates[1]["text"], distinct_candidates[0])
            self.assertIs(candidates[1]["hidden"], True)
            self.assertEqual(candidates[1]["filterReason"], HIDDEN_REASON_MEANING)

            # Top-level candidate/ops/panel matches the first visible candidate
            self.assertEqual(res["candidate"], candidates[0]["text"])
            self.assertEqual(res["ops"], candidates[0]["ops"])
            self.assertEqual(res["panel"], candidates[0]["panel"])
            self.assertIsNone(FORBIDDEN_I8_KEY_RE.search(json.dumps(res)))
        finally:
            server.shutdown()
            server.server_close()

    def test_iter_exemplars_jsonl_streaming_and_fail_closed(self) -> None:
        import tempfile
        from service.proposal_bridge import iter_exemplars_jsonl

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            valid_file = tmp / "exemplars.jsonl"
            valid_file.write_text(
                "\n".join([
                    json.dumps({
                        "id": "ex-1",
                        "document_id": "doc-other-1",
                        "section_type": "methods",
                        "move": "context",
                        "text": "Other document exemplar one.",
                    }),
                    "",
                    "   ",
                    json.dumps({
                        "id": "ex-2",
                        "document_id": "doc-other-2",
                        "section_type": "methods",
                        "move": "context",
                        "text": "Other document exemplar two.",
                    }),
                ]) + "\n",
                encoding="utf-8",
            )

            loaded = list(iter_exemplars_jsonl(valid_file))
            self.assertEqual([e.id for e in loaded], ["ex-1", "ex-2"])
            self.assertEqual(loaded[0].document_id, "doc-other-1")
            self.assertEqual(loaded[1].text, "Other document exemplar two.")

            # Missing file fails closed
            with self.assertRaises(ValueError):
                list(iter_exemplars_jsonl(tmp / "missing.jsonl"))

            # Symlink fails closed
            link_path = tmp / "link.jsonl"
            link_path.symlink_to(valid_file)
            with self.assertRaises(ValueError):
                list(iter_exemplars_jsonl(link_path))

            # Directory (non-regular) fails closed
            with self.assertRaises(ValueError):
                list(iter_exemplars_jsonl(tmp))

            # Oversized file fails closed
            with self.assertRaises(ValueError):
                list(iter_exemplars_jsonl(valid_file, max_bytes=32))

            # Malformed JSON line fails closed
            bad_json = tmp / "bad-json.jsonl"
            bad_json.write_text("{not-valid-json\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                list(iter_exemplars_jsonl(bad_json))

            # Missing/empty required string field fails closed
            bad_field = tmp / "bad-field.jsonl"
            bad_field.write_text(
                json.dumps({
                    "id": "ex-bad",
                    "document_id": "   ",
                    "section_type": "methods",
                    "move": "context",
                    "text": "Some text.",
                }) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                list(iter_exemplars_jsonl(bad_field))

    def test_ge02_exemplar_conditioning_excludes_current_document_and_changes_run_id(self) -> None:
        import tempfile
        from service.proposal_bridge import generate_proposal

        seen_prompts: list[str] = []
        call_counter = {"n": 0}

        class CaptureHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                msgs = body.get("messages") or []
                seen_prompts.append(msgs[-1]["content"] if msgs else "")
                call_counter["n"] += 1
                candidate = f"Revised synthetic passage variant {call_counter['n']}."
                raw = json.dumps({
                    "id": f"chatcmpl-ge02-{call_counter['n']}",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": candidate}}],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format, *args):
                return

        server, base_url = _start_fake_openai_server(CaptureHandler)
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                ex_path = Path(tmpdir) / "exemplars.jsonl"
                ex_path.write_text(
                    "\n".join([
                        json.dumps({
                            "id": "ex-same-doc-decoy",
                            "document_id": "doc-current",
                            "section_type": "methods",
                            "move": "context",
                            "text": "DECOY_SAME_DOC_EXEMPLAR_MUST_NEVER_APPEAR",
                        }),
                        json.dumps({
                            "id": "ex-other-1",
                            "document_id": "doc-other-a",
                            "section_type": "methods",
                            "move": "context",
                            "text": "OTHER_DOC_EXEMPLAR_ALPHA",
                        }),
                        json.dumps({
                            "id": "ex-wrong-move",
                            "document_id": "doc-other-b",
                            "section_type": "methods",
                            "move": "finding",
                            "text": "WRONG_MOVE_EXEMPLAR",
                        }),
                        json.dumps({
                            "id": "ex-other-2",
                            "document_id": "doc-other-c",
                            "section_type": "methods",
                            "move": "context",
                            "text": "OTHER_DOC_EXEMPLAR_BETA",
                        }),
                    ]) + "\n",
                    encoding="utf-8",
                )

                original = "Initial synthetic paragraph retaining 5 kg."
                # Baseline without exemplars (backward compatibility)
                res_plain = generate_proposal(
                    text=original,
                    base_url=base_url,
                    model="test-local-model",
                    n_candidates=1,
                    seed=7,
                    document_id="doc-current",
                    section_type="methods",
                    move="context",
                )
                self.assertEqual(res_plain["exemplar_ids"], [])

                # Conditioned with exemplars
                res_cond = generate_proposal(
                    text=original,
                    base_url=base_url,
                    model="test-local-model",
                    n_candidates=1,
                    seed=7,
                    document_id="doc-current",
                    section_type="methods",
                    move="context",
                    exemplars_path=ex_path,
                    exemplar_limit=3,
                )
                self.assertEqual(res_cond["exemplar_ids"], ["ex-other-1", "ex-other-2"])
                self.assertNotIn("ex-same-doc-decoy", res_cond["exemplar_ids"])
                self.assertRegex(res_cond["generation_run_id"], r"^[0-9a-f]{64}$")
                self.assertNotEqual(res_cond["generation_run_id"], res_plain["generation_run_id"])

                cond_prompt = seen_prompts[-1]
                self.assertIn("OTHER_DOC_EXEMPLAR_ALPHA", cond_prompt)
                self.assertIn("OTHER_DOC_EXEMPLAR_BETA", cond_prompt)
                self.assertNotIn("DECOY_SAME_DOC_EXEMPLAR_MUST_NEVER_APPEAR", cond_prompt)
                self.assertNotIn("WRONG_MOVE_EXEMPLAR", cond_prompt)
        finally:
            server.shutdown()
            server.server_close()

    def test_ge01_neighbour_context_included_in_prompt(self) -> None:
        from service.proposal_bridge import generate_proposal

        seen_prompts: list[str] = []

        class CaptureHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                msgs = body.get("messages") or []
                seen_prompts.append(msgs[-1]["content"] if msgs else "")
                raw = json.dumps({
                    "id": "chatcmpl-ge01-1",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Revised core passage."}}],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format, *args):
                return

        server, base_url = _start_fake_openai_server(CaptureHandler)
        try:
            res = generate_proposal(
                text="Core synthetic passage.",
                base_url=base_url,
                model="test-local-model",
                n_candidates=1,
                seed=7,
                neighbours_before=["Preceding context sentence."],
                neighbours_after=["Following context sentence."],
            )
            self.assertEqual(res["exemplar_ids"], [])
            self.assertEqual(len(seen_prompts), 1)
            self.assertIn("Preceding context sentence.", seen_prompts[0])
            self.assertIn("Following context sentence.", seen_prompts[0])

            # Validation rejects >5 neighbours per side
            with self.assertRaises(ValueError):
                generate_proposal(
                    text="Core synthetic passage.",
                    base_url=base_url,
                    model="test-local-model",
                    n_candidates=1,
                    neighbours_before=["n"] * 6,
                )
        finally:
            server.shutdown()
            server.server_close()

    def test_signals_context_forwarding_and_validation(self) -> None:
        from analysis.signal_contract import (
            SignalProvenance,
            build_signal_v2,
            format_signals_for_llm_context,
        )
        from service.proposal_bridge import generate_proposal

        seen_prompts: list[str] = []

        class CaptureHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                msgs = body.get("messages") or []
                seen_prompts.append(msgs[-1]["content"] if msgs else "")
                raw = json.dumps({
                    "id": "chatcmpl-sig-1",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Revised passage with 5 kg."}}],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format, *args):
                return

        sig = build_signal_v2(
            node_id="p0",
            level="block",
            kind="source_coverage",
            subkind="unaddressed_source_item",
            label="Unaddressed source item",
            confidence=0.82,
            method_ref="docs/architecture.md#54",
            layer="provisional",
            computed_at="2026-12-28T00:00:00Z",
            provenance=SignalProvenance(basis="llm-built", expert_count=0),
            observation="Source item S-1 not mentioned in current block.",
            section_id="sec-1",
            section_heading="Methods",
            section_type="methods",
        )
        envelope = format_signals_for_llm_context([sig])

        server, base_url = _start_fake_openai_server(CaptureHandler)
        try:
            res_plain = generate_proposal(
                text="Initial synthetic paragraph with 5 kg.",
                base_url=base_url,
                model="test-local-model",
                n_candidates=1,
            )
            res_with_sig = generate_proposal(
                text="Initial synthetic paragraph with 5 kg.",
                base_url=base_url,
                model="test-local-model",
                n_candidates=1,
                signals_context=envelope,
            )
            self.assertEqual(len(seen_prompts), 2)
            self.assertNotIn("stw.signal/v2", seen_prompts[0])
            self.assertIn("stw.signal/v2", seen_prompts[1])
            self.assertIn("Unaddressed source item", seen_prompts[1])
            self.assertNotEqual(res_plain["generation_run_id"], res_with_sig["generation_run_id"])
            self.assertIsNone(FORBIDDEN_I8_KEY_RE.search(json.dumps(res_with_sig)))

            # Non-mapping rejected
            with self.assertRaises((TypeError, ValueError)):
                generate_proposal(
                    text="Initial synthetic paragraph.",
                    base_url=base_url,
                    model="test-local-model",
                    n_candidates=1,
                    signals_context=["not-a-mapping"],  # type: ignore[arg-type]
                )

            # Oversized (> 64 KiB) rejected
            with self.assertRaises(ValueError):
                generate_proposal(
                    text="Initial synthetic paragraph.",
                    base_url=base_url,
                    model="test-local-model",
                    n_candidates=1,
                    signals_context={"blob": "x" * (65 * 1024)},
                )
        finally:
            server.shutdown()
            server.server_close()

    def test_dedup_cutoff_and_custom_embedder_injection(self) -> None:
        from service.proposal_bridge import generate_proposal
        from service.vectors import Level, LevelVector

        call_counter = {"n": 0}
        replies = ["Candidate alpha.", "Candidate near-alpha."]

        class TwoReplyHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                idx = call_counter["n"]
                call_counter["n"] += 1
                raw = json.dumps({
                    "id": f"chatcmpl-dedup-{idx}",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": replies[idx % 2]}}],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format, *args):
                return

        embed_calls: list[list[str]] = []

        def custom_embedder(texts: list[str]) -> list[LevelVector]:
            embed_calls.append(list(texts))
            # Cosine similarity ~ 0.980: dropped at cutoff=0.95, kept at cutoff=0.990
            vecs = [
                LevelVector(Level.BLOCK, (1.0, 0.0)),
                LevelVector(Level.BLOCK, (0.98, 0.198997487421324)),
            ]
            return [vecs[i % 2] for i in range(len(texts))]

        server, base_url = _start_fake_openai_server(TwoReplyHandler)
        try:
            res_strict = generate_proposal(
                text="Original text.",
                base_url=base_url,
                model="test-local-model",
                n_candidates=2,
                dedup_cutoff=0.95,
                embedder=custom_embedder,
            )
            self.assertEqual(res_strict["candidates_count"], 1)
            self.assertEqual(res_strict["dropped_count"], 1)

            res_bge = generate_proposal(
                text="Original text.",
                base_url=base_url,
                model="test-local-model",
                n_candidates=2,
                dedup_cutoff=0.990,
                embedder=custom_embedder,
            )
            self.assertEqual(res_bge["candidates_count"], 2)
            self.assertEqual(res_bge["dropped_count"], 0)
            self.assertEqual(len(embed_calls), 2)

            for bad_cutoff in (0.0, -0.5, 1.01, float("nan"), float("inf"), True):
                with self.subTest(bad_cutoff=bad_cutoff), self.assertRaises((ValueError, TypeError)):
                    generate_proposal(
                        text="Original text.",
                        base_url=base_url,
                        model="test-local-model",
                        n_candidates=1,
                        dedup_cutoff=bad_cutoff,  # type: ignore[arg-type]
                    )
            with self.assertRaises((TypeError, ValueError)):
                generate_proposal(
                    text="Original text.",
                    base_url=base_url,
                    model="test-local-model",
                    n_candidates=1,
                    embedder="not-callable",  # type: ignore[arg-type]
                )
        finally:
            server.shutdown()
            server.server_close()

    def test_axis_builders_default_off_and_vf02_contra_veto_hidden_filtering(self) -> None:
        import tempfile
        from analysis.entailment import LABEL_ENTAILS, EntailmentResult
        from service.meaning_check import MEANING_AXIS, meaning_axis_entry
        from service.proposal_bridge import generate_proposal
        from service.proposal_filter import HIDDEN_REASON_MEANING

        call_counter = {"n": 0}
        replies = [
            "First candidate with subtle contradiction retaining 5 kg.",
            "Second clean candidate retaining 5 kg.",
        ]

        class TwoReplyHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                idx = call_counter["n"]
                call_counter["n"] += 1
                raw = json.dumps({
                    "id": f"chatcmpl-vf02-{idx}",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": replies[idx % 2]}}],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format, *args):
                return

        server, base_url = _start_fake_openai_server(TwoReplyHandler)
        try:
            # Default OFF (I6): Meaning preserved stays not_available
            res_default = generate_proposal(
                text="Original paragraph retaining 5 kg.",
                base_url=base_url,
                model="test-local-model",
                n_candidates=2,
            )
            meaning_axes = [
                axis
                for axis in res_default["panel"]["axes"]
                if axis["axis"] == MEANING_AXIS
            ]
            self.assertEqual(meaning_axes[0]["status"], "not_available")
            self.assertEqual(res_default["hidden_count"], 0)

            # Opted-in VF-02 contra_veto with passed G-08 triggers filter_candidates hidden filtering
            with tempfile.TemporaryDirectory() as tmpdir:
                results_dir = Path(tmpdir)
                (results_dir / "G-08.md").write_text(
                    "# Gate G-08\n\n## Verdict\n\npassed\n",
                    encoding="utf-8",
                )

                def fake_nli(premise: str, hypothesis: str) -> EntailmentResult:
                    if "subtle contradiction" in premise or "subtle contradiction" in hypothesis:
                        return EntailmentResult(LABEL_ENTAILS, 0.80, 0.00, 0.20, "borderline contra")
                    return EntailmentResult(LABEL_ENTAILS, 0.94, 0.04, 0.02, "clean")

                builders = {
                    MEANING_AXIS: lambda orig, cand: meaning_axis_entry(
                        orig,
                        cand,
                        entailment_fn=fake_nli,
                        results_dir=results_dir,
                        contra_veto=0.15,
                    )
                }
                res_veto = generate_proposal(
                    text="Original paragraph retaining 5 kg.",
                    base_url=base_url,
                    model="test-local-model",
                    n_candidates=2,
                    axis_builders=builders,
                    results_dir=results_dir,
                )
                self.assertEqual(res_veto["hidden_count"], 1)
                self.assertEqual(len(res_veto["candidates"]), 2)
                self.assertEqual(res_veto["candidates"][0]["text"], replies[1])
                self.assertIs(res_veto["candidates"][0]["hidden"], False)
                self.assertEqual(res_veto["candidates"][1]["text"], replies[0])
                self.assertIs(res_veto["candidates"][1]["hidden"], True)
                self.assertEqual(res_veto["candidates"][1]["filterReason"], HIDDEN_REASON_MEANING)
                self.assertIsNone(FORBIDDEN_I8_KEY_RE.search(json.dumps(res_veto)))
        finally:
            server.shutdown()
            server.server_close()

    def test_ge05_sse_streaming_thought_suppression_error_sanitization_and_ndjson_cli(self) -> None:
        from service.proposal_bridge import generate_proposal

        seen_stream_flags: list[bool] = []
        mode = {"value": "ok"}

        class SSEHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                seen_stream_flags.append(bool(body.get("stream")))
                if mode["value"] == "error500":
                    err_body = b"internal error echoing PRIVATE_CANARY_TEXT_XYZ"
                    self.send_response(500)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(err_body)))
                    self.end_headers()
                    self.wfile.write(err_body)
                    return

                # Split <thought>...</thought> and <think>...</think> across SSE chunks
                chunks = [
                    "<tho",
                    "ught>secret reasoning ",
                    "must never leak</thou",
                    "ght>Visible ",
                    "<THINK>hidden</think>",
                    "candidate text.",
                ]
                sse_lines = [
                    f"data: {json.dumps({'choices': [{'delta': {'content': chunk}}]})}\n\n"
                    for chunk in chunks
                ]
                sse_lines.append("data: [DONE]\n\n")
                raw = "".join(sse_lines).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format, *args):
                return

        server, base_url = _start_fake_openai_server(SSEHandler)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        env["LOCAL_LLM_API_KEY"] = "secret-stream-key-777"
        try:
            # 1. Python API with on_token streams visible tokens only
            streamed: list[tuple[int, str]] = []
            res = generate_proposal(
                text="Original text.",
                base_url=base_url,
                model="test-stream-model",
                n_candidates=1,
                on_token=lambda idx, delta: streamed.append((idx, delta)),
            )
            self.assertEqual(seen_stream_flags, [True])
            self.assertEqual(res["candidate"], "Visible candidate text.")
            joined_tokens = "".join(delta for _, delta in streamed)
            self.assertEqual(joined_tokens.strip(), "Visible candidate text.")
            self.assertNotIn("secret reasoning", joined_tokens)
            self.assertNotIn("hidden", joined_tokens)
            self.assertNotIn("<thought>", joined_tokens)
            self.assertNotIn("<THINK>", joined_tokens)

            # 2. CLI --stream-ndjson emits token lines followed by final result line
            proc = subprocess.run(
                [sys.executable, "-m", "service.proposal_bridge", "--stream-ndjson"],
                input=json.dumps({
                    "text": "Original text.",
                    "base_url": base_url,
                    "model": "test-stream-model",
                    "n_candidates": 1,
                }),
                text=True,
                capture_output=True,
                cwd=str(REPO_ROOT),
                env=env,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            lines = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
            self.assertGreaterEqual(len(lines), 2)
            token_events = [ev for ev in lines[:-1] if ev.get("type") == "token"]
            self.assertEqual(len(token_events), len(lines) - 1)
            self.assertEqual(
                "".join(ev["delta"] for ev in token_events).strip(),
                "Visible candidate text.",
            )
            self.assertTrue(all(ev["candidate_index"] == 0 for ev in token_events))
            self.assertEqual(lines[-1]["type"], "result")
            self.assertEqual(lines[-1]["result"]["candidate"], "Visible candidate text.")

            # 3. HTTP 500 error in streaming mode is sanitized (no prompt or API key leak)
            mode["value"] = "error500"
            proc_err = subprocess.run(
                [sys.executable, "-m", "service.proposal_bridge", "--stream-ndjson"],
                input=json.dumps({
                    "text": "PRIVATE_CANARY_TEXT_XYZ",
                    "base_url": base_url,
                    "model": "test-stream-model",
                    "n_candidates": 1,
                }),
                text=True,
                capture_output=True,
                cwd=str(REPO_ROOT),
                env=env,
                timeout=15,
            )
            self.assertNotEqual(proc_err.returncode, 0)
            self.assertIn("llm_http_error: HTTP 500", proc_err.stderr)
            self.assertNotIn("PRIVATE_CANARY_TEXT_XYZ", proc_err.stderr)
            self.assertNotIn("secret-stream-key-777", proc_err.stderr)
        finally:
            server.shutdown()
            server.server_close()

    def test_clean_subprocess_i9_import_hygiene(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        code = (
            "import sys\n"
            "import service.meaning_check\n"
            "import generation.propose\n"
            "import service.proposal_bridge\n"
            "forbidden = {'torch', 'transformers', 'numpy', 'onnxruntime'}\n"
            "loaded = sorted(m for m in forbidden if m in sys.modules)\n"
            "assert not loaded, f'forbidden heavy modules loaded: {loaded}'\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            text=True,
            capture_output=True,
            cwd=str(REPO_ROOT),
            env=env,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_prefer_support_preserved_ordering_default_off_and_opt_in(self) -> None:
        from service.proposal_bridge import generate_proposal

        call_counter = {"n": 0}
        # Candidate 0 drops 5 kg & [14]; Candidate 1 preserves both; Candidate 2 also preserves both.
        replies = [
            "First rewrite that omits the numeric measurement and reference.",
            "Second rewrite retaining 5 kg and citation [14] cleanly.",
            "Third rewrite also preserving 5 kg and citation [14] faithfully.",
        ]

        class ThreeReplyHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                idx = call_counter["n"]
                call_counter["n"] += 1
                raw = json.dumps({
                    "id": f"chatcmpl-sup-{idx}",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": replies[idx % 3]}}],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format, *args):
                return

        server, base_url = _start_fake_openai_server(ThreeReplyHandler)
        try:
            original = "Original sentence reporting 5 kg mass in [14]."
            # Default OFF: keeps candidate 0 first even though it dropped support tokens
            call_counter["n"] = 0
            res_default = generate_proposal(
                text=original,
                base_url=base_url,
                model="test-local-model",
                n_candidates=3,
                dedup_cutoff=0.99,
            )
            self.assertEqual(res_default["candidate"], replies[0])
            self.assertEqual([c["text"] for c in res_default["candidates"]], replies)

            # Opt-in prefer_support_preserved=True: orders preserved candidates ahead while
            # keeping relative order within preserved (1, 2) and unpreserved (0) groups
            call_counter["n"] = 0
            res_pref = generate_proposal(
                text=original,
                base_url=base_url,
                model="test-local-model",
                n_candidates=3,
                dedup_cutoff=0.99,
                prefer_support_preserved=True,
            )
            self.assertEqual(res_pref["candidate"], replies[1])
            self.assertEqual(
                [c["text"] for c in res_pref["candidates"]],
                [replies[1], replies[2], replies[0]],
            )
            self.assertEqual([c["index"] for c in res_pref["candidates"]], [0, 1, 2])
            self.assertIsNone(FORBIDDEN_I8_KEY_RE.search(json.dumps(res_pref)))

            # Non-bool prefer_support_preserved rejected
            with self.assertRaises(ValueError):
                generate_proposal(
                    text=original,
                    base_url=base_url,
                    model="test-local-model",
                    n_candidates=1,
                    prefer_support_preserved="yes",  # type: ignore[arg-type]
                )
        finally:
            server.shutdown()
            server.server_close()

    def test_prompt_format_default_legacy_json_opt_in_structured_text_and_validation(self) -> None:
        from service.proposal_bridge import generate_proposal

        seen_prompts: list[str] = []

        class CaptureHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                msgs = body.get("messages") or []
                seen_prompts.append(msgs[-1]["content"] if msgs else "")
                raw = json.dumps({
                    "id": "chatcmpl-pf-1",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Revised core passage retaining 5 kg."}}],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format, *args):
                return

        server, base_url = _start_fake_openai_server(CaptureHandler)
        try:
            res_default = generate_proposal(
                text="Core synthetic passage retaining 5 kg.",
                base_url=base_url,
                model="test-local-model",
                n_candidates=1,
                neighbours_before=["Before context sentence."],
                neighbours_after=["After context sentence."],
            )
            res_structured = generate_proposal(
                text="Core synthetic passage retaining 5 kg.",
                base_url=base_url,
                model="test-local-model",
                n_candidates=1,
                neighbours_before=["Before context sentence."],
                neighbours_after=["After context sentence."],
                prompt_format="structured_text",
            )
            self.assertEqual(len(seen_prompts), 2)
            # Default remains legacy JSON
            self.assertIn('"passage":', seen_prompts[0])
            self.assertNotIn("<target_passage>", seen_prompts[0])
            # Opt-in structured_text uses delimited tags
            self.assertIn("<surrounding_context>", seen_prompts[1])
            self.assertIn("<target_passage>\nCore synthetic passage retaining 5 kg.\n</target_passage>", seen_prompts[1])
            self.assertNotIn('"passage":', seen_prompts[1])
            self.assertNotEqual(res_default["generation_run_id"], res_structured["generation_run_id"])

            # Invalid prompt_format fails closed before calling LLM
            for bad_fmt in ("plain", "", None, 42):
                with self.subTest(bad_fmt=bad_fmt), self.assertRaises(ValueError):
                    generate_proposal(
                        text="Core synthetic passage retaining 5 kg.",
                        base_url=base_url,
                        model="test-local-model",
                        n_candidates=1,
                        prompt_format=bad_fmt,  # type: ignore[arg-type]
                    )
            self.assertEqual(len(seen_prompts), 2)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
