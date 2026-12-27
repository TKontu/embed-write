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


if __name__ == "__main__":
    unittest.main()
