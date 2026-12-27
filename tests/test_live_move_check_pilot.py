"""Offline TDD unit tests for VF-01 live public-OOD move-check pilot (R313/A783).

All tests run strictly offline with zero network calls, zero private corpus data,
and zero heavy ML dependencies (no onnxruntime/numpy/torch), using deterministic
fake fast classifiers and fake HTTP transports.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path
from typing import Any

from scripts import lint_no_aggregate
from service import live_move_check_pilot as pilot
from service.move_check import LAYER_CONFIRMED, LAYER_PROVISIONAL, MovePrediction

_FORBIDDEN_TOP_LEVEL_IMPORTS = frozenset(
    {"numpy", "torch", "transformers", "onnxruntime", "lmdb", "requests", "httpx"}
)

_SYNTHETIC_SENTENCES: tuple[tuple[str, str, str, str], ...] = (
    # (node_id, doc_id, label, text)
    (
        "docA__s0",
        "arxiv_cs__docA",
        "provide_background_or_context",
        "SYNTH_UNIQUE_BG_A0: Distributed queues decouple producers from consumers.",
    ),
    (
        "docA__s1",
        "arxiv_cs__docA",
        "describe_method_or_procedure",
        "SYNTH_UNIQUE_METHOD_A1: Each worker pulls one bounded job per poll cycle.",
    ),
    (
        "docA__s2",
        "arxiv_cs__docA",
        "report_finding_or_observation",
        "SYNTH_UNIQUE_FIND_A2: Median latency remained 4.2 ms across 500 trials.",
    ),
    (
        "docA__s3",
        "arxiv_cs__docA",
        "state_limitation_or_caveat",
        "SYNTH_UNIQUE_LIM_A3: Measurements excluded burst traffic above 10 kHz.",
    ),
    (
        "docB__s0",
        "arxiv_stat__docB",
        "provide_background_or_context",
        "SYNTH_UNIQUE_BG_B0: Prior surveys compared batch and streaming pipelines.",
    ),
    (
        "docB__s1",
        "arxiv_stat__docB",
        "describe_method_or_procedure",
        "SYNTH_UNIQUE_METHOD_B1: We stratified observations by calendar quarter.",
    ),
    (
        "docB__s2",
        "arxiv_stat__docB",
        "report_finding_or_observation",
        "SYNTH_UNIQUE_FIND_B2: Variance dropped by 18 percent after normalization.",
    ),
    (
        "docB__s3",
        "arxiv_stat__docB",
        "state_limitation_or_caveat",
        "SYNTH_UNIQUE_LIM_B3: Sparse categories had fewer than twelve records.",
    ),
    (
        "docC__s0",
        "gutenberg_essays__docC",
        "provide_background_or_context",
        "SYNTH_UNIQUE_BG_C0: Earlier treatises framed the question in legal terms.",
    ),
    (
        "docC__s1",
        "gutenberg_essays__docC",
        "describe_method_or_procedure",
        "SYNTH_UNIQUE_METHOD_C1: We collated three printed editions line by line.",
    ),
    (
        "docC__s2",
        "gutenberg_essays__docC",
        "report_finding_or_observation",
        "SYNTH_UNIQUE_FIND_C2: Fourteen passages differed in punctuation alone.",
    ),
    (
        "docC__s3",
        "gutenberg_essays__docC",
        "state_limitation_or_caveat",
        "SYNTH_UNIQUE_LIM_C3: Surviving marginalia cover only the second volume.",
    ),
)


class _FakeHTTPResponse:
    def __init__(self, body: bytes) -> None:
        self._buf = io.BytesIO(body)

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        self._buf.close()


def _make_chat_response(content: str) -> _FakeHTTPResponse:
    payload = {"choices": [{"message": {"content": content}}]}
    return _FakeHTTPResponse(json.dumps(payload).encode("utf-8"))


def _write_synthetic_distill_dir(base_tmp: Path, dim: int = 8) -> Path:
    distill_dir = base_tmp / "output" / "distill-synth"
    distill_dir.mkdir(parents=True, exist_ok=True)
    with (distill_dir / "documents.jsonl").open("w", encoding="utf-8") as f_doc, (
        distill_dir / "labels.jsonl"
    ).open("w", encoding="utf-8") as f_lbl, (
        distill_dir / "vectors.jsonl"
    ).open("w", encoding="utf-8") as f_vec:
        for idx, (nid, did, label, text) in enumerate(_SYNTHETIC_SENTENCES):
            f_doc.write(
                json.dumps({"node_id": nid, "document_id": did, "text": text}) + "\n"
            )
            f_lbl.write(
                json.dumps(
                    {
                        "node_id": nid,
                        "label": label,
                        "source": "llm_consensus",
                        "model_version": "synth-v1",
                        "timestamp": 1700000000.0 + idx,
                    }
                )
                + "\n"
            )
            vec = [0.0] * dim
            vec[idx % dim] = 1.0
            f_vec.write(json.dumps({"node_id": nid, "vector": vec}) + "\n")
    (distill_dir / "r313-mlp-candidate.onnx").write_bytes(b"fake-onnx")
    return distill_dir


class TestStaticInvariants(unittest.TestCase):
    def test_zero_top_level_heavy_ml_imports_i9(self) -> None:
        source_path = Path(pilot.__file__).resolve()
        tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
        top_level_modules: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_level_modules.add(alias.name.split(".", 1)[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_level_modules.add(node.module.split(".", 1)[0])
        self.assertEqual(
            top_level_modules & _FORBIDDEN_TOP_LEVEL_IMPORTS,
            set(),
            "service/live_move_check_pilot.py must not import heavy ML/HTTP libs at top level (I9)",
        )

    def test_lint_no_aggregate_clean_i8(self) -> None:
        source_path = Path(pilot.__file__).resolve()
        findings = lint_no_aggregate.findings(
            source_path.read_text(encoding="utf-8"), str(source_path)
        )
        self.assertEqual(findings, [])

    def test_fresh_process_i9_import_isolation(self) -> None:
        code = (
            "import json, sys; "
            "import service.live_move_check_pilot; "
            "present = sorted(m for m in ('torch', 'transformers', 'numpy', 'onnxruntime') if m in sys.modules); "
            "print(json.dumps(present))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(json.loads(proc.stdout.strip()), [])


class TestGatewayAndPathGuards(unittest.TestCase):
    def test_validate_gateway_url_accepts_loopback_and_rfc1918(self) -> None:
        allowed = (
            "http://127.0.0.1:9292/v1",
            "http://localhost:9292/v1/",
            "http://[::1]:9292/v1",
            "http://192.168.0.94:9292/v1",
            "http://10.1.2.3:8080/v1",
            "http://172.16.0.10:8000/v1",
        )
        for url in allowed:
            self.assertEqual(pilot.validate_gateway_url(url), url.rstrip("/"))

    def test_validate_gateway_url_rejects_remote_and_malformed(self) -> None:
        rejected = (
            "",
            "   ",
            "https://api.openai.com/v1",
            "http://8.8.8.8:9292/v1",
            "http://[::ffff:127.0.0.1]:9292/v1",
            "http://user:secret@127.0.0.1:9292/v1",
            "http://127.0.0.1:9292/v1?foo=bar",
            "http://127.0.0.1:9292/v1#frag",
            "http://127.0.0.1:9292/v1\nX-Injected: 1",
            "file:///etc/passwd",
        )
        for url in rejected:
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    pilot.validate_gateway_url(url)

    def test_no_redirect_handler_refuses_redirects(self) -> None:
        handler = pilot._NoRedirectHandler()
        req = urllib.request.Request("http://127.0.0.1:9292/v1/chat/completions")
        with self.assertRaises(ValueError):
            handler.redirect_request(
                req, None, 302, "Found", {}, "https://evil.example.com"
            )

    def test_validate_distill_dir_refuses_private_and_non_output_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for bad_name in ("corpus", "private", "test_half", "annotations", "edit_log"):
                bad_dir = root / "output" / bad_name
                bad_dir.mkdir(parents=True, exist_ok=True)
                with self.assertRaises(ValueError):
                    pilot.validate_distill_dir(bad_dir)

            non_output = root / "data" / "distill"
            non_output.mkdir(parents=True, exist_ok=True)
            with self.assertRaises(ValueError):
                pilot.validate_distill_dir(non_output)

    def test_validate_safe_out_dir_refuses_tracked_repo_paths(self) -> None:
        repo_root = Path(pilot.__file__).resolve().parents[1]
        for bad in (repo_root / "service", repo_root / "docs", repo_root / "tests"):
            with self.assertRaises(ValueError):
                pilot.validate_safe_out_dir(bad)

    def test_write_json_atomic_sets_0600_and_returns_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "summary.json"
            digest = pilot.write_json_atomic(out_file, {"count": 3, "ok": True})
            self.assertEqual(len(digest), 64)
            self.assertEqual(digest, hashlib.sha256(out_file.read_bytes()).hexdigest())
            mode = stat.S_IMODE(os.stat(out_file).st_mode)
            self.assertEqual(mode, 0o600)


class TestSlowResponseParsing(unittest.TestCase):
    def test_parse_valid_plain_and_fenced_and_think_wrapped(self) -> None:
        move, conf = pilot.parse_slow_move_response(
            '{"move": "report_finding_or_observation", "confidence": 0.87}'
        )
        self.assertEqual(move, "report_finding_or_observation")
        self.assertAlmostEqual(conf, 0.87)

        fenced = (
            "<thought>considering rhetorical role</thought>\n"
            "```json\n"
            '{"move": "describe_method_or_procedure", "confidence": 0.92}\n'
            "```"
        )
        move2, conf2 = pilot.parse_slow_move_response(fenced)
        self.assertEqual(move2, "describe_method_or_procedure")
        self.assertAlmostEqual(conf2, 0.92)

    def test_parse_rejects_malformed_and_does_not_echo_raw_text(self) -> None:
        secret_marker = "DO_NOT_ECHO_PRIVATE_MARKER_999"
        bad_payloads = (
            f"not json {secret_marker}",
            f'["list", "{secret_marker}"]',
            f'{{"move": "unknown_move_{secret_marker}", "confidence": 0.5}}',
            '{"move": "other", "confidence": true}',
            '{"move": "other", "confidence": NaN}',
            '{"move": "other", "confidence": 1.5}',
            '{"move": "other", "confidence": -0.1}',
            '{"confidence": 0.5}',
        )
        for raw in bad_payloads:
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError) as ctx:
                    pilot.parse_slow_move_response(raw)
                self.assertNotIn(secret_marker, str(ctx.exception))


class TestEndToEndOfflinePilot(unittest.TestCase):
    def test_run_pilot_offline_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            distill_dir = _write_synthetic_distill_dir(root, dim=8)
            out_dir = root / "out-pilot"

            text_to_label = {text: label for _, _, label, text in _SYNTHETIC_SENTENCES}
            fast_calls: list[str] = []

            def fake_fast_factory(_onnx_path: Path) -> Any:
                def _predict(vec: tuple[float, ...], text: str) -> MovePrediction:
                    fast_calls.append(text)
                    # Return the reference label for 3 of 4 moves, intentionally wrong on limitation
                    ref = text_to_label[text]
                    pred_move = (
                        "provide_background_or_context"
                        if ref == "state_limitation_or_caveat"
                        else ref
                    )
                    return MovePrediction(
                        move=pred_move,
                        confidence=0.78,
                        layer=LAYER_PROVISIONAL,
                        source="fake_onnx",
                    )

                return _predict

            slow_requests: list[dict[str, Any]] = []

            def fake_transport(req: urllib.request.Request) -> _FakeHTTPResponse:
                body = json.loads((req.data or b"{}").decode("utf-8"))
                slow_requests.append(body)
                prompt_text = body["messages"][0]["content"]
                # Inject 1 malformed response on call #2 to verify LY-04 fallback & error accounting
                if len(slow_requests) == 2:
                    return _make_chat_response("MALFORMED_NOT_JSON")
                for text, label in text_to_label.items():
                    if text in prompt_text:
                        return _make_chat_response(
                            json.dumps({"move": label, "confidence": 0.91})
                        )
                return _make_chat_response(
                    json.dumps({"move": "other", "confidence": 0.5})
                )

            summary = pilot.run_pilot(
                distill_dir=distill_dir,
                onnx_path=distill_dir / "r313-mlp-candidate.onnx",
                out_dir=out_dir,
                model="gemma-26b-gguf",
                base_url="http://127.0.0.1:9292/v1",
                n_same=4,
                n_cross=4,
                seed=7,
                held_out_fraction=1.0,
                fast_predictor_factory=fake_fast_factory,
                transport=fake_transport,
            )

            # Basis & zero-private / zero-cost metadata
            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(summary["cost_usd"], 0.0)
            self.assertFalse(summary["is_gate_verdict"])
            self.assertIn("LLM-built", summary["basis"])

            # Pair selection invariants
            sel = summary["selection"]
            self.assertEqual(sel["total_pairs"], 8)
            self.assertEqual(sel["same_move_pairs"], 4)
            self.assertEqual(sel["cross_move_pairs"], 4)
            self.assertEqual(sel["distinct_doc_pairs"], 8)

            # I6 default-OFF verification
            i6 = summary["i6_gate_check"]
            self.assertTrue(i6["all_not_available"])
            self.assertEqual(i6["fast_calls_under_gate"], 0)
            self.assertEqual(i6["slow_calls_under_gate"], 0)

            # LY-04 precedence & error fallback
            ly04 = summary["ly04_reconciliation"]
            self.assertEqual(ly04["confirmed_count"], 7)
            self.assertEqual(ly04["provisional_fallback_count"], 1)
            self.assertEqual(ly04["slow_parse_errors"], 1)
            self.assertTrue(ly04["confirmed_supersedes_provisional_verified"])

            # VF-07 + VF-09 multi-candidate synthetic group
            panel_rerank = summary["vf07_vf09_panel_rerank"]
            self.assertEqual(panel_rerank["ordering_kind"], "default")
            self.assertEqual(panel_rerank["criteria"], ["move_preserved", "register_fit"])
            self.assertFalse(panel_rerank["g08_gate_active"])
            self.assertEqual(panel_rerank["hidden_count"], 0)
            self.assertTrue(panel_rerank["preserved_ranked_before_not_preserved"])
            self.assertTrue(panel_rerank["i6_panel_move_axis_not_available"])

            # Counts-only summary.json on disk with 0o600 and zero raw sentence text
            summary_path = out_dir / "summary.json"
            self.assertTrue(summary_path.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(summary_path).st_mode), 0o600)
            raw_summary = summary_path.read_text(encoding="utf-8")
            for _, _, _, text in _SYNTHETIC_SENTENCES:
                self.assertNotIn(text, raw_summary)
                self.assertNotIn(text.split(":", 1)[0], raw_summary)

            # I8: no aggregate/combined/composite score key anywhere in summary.json
            def _walk_keys(obj: Any) -> list[str]:
                keys: list[str] = []
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        keys.append(str(k))
                        keys.extend(_walk_keys(v))
                elif isinstance(obj, list):
                    for item in obj:
                        keys.extend(_walk_keys(item))
                return keys

            for key in _walk_keys(json.loads(raw_summary)):
                self.assertIsNone(
                    lint_no_aggregate.NAME_RE.search(key),
                    f"Forbidden aggregate-score key found in summary.json: {key!r}",
                )


def _walk_json_keys(obj: Any) -> list[str]:
    keys: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.append(str(k))
            keys.extend(_walk_json_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.extend(_walk_json_keys(item))
    return keys


class TestModernBertTwoPhasePilot(unittest.TestCase):
    def test_score_modernbert_offline_atomic_0600_zero_text_and_path_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            distill_dir = _write_synthetic_distill_dir(root, dim=8)
            out_dir = root / "out-modernbert"
            text_to_label = {text: label for _, _, label, text in _SYNTHETIC_SENTENCES}

            def fake_scorer_factory(_model_dir: Path) -> Any:
                def _score(node_id: str, text: str) -> tuple[str, float, bool]:
                    return text_to_label[text], 0.94, True

                return _score, {
                    "device": "mock-cuda",
                    "precision": "bf16",
                    "model_version": "hf:strict_5pct:mock",
                    "model_load_seconds": 0.01,
                    "peak_vram_mb": 0.0,
                }

            result = pilot.score_modernbert(
                distill_dir=distill_dir,
                out_dir=out_dir,
                n_same=4,
                n_cross=4,
                seed=7,
                held_out_fraction=1.0,
                scorer_factory=fake_scorer_factory,
            )

            self.assertEqual(result["schema"], "vf01-modernbert-fast-scores/1")
            self.assertEqual(result["expert_count"], 0)
            self.assertEqual(result["cost_usd"], 0.0)
            self.assertFalse(result["is_gate_verdict"])
            self.assertEqual(len(result["predictions"]), 8)

            scores_path = out_dir / "modernbert_fast_scores.json"
            self.assertTrue(scores_path.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(scores_path).st_mode), 0o600)
            self.assertEqual(
                result["output"]["scores_sha256"],
                hashlib.sha256(scores_path.read_bytes()).hexdigest(),
            )

            raw_scores = scores_path.read_text(encoding="utf-8")
            for _, _, _, text in _SYNTHETIC_SENTENCES:
                self.assertNotIn(text, raw_scores)
                self.assertNotIn(text.split(":", 1)[0], raw_scores)

            for key in _walk_json_keys(json.loads(raw_scores)):
                self.assertIsNone(
                    lint_no_aggregate.NAME_RE.search(key),
                    f"Forbidden aggregate-score key in modernbert_fast_scores.json: {key!r}",
                )

            # Fail-closed tracked-repo output guard
            repo_root = Path(pilot.__file__).resolve().parents[1]
            with self.assertRaises(ValueError):
                pilot.score_modernbert(
                    distill_dir=distill_dir,
                    out_dir=repo_root / "service",
                    n_same=4,
                    n_cross=4,
                    seed=7,
                    held_out_fraction=1.0,
                    scorer_factory=fake_scorer_factory,
                )

    def test_run_pilot_modernbert_hf_paired_comparison_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            distill_dir = _write_synthetic_distill_dir(root, dim=8)
            out_dir = root / "out-modernbert-eval"
            text_to_label = {text: label for _, _, label, text in _SYNTHETIC_SENTENCES}

            # Phase 1: deterministic mock ModernBERT scorer (accurate on all 4 moves)
            def fake_scorer_factory(_model_dir: Path) -> Any:
                def _score(node_id: str, text: str) -> tuple[str, float, bool]:
                    return text_to_label[text], 0.93, True

                return _score, {
                    "device": "mock-cuda",
                    "precision": "bf16",
                    "model_version": "hf:strict_5pct:mock",
                    "model_load_seconds": 0.02,
                    "peak_vram_mb": 123.4,
                }

            score_res = pilot.score_modernbert(
                distill_dir=distill_dir,
                out_dir=out_dir,
                n_same=4,
                n_cross=4,
                seed=7,
                held_out_fraction=1.0,
                scorer_factory=fake_scorer_factory,
            )
            scores_path = Path(score_res["output"]["scores_path"])

            # Fake ONNX intentionally misses state_limitation_or_caveat
            def fake_onnx_factory(_onnx_path: Path) -> Any:
                def _predict(vec: tuple[float, ...], text: str) -> MovePrediction:
                    ref = text_to_label[text]
                    pred_move = (
                        "provide_background_or_context"
                        if ref == "state_limitation_or_caveat"
                        else ref
                    )
                    return MovePrediction(
                        move=pred_move,
                        confidence=0.72,
                        layer=LAYER_PROVISIONAL,
                        source="fake_onnx",
                    )

                return _predict

            slow_requests: list[dict[str, Any]] = []

            def fake_transport(req: urllib.request.Request) -> _FakeHTTPResponse:
                body = json.loads((req.data or b"{}").decode("utf-8"))
                slow_requests.append(body)
                prompt_text = body["messages"][0]["content"]
                # Inject 1 malformed response on call #2 to verify LY-04 fallback
                if len(slow_requests) == 2:
                    return _make_chat_response("MALFORMED_NOT_JSON")
                for text, label in text_to_label.items():
                    if text in prompt_text:
                        return _make_chat_response(
                            json.dumps({"move": label, "confidence": 0.91})
                        )
                return _make_chat_response(
                    json.dumps({"move": "other", "confidence": 0.5})
                )

            summary = pilot.run_pilot(
                distill_dir=distill_dir,
                onnx_path=distill_dir / "r313-mlp-candidate.onnx",
                out_dir=out_dir,
                model="gemma-26b-gguf",
                base_url="http://127.0.0.1:9292/v1",
                n_same=4,
                n_cross=4,
                seed=7,
                held_out_fraction=1.0,
                fast_classifier="modernbert-hf",
                modernbert_scores_path=scores_path,
                fast_predictor_factory=fake_onnx_factory,
                transport=fake_transport,
            )

            # Slow LLM must be called once per pair (8 total), shared across paired comparison
            self.assertEqual(len(slow_requests), 8)
            self.assertEqual(summary["config"]["fast_classifier"], "modernbert-hf")
            self.assertEqual(
                summary["config"]["modernbert_scores_sha256"],
                score_res["output"]["scores_sha256"],
            )

            # I6 default-OFF
            i6 = summary["i6_gate_check"]
            self.assertTrue(i6["all_not_available"])
            self.assertEqual(i6["fast_calls_under_gate"], 0)
            self.assertEqual(i6["slow_calls_under_gate"], 0)

            # LY-04 precedence & error fallback
            ly04 = summary["ly04_reconciliation"]
            self.assertEqual(ly04["confirmed_count"], 7)
            self.assertEqual(ly04["provisional_fallback_count"], 1)
            self.assertEqual(ly04["slow_parse_errors"], 1)
            self.assertTrue(ly04["confirmed_supersedes_provisional_verified"])
            self.assertTrue(ly04["no_confidence_blending_verified"])
            self.assertEqual(ly04["layers_agree_count"], 7)
            self.assertAlmostEqual(ly04["layers_agree_rate"], 1.0)

            # Paired comparison on the exact same slow verdicts
            paired = summary["paired_comparison"]
            self.assertEqual(paired["confirmed_subset_count"], 7)
            self.assertAlmostEqual(paired["modernbert_hf"]["layers_agree_rate"], 1.0)
            self.assertLess(
                paired["onnx"]["layers_agree_rate"],
                paired["modernbert_hf"]["layers_agree_rate"],
            )
            self.assertGreater(
                paired["delta_modernbert_minus_onnx"]["layers_agree_rate"], 0.0
            )
            self.assertIn("fast_vs_slow_confirmed", paired["modernbert_hf"])
            self.assertIn("fast_vs_slow_confirmed", paired["onnx"])
            self.assertAlmostEqual(
                paired["modernbert_hf"]["fast_vs_slow_confirmed"]["f1"], 1.0
            )

            # VF-07 + VF-09 rerank
            panel_rerank = summary["vf07_vf09_panel_rerank"]
            self.assertEqual(panel_rerank["ordering_kind"], "default")
            self.assertEqual(panel_rerank["criteria"], ["move_preserved", "register_fit"])
            self.assertFalse(panel_rerank["g08_gate_active"])
            self.assertTrue(panel_rerank["preserved_ranked_before_not_preserved"])
            self.assertTrue(panel_rerank["i6_panel_move_axis_not_available"])

            # 0o600 counts-only summary.json with zero raw text & zero aggregate keys
            summary_path = out_dir / "summary.json"
            self.assertTrue(summary_path.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(summary_path).st_mode), 0o600)
            raw_summary = summary_path.read_text(encoding="utf-8")
            for _, _, _, text in _SYNTHETIC_SENTENCES:
                self.assertNotIn(text, raw_summary)
                self.assertNotIn(text.split(":", 1)[0], raw_summary)
            for key in _walk_json_keys(json.loads(raw_summary)):
                self.assertIsNone(
                    lint_no_aggregate.NAME_RE.search(key),
                    f"Forbidden aggregate-score key found in summary.json: {key!r}",
                )

    def test_cli_backward_compat_and_modernbert_flags(self) -> None:
        # Backward-compatible `run` subcommand with default onnx
        args_run = pilot.parse_cli_args(["run", "--model", "gemma-26b-gguf"])
        self.assertEqual(args_run.command, "run")
        self.assertEqual(args_run.fast_classifier, "onnx")
        self.assertIsNone(args_run.modernbert_scores)

        # Direct flags without `run` subcommand (Step B invocation)
        args_direct = pilot.parse_cli_args(
            [
                "--fast-classifier",
                "modernbert-hf",
                "--modernbert-scores",
                "/tmp/modernbert_fast_scores.json",
                "--model",
                "gemma-26b-gguf",
            ]
        )
        self.assertEqual(args_direct.command, "run")
        self.assertEqual(args_direct.fast_classifier, "modernbert-hf")
        self.assertEqual(
            args_direct.modernbert_scores, Path("/tmp/modernbert_fast_scores.json")
        )

        # `score-modernbert` subcommand (Step A invocation)
        args_score = pilot.parse_cli_args(["score-modernbert", "--out", "/tmp/mb-out"])
        self.assertEqual(args_score.command, "score-modernbert")
        self.assertEqual(args_score.out, Path("/tmp/mb-out"))

        # Missing --modernbert-scores for modernbert-hf raises ValueError
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            distill_dir = _write_synthetic_distill_dir(root, dim=8)
            with self.assertRaises(ValueError):
                pilot.run_pilot(
                    distill_dir=distill_dir,
                    onnx_path=distill_dir / "r313-mlp-candidate.onnx",
                    out_dir=root / "out",
                    model="gemma-26b-gguf",
                    fast_classifier="modernbert-hf",
                    modernbert_scores_path=None,
                )


if __name__ == "__main__":
    unittest.main()
