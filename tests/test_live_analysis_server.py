"""Unit and loopback integration tests for service/live_analysis_server.py (LY-01, PT-05, D-194)."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np

from analysis.calibration import TemperatureScaling
from analysis.classifier_head import LogisticRegression, MLP
from analysis.entailment import EntailmentResult
from analysis.fast_path import DirtyNode
from analysis.fluff_pacing import SectionProfile, fit_pacing_envelope
from analysis.onnx_export import export_onnx
from analysis.signals import BANNED_WORDS, lint_non_directive_label, registered_kinds
from service.contract import node_hash
from service.live_analysis_server import (
    DEFAULT_NLI_MODEL_ID,
    SCALED_BENCH_SECTIONS,
    SYNTHETIC_BENCH_ITEMS,
    SYNTHETIC_D192_BENCH_ITEMS,
    SYNTHETIC_D192_REPEAT_PAIR,
    SYNTHETIC_D192_SOURCE_FACTS,
    SYNTHETIC_REPEAT_PAIR,
    _adapt_nli_for_contextual_density,
    _adapt_nli_for_entailment_result,
    build_live_analysis_service,
    build_parser,
    build_scaled_bench_items,
    embed_source_facts,
    load_local_nli_scorer,
    load_mark_onnx_heads,
    load_pacing_envelope,
    load_source_facts_specs,
    main,
    make_contextual_density_detector,
    make_cross_section_consistency_detector,
    make_hash_stub_embedder,
    make_marks_onnx_detector,
    make_objective_redundancy_detector,
    make_onnx_move_classifier,
    make_section_pacing_detector,
    make_source_coverage_detector,
    run_benchmark,
    validate_safe_out_path,
)
from service.network_guard import NetworkGuardError

REPO = Path(__file__).resolve().parents[1]


def _export_tiny_onnx(path: Path, dim: int = 16) -> Path:
    """Export a tiny deterministic LogisticRegression ONNX model for unit tests."""
    rng = np.random.default_rng(7)
    labels = ["provide_background_or_context", "report_finding_or_observation", "state_limitation_or_caveat"]
    rows: list[tuple[str, str, str, str]] = []
    vectors: dict[str, list[float]] = {}
    idx_counter = 0
    for idx, label in enumerate(labels):
        center = np.zeros(dim, dtype=np.float64)
        center[idx] = 1.0
        for _ in range(6):
            nid = f"n{idx_counter}"
            idx_counter += 1
            vec = center + rng.normal(0.0, 0.05, size=dim)
            vec = vec / np.linalg.norm(vec)
            rows.append((nid, "doc0", label, "llm_consensus"))
            vectors[nid] = vec.tolist()
    model = LogisticRegression(epochs=40, learning_rate=0.5, l2=1e-3, seed=0)
    model.fit(rows, vectors)
    export_onnx(model, path)
    return path


def _post_batch(host: str, port: int, items: list[dict]) -> tuple[int, dict]:
    body = json.dumps({"items": items}).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=10.0)
    try:
        conn.request(
            "POST",
            "/v1/batch",
            body=body,
            headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
        )
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, json.loads(raw.decode("utf-8"))
    finally:
        conn.close()


class ModuleLoadIsolationTest(unittest.TestCase):
    def test_module_loads_without_torch_or_transformers(self):
        code = "\n".join(
            [
                "import sys",
                "import service.live_analysis_server as m",
                "for banned in ('torch', 'transformers'):",
                "    assert banned not in sys.modules, f'{banned} imported at module load'",
                "assert callable(m.make_onnx_move_classifier)",
                "assert callable(m.make_objective_redundancy_detector)",
                "assert callable(m.make_contextual_density_detector)",
                "assert callable(m.make_cross_section_consistency_detector)",
                "assert callable(m.make_section_pacing_detector)",
                "assert callable(m.load_pacing_envelope)",
                "assert callable(m.load_source_facts_specs)",
                "assert callable(m.embed_source_facts)",
                "assert callable(m.make_source_coverage_detector)",
                "assert callable(m.load_mark_onnx_heads)",
                "assert callable(m.make_marks_onnx_detector)",
                "assert len(m.SYNTHETIC_D192_SOURCE_FACTS) == 3",
                "assert callable(m.make_hash_stub_embedder)",
                "assert callable(m.make_bge_m3_embedder)",
                "assert callable(m.build_live_analysis_service)",
            ]
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


class HashStubEmbedderTest(unittest.TestCase):
    def test_deterministic_unit_vectors_and_exact_repeat_identity(self):
        embed_fn = make_hash_stub_embedder(dim=32)
        nodes = (
            DirtyNode(node_id="sec1::s0", text="Synthetic calibration reduces thermal drift across cycles.", section_id="sec1"),
            DirtyNode(node_id="sec2::s0", text="Another unrelated synthetic sentence describing sensor layout.", section_id="sec2"),
            DirtyNode(node_id="sec3::s0", text="Synthetic calibration reduces thermal drift across cycles.", section_id="sec3"),
        )
        vecs_a = embed_fn(nodes)
        vecs_b = embed_fn(nodes)
        self.assertEqual(vecs_a, vecs_b)
        self.assertEqual(len(vecs_a), 3)
        for vec in vecs_a:
            self.assertEqual(len(vec), 32)
            norm = float(np.linalg.norm(np.asarray(vec, dtype=np.float64)))
            self.assertAlmostEqual(norm, 1.0, places=5)
        self.assertEqual(vecs_a[0], vecs_a[2])
        self.assertNotEqual(vecs_a[0], vecs_a[1])

    def test_rejects_invalid_dim(self):
        with self.assertRaises(ValueError):
            make_hash_stub_embedder(dim=0)
        with self.assertRaises(ValueError):
            make_hash_stub_embedder(dim=True)  # type: ignore[arg-type]


class OnnxMoveClassifierTest(unittest.TestCase):
    def test_emits_provisional_move_signals_and_validates_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = _export_tiny_onnx(Path(tmp) / "tiny.onnx", dim=16)
            classify_fn = make_onnx_move_classifier(onnx_path)
            embed_fn = make_hash_stub_embedder(dim=16)

            nodes = (
                DirtyNode(node_id="sec1::s0", text="First synthetic technical statement.", section_id="sec1"),
                DirtyNode(node_id="sec2::s0", text="Second synthetic technical statement.", section_id="sec2"),
            )
            embs = embed_fn(nodes)
            signals = classify_fn(nodes, embs)
            self.assertIsInstance(signals, tuple)
            self.assertEqual(len(signals), 2)
            for node, sig in zip(nodes, signals, strict=True):
                self.assertEqual(sig.node_id, node.node_id)
                self.assertEqual(sig.level, "sentence")
                self.assertEqual(sig.kind, "move")
                self.assertEqual(sig.layer, "provisional")
                self.assertGreaterEqual(sig.confidence, 0.0)
                self.assertLessEqual(sig.confidence, 1.0)
                self.assertIn("tiny.onnx", sig.method_ref)

            # Empty input returns empty tuple
            self.assertEqual(classify_fn((), []), ())

            # Mismatched count or dim raises ValueError
            with self.assertRaises(ValueError):
                classify_fn(nodes, embs[:1])
            with self.assertRaises(ValueError):
                classify_fn(nodes[:1], [[1.0, 0.0]])


class ObjectiveRedundancyDetectorTest(unittest.TestCase):
    def test_d194_paired_surfacing_cross_section_and_adjacent_exclusion(self):
        embed_fn = make_hash_stub_embedder(dim=32)
        detector = make_objective_redundancy_detector(threshold=0.85, limit=25, min_chars=20)

        repeated_text = "Baseline throughput scales linearly with batch size up to thirty-two items."
        nodes = (
            # idx 0 (sec1) repeats idx 3 (sec3): non-adjacent, cross-section -> MUST pair
            DirtyNode(node_id="sec1::s0", text=repeated_text, section_id="sec1"),
            # idx 1 (sec1) repeats idx 0 (sec1): same section -> MUST NOT pair
            DirtyNode(node_id="sec1::s1", text=repeated_text, section_id="sec1"),
            # idx 2 (sec2) distinct spacer sentence
            DirtyNode(node_id="sec2::s0", text="Memory bandwidth saturates before arithmetic units on small matrices.", section_id="sec2"),
            # idx 3 (sec3) repeats idx 0 (sec1) -> MUST pair with sec1::s0
            DirtyNode(node_id="sec3::s0", text=repeated_text, section_id="sec3"),
            # idx 4 (sec4) adjacent to idx 3 (sec3) with same text -> adjacent (4 - 3 == 1) MUST NOT pair with idx 3
            # (note: idx 4 WILL pair with idx 0 and idx 1 since non-adjacent & cross-section)
            DirtyNode(node_id="sec4::s0", text="Short.", section_id="sec4"),  # < min_chars -> skipped
        )
        embs = embed_fn(nodes)
        signals = detector(nodes, embs)
        self.assertIsInstance(signals, tuple)
        self.assertGreaterEqual(len(signals), 2)

        # Verify sec1::s0 and sec3::s0 are paired symmetrically (D-194)
        pairs = {(s.node_id, s.value["other_node_id"]) for s in signals}
        self.assertIn(("sec1::s0", "sec3::s0"), pairs)
        self.assertIn(("sec3::s0", "sec1::s0"), pairs)
        # Same-section pair excluded
        self.assertNotIn(("sec1::s0", "sec1::s1"), pairs)
        # Short sentence excluded
        self.assertTrue(all(s.node_id != "sec4::s0" for s in signals))

        for sig in signals:
            self.assertEqual(sig.level, "sentence")
            self.assertEqual(sig.kind, "redundancy")
            self.assertEqual(sig.layer, "provisional")
            self.assertEqual(sig.method_ref, "rd01-d194-cosine")
            self.assertGreaterEqual(sig.confidence, 0.85)
            self.assertLessEqual(sig.confidence, 1.0)
            self.assertEqual(
                set(sig.value.keys()),
                {
                    "other_node_id",
                    "similarity",
                    "section_a",
                    "section_b",
                    "self_text",
                    "other_text",
                    "observation",
                },
            )
            self.assertEqual(sig.value["observation"], "repeated_passage")
            self.assertEqual(sig.value["self_text"], repeated_text)
            self.assertEqual(sig.value["other_text"], repeated_text)
            # D-194 / D-197 / I8: no intentional/redundant judgment keys or prescriptive words
            serialized = json.dumps(sig.value).lower()
            for banned in BANNED_WORDS:
                self.assertNotIn(banned, serialized)
            for prescriptive in (
                "intentional",
                "filler",
                "fluff",
                "cuttable",
                "trim",
                "keep",
                "delete",
                "remove",
                "rewrite",
            ):
                self.assertNotIn(prescriptive, serialized)

    def test_d198_paired_payload_carries_distinct_self_and_other_texts(self):
        detector = make_objective_redundancy_detector(threshold=0.85, limit=25, min_chars=20)
        text_a = "Thermal cycling stabilized baseline voltage across four consecutive runs."
        text_b = "Across four consecutive runs, thermal cycling stabilized the baseline voltage."
        text_mid = "Optical interferometers logged axial displacement at ten kilohertz."
        nodes = (
            DirtyNode(node_id="sec1::s0", text=text_a, section_id="sec1"),
            DirtyNode(node_id="sec2::s0", text=text_mid, section_id="sec2"),
            DirtyNode(node_id="sec3::s0", text=text_b, section_id="sec3"),
        )
        # Deterministic unit vectors: sec1::s0 and sec3::s0 have cosine ~0.99; sec2::s0 orthogonal.
        embs = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.99, 0.0, float(np.sqrt(1.0 - 0.99 ** 2))],
        ]
        signals = detector(nodes, embs)
        self.assertEqual(len(signals), 2)
        by_id = {sig.node_id: sig for sig in signals}
        self.assertEqual(set(by_id.keys()), {"sec1::s0", "sec3::s0"})

        sig_a = by_id["sec1::s0"]
        sig_b = by_id["sec3::s0"]
        self.assertEqual(sig_a.value["other_node_id"], "sec3::s0")
        self.assertEqual(sig_a.value["section_a"], "sec1")
        self.assertEqual(sig_a.value["section_b"], "sec3")
        self.assertEqual(sig_a.value["self_text"], text_a)
        self.assertEqual(sig_a.value["other_text"], text_b)
        self.assertEqual(sig_a.value["observation"], "repeated_passage")
        self.assertAlmostEqual(sig_a.value["similarity"], 0.99, places=3)

        self.assertEqual(sig_b.value["other_node_id"], "sec1::s0")
        self.assertEqual(sig_b.value["section_a"], "sec3")
        self.assertEqual(sig_b.value["section_b"], "sec1")
        self.assertEqual(sig_b.value["self_text"], text_b)
        self.assertEqual(sig_b.value["other_text"], text_a)
        self.assertEqual(sig_b.value["observation"], "repeated_passage")
        self.assertAlmostEqual(sig_b.value["similarity"], 0.99, places=3)

    def test_adjacent_cross_section_excluded(self):
        embed_fn = make_hash_stub_embedder(dim=32)
        detector = make_objective_redundancy_detector(threshold=0.85, min_chars=20)
        text = "Adjacent cross-section repetition should be excluded by RD-01."
        nodes = (
            DirtyNode(node_id="sec1::s0", text=text, section_id="sec1"),
            DirtyNode(node_id="sec2::s0", text=text, section_id="sec2"),
        )
        signals = detector(nodes, embed_fn(nodes))
        self.assertEqual(signals, ())


class LoopbackLiveServiceTest(unittest.TestCase):
    def test_loopback_http_v1_batch_g04_redundancy_live_and_g01_move_gated_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = _export_tiny_onnx(Path(tmp) / "tiny.onnx", dim=16)

            # Reject non-loopback host (I9)
            with self.assertRaises((ValueError, NetworkGuardError)):
                build_live_analysis_service(
                    onnx_path=onnx_path,
                    embedder="hash-stub",
                    embed_fn=make_hash_stub_embedder(dim=16),
                    host="0.0.0.0",
                )

            service, handler = build_live_analysis_service(
                onnx_path=onnx_path,
                embedder="hash-stub",
                embed_fn=make_hash_stub_embedder(dim=16),
                host="127.0.0.1",
                port=0,
            )
            with service:
                host, port = service.address
                self.assertEqual(host, "127.0.0.1")

                rep = "Thermal drift stabilizes after fifteen minutes of steady load."
                raw_items = [
                    ("sec1::s0", rep),
                    ("sec2::s0", "Optical encoders sample angular position at four kilohertz."),
                    ("sec3::s0", rep),
                ]
                items = [
                    {"id": nid, "text": txt, "hash": node_hash(txt)}
                    for nid, txt in raw_items
                ]
                status, payload = _post_batch(host, port, items)
                self.assertEqual(status, 200)
                self.assertEqual(len(payload["results"]), 3)

                by_id = {entry["id"]: entry["result"]["signals"] for entry in payload["results"]}
                # G-04 redundancy is live for the cross-section repeated pair
                self.assertEqual(len(by_id["sec1::s0"]), 1)
                self.assertEqual(len(by_id["sec3::s0"]), 1)
                self.assertEqual(by_id["sec2::s0"], [])

                sig0 = by_id["sec1::s0"][0]
                sig2 = by_id["sec3::s0"][0]
                self.assertEqual(sig0["kind"], "redundancy")
                self.assertEqual(sig0["value"]["other_node_id"], "sec3::s0")
                self.assertEqual(sig0["value"]["self_text"], rep)
                self.assertEqual(sig0["value"]["other_text"], rep)
                self.assertEqual(sig0["value"]["section_a"], "sec1")
                self.assertEqual(sig0["value"]["section_b"], "sec3")
                self.assertEqual(sig0["value"]["observation"], "repeated_passage")
                self.assertEqual(sig2["kind"], "redundancy")
                self.assertEqual(sig2["value"]["other_node_id"], "sec1::s0")
                self.assertEqual(sig2["value"]["self_text"], rep)
                self.assertEqual(sig2["value"]["other_text"], rep)
                self.assertEqual(sig2["value"]["section_a"], "sec3")
                self.assertEqual(sig2["value"]["section_b"], "sec1")
                self.assertEqual(sig2["value"]["observation"], "repeated_passage")

                # G-01 move is gated off by default under I6
                all_kinds = {
                    s["kind"]
                    for entry in payload["results"]
                    for s in entry["result"]["signals"]
                }
                self.assertEqual(all_kinds, {"redundancy"})
                self.assertNotIn("move", all_kinds)

                # I4 + I8 checks on every emitted signal
                for entry in payload["results"]:
                    for sig in entry["result"]["signals"]:
                        self.assertIn("confidence", sig)
                        self.assertIn("method_ref", sig)
                        self.assertIn("layer", sig)
                        self.assertEqual(sig["layer"], "provisional")
                        text_blob = json.dumps(sig).lower()
                        for banned in BANNED_WORDS:
                            self.assertNotIn(banned, text_blob)
            handler.shutdown()


class BenchCliAndPathGuardTest(unittest.TestCase):
    def test_path_guard_refuses_tracked_repo_and_private_paths(self):
        with self.assertRaises(ValueError):
            validate_safe_out_path(REPO / "docs" / "bad.json")
        with self.assertRaises(ValueError):
            validate_safe_out_path(REPO / "service" / "bad.json")
        with self.assertRaises(ValueError):
            validate_safe_out_path("/work/embed-write/output/private/bench.json")
        with self.assertRaises(ValueError):
            validate_safe_out_path("/work/embed-write/output/corpus/bench.json")

        # Allowed: repo output/ and /tmp
        ok_out = validate_safe_out_path("/work/embed-write/output/ly01-live-bench/test.json")
        self.assertTrue(str(ok_out).endswith("test.json"))

    def test_bench_subcommand_hash_stub_writes_counts_only_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            onnx_path = _export_tiny_onnx(tmp_dir / "tiny.onnx", dim=1024)
            out_path = tmp_dir / "bench_summary.json"

            rc = main(
                [
                    "bench",
                    "--onnx-model",
                    str(onnx_path),
                    "--out",
                    str(out_path),
                    "--embedder",
                    "hash-stub",
                    "--device",
                    "cpu",
                    "--warmup",
                    "2",
                    "--repeats",
                    "5",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_path.is_file())
            summary = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["embedder"], "hash-stub")
            self.assertTrue(summary["offline"])
            self.assertIn("LLM-built", summary["basis"])
            self.assertNotIn("expert", summary["basis"].lower())
            self.assertEqual(summary["http_status"], 200)
            self.assertTrue(summary["gate_verification"]["redundancy_emitted_for_repeat_pair"])
            self.assertTrue(summary["gate_verification"]["move_gated_off_under_i6"])
            self.assertTrue(summary["gate_verification"]["i4_fields_valid"])
            self.assertTrue(summary["gate_verification"]["i8_clean"])
            self.assertEqual(summary["latency_ms"]["target_ms"], 100.0)
            self.assertIn("median_ms", summary["latency_ms"])
            self.assertIn("p95_ms", summary["latency_ms"])
            self.assertIn("max_ms", summary["latency_ms"])
            self.assertIn("under_100ms_median", summary["latency_ms"])
            self.assertIn("under_100ms_p95", summary["latency_ms"])
            self.assertIn("embed_ms", summary["stage_breakdown_ms"])
            self.assertIn("classify_ms", summary["stage_breakdown_ms"])
            self.assertIn("redundancy_ms", summary["stage_breakdown_ms"])
            # Zero raw text in counts-only JSON
            serialized = json.dumps(summary).lower()
            self.assertNotIn("thermal", serialized)
            self.assertNotIn("steady-state", serialized)
            self.assertNotIn("self_text", serialized)
            self.assertNotIn("other_text", serialized)
            for banned in BANNED_WORDS:
                self.assertNotIn(banned, serialized)

    def test_serve_subcommand_prints_ready_json_and_stops_on_sigterm(self):
        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = _export_tiny_onnx(Path(tmp) / "tiny.onnx", dim=16)
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "service.live_analysis_server",
                    "serve",
                    "--onnx-model",
                    str(onnx_path),
                    "--embedder",
                    "hash-stub",
                    "--device",
                    "cpu",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "0",
                ],
                cwd=str(REPO),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                assert proc.stdout is not None
                ready_line = proc.stdout.readline()
                ready = json.loads(ready_line)
                self.assertTrue(ready["url"].startswith("http://127.0.0.1:"))
                self.assertEqual(ready["embedder"], "hash-stub")
                self.assertIn("redundancy", ready["enabled_kinds"])
                self.assertNotIn("move", ready["enabled_kinds"])

                port = int(ready["url"].rsplit(":", 1)[1])
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
                try:
                    conn.request("GET", "/v1/health")
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(json.loads(resp.read().decode("utf-8")), {"status": "ok"})
                finally:
                    conn.close()
            finally:
                proc.terminate()
                proc.wait(timeout=10)
                if proc.stdout is not None:
                    proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()
            self.assertEqual(proc.returncode, 0)


class D192OptInLiveWiringTest(unittest.TestCase):
    def test_default_off_emits_zero_d192_signals(self):
        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = _export_tiny_onnx(Path(tmp) / "tiny.onnx", dim=16)
            service, handler = build_live_analysis_service(
                onnx_path=onnx_path,
                embedder="hash-stub",
                embed_fn=make_hash_stub_embedder(dim=16),
                host="127.0.0.1",
                port=0,
            )
            with service:
                host, port = service.address
                raw_items = [
                    (
                        "sec1::s0",
                        "In this section, we will discuss the general approach in general terms.",
                    ),
                    (
                        "sec1::s1",
                        "The turbine fixture consumed 120 kg of titanium during baseline assembly.",
                    ),
                    (
                        "sec2::s0",
                        "The turbine fixture consumed 240 kg of titanium during baseline assembly.",
                    ),
                ]
                items = [
                    {"id": nid, "text": txt, "hash": node_hash(txt)}
                    for nid, txt in raw_items
                ]
                status, payload = _post_batch(host, port, items)
                self.assertEqual(status, 200)
                emitted_kinds = {
                    sig["kind"]
                    for entry in payload["results"]
                    for sig in entry["result"]["signals"]
                }
                self.assertNotIn("contextual_density", emitted_kinds)
                self.assertNotIn("cross_section_consistency", emitted_kinds)
                self.assertNotIn("move", emitted_kinds)
            handler.shutdown()

    def test_opt_in_contextual_density_emits_valid_i4_i8_d197_signals(self):
        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = _export_tiny_onnx(Path(tmp) / "tiny.onnx", dim=16)
            service, handler = build_live_analysis_service(
                onnx_path=onnx_path,
                embedder="hash-stub",
                embed_fn=make_hash_stub_embedder(dim=16),
                host="127.0.0.1",
                port=0,
                enable_contextual_density=True,
            )
            with service:
                host, port = service.address
                raw_items = [
                    (
                        "sec1::s0",
                        "In this section, we will discuss the general approach in general terms.",
                    ),
                    (
                        "sec1::s1",
                        "Optical interferometers measured 12.5 mm axial drift across 4 thermal cycles.",
                    ),
                ]
                items = [
                    {"id": nid, "text": txt, "hash": node_hash(txt)}
                    for nid, txt in raw_items
                ]
                status, payload = _post_batch(host, port, items)
                self.assertEqual(status, 200)
                by_id = {entry["id"]: entry["result"]["signals"] for entry in payload["results"]}
                cd_sigs = [s for s in by_id["sec1::s0"] if s["kind"] == "contextual_density"]
                self.assertEqual(len(cd_sigs), 1)
                self.assertEqual(
                    [s for s in by_id["sec1::s1"] if s["kind"] == "contextual_density"],
                    [],
                )

                sig = cd_sigs[0]
                self.assertEqual(sig["node_id"], "sec1::s0")
                self.assertEqual(sig["level"], "sentence")
                self.assertEqual(sig["layer"], "provisional")
                self.assertGreaterEqual(sig["confidence"], 0.0)
                self.assertLessEqual(sig["confidence"], 1.0)
                self.assertTrue(isinstance(sig["method_ref"], str) and sig["method_ref"].strip())
                self.assertTrue(isinstance(sig["computed_at"], str) and sig["computed_at"].strip())
                val = sig["value"]
                self.assertIn("observation", val)
                self.assertIn("reasons", val)
                self.assertIn("concrete_density", val)
                self.assertIn("word_count", val)
                self.assertGreater(val["word_count"], 0)
                # I8 + D-197 lint on all emitted label/constant strings
                lint_non_directive_label(sig["kind"])
                lint_non_directive_label(sig["method_ref"])
                lint_non_directive_label(sig["layer"])
                lint_non_directive_label(val["observation"])
                for reason in val["reasons"]:
                    lint_non_directive_label(reason)
                for pat in val.get("matched_patterns", []):
                    lint_non_directive_label(pat)
            handler.shutdown()

    def test_contextual_density_detector_with_entailment_fn_and_section_grouping(self):
        detector = make_contextual_density_detector(
            min_chars=15,
            entailment_fn=lambda ctx, sent: 0.92 if "thermal" in ctx.lower() and "thermal" in sent.lower() else 0.1,
        )
        # Interleaved sections to verify grouping by _resolve_section_id
        nodes = (
            DirtyNode(node_id="sec1::s0", text="Thermal expansion altered the fixture gap by 2 mm."),
            DirtyNode(node_id="sec2::s0", text="Acoustic dampers reduced background noise."),
            DirtyNode(node_id="sec1::s1", text="Thermal expansion changed the gap spacing again."),
        )
        sigs = detector(nodes)
        self.assertEqual(len(sigs), 1)
        sig = sigs[0]
        self.assertEqual(sig["node_id"], "sec1::s1")
        self.assertEqual(sig["kind"], "contextual_density")
        self.assertEqual(sig["value"]["observation"], "contextual_restatement")
        self.assertIn("contextual_restatement", sig["value"]["reasons"])
        self.assertAlmostEqual(sig["confidence"], 0.92, places=4)
        lint_non_directive_label(sig["value"]["observation"])

    def test_opt_in_cross_section_consistency_emits_symmetric_d198_paired_signals(self):
        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = _export_tiny_onnx(Path(tmp) / "tiny.onnx", dim=16)
            service, handler = build_live_analysis_service(
                onnx_path=onnx_path,
                embedder="hash-stub",
                embed_fn=make_hash_stub_embedder(dim=16),
                host="127.0.0.1",
                port=0,
                enable_cross_section_consistency=True,
            )
            with service:
                host, port = service.address
                text_a = "The turbine fixture consumed 120 kg of titanium during baseline assembly."
                text_b = "The turbine fixture consumed 240 kg of titanium during baseline assembly."
                date_a = "The turbine baseline campaign started in 2021 for assembly calibration."
                date_b = "The turbine baseline campaign started in 2024 for assembly calibration."
                raw_items = [
                    ("sec1::s0", text_a),
                    ("sec1::s1", date_a),
                    ("sec2::s0", text_b),
                    ("sec2::s1", date_b),
                ]
                items = [
                    {"id": nid, "text": txt, "hash": node_hash(txt)}
                    for nid, txt in raw_items
                ]
                status, payload = _post_batch(host, port, items)
                self.assertEqual(status, 200)
                by_id = {entry["id"]: entry["result"]["signals"] for entry in payload["results"]}

                q_a = [
                    s
                    for s in by_id["sec1::s0"]
                    if s["kind"] == "cross_section_consistency"
                    and s["value"]["observation"] == "quantity_conflict"
                ]
                q_b = [
                    s
                    for s in by_id["sec2::s0"]
                    if s["kind"] == "cross_section_consistency"
                    and s["value"]["observation"] == "quantity_conflict"
                ]
                self.assertEqual(len(q_a), 1)
                self.assertEqual(len(q_b), 1)

                sig_a, sig_b = q_a[0], q_b[0]
                self.assertEqual(sig_a["level"], "sentence")
                self.assertEqual(sig_a["layer"], "provisional")
                self.assertGreaterEqual(sig_a["confidence"], 0.0)
                self.assertLessEqual(sig_a["confidence"], 1.0)
                self.assertEqual(sig_a["value"]["other_node_id"], "sec2::s0")
                self.assertEqual(sig_a["value"]["section_a"], "sec1")
                self.assertEqual(sig_a["value"]["section_b"], "sec2")
                self.assertEqual(sig_a["value"]["self_text"], text_a)
                self.assertEqual(sig_a["value"]["other_text"], text_b)
                self.assertIn("mention_a", sig_a["value"])
                self.assertIn("mention_b", sig_a["value"])
                self.assertIn("shared_anchors", sig_a["value"])

                self.assertEqual(sig_b["value"]["other_node_id"], "sec1::s0")
                self.assertEqual(sig_b["value"]["section_a"], "sec2")
                self.assertEqual(sig_b["value"]["section_b"], "sec1")
                self.assertEqual(sig_b["value"]["self_text"], text_b)
                self.assertEqual(sig_b["value"]["other_text"], text_a)

                # Date conflict pair
                d_a = [
                    s
                    for s in by_id["sec1::s1"]
                    if s["kind"] == "cross_section_consistency"
                    and s["value"]["observation"] == "date_conflict"
                ]
                d_b = [
                    s
                    for s in by_id["sec2::s1"]
                    if s["kind"] == "cross_section_consistency"
                    and s["value"]["observation"] == "date_conflict"
                ]
                self.assertEqual(len(d_a), 1)
                self.assertEqual(len(d_b), 1)
                self.assertEqual(d_a[0]["value"]["other_node_id"], "sec2::s1")
                self.assertEqual(d_b[0]["value"]["other_node_id"], "sec1::s1")

                for sig in (sig_a, sig_b, d_a[0], d_b[0]):
                    lint_non_directive_label(sig["kind"])
                    lint_non_directive_label(sig["method_ref"])
                    lint_non_directive_label(sig["layer"])
                    lint_non_directive_label(sig["value"]["observation"])
            handler.shutdown()

    def test_opt_in_cross_section_consistency_with_injected_nli_fn(self):
        def fake_nli(premise: str, hypothesis: str) -> EntailmentResult:
            return EntailmentResult(
                entailment_prob=0.05,
                neutral_prob=0.05,
                contradiction_prob=0.90,
                label="contradicts",
                rationale="",
            )

        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = _export_tiny_onnx(Path(tmp) / "tiny.onnx", dim=16)
            detector = make_cross_section_consistency_detector(nli_fn=fake_nli)
            service, handler = build_live_analysis_service(
                onnx_path=onnx_path,
                embedder="hash-stub",
                embed_fn=make_hash_stub_embedder(dim=16),
                host="127.0.0.1",
                port=0,
                enable_cross_section_consistency=True,
                consistency_fn=detector,
            )
            with service:
                host, port = service.address
                text_a = "Acoustic damping pads eliminated vibration drift during thermal acquisition."
                text_b = "Acoustic damping pads increased vibration drift during thermal acquisition."
                items = [
                    {"id": "results::s0", "text": text_a, "hash": node_hash(text_a)},
                    {"id": "conclusion::s0", "text": text_b, "hash": node_hash(text_b)},
                ]
                status, payload = _post_batch(host, port, items)
                self.assertEqual(status, 200)
                by_id = {entry["id"]: entry["result"]["signals"] for entry in payload["results"]}
                fc_a = [
                    s
                    for s in by_id["results::s0"]
                    if s["kind"] == "cross_section_consistency"
                    and s["value"]["observation"] == "factual_contradiction"
                ]
                fc_b = [
                    s
                    for s in by_id["conclusion::s0"]
                    if s["kind"] == "cross_section_consistency"
                    and s["value"]["observation"] == "factual_contradiction"
                ]
                self.assertEqual(len(fc_a), 1)
                self.assertEqual(len(fc_b), 1)
                self.assertEqual(fc_a[0]["layer"], "confirmed")
                self.assertAlmostEqual(fc_a[0]["confidence"], 0.90, places=4)
                self.assertEqual(fc_a[0]["value"]["other_node_id"], "conclusion::s0")
                self.assertEqual(fc_a[0]["value"]["self_text"], text_a)
                self.assertEqual(fc_a[0]["value"]["other_text"], text_b)
                self.assertIn("contradiction_prob", fc_a[0]["value"])
                self.assertIn("similarity", fc_a[0]["value"])
                self.assertEqual(fc_b[0]["value"]["other_node_id"], "results::s0")
                self.assertEqual(fc_b[0]["value"]["self_text"], text_b)
                self.assertEqual(fc_b[0]["value"]["other_text"], text_a)
                for sig in (fc_a[0], fc_b[0]):
                    lint_non_directive_label(sig["kind"])
                    lint_non_directive_label(sig["method_ref"])
                    lint_non_directive_label(sig["layer"])
                    lint_non_directive_label(sig["value"]["observation"])
            handler.shutdown()

    def test_non_bool_flags_rejected_and_serve_cli_parser_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = _export_tiny_onnx(Path(tmp) / "tiny.onnx", dim=16)
            for bad in (1, 0, "true", None):
                with self.assertRaises(ValueError):
                    build_live_analysis_service(
                        onnx_path=onnx_path,
                        embedder="hash-stub",
                        embed_fn=make_hash_stub_embedder(dim=16),
                        enable_contextual_density=bad,  # type: ignore[arg-type]
                    )
                with self.assertRaises(ValueError):
                    build_live_analysis_service(
                        onnx_path=onnx_path,
                        embedder="hash-stub",
                        embed_fn=make_hash_stub_embedder(dim=16),
                        enable_cross_section_consistency=bad,  # type: ignore[arg-type]
                    )

        parser = build_parser()
        default_args = parser.parse_args(["serve", "--onnx-model", "tiny.onnx"])
        self.assertIs(default_args.enable_contextual_density, False)
        self.assertIs(default_args.enable_cross_section_consistency, False)

        opt_in_args = parser.parse_args(
            [
                "serve",
                "--onnx-model",
                "tiny.onnx",
                "--enable-contextual-density",
                "--enable-cross-section-consistency",
            ]
        )
        self.assertIs(opt_in_args.enable_contextual_density, True)
        self.assertIs(opt_in_args.enable_cross_section_consistency, True)

    def test_i6_registered_kinds_remain_six(self):
        self.assertEqual(len(registered_kinds()), 6)


class D192BenchmarkOptInTest(unittest.TestCase):
    def test_default_off_benchmark_preserves_i6_and_synthetic_bench_items(self):
        self.assertEqual(len(SYNTHETIC_BENCH_ITEMS), 9)
        self.assertEqual(SYNTHETIC_REPEAT_PAIR, ("sec1::s0", "sec3::s1"))
        self.assertEqual(len(SYNTHETIC_D192_BENCH_ITEMS), 12)
        self.assertEqual(len(SYNTHETIC_D192_REPEAT_PAIR), 2)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            onnx_path = _export_tiny_onnx(tmp_dir / "tiny.onnx", dim=64)
            out_path = tmp_dir / "bench_default.json"
            summary = run_benchmark(
                onnx_path=onnx_path,
                out_path=out_path,
                embedder="hash-stub",
                device="cpu",
                warmup=1,
                repeats=3,
                enable_contextual_density=False,
                enable_cross_section_consistency=False,
            )
            self.assertEqual(summary["synthetic_sentences"], 9)
            self.assertEqual(summary["enabled_kinds"], ["redundancy"])
            self.assertEqual(summary["gate_verification"]["emitted_kinds"], ["redundancy"])
            self.assertNotIn("contextual_density", summary["gate_verification"]["emitted_kinds"])
            self.assertNotIn("cross_section_consistency", summary["gate_verification"]["emitted_kinds"])
            self.assertEqual(
                set(summary["stage_breakdown_ms"].keys()),
                {"embed_ms", "classify_ms", "redundancy_ms"},
            )

    def test_opt_in_d192_benchmark_hash_stub_emits_all_three_and_verifies_invariants(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            onnx_path = _export_tiny_onnx(tmp_dir / "tiny.onnx", dim=64)
            out_path = tmp_dir / "bench_d192.json"
            summary = run_benchmark(
                onnx_path=onnx_path,
                out_path=out_path,
                embedder="hash-stub",
                device="cpu",
                warmup=2,
                repeats=4,
                enable_contextual_density=True,
                enable_cross_section_consistency=True,
            )
            self.assertTrue(out_path.is_file())
            self.assertEqual(summary["http_status"], 200)
            self.assertEqual(summary["synthetic_sentences"], 12)
            self.assertEqual(summary["synthetic_sections"], 3)
            self.assertIs(summary["enable_contextual_density"], True)
            self.assertIs(summary["enable_cross_section_consistency"], True)

            gv = summary["gate_verification"]
            self.assertTrue(gv["redundancy_emitted_for_repeat_pair"])
            self.assertTrue(gv["move_gated_off_under_i6"])
            self.assertTrue(gv["i4_fields_valid"])
            self.assertTrue(gv["i8_clean"])
            self.assertTrue(gv["contextual_density_emitted"])
            self.assertGreaterEqual(gv["contextual_density_count"], 1)
            self.assertTrue(gv["contextual_density_d197_clean"])
            self.assertTrue(gv["cross_section_consistency_emitted"])
            self.assertGreaterEqual(gv["cross_section_consistency_count"], 2)
            self.assertTrue(gv["cross_section_consistency_d198_symmetric"])
            self.assertTrue(gv["cross_section_consistency_d197_clean"])
            self.assertEqual(
                set(gv["emitted_kinds"]),
                {"redundancy", "contextual_density", "cross_section_consistency"},
            )
            self.assertNotIn("move", gv["emitted_kinds"])

            stages = summary["stage_breakdown_ms"]
            self.assertEqual(
                set(stages.keys()),
                {
                    "embed_ms",
                    "classify_ms",
                    "redundancy_ms",
                    "contextual_density_ms",
                    "cross_section_consistency_ms",
                },
            )
            for stage_stats in stages.values():
                self.assertIn("mean_ms", stage_stats)
                self.assertIn("median_ms", stage_stats)
                self.assertIn("p95_ms", stage_stats)
                self.assertIn("max_ms", stage_stats)

            # Counts-only JSON: zero raw text, passes I8 + D-197
            raw_json = out_path.read_text(encoding="utf-8")
            lint_non_directive_label(raw_json)
            low = raw_json.lower()
            self.assertNotIn("self_text", low)
            self.assertNotIn("other_text", low)
            self.assertNotIn("manifold", low)
            self.assertNotIn("general approach", low)
            for banned in BANNED_WORDS:
                self.assertNotIn(banned, low)

    def test_run_benchmark_rejects_non_bool_d192_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            onnx_path = _export_tiny_onnx(tmp_dir / "tiny.onnx", dim=16)
            out_path = tmp_dir / "bench_bad.json"
            for bad in (1, 0, "true", None):
                with self.assertRaises(ValueError):
                    run_benchmark(
                        onnx_path=onnx_path,
                        out_path=out_path,
                        embedder="hash-stub",
                        device="cpu",
                        warmup=0,
                        repeats=1,
                        enable_contextual_density=bad,  # type: ignore[arg-type]
                    )
                with self.assertRaises(ValueError):
                    run_benchmark(
                        onnx_path=onnx_path,
                        out_path=out_path,
                        embedder="hash-stub",
                        device="cpu",
                        warmup=0,
                        repeats=1,
                        enable_cross_section_consistency=bad,  # type: ignore[arg-type]
                    )

    def test_bench_cli_parser_and_execution_with_d192_flags(self):
        parser = build_parser()
        default_args = parser.parse_args(
            ["bench", "--onnx-model", "tiny.onnx", "--out", "/tmp/out.json"]
        )
        self.assertIs(default_args.enable_contextual_density, False)
        self.assertIs(default_args.enable_cross_section_consistency, False)

        opt_in_args = parser.parse_args(
            [
                "bench",
                "--onnx-model",
                "tiny.onnx",
                "--out",
                "/tmp/out.json",
                "--enable-contextual-density",
                "--enable-cross-section-consistency",
            ]
        )
        self.assertIs(opt_in_args.enable_contextual_density, True)
        self.assertIs(opt_in_args.enable_cross_section_consistency, True)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            onnx_path = _export_tiny_onnx(tmp_dir / "tiny.onnx", dim=64)
            out_path = tmp_dir / "cli_bench_d192.json"
            rc = main(
                [
                    "bench",
                    "--onnx-model",
                    str(onnx_path),
                    "--out",
                    str(out_path),
                    "--embedder",
                    "hash-stub",
                    "--device",
                    "cpu",
                    "--warmup",
                    "1",
                    "--repeats",
                    "3",
                    "--enable-contextual-density",
                    "--enable-cross-section-consistency",
                ]
            )
            self.assertEqual(rc, 0)
            summary = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(summary["gate_verification"]["contextual_density_emitted"])
            self.assertTrue(summary["gate_verification"]["cross_section_consistency_emitted"])
            self.assertIn("contextual_density_ms", summary["stage_breakdown_ms"])
            self.assertIn("cross_section_consistency_ms", summary["stage_breakdown_ms"])


def _build_synthetic_pacing_envelope():
    """Build a synthetic PacingEnvelope with supported (n_docs=6) and low-support (n_docs=2) types."""
    profiles: list[SectionProfile] = []
    # Supported 'methods' (n_docs=6): word_count in [15, 25], sentence_count in [2, 4]
    for idx, (wc, sc) in enumerate(((15, 2), (17, 2), (19, 3), (21, 3), (23, 4), (25, 4))):
        profiles.append(
            SectionProfile(
                doc_id=f"doc_m_{idx}",
                section_id=f"sec_m_{idx}",
                section_type="methods",
                word_count=wc,
                sentence_count=sc,
                role_counts={},
            )
        )
    # Supported 'results' (n_docs=6): word_count in [20, 30], sentence_count in [3, 5]
    for idx, (wc, sc) in enumerate(((20, 3), (22, 3), (24, 4), (26, 4), (28, 5), (30, 5))):
        profiles.append(
            SectionProfile(
                doc_id=f"doc_r_{idx}",
                section_id=f"sec_r_{idx}",
                section_type="results",
                word_count=wc,
                sentence_count=sc,
                role_counts={},
            )
        )
    # Low-support 'discussion' (n_docs=2 < 5): must emit nothing at default min_support=5
    for idx, (wc, sc) in enumerate(((20, 3), (25, 4))):
        profiles.append(
            SectionProfile(
                doc_id=f"doc_d_{idx}",
                section_id=f"sec_d_{idx}",
                section_type="discussion",
                word_count=wc,
                sentence_count=sc,
                role_counts={},
            )
        )
    return fit_pacing_envelope(profiles, min_support=5)


class D192SectionPacingLiveWiringTest(unittest.TestCase):
    def test_default_off_emits_zero_section_pacing_even_with_envelope(self):
        envelope = _build_synthetic_pacing_envelope()
        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = _export_tiny_onnx(Path(tmp) / "tiny.onnx", dim=16)
            service, handler = build_live_analysis_service(
                onnx_path=onnx_path,
                embedder="hash-stub",
                embed_fn=make_hash_stub_embedder(dim=16),
                host="127.0.0.1",
                port=0,
                enable_section_pacing=False,
                pacing_envelope=envelope,
            )
            with service:
                host, port = service.address
                # Short 1-sentence 'methods' section would trigger below_envelope if enabled
                txt = "Calibration completed."
                items = [{"id": "methods::s0", "text": txt, "hash": node_hash(txt)}]
                status, payload = _post_batch(host, port, items)
                self.assertEqual(status, 200)
                emitted_kinds = {
                    sig["kind"]
                    for entry in payload["results"]
                    for sig in entry["result"]["signals"]
                }
                self.assertNotIn("section_pacing", emitted_kinds)
                self.assertNotIn("move", emitted_kinds)
            handler.shutdown()

    def test_argument_validation_and_malformed_json(self):
        envelope = _build_synthetic_pacing_envelope()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            onnx_path = _export_tiny_onnx(tmp_dir / "tiny.onnx", dim=16)
            env_path = tmp_dir / "envelope.json"
            env_path.write_text(json.dumps(envelope.to_dict()), encoding="utf-8")

            # Non-bool enable_section_pacing rejected
            for bad in (1, 0, "true", None):
                with self.assertRaises(ValueError):
                    build_live_analysis_service(
                        onnx_path=onnx_path,
                        embedder="hash-stub",
                        embed_fn=make_hash_stub_embedder(dim=16),
                        enable_section_pacing=bad,  # type: ignore[arg-type]
                        pacing_envelope=envelope,
                    )

            # Enabled with none of pacing_fn / pacing_envelope / pacing_envelope_path
            with self.assertRaises(ValueError):
                build_live_analysis_service(
                    onnx_path=onnx_path,
                    embedder="hash-stub",
                    embed_fn=make_hash_stub_embedder(dim=16),
                    enable_section_pacing=True,
                )

            # Enabled with both pacing_envelope and pacing_envelope_path
            with self.assertRaises(ValueError):
                build_live_analysis_service(
                    onnx_path=onnx_path,
                    embedder="hash-stub",
                    embed_fn=make_hash_stub_embedder(dim=16),
                    enable_section_pacing=True,
                    pacing_envelope=envelope,
                    pacing_envelope_path=env_path,
                )

            # Invalid pacing_fn
            with self.assertRaises(TypeError):
                build_live_analysis_service(
                    onnx_path=onnx_path,
                    embedder="hash-stub",
                    embed_fn=make_hash_stub_embedder(dim=16),
                    enable_section_pacing=True,
                    pacing_fn="not-callable",  # type: ignore[arg-type]
                )

            # Missing or malformed JSON file
            with self.assertRaises(OSError):
                load_pacing_envelope(tmp_dir / "does_not_exist.json")

            bad_json = tmp_dir / "bad.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_pacing_envelope(bad_json)

            bad_schema = tmp_dir / "bad_schema.json"
            bad_schema.write_text(json.dumps({"min_support": 5}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_pacing_envelope(bad_schema)

            # Detector factory argument validation
            with self.assertRaises(TypeError):
                make_section_pacing_detector("not-an-envelope")  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                make_section_pacing_detector(envelope, low_quantile=True)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                make_section_pacing_detector(envelope, high_quantile=False)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                make_section_pacing_detector(envelope, low_quantile=0.9, high_quantile=0.1)
            with self.assertRaises(ValueError):
                make_section_pacing_detector(envelope, min_support=True)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                make_section_pacing_detector(envelope, min_support=0)
            with self.assertRaises(TypeError):
                make_section_pacing_detector(
                    envelope, section_type_normalizer="not-callable"  # type: ignore[arg-type]
                )
            with self.assertRaises(ValueError):
                make_section_pacing_detector(envelope, method_ref="   ")

    def test_opt_in_section_pacing_loopback_batch_above_below_low_support_and_unknown(self):
        envelope = _build_synthetic_pacing_envelope()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            onnx_path = _export_tiny_onnx(tmp_dir / "tiny.onnx", dim=16)
            env_path = tmp_dir / "pacing_envelope.json"
            env_path.write_text(json.dumps(envelope.to_dict()), encoding="utf-8")

            service, handler = build_live_analysis_service(
                onnx_path=onnx_path,
                embedder="hash-stub",
                embed_fn=make_hash_stub_embedder(dim=16),
                host="127.0.0.1",
                port=0,
                enable_section_pacing=True,
                pacing_envelope_path=env_path,
            )
            with service:
                host, port = service.address
                # 1. 'methods' (n_docs=6, word_count [15..25], sentence_count [2..4]):
                #    6 sentences and 60 words -> above_envelope for both word_count and sentence_count
                methods_items = [
                    (
                        f"methods::s{i}",
                        f"Titanium manifold fixture trial {i} logged ten calibration readings accurately.",
                    )
                    for i in range(6)
                ]
                # 2. 'results' (n_docs=6, word_count [20..30], sentence_count [3..5]):
                #    1 short sentence (3 words) -> below_envelope for both word_count and sentence_count
                results_items = [
                    ("results::s0", "Drift remained flat."),
                ]
                # 3. 'discussion' (n_docs=2 < 5): low-support -> must emit nothing
                discussion_items = [
                    ("discussion::s0", "Brief note."),
                ]
                # 4. 'appendix' (normalizes to 'other', absent from envelope): unknown -> must emit nothing
                unknown_items = [
                    ("appendix::s0", "Extra note."),
                ]
                raw_items = methods_items + results_items + discussion_items + unknown_items
                items = [
                    {"id": nid, "text": txt, "hash": node_hash(txt)}
                    for nid, txt in raw_items
                ]
                status, payload = _post_batch(host, port, items)
                self.assertEqual(status, 200)

                by_id = {entry["id"]: entry["result"]["signals"] for entry in payload["results"]}

                # Supported 'methods' signals attached ONLY to first node ('methods::s0')
                m_sigs = [s for s in by_id["methods::s0"] if s["kind"] == "section_pacing"]
                self.assertEqual(len(m_sigs), 2)
                for i in range(1, 6):
                    self.assertEqual(
                        [s for s in by_id[f"methods::s{i}"] if s["kind"] == "section_pacing"],
                        [],
                    )
                m_by_metric = {s["value"]["metric"]: s for s in m_sigs}
                self.assertEqual(set(m_by_metric.keys()), {"word_count", "sentence_count"})
                self.assertEqual(m_by_metric["word_count"]["value"]["direction"], "above_envelope")
                self.assertEqual(m_by_metric["sentence_count"]["value"]["direction"], "above_envelope")
                self.assertEqual(m_by_metric["sentence_count"]["value"]["observed"], 6.0)

                # Supported 'results' signals attached to 'results::s0'
                r_sigs = [s for s in by_id["results::s0"] if s["kind"] == "section_pacing"]
                self.assertEqual(len(r_sigs), 2)
                r_by_metric = {s["value"]["metric"]: s for s in r_sigs}
                self.assertEqual(set(r_by_metric.keys()), {"word_count", "sentence_count"})
                self.assertEqual(r_by_metric["word_count"]["value"]["direction"], "below_envelope")
                self.assertEqual(r_by_metric["sentence_count"]["value"]["direction"], "below_envelope")
                self.assertEqual(r_by_metric["sentence_count"]["value"]["observed"], 1.0)

                # Low-support 'discussion' and unknown 'appendix' emit nothing
                self.assertEqual(
                    [s for s in by_id["discussion::s0"] if s["kind"] == "section_pacing"],
                    [],
                )
                self.assertEqual(
                    [s for s in by_id["appendix::s0"] if s["kind"] == "section_pacing"],
                    [],
                )

                # Move remains gated off under I6
                all_kinds = {
                    s["kind"]
                    for entry in payload["results"]
                    for s in entry["result"]["signals"]
                }
                self.assertNotIn("move", all_kinds)

                # I4 provenance + I8 + D-197 lint on all section_pacing signals
                expected_value_keys = {
                    "observation",
                    "section_id",
                    "section_heading",
                    "section_type",
                    "span",
                    "writer_note",
                    "evidence",
                    "metric",
                    "direction",
                    "observed",
                    "low_bound",
                    "high_bound",
                    "low_quantile",
                    "high_quantile",
                    "n_docs",
                    "n_sections",
                    "message",
                }
                for sig in m_sigs + r_sigs:
                    self.assertEqual(sig["level"], "section")
                    self.assertEqual(sig["kind"], "section_pacing")
                    self.assertEqual(sig["layer"], "provisional")
                    self.assertEqual(sig["confidence"], 1.0)
                    self.assertTrue(isinstance(sig["method_ref"], str) and sig["method_ref"].strip())
                    self.assertTrue(isinstance(sig["computed_at"], str) and sig["computed_at"].strip())
                    val = sig["value"]
                    self.assertEqual(set(val.keys()), expected_value_keys)
                    self.assertEqual(val["observation"], "section_pacing_envelope")
                    self.assertGreaterEqual(val["n_docs"], 5)
                    lint_non_directive_label(sig["kind"])
                    lint_non_directive_label(sig["method_ref"])
                    lint_non_directive_label(sig["layer"])
                    lint_non_directive_label(val["observation"])
                    lint_non_directive_label(val["metric"])
                    lint_non_directive_label(val["direction"])
                    lint_non_directive_label(val["message"])
                    blob = json.dumps(sig).lower()
                    for banned in BANNED_WORDS:
                        self.assertNotIn(banned, blob)
            handler.shutdown()

    def test_serve_cli_parser_section_pacing_flags(self):
        parser = build_parser()
        default_args = parser.parse_args(["serve", "--onnx-model", "tiny.onnx"])
        self.assertIs(default_args.enable_section_pacing, False)
        self.assertIsNone(default_args.pacing_envelope_json)

        opt_in_args = parser.parse_args(
            [
                "serve",
                "--onnx-model",
                "tiny.onnx",
                "--enable-section-pacing",
                "--pacing-envelope-json",
                "/tmp/envelope.json",
            ]
        )
        self.assertIs(opt_in_args.enable_section_pacing, True)
        self.assertEqual(opt_in_args.pacing_envelope_json, "/tmp/envelope.json")


def _build_length_only_other_envelope():
    """Build a length-only PacingEnvelope with supported 'other' (n_docs=6) and empty role_shares."""
    profiles: list[SectionProfile] = []
    # Supported 'other' (n_docs=6): word_count in [150, 300], sentence_count in [10, 20].
    # SYNTHETIC_D192_BENCH_ITEMS has 3 'other' sections of 4 sentences (~45 words) -> below_envelope.
    for idx, (wc, sc) in enumerate(
        ((150, 10), (180, 12), (210, 14), (240, 16), (270, 18), (300, 20))
    ):
        profiles.append(
            SectionProfile(
                doc_id=f"doc_o_{idx}",
                section_id=f"sec_o_{idx}",
                section_type="other",
                word_count=wc,
                sentence_count=sc,
                role_counts={},
            )
        )
    return fit_pacing_envelope(profiles, min_support=5)


class D192FullStackPacingBenchTest(unittest.TestCase):
    def test_default_off_section_pacing_emits_zero_and_omits_stage(self):
        envelope = _build_length_only_other_envelope()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            onnx_path = _export_tiny_onnx(tmp_dir / "tiny.onnx", dim=64)
            env_path = tmp_dir / "pacing_envelope.json"
            env_path.write_text(json.dumps(envelope.to_dict()), encoding="utf-8")
            out_path = tmp_dir / "bench_pacing_off.json"

            summary = run_benchmark(
                onnx_path=onnx_path,
                out_path=out_path,
                embedder="hash-stub",
                device="cpu",
                warmup=1,
                repeats=2,
                enable_section_pacing=False,
                pacing_envelope_path=env_path,
            )
            self.assertEqual(summary["http_status"], 200)
            self.assertEqual(summary["synthetic_sentences"], 9)
            self.assertIs(summary["enable_section_pacing"], False)
            self.assertIsNone(summary["pacing_envelope_path"])
            self.assertNotIn("section_pacing", summary["gate_verification"]["emitted_kinds"])
            self.assertNotIn("section_pacing_ms", summary["stage_breakdown_ms"])
            self.assertNotIn("section_pacing_emitted", summary["gate_verification"])

    def test_run_benchmark_strict_section_pacing_validation(self):
        envelope = _build_length_only_other_envelope()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            onnx_path = _export_tiny_onnx(tmp_dir / "tiny.onnx", dim=16)
            env_path = tmp_dir / "pacing_envelope.json"
            env_path.write_text(json.dumps(envelope.to_dict()), encoding="utf-8")
            out_path = tmp_dir / "bench_bad_pacing.json"

            for bad in (1, 0, "true", None):
                with self.assertRaises(ValueError):
                    run_benchmark(
                        onnx_path=onnx_path,
                        out_path=out_path,
                        embedder="hash-stub",
                        device="cpu",
                        warmup=0,
                        repeats=1,
                        enable_section_pacing=bad,  # type: ignore[arg-type]
                        pacing_envelope_path=env_path,
                    )

            for missing in (None, "", "   "):
                with self.assertRaises(ValueError):
                    run_benchmark(
                        onnx_path=onnx_path,
                        out_path=out_path,
                        embedder="hash-stub",
                        device="cpu",
                        warmup=0,
                        repeats=1,
                        enable_section_pacing=True,
                        pacing_envelope_path=missing,
                    )

    def test_opt_in_full_stack_d192_and_pacing_benchmark_hash_stub(self):
        envelope = _build_length_only_other_envelope()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            onnx_path = _export_tiny_onnx(tmp_dir / "tiny.onnx", dim=64)
            env_path = tmp_dir / "pacing_envelope.json"
            env_path.write_text(json.dumps(envelope.to_dict()), encoding="utf-8")
            out_path = tmp_dir / "bench_full_stack.json"

            summary = run_benchmark(
                onnx_path=onnx_path,
                out_path=out_path,
                embedder="hash-stub",
                device="cpu",
                warmup=1,
                repeats=3,
                enable_contextual_density=True,
                enable_cross_section_consistency=True,
                enable_section_pacing=True,
                pacing_envelope_path=env_path,
            )
            self.assertTrue(out_path.is_file())
            self.assertEqual(summary["http_status"], 200)
            self.assertEqual(summary["synthetic_sentences"], 12)
            self.assertEqual(summary["synthetic_sections"], 3)
            self.assertIs(summary["enable_contextual_density"], True)
            self.assertIs(summary["enable_cross_section_consistency"], True)
            self.assertIs(summary["enable_section_pacing"], True)
            self.assertEqual(summary["pacing_envelope_path"], str(env_path))

            gv = summary["gate_verification"]
            self.assertEqual(
                gv["emitted_kinds"],
                [
                    "contextual_density",
                    "cross_section_consistency",
                    "redundancy",
                    "section_pacing",
                ],
            )
            self.assertTrue(gv["move_gated_off_under_i6"])
            self.assertNotIn("move", gv["emitted_kinds"])
            self.assertTrue(gv["i4_fields_valid"])
            self.assertTrue(gv["i8_clean"])
            self.assertTrue(gv["section_pacing_emitted"])
            self.assertGreaterEqual(gv["section_pacing_count"], 1)
            self.assertTrue(gv["section_pacing_d197_clean"])
            self.assertTrue(gv["section_pacing_zero_role_share_hints"])

            stages = summary["stage_breakdown_ms"]
            self.assertEqual(
                set(stages.keys()),
                {
                    "embed_ms",
                    "classify_ms",
                    "redundancy_ms",
                    "contextual_density_ms",
                    "cross_section_consistency_ms",
                    "section_pacing_ms",
                },
            )
            for stage_stats in stages.values():
                self.assertIn("mean_ms", stage_stats)
                self.assertIn("median_ms", stage_stats)
                self.assertIn("p95_ms", stage_stats)
                self.assertIn("max_ms", stage_stats)

            # Counts-only JSON hygiene: zero passage text, I8 + D-197 clean
            raw_json = out_path.read_text(encoding="utf-8")
            lint_non_directive_label(raw_json)
            low = raw_json.lower()
            self.assertNotIn("self_text", low)
            self.assertNotIn("other_text", low)
            self.assertNotIn("manifold", low)
            self.assertNotIn("general approach", low)
            self.assertNotIn("calibration drift", low)
            for banned in BANNED_WORDS:
                self.assertNotIn(banned, low)

    def test_bench_cli_parser_and_execution_with_section_pacing_flags(self):
        parser = build_parser()
        default_args = parser.parse_args(
            ["bench", "--onnx-model", "tiny.onnx", "--out", "/tmp/out.json"]
        )
        self.assertIs(default_args.enable_section_pacing, False)
        self.assertIsNone(default_args.pacing_envelope_json)

        opt_in_args = parser.parse_args(
            [
                "bench",
                "--onnx-model",
                "tiny.onnx",
                "--out",
                "/tmp/out.json",
                "--enable-section-pacing",
                "--pacing-envelope-json",
                "/tmp/envelope.json",
            ]
        )
        self.assertIs(opt_in_args.enable_section_pacing, True)
        self.assertEqual(opt_in_args.pacing_envelope_json, "/tmp/envelope.json")

        envelope = _build_length_only_other_envelope()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            onnx_path = _export_tiny_onnx(tmp_dir / "tiny.onnx", dim=64)
            env_path = tmp_dir / "pacing_envelope.json"
            env_path.write_text(json.dumps(envelope.to_dict()), encoding="utf-8")
            out_path = tmp_dir / "cli_bench_pacing.json"

            rc = main(
                [
                    "bench",
                    "--onnx-model",
                    str(onnx_path),
                    "--out",
                    str(out_path),
                    "--embedder",
                    "hash-stub",
                    "--device",
                    "cpu",
                    "--warmup",
                    "1",
                    "--repeats",
                    "2",
                    "--enable-section-pacing",
                    "--pacing-envelope-json",
                    str(env_path),
                ]
            )
            self.assertEqual(rc, 0)
            summary = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["synthetic_sentences"], 12)
            self.assertIs(summary["enable_section_pacing"], True)
            self.assertEqual(summary["pacing_envelope_path"], str(env_path))
            self.assertTrue(summary["gate_verification"]["section_pacing_emitted"])
            self.assertTrue(summary["gate_verification"]["section_pacing_d197_clean"])
            self.assertTrue(summary["gate_verification"]["section_pacing_zero_role_share_hints"])
            self.assertIn("section_pacing_ms", summary["stage_breakdown_ms"])


class D192SourceCoverageLiveWiringTest(unittest.TestCase):
    def test_default_off_emits_zero_source_coverage_and_omits_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            onnx_path = _export_tiny_onnx(tmp_dir / "tiny.onnx", dim=64)
            facts_path = tmp_dir / "facts.json"
            facts_path.write_text(
                json.dumps(list(SYNTHETIC_D192_SOURCE_FACTS)),
                encoding="utf-8",
            )

            embed_fn = make_hash_stub_embedder(dim=64)
            embedded_facts = embed_source_facts(SYNTHETIC_D192_SOURCE_FACTS, embed_fn)

            service, handler = build_live_analysis_service(
                onnx_path=onnx_path,
                embedder="hash-stub",
                embed_fn=embed_fn,
                host="127.0.0.1",
                port=0,
                enable_source_coverage=False,
                source_facts=embedded_facts,
            )
            with service:
                host, port = service.address
                items = [
                    {"id": nid, "text": txt, "hash": node_hash(txt)}
                    for nid, txt in SYNTHETIC_D192_BENCH_ITEMS[:3]
                ]
                status, payload = _post_batch(host, port, items)
                self.assertEqual(status, 200)
                emitted_kinds = {
                    sig["kind"]
                    for entry in payload["results"]
                    for sig in entry["result"]["signals"]
                }
                self.assertNotIn("source_coverage", emitted_kinds)
                self.assertNotIn("move", emitted_kinds)
            handler.shutdown()

            out_path = tmp_dir / "bench_sc_off.json"
            summary = run_benchmark(
                onnx_path=onnx_path,
                out_path=out_path,
                embedder="hash-stub",
                device="cpu",
                warmup=1,
                repeats=2,
                enable_source_coverage=False,
                source_facts_path=facts_path,
            )
            self.assertEqual(summary["http_status"], 200)
            self.assertEqual(summary["synthetic_sentences"], 9)
            self.assertIs(summary["enable_source_coverage"], False)
            self.assertIsNone(summary["source_facts_path"])
            self.assertNotIn("source_coverage", summary["gate_verification"]["emitted_kinds"])
            self.assertNotIn("source_coverage_ms", summary["stage_breakdown_ms"])
            self.assertNotIn("source_coverage_emitted", summary["gate_verification"])

    def test_strict_validation_and_malformed_source_facts_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            onnx_path = _export_tiny_onnx(tmp_dir / "tiny.onnx", dim=16)
            embed_fn = make_hash_stub_embedder(dim=16)
            embedded_facts = embed_source_facts(SYNTHETIC_D192_SOURCE_FACTS, embed_fn)

            list_path = tmp_dir / "facts_list.json"
            list_path.write_text(json.dumps(list(SYNTHETIC_D192_SOURCE_FACTS)), encoding="utf-8")
            wrapped_path = tmp_dir / "facts_wrapped.json"
            wrapped_path.write_text(
                json.dumps({"facts": list(SYNTHETIC_D192_SOURCE_FACTS)}),
                encoding="utf-8",
            )
            self.assertEqual(len(load_source_facts_specs(list_path)), 3)
            self.assertEqual(len(load_source_facts_specs(wrapped_path)), 3)

            # Non-bool enable_source_coverage rejected in service and benchmark
            for bad in (1, 0, "true", None):
                with self.assertRaises(ValueError):
                    build_live_analysis_service(
                        onnx_path=onnx_path,
                        embedder="hash-stub",
                        embed_fn=embed_fn,
                        enable_source_coverage=bad,  # type: ignore[arg-type]
                        source_facts=embedded_facts,
                    )
                with self.assertRaises(ValueError):
                    run_benchmark(
                        onnx_path=onnx_path,
                        out_path=tmp_dir / "bad_bench.json",
                        embedder="hash-stub",
                        device="cpu",
                        warmup=0,
                        repeats=1,
                        enable_source_coverage=bad,  # type: ignore[arg-type]
                    )

            # enable_source_coverage=True without facts or fn raises ValueError
            with self.assertRaises(ValueError):
                build_live_analysis_service(
                    onnx_path=onnx_path,
                    embedder="hash-stub",
                    embed_fn=embed_fn,
                    enable_source_coverage=True,
                )

            # Both source_facts and source_facts_path raises ValueError
            with self.assertRaises(ValueError):
                build_live_analysis_service(
                    onnx_path=onnx_path,
                    embedder="hash-stub",
                    embed_fn=embed_fn,
                    enable_source_coverage=True,
                    source_facts=embedded_facts,
                    source_facts_path=list_path,
                )

            # Non-callable source_coverage_fn raises TypeError
            with self.assertRaises(TypeError):
                build_live_analysis_service(
                    onnx_path=onnx_path,
                    embedder="hash-stub",
                    embed_fn=embed_fn,
                    enable_source_coverage=True,
                    source_coverage_fn="not-callable",  # type: ignore[arg-type]
                )

            # Malformed source-facts-json payloads raise ValueError
            bad_payloads = [
                "{not-json",
                json.dumps({"wrong_key": []}),
                json.dumps("not-a-list"),
                json.dumps([{"fact_id": "", "text": "Valid text."}]),
                json.dumps([{"fact_id": "f1", "text": "   "}]),
                json.dumps([{"fact_id": "f1"}]),
                json.dumps([{"fact_id": "f1", "text": "A."}, {"fact_id": "f1", "text": "B."}]),
                json.dumps([{"fact_id": "f1", "text": "A.", "source_id": 123}]),
                json.dumps([{"fact_id": "f1", "text": "A.", "heading": ["bad"]}]),
            ]
            for idx, raw in enumerate(bad_payloads):
                p = tmp_dir / f"bad_facts_{idx}.json"
                p.write_text(raw, encoding="utf-8")
                with self.assertRaises(ValueError, msg=f"bad payload {idx} did not raise"):
                    load_source_facts_specs(p)

    def test_zero_duplicate_embedding_and_entailment_layer_switch(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            onnx_path = _export_tiny_onnx(tmp_dir / "tiny.onnx", dim=32)
            facts_path = tmp_dir / "facts.json"
            facts_path.write_text(
                json.dumps({"facts": list(SYNTHETIC_D192_SOURCE_FACTS)}),
                encoding="utf-8",
            )

            base_embed = make_hash_stub_embedder(dim=32)
            embed_calls = 0

            def counting_embed(nodes: tuple[DirtyNode, ...]) -> list[list[float]]:
                nonlocal embed_calls
                embed_calls += 1
                return base_embed(nodes)

            service, handler = build_live_analysis_service(
                onnx_path=onnx_path,
                embedder="hash-stub",
                embed_fn=counting_embed,
                host="127.0.0.1",
                port=0,
                enable_source_coverage=True,
                source_facts_path=facts_path,
            )
            # Facts were embedded exactly once at startup.
            self.assertEqual(embed_calls, 1)

            with service:
                host, port = service.address
                items = [
                    {"id": nid, "text": txt, "hash": node_hash(txt)}
                    for nid, txt in SYNTHETIC_D192_BENCH_ITEMS
                ]
                status, payload = _post_batch(host, port, items)
                self.assertEqual(status, 200)
                # Exactly 1 additional embed call for the batch (zero duplicate embedding).
                self.assertEqual(embed_calls, 2)

                by_id = {entry["id"]: entry["result"]["signals"] for entry in payload["results"]}
                first_id = SYNTHETIC_D192_BENCH_ITEMS[0][0]
                sc_sigs = [s for s in by_id[first_id] if s["kind"] == "source_coverage"]
                self.assertGreaterEqual(len(sc_sigs), 1)
                # Attached only to nodes[0].node_id
                for nid, _ in SYNTHETIC_D192_BENCH_ITEMS[1:]:
                    self.assertEqual(
                        [s for s in by_id[nid] if s["kind"] == "source_coverage"],
                        [],
                    )
                for sig in sc_sigs:
                    self.assertEqual(sig["node_id"], first_id)
                    self.assertEqual(sig["level"], "document")
                    self.assertEqual(sig["kind"], "source_coverage")
                    self.assertEqual(sig["layer"], "provisional")
                    self.assertGreaterEqual(sig["confidence"], 0.0)
                    self.assertLessEqual(sig["confidence"], 1.0)
                    val = sig["value"]
                    self.assertEqual(
                        set(val.keys()),
                        {
                            "observation",
                            "section_id",
                            "section_heading",
                            "section_type",
                            "span",
                            "writer_note",
                            "evidence",
                            "fact_id",
                            "fact_text",
                            "source_id",
                            "heading",
                            "best_similarity",
                            "best_match_unit_id",
                        },
                    )
                    self.assertIn(
                        val["observation"],
                        ("unaddressed_source_item", "partial_source_coverage"),
                    )
                    lint_non_directive_label(sig["kind"])
                    lint_non_directive_label(sig["method_ref"])
                    lint_non_directive_label(sig["layer"])
                    lint_non_directive_label(val["observation"])
            handler.shutdown()

            # Confirmed layer when entailment_fn is supplied to make_source_coverage_detector
            facts = embed_source_facts(SYNTHETIC_D192_SOURCE_FACTS, base_embed)
            detector = make_source_coverage_detector(
                facts,
                entailment_fn=lambda premise, hypothesis: 0.9 if premise == hypothesis else 0.1,
            )
            nodes = tuple(
                DirtyNode(node_id=nid, text=txt, content_hash=node_hash(txt))
                for nid, txt in SYNTHETIC_D192_BENCH_ITEMS
            )
            sigs = detector(nodes, base_embed(nodes))
            self.assertGreaterEqual(len(sigs), 1)
            for sig in sigs:
                self.assertEqual(sig["layer"], "confirmed")
                self.assertEqual(sig["level"], "document")
                self.assertEqual(sig["node_id"], nodes[0].node_id)

    def test_opt_in_5layer_full_stack_benchmark_hash_stub(self):
        envelope = _build_length_only_other_envelope()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            onnx_path = _export_tiny_onnx(tmp_dir / "tiny.onnx", dim=64)
            env_path = tmp_dir / "pacing_envelope.json"
            env_path.write_text(json.dumps(envelope.to_dict()), encoding="utf-8")
            out_path = tmp_dir / "bench_5layer.json"

            summary = run_benchmark(
                onnx_path=onnx_path,
                out_path=out_path,
                embedder="hash-stub",
                device="cpu",
                warmup=1,
                repeats=3,
                enable_contextual_density=True,
                enable_cross_section_consistency=True,
                enable_section_pacing=True,
                pacing_envelope_path=env_path,
                enable_source_coverage=True,
            )
            self.assertTrue(out_path.is_file())
            self.assertEqual(summary["http_status"], 200)
            self.assertEqual(summary["synthetic_sentences"], 12)
            self.assertIs(summary["enable_source_coverage"], True)
            self.assertIsNone(summary["source_facts_path"])

            gv = summary["gate_verification"]
            self.assertEqual(
                gv["emitted_kinds"],
                [
                    "contextual_density",
                    "cross_section_consistency",
                    "redundancy",
                    "section_pacing",
                    "source_coverage",
                ],
            )
            self.assertTrue(gv["move_gated_off_under_i6"])
            self.assertNotIn("move", gv["emitted_kinds"])
            self.assertTrue(gv["i4_fields_valid"])
            self.assertTrue(gv["i8_clean"])
            self.assertTrue(gv["source_coverage_emitted"])
            self.assertGreaterEqual(gv["source_coverage_count"], 1)
            self.assertTrue(gv["source_coverage_d197_clean"])

            stages = summary["stage_breakdown_ms"]
            self.assertEqual(
                set(stages.keys()),
                {
                    "embed_ms",
                    "classify_ms",
                    "redundancy_ms",
                    "contextual_density_ms",
                    "cross_section_consistency_ms",
                    "section_pacing_ms",
                    "source_coverage_ms",
                },
            )
            for stage_stats in stages.values():
                self.assertIn("mean_ms", stage_stats)
                self.assertIn("median_ms", stage_stats)
                self.assertIn("p95_ms", stage_stats)
                self.assertIn("max_ms", stage_stats)

            # Counts-only JSON hygiene: zero passage or fact text, I8 + D-197 clean
            raw_json = out_path.read_text(encoding="utf-8")
            lint_non_directive_label(raw_json)
            low = raw_json.lower()
            for forbidden_snippet in (
                "self_text",
                "other_text",
                "manifold",
                "general approach",
                "calibration drift",
                "helium",
                "sapphire",
                "interferometer",
            ):
                self.assertNotIn(forbidden_snippet, low)
            for banned in BANNED_WORDS:
                self.assertNotIn(banned, low)

            # Registry remains untouched (I6: 6 pre-registered kinds)
            self.assertEqual(len(registered_kinds()), 6)

    def test_cli_parser_serve_and_bench_source_coverage_flags(self):
        parser = build_parser()
        for subcmd, extra in (
            ("serve", ["--onnx-model", "tiny.onnx"]),
            ("bench", ["--onnx-model", "tiny.onnx", "--out", "/tmp/out.json"]),
        ):
            default_args = parser.parse_args([subcmd, *extra])
            self.assertIs(default_args.enable_source_coverage, False)
            self.assertIsNone(default_args.source_facts_json)

            opt_in_args = parser.parse_args(
                [
                    subcmd,
                    *extra,
                    "--enable-source-coverage",
                    "--source-facts-json",
                    "/tmp/facts.json",
                ]
            )
            self.assertIs(opt_in_args.enable_source_coverage, True)
            self.assertEqual(opt_in_args.source_facts_json, "/tmp/facts.json")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            onnx_path = _export_tiny_onnx(tmp_dir / "tiny.onnx", dim=64)
            facts_path = tmp_dir / "custom_facts.json"
            facts_path.write_text(
                json.dumps({"facts": list(SYNTHETIC_D192_SOURCE_FACTS)}),
                encoding="utf-8",
            )
            out_path = tmp_dir / "cli_bench_sc.json"
            rc = main(
                [
                    "bench",
                    "--onnx-model",
                    str(onnx_path),
                    "--out",
                    str(out_path),
                    "--embedder",
                    "hash-stub",
                    "--device",
                    "cpu",
                    "--warmup",
                    "1",
                    "--repeats",
                    "2",
                    "--enable-source-coverage",
                    "--source-facts-json",
                    str(facts_path),
                ]
            )
            self.assertEqual(rc, 0)
            summary = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["synthetic_sentences"], 12)
            self.assertIs(summary["enable_source_coverage"], True)
            self.assertEqual(summary["source_facts_path"], str(facts_path))
            self.assertTrue(summary["gate_verification"]["source_coverage_emitted"])
            self.assertTrue(summary["gate_verification"]["source_coverage_d197_clean"])
            self.assertIn("source_coverage_ms", summary["stage_breakdown_ms"])


class D192LiveNLIWiringTest(unittest.TestCase):
    def test_default_off_never_loads_nli_and_keeps_source_coverage_provisional(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            onnx_path = _export_tiny_onnx(tmp_dir / "tiny.onnx", dim=32)
            embed_fn = make_hash_stub_embedder(dim=32)
            facts = embed_source_facts(SYNTHETIC_D192_SOURCE_FACTS, embed_fn)

            with mock.patch(
                "service.live_analysis_server.load_local_nli_scorer",
                side_effect=AssertionError("load_local_nli_scorer must not be called when enable_nli=False"),
            ) as mocked_loader:
                service, handler = build_live_analysis_service(
                    onnx_path=onnx_path,
                    embedder="hash-stub",
                    embed_fn=embed_fn,
                    host="127.0.0.1",
                    port=0,
                    enable_contextual_density=True,
                    enable_cross_section_consistency=True,
                    enable_source_coverage=True,
                    source_facts=facts,
                    enable_nli=False,
                )
                with service:
                    host, port = service.address
                    items = [
                        {"id": nid, "text": txt, "hash": node_hash(txt)}
                        for nid, txt in SYNTHETIC_D192_BENCH_ITEMS
                    ]
                    status, payload = _post_batch(host, port, items)
                    self.assertEqual(status, 200)
                    sc_sigs = [
                        s
                        for entry in payload["results"]
                        for s in entry["result"]["signals"]
                        if s["kind"] == "source_coverage"
                    ]
                    self.assertGreaterEqual(len(sc_sigs), 1)
                    for sig in sc_sigs:
                        self.assertEqual(sig["layer"], "provisional")
                handler.shutdown()

                out_path = tmp_dir / "bench_nli_off.json"
                summary = run_benchmark(
                    onnx_path=onnx_path,
                    out_path=out_path,
                    embedder="hash-stub",
                    device="cpu",
                    warmup=1,
                    repeats=2,
                    enable_source_coverage=True,
                    enable_nli=False,
                )
                self.assertIs(summary["enable_nli"], False)
                self.assertIsNone(summary["nli_model_id"])
                self.assertEqual(summary["nli_load_s"], 0.0)
                self.assertFalse(
                    summary["gate_verification"].get("source_coverage_confirmed_layer", False)
                )
                mocked_loader.assert_not_called()

    def test_strict_enable_nli_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            onnx_path = _export_tiny_onnx(tmp_dir / "tiny.onnx", dim=16)
            embed_fn = make_hash_stub_embedder(dim=16)

            for bad in (1, 0, "true", None):
                with self.assertRaises((TypeError, ValueError)):
                    build_live_analysis_service(
                        onnx_path=onnx_path,
                        embedder="hash-stub",
                        embed_fn=embed_fn,
                        enable_nli=bad,  # type: ignore[arg-type]
                    )
                with self.assertRaises((TypeError, ValueError)):
                    run_benchmark(
                        onnx_path=onnx_path,
                        out_path=tmp_dir / "bad_nli.json",
                        embedder="hash-stub",
                        device="cpu",
                        warmup=0,
                        repeats=1,
                        enable_nli=bad,  # type: ignore[arg-type]
                    )

            with self.assertRaises(TypeError):
                build_live_analysis_service(
                    onnx_path=onnx_path,
                    embedder="hash-stub",
                    embed_fn=embed_fn,
                    enable_nli=True,
                    nli_fn="not-callable",  # type: ignore[arg-type]
                )

            with self.assertRaises(ValueError):
                build_live_analysis_service(
                    onnx_path=onnx_path,
                    embedder="hash-stub",
                    embed_fn=embed_fn,
                    enable_nli=True,
                    nli_model="   ",
                )

    def test_injected_shared_nli_fn_feeds_all_three_detectors_over_loopback(self):
        envelope = _build_length_only_other_envelope()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            onnx_path = _export_tiny_onnx(tmp_dir / "tiny.onnx", dim=64)
            embed_fn = make_hash_stub_embedder(dim=64)
            facts = embed_source_facts(SYNTHETIC_D192_SOURCE_FACTS, embed_fn)

            calls: list[tuple[str, str]] = []

            def stub_nli(premise: str, hypothesis: str) -> EntailmentResult:
                calls.append((premise, hypothesis))
                # Trigger factual contradiction on cooling manifold pair
                if "18.5 kPa" in premise and "31.2 kPa" in hypothesis:
                    return EntailmentResult(
                        label="contradicts",
                        entailment_prob=0.05,
                        neutral_prob=0.10,
                        contradiction_prob=0.85,
                    )
                if "31.2 kPa" in premise and "18.5 kPa" in hypothesis:
                    return EntailmentResult(
                        label="contradicts",
                        entailment_prob=0.05,
                        neutral_prob=0.10,
                        contradiction_prob=0.85,
                    )
                # Entail exact verbatim matches (e.g. fact_01 vs sec1::s1)
                if premise.strip() == hypothesis.strip():
                    return EntailmentResult(
                        label="entails",
                        entailment_prob=0.95,
                        neutral_prob=0.04,
                        contradiction_prob=0.01,
                    )
                # Entail metadiscourse restatement if preceded by context
                if "general approach" in hypothesis:
                    return EntailmentResult(
                        label="entails",
                        entailment_prob=0.90,
                        neutral_prob=0.08,
                        contradiction_prob=0.02,
                    )
                return EntailmentResult(
                    label="neutral",
                    entailment_prob=0.05,
                    neutral_prob=0.90,
                    contradiction_prob=0.05,
                )

            with mock.patch(
                "service.live_analysis_server.load_local_nli_scorer",
                side_effect=AssertionError("load_local_nli_scorer must not be called when nli_fn is injected"),
            ):
                service, handler = build_live_analysis_service(
                    onnx_path=onnx_path,
                    embedder="hash-stub",
                    embed_fn=embed_fn,
                    host="127.0.0.1",
                    port=0,
                    enable_contextual_density=True,
                    enable_cross_section_consistency=True,
                    enable_section_pacing=True,
                    pacing_envelope=envelope,
                    enable_source_coverage=True,
                    source_facts=facts,
                    enable_nli=True,
                    nli_fn=stub_nli,
                )
                with service:
                    host, port = service.address
                    items = [
                        {"id": nid, "text": txt, "hash": node_hash(txt)}
                        for nid, txt in SYNTHETIC_D192_BENCH_ITEMS
                    ]
                    status, payload = _post_batch(host, port, items)
                    self.assertEqual(status, 200)

                    all_sigs = [
                        sig
                        for entry in payload["results"]
                        for sig in entry["result"]["signals"]
                    ]
                    emitted_kinds = {sig["kind"] for sig in all_sigs}
                    self.assertEqual(
                        emitted_kinds,
                        {
                            "contextual_density",
                            "cross_section_consistency",
                            "redundancy",
                            "section_pacing",
                            "source_coverage",
                        },
                    )
                    self.assertNotIn("move", emitted_kinds)

                    # Verify all 3 NLI-capable detectors invoked stub_nli:
                    # 1. contextual_density saw entailment_prob on sec1::s3
                    cd_sigs = [s for s in all_sigs if s["kind"] == "contextual_density"]
                    self.assertTrue(
                        any(
                            s["value"].get("entailment_prob") is not None
                            and "contextual_restatement" in s["value"].get("reasons", [])
                            for s in cd_sigs
                        ),
                        f"expected contextual_density to invoke shared NLI scorer; got {cd_sigs}",
                    )
                    # 2. cross_section_consistency emitted factual_contradiction (layer=confirmed)
                    csc_sigs = [s for s in all_sigs if s["kind"] == "cross_section_consistency"]
                    self.assertTrue(
                        any(
                            s["value"].get("observation") == "factual_contradiction"
                            and s["layer"] == "confirmed"
                            for s in csc_sigs
                        ),
                        f"expected cross_section_consistency factual_contradiction; got {csc_sigs}",
                    )
                    # 3. source_coverage emitted layer="confirmed"
                    sc_sigs = [s for s in all_sigs if s["kind"] == "source_coverage"]
                    self.assertGreaterEqual(len(sc_sigs), 1)
                    for sig in sc_sigs:
                        self.assertEqual(sig["layer"], "confirmed")

                    # Verify I4 / I8 / D-197 on every signal
                    for sig in all_sigs:
                        self.assertGreaterEqual(sig["confidence"], 0.0)
                        self.assertLessEqual(sig["confidence"], 1.0)
                        self.assertTrue(isinstance(sig["method_ref"], str) and sig["method_ref"].strip())
                        self.assertIn(sig["layer"], ("provisional", "confirmed"))
                        blob = json.dumps(sig).lower()
                        for banned in BANNED_WORDS:
                            self.assertNotIn(banned, blob)

                    # Confirm stub_nli was called for all 3 detectors (context, cross-section, facts)
                    self.assertGreater(len(calls), 0)
                    self.assertTrue(any("general approach" in hyp for _, hyp in calls))
                    self.assertTrue(any("31.2 kPa" in hyp for _, hyp in calls))
                    self.assertTrue(any("interferometers" in hyp or "Helium" in hyp for _, hyp in calls))
                handler.shutdown()

    def test_load_local_nli_scorer_is_thread_safe_under_concurrent_calls(self):
        active = 0
        max_active = 0
        total_calls = 0
        counter_lock = threading.Lock()

        def fake_raw_scorer(premise: str, hypothesis: str) -> EntailmentResult:
            nonlocal active, max_active, total_calls
            with counter_lock:
                active += 1
                if active > max_active:
                    max_active = active
            time.sleep(0.015)
            with counter_lock:
                active -= 1
                total_calls += 1
            return EntailmentResult(
                label="neutral",
                entailment_prob=0.1,
                neutral_prob=0.8,
                contradiction_prob=0.1,
            )

        with mock.patch(
            "service.live_analysis_server._build_standalone_deberta_nli_fn",
            return_value=(fake_raw_scorer, {"device": "cpu", "calls": 0, "elapsed_s": 0.0}),
        ) as mocked_builder:
            scorer, stats = load_local_nli_scorer(DEFAULT_NLI_MODEL_ID)
            mocked_builder.assert_called_once_with(DEFAULT_NLI_MODEL_ID, batch_size=32)
            self.assertEqual(stats["device"], "cpu")
            self.assertIn("load_s", stats)
            self.assertTrue(callable(getattr(scorer, "score_batch", None)))

            n_threads = 6
            barrier = threading.Barrier(n_threads)
            results: list[EntailmentResult] = []
            res_lock = threading.Lock()

            def worker(idx: int) -> None:
                barrier.wait()
                if idx % 2 == 0:
                    res = scorer(f"premise {idx}", f"hypothesis {idx}")
                    with res_lock:
                        results.append(res)
                else:
                    batch_res = scorer.score_batch(
                        [(f"premise {idx}a", f"hypothesis {idx}a"), (f"premise {idx}b", f"hypothesis {idx}b")]
                    )
                    with res_lock:
                        results.extend(batch_res)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)

            # 3 single-pair calls + 3 batches of 2 = 9 scored pairs
            self.assertEqual(len(results), 9)
            self.assertEqual(total_calls, 9)
            self.assertEqual(max_active, 1, "load_local_nli_scorer must serialize concurrent calls")
            # Live stats (PR #1851 nit closed: not a stale snapshot)
            self.assertEqual(stats["calls"], 9)
            self.assertGreater(stats["elapsed_s"], 0.0)

    def test_nli_adapters_propagate_score_batch_and_preserve_plain_callables(self):
        # Plain callable without score_batch -> adapters must NOT expose score_batch
        plain = lambda p, h: EntailmentResult("entails", 0.9, 0.05, 0.05)
        ent_plain = _adapt_nli_for_entailment_result(plain)
        cd_plain = _adapt_nli_for_contextual_density(plain)
        self.assertIsNone(getattr(ent_plain, "score_batch", None))
        self.assertIsNone(getattr(cd_plain, "score_batch", None))
        self.assertEqual(ent_plain("a", "b").entailment_prob, 0.9)
        self.assertAlmostEqual(cd_plain("a", "b"), 0.9)

        # Scorer with score_batch -> both adapters propagate score_batch
        batch_seen: list[list[tuple[str, str]]] = []

        class RawObj:
            def __init__(self, e: float, n: float, c: float) -> None:
                self.entailment_prob = e
                self.neutral_prob = n
                self.contradiction_prob = c

        class BatchedScorer:
            def __call__(self, p: str, h: str) -> RawObj:
                raise AssertionError("single-pair call not expected")

            def score_batch(self, pairs: list[tuple[str, str]]) -> list[RawObj]:
                batch_seen.append(list(pairs))
                return [RawObj(0.85, 0.10, 0.05) for _ in pairs]

        ent_batched = _adapt_nli_for_entailment_result(BatchedScorer())
        cd_batched = _adapt_nli_for_contextual_density(BatchedScorer())
        self.assertTrue(callable(getattr(ent_batched, "score_batch", None)))
        self.assertTrue(callable(getattr(cd_batched, "score_batch", None)))

        pairs = [("p1", "h1"), ("p2", "h2")]
        ent_res = ent_batched.score_batch(pairs)
        self.assertEqual(len(ent_res), 2)
        self.assertTrue(all(isinstance(r, EntailmentResult) and r.label == "entails" for r in ent_res))
        cd_res = cd_batched.score_batch(pairs)
        self.assertEqual(cd_res, [0.85, 0.85])
        self.assertEqual(len(batch_seen), 2)

    def test_5layer_loopback_invokes_score_batch_across_all_three_detectors(self):
        envelope = _build_length_only_other_envelope()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            onnx_path = _export_tiny_onnx(tmp_dir / "tiny.onnx", dim=64)
            embed_fn = make_hash_stub_embedder(dim=64)
            facts = embed_source_facts(SYNTHETIC_D192_SOURCE_FACTS, embed_fn)

            batch_calls: list[list[tuple[str, str]]] = []

            class BatchedStubNLI:
                def __call__(self, premise: str, hypothesis: str) -> EntailmentResult:
                    raise AssertionError(
                        "per-pair __call__ must not be invoked when score_batch is available"
                    )

                def score_batch(self, pairs: list[tuple[str, str]]) -> list[EntailmentResult]:
                    batch_calls.append(list(pairs))
                    out: list[EntailmentResult] = []
                    for premise, hypothesis in pairs:
                        if (
                            ("18.5 kPa" in premise and "31.2 kPa" in hypothesis)
                            or ("31.2 kPa" in premise and "18.5 kPa" in hypothesis)
                        ):
                            out.append(EntailmentResult("contradicts", 0.05, 0.10, 0.85))
                        elif premise.strip() == hypothesis.strip():
                            out.append(EntailmentResult("entails", 0.95, 0.04, 0.01))
                        elif "general approach" in hypothesis:
                            out.append(EntailmentResult("entails", 0.90, 0.08, 0.02))
                        else:
                            out.append(EntailmentResult("neutral", 0.05, 0.90, 0.05))
                    return out

            service, handler = build_live_analysis_service(
                onnx_path=onnx_path,
                embedder="hash-stub",
                embed_fn=embed_fn,
                host="127.0.0.1",
                port=0,
                enable_contextual_density=True,
                enable_cross_section_consistency=True,
                enable_section_pacing=True,
                pacing_envelope=envelope,
                enable_source_coverage=True,
                source_facts=facts,
                enable_nli=True,
                nli_fn=BatchedStubNLI(),
            )
            with service:
                host, port = service.address
                items = [
                    {"id": nid, "text": txt, "hash": node_hash(txt)}
                    for nid, txt in SYNTHETIC_D192_BENCH_ITEMS
                ]
                status, payload = _post_batch(host, port, items)
                self.assertEqual(status, 200)
                all_sigs = [
                    sig
                    for entry in payload["results"]
                    for sig in entry["result"]["signals"]
                ]
                sc_sigs = [s for s in all_sigs if s["kind"] == "source_coverage"]
                self.assertGreaterEqual(len(sc_sigs), 1)
                self.assertTrue(all(s["layer"] == "confirmed" for s in sc_sigs))
                # Expect exactly 3 score_batch calls: 1 contextual_density, 1 cross_section_consistency, 1 source_coverage
                self.assertEqual(len(batch_calls), 3)
            handler.shutdown()

    def test_run_benchmark_with_enable_nli_and_cli_flags_and_i9_isolation(self):
        envelope = _build_length_only_other_envelope()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            onnx_path = _export_tiny_onnx(tmp_dir / "tiny.onnx", dim=64)
            env_path = tmp_dir / "pacing_envelope.json"
            env_path.write_text(json.dumps(envelope.to_dict()), encoding="utf-8")
            out_path = tmp_dir / "bench_5layer_nli.json"

            def stub_nli(premise: str, hypothesis: str) -> EntailmentResult:
                if premise.strip() == hypothesis.strip():
                    return EntailmentResult(
                        label="entails",
                        entailment_prob=0.95,
                        neutral_prob=0.04,
                        contradiction_prob=0.01,
                    )
                return EntailmentResult(
                    label="neutral",
                    entailment_prob=0.05,
                    neutral_prob=0.90,
                    contradiction_prob=0.05,
                )

            summary = run_benchmark(
                onnx_path=onnx_path,
                out_path=out_path,
                embedder="hash-stub",
                device="cpu",
                warmup=1,
                repeats=2,
                enable_contextual_density=True,
                enable_cross_section_consistency=True,
                enable_section_pacing=True,
                pacing_envelope_path=env_path,
                enable_source_coverage=True,
                enable_nli=True,
                nli_fn=stub_nli,
            )
            self.assertTrue(out_path.is_file())
            self.assertEqual(summary["http_status"], 200)
            self.assertIs(summary["enable_nli"], True)
            self.assertEqual(summary["nli_model_id"], DEFAULT_NLI_MODEL_ID)
            self.assertIsInstance(summary["nli_load_s"], float)
            self.assertGreaterEqual(summary["nli_load_s"], 0.0)

            gv = summary["gate_verification"]
            self.assertTrue(gv["source_coverage_emitted"])
            self.assertTrue(gv["source_coverage_confirmed_layer"])
            self.assertTrue(gv["move_gated_off_under_i6"])
            self.assertTrue(gv["i4_fields_valid"])
            self.assertTrue(gv["i8_clean"])

            # Registry untouched (6 kinds)
            self.assertEqual(len(registered_kinds()), 6)

        # CLI parser flags for both serve and bench
        parser = build_parser()
        for subcmd, extra in (
            ("serve", ["--onnx-model", "tiny.onnx"]),
            ("bench", ["--onnx-model", "tiny.onnx", "--out", "/tmp/out.json"]),
        ):
            default_args = parser.parse_args([subcmd, *extra])
            self.assertIs(default_args.enable_nli, False)
            self.assertEqual(default_args.nli_model, DEFAULT_NLI_MODEL_ID)

            opt_in_args = parser.parse_args(
                [
                    subcmd,
                    *extra,
                    "--enable-nli",
                    "--nli-model",
                    "local/custom-nli",
                ]
            )
            self.assertIs(opt_in_args.enable_nli, True)
            self.assertEqual(opt_in_args.nli_model, "local/custom-nli")

        # I9 subprocess check: importing service.live_analysis_server loads zero torch/transformers
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, service.live_analysis_server; "
                    "bad = [m for m in ('torch', 'transformers') if m in sys.modules]; "
                    "assert not bad, f'unexpected top-level ML imports: {bad}'"
                ),
            ],
            cwd=str(REPO),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"I9 import check failed: {proc.stderr}")


def _export_tiny_binary_mark_onnx(
    path: Path,
    *,
    dim: int = 16,
    model_type: str = "logreg",
    present_dir_idx: int = 0,
    temperature: float | None = None,
) -> Path:
    """Export a tiny deterministic binary ('absent', 'present') ONNX mark head for unit tests."""
    rng = np.random.default_rng(100 + present_dir_idx)
    rows: list[tuple[str, str, str, str]] = []
    vectors: dict[str, list[float]] = {}
    pos_center = np.zeros(dim, dtype=np.float64)
    pos_center[present_dir_idx % dim] = 1.0
    neg_center = -pos_center
    idx_counter = 0
    for label, center in (("absent", neg_center), ("present", pos_center)):
        for _ in range(8):
            nid = f"m{idx_counter}"
            idx_counter += 1
            vec = center + rng.normal(0.0, 0.05, size=dim)
            vec = vec / np.linalg.norm(vec)
            rows.append((nid, "doc0", label, "llm_consensus"))
            vectors[nid] = vec.tolist()
    if model_type == "mlp":
        model: LogisticRegression | MLP = MLP(
            hidden=8, epochs=40, learning_rate=0.2, l2=1e-3, seed=0
        )
    else:
        model = LogisticRegression(epochs=40, learning_rate=0.5, l2=1e-3, seed=0)
    model.fit(rows, vectors)
    cal = TemperatureScaling(temperature) if temperature is not None else None
    export_onnx(model, path, calibrator=cal)
    return path


class LiveMarksOnnxWiringTest(unittest.TestCase):
    def _build_mixed_marks_summary(self, tmp_dir: Path, dim: int = 16) -> Path:
        cand_onnx = _export_tiny_binary_mark_onnx(
            tmp_dir / "cand_hedged.onnx",
            dim=dim,
            model_type="mlp",
            present_dir_idx=0,
            temperature=1.25,
        )
        base_onnx = _export_tiny_binary_mark_onnx(
            tmp_dir / "base_soc.onnx",
            dim=dim,
            model_type="logreg",
            present_dir_idx=1,
            temperature=0.85,
        )
        summary = {
            "schema": "ds03-live-mark-distill-run/1",
            "marks": {
                "states_own_conclusion": {
                    "active_source": "baseline",
                    "adopted": False,
                    "baseline_onnx_path": str(base_onnx),
                    "onnx_path": str(tmp_dir / "unused_candidate.onnx"),
                    "calibration": {
                        "onnx_path": str(base_onnx),
                        "temperature": 0.85,
                    },
                    "threshold_tuning": {"tau_present": 0.30},
                },
                "hedged": {
                    "active_source": "candidate",
                    "adopted": True,
                    "baseline_onnx_path": str(tmp_dir / "unused_baseline.onnx"),
                    "onnx_path": str(cand_onnx),
                    "calibration": {
                        "onnx_path": str(cand_onnx),
                        "temperature": 1.25,
                    },
                    "threshold_tuning": {"tau_present": 0.25},
                },
            },
        }
        summary_path = tmp_dir / "distill_marks_summary.json"
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        return summary_path

    def test_enable_marks_default_off_and_strict_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            onnx_path = _export_tiny_onnx(tmp_dir / "tiny.onnx", dim=16)
            embed_fn = make_hash_stub_embedder(dim=16)

            # Default OFF emits zero mark signals (I6)
            service, handler = build_live_analysis_service(
                onnx_path=onnx_path,
                embedder="hash-stub",
                embed_fn=embed_fn,
                host="127.0.0.1",
                port=0,
            )
            with service:
                host, port = service.address
                items = [
                    {"id": nid, "text": txt, "hash": node_hash(txt)}
                    for nid, txt in SYNTHETIC_BENCH_ITEMS
                ]
                status, payload = _post_batch(host, port, items)
                self.assertEqual(status, 200)
                kinds = {
                    s["kind"]
                    for entry in payload["results"]
                    for s in entry["result"]["signals"]
                }
                self.assertNotIn("mark", kinds)
            handler.shutdown()

            # Non-bool enable_marks rejected
            for bad in (1, 0, "true", None):
                with self.assertRaises((TypeError, ValueError)):
                    build_live_analysis_service(
                        onnx_path=onnx_path,
                        embedder="hash-stub",
                        embed_fn=embed_fn,
                        enable_marks=bad,  # type: ignore[arg-type]
                    )
                with self.assertRaises((TypeError, ValueError)):
                    run_benchmark(
                        onnx_path=onnx_path,
                        out_path=tmp_dir / "bad_marks.json",
                        embedder="hash-stub",
                        device="cpu",
                        warmup=0,
                        repeats=1,
                        enable_marks=bad,  # type: ignore[arg-type]
                    )

            # enable_marks=True without marks_summary_path or marks_fn raises ValueError
            with self.assertRaises(ValueError):
                build_live_analysis_service(
                    onnx_path=onnx_path,
                    embedder="hash-stub",
                    embed_fn=embed_fn,
                    enable_marks=True,
                )
            with self.assertRaises(ValueError):
                run_benchmark(
                    onnx_path=onnx_path,
                    out_path=tmp_dir / "missing_marks.json",
                    embedder="hash-stub",
                    device="cpu",
                    warmup=0,
                    repeats=1,
                    enable_marks=True,
                )

    def test_load_mark_onnx_heads_mixed_sources_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            summary_path = self._build_mixed_marks_summary(tmp_dir, dim=16)

            heads = load_mark_onnx_heads(summary_path)
            self.assertIsInstance(heads, tuple)
            self.assertEqual(len(heads), 2)
            # Deterministic sorted order
            self.assertEqual([h["mark"] for h in heads], ["hedged", "states_own_conclusion"])

            h_hedged, h_soc = heads
            self.assertEqual(h_hedged["active_source"], "candidate")
            self.assertEqual(h_hedged["model_kind"], "mlp")
            self.assertAlmostEqual(h_hedged["temperature"], 1.25, places=6)
            self.assertAlmostEqual(h_hedged["tau_present"], 0.25, places=6)

            self.assertEqual(h_soc["active_source"], "baseline")
            self.assertEqual(h_soc["model_kind"], "logreg")
            self.assertAlmostEqual(h_soc["temperature"], 0.85, places=6)
            self.assertAlmostEqual(h_soc["tau_present"], 0.30, places=6)

            # Missing ONNX path raises FileNotFoundError or ValueError
            missing_summary = tmp_dir / "missing_onnx.json"
            missing_summary.write_text(
                json.dumps(
                    {
                        "marks": {
                            "hedged": {
                                "active_source": "candidate",
                                "calibration": {"onnx_path": str(tmp_dir / "does_not_exist.onnx")},
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises((FileNotFoundError, ValueError)):
                load_mark_onnx_heads(missing_summary)

            # Non-existent summary file raises FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                load_mark_onnx_heads(tmp_dir / "nonexistent_summary.json")

            # Empty marks mapping raises ValueError
            empty_summary = tmp_dir / "empty_marks.json"
            empty_summary.write_text(json.dumps({"marks": {}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_mark_onnx_heads(empty_summary)

    def test_make_marks_onnx_detector_threshold_filtering_i4_i8_d197_and_registry(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            summary_path = self._build_mixed_marks_summary(tmp_dir, dim=16)
            heads = load_mark_onnx_heads(summary_path)
            detector = make_marks_onnx_detector(heads)

            before_kinds = set(registered_kinds())
            nodes = (
                DirtyNode(node_id="sec1::s0", text="Pos direction 0", section_id="sec1"),
                DirtyNode(node_id="sec1::s1", text="Pos direction 1", section_id="sec1"),
                DirtyNode(node_id="sec1::s2", text="Neg both", section_id="sec1"),
            )
            vec0 = [1.0] + [0.0] * 15
            vec1 = [0.0, 1.0] + [0.0] * 14
            vec_neg = [-1.0, -1.0] + [0.0] * 14

            sigs = detector(nodes, [vec0, vec1, vec_neg])
            self.assertIsInstance(sigs, tuple)
            self.assertEqual(set(registered_kinds()), before_kinds)
            self.assertEqual(len(registered_kinds()), 6)

            by_node: dict[str, list[dict]] = {}
            for sig in sigs:
                by_node.setdefault(sig["node_id"], []).append(sig)
                self.assertEqual(sig["level"], "sentence")
                self.assertEqual(sig["kind"], "mark")
                self.assertEqual(sig["layer"], "provisional")
                self.assertEqual(sig["method_ref"], "ds03-live-marks-onnx-r313")
                self.assertGreaterEqual(sig["confidence"], 0.0)
                self.assertLessEqual(sig["confidence"], 1.0)
                val = sig["value"]
                self.assertIs(val["present"], True)
                self.assertGreaterEqual(val["prob"], val["threshold"])
                self.assertAlmostEqual(sig["confidence"], val["prob"], places=6)
                self.assertIn(val["active_source"], ("candidate", "baseline"))
                self.assertIn(val["model_kind"], ("mlp", "logreg"))
                lint_non_directive_label(sig["kind"])
                lint_non_directive_label(sig["method_ref"])
                lint_non_directive_label(val["mark"])
                blob = json.dumps(sig).lower()
                for banned in BANNED_WORDS:
                    self.assertNotIn(banned, blob)

            # vec0 should fire hedged, vec1 should fire states_own_conclusion, vec_neg should fire neither
            self.assertIn("hedged", {s["value"]["mark"] for s in by_node.get("sec1::s0", [])})
            self.assertIn(
                "states_own_conclusion",
                {s["value"]["mark"] for s in by_node.get("sec1::s1", [])},
            )
            self.assertEqual(by_node.get("sec1::s2", []), [])

    def test_make_marks_onnx_detector_shared_batch_validation_and_fake_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            dim = 16
            summary_path = self._build_mixed_marks_summary(tmp_dir, dim=dim)
            heads = load_mark_onnx_heads(summary_path)

            seen_inputs: list[object] = []
            for head in heads:
                clf = head["classifier"]
                orig_predict_proba = clf.predict_proba

                def _spy(vectors, *, level="sentence", _orig=orig_predict_proba):
                    seen_inputs.append(vectors)
                    return _orig(vectors, level=level)

                clf.predict_proba = _spy  # type: ignore[method-assign]

            detector = make_marks_onnx_detector(heads)
            nodes = (
                DirtyNode(node_id="sec1::s0", text="Pos direction 0", section_id="sec1"),
                DirtyNode(node_id="sec1::s1", text="Pos direction 1", section_id="sec1"),
            )
            vecs = [[1.0] + [0.0] * (dim - 1), [0.0, 1.0] + [0.0] * (dim - 2)]
            sigs = detector(nodes, vecs)
            self.assertGreater(len(sigs), 0)
            self.assertEqual(len(seen_inputs), len(heads))
            # Every OnnxClassifier head must receive the SAME pre-validated 2D float32 ndarray
            first_batch = seen_inputs[0]
            self.assertIsInstance(first_batch, np.ndarray)
            self.assertEqual(first_batch.dtype, np.float32)
            self.assertEqual(first_batch.shape, (2, dim))
            for inp in seen_inputs[1:]:
                self.assertIs(inp, first_batch)

        # Fallback compatibility: fake/non-ONNX classifiers still receive the original embeddings
        class _FakeMarkClf:
            labels = ("absent", "present")
            kind = "fake"

            def __init__(self) -> None:
                self.received: list[object] = []

            def predict_proba(self, vectors, *, level="sentence"):
                self.received.append(vectors)
                return [[0.1, 0.9] for _ in vectors]

        fake_clf = _FakeMarkClf()
        fake_detector = make_marks_onnx_detector(
            [
                {
                    "mark": "hedged",
                    "classifier": fake_clf,
                    "tau_present": 0.5,
                    "temperature": 1.0,
                    "model_kind": "fake",
                    "active_source": "candidate",
                }
            ]
        )
        nodes = (DirtyNode(node_id="sec1::s0", text="Fake check", section_id="sec1"),)
        raw_vecs = [[0.5, 0.5]]
        fake_sigs = fake_detector(nodes, raw_vecs)
        self.assertEqual(len(fake_sigs), 1)
        self.assertEqual(len(fake_clf.received), 1)
        self.assertIs(fake_clf.received[0], raw_vecs)

    def test_loopback_and_benchmark_single_embed_call_with_source_coverage_and_marks(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            dim = 16
            onnx_path = _export_tiny_onnx(tmp_dir / "tiny.onnx", dim=dim)
            summary_path = self._build_mixed_marks_summary(tmp_dir, dim=dim)

            raw_embed = make_hash_stub_embedder(dim=dim)
            facts = embed_source_facts(SYNTHETIC_D192_SOURCE_FACTS, raw_embed)

            embed_calls = 0

            def counting_embed(nodes: tuple[DirtyNode, ...]) -> list[list[float]]:
                nonlocal embed_calls
                embed_calls += 1
                return raw_embed(nodes)

            service, handler = build_live_analysis_service(
                onnx_path=onnx_path,
                embedder="hash-stub",
                embed_fn=counting_embed,
                host="127.0.0.1",
                port=0,
                enable_source_coverage=True,
                source_facts=facts,
                enable_marks=True,
                marks_summary_path=summary_path,
            )
            with service:
                host, port = service.address
                items = [
                    {"id": nid, "text": txt, "hash": node_hash(txt)}
                    for nid, txt in SYNTHETIC_D192_BENCH_ITEMS
                ]
                status, payload = _post_batch(host, port, items)
                self.assertEqual(status, 200)
                self.assertEqual(
                    embed_calls,
                    1,
                    "embed_fn must be called exactly once per /v1/batch request even with source_coverage + marks",
                )
                all_sigs = [
                    s
                    for entry in payload["results"]
                    for s in entry["result"]["signals"]
                ]
                kinds = {s["kind"] for s in all_sigs}
                self.assertIn("redundancy", kinds)
                self.assertIn("source_coverage", kinds)
                self.assertIn("mark", kinds)
                self.assertNotIn("move", kinds)
            handler.shutdown()

            # End-to-end run_benchmark with --enable-marks + --enable-source-coverage
            out_path = tmp_dir / "bench_marks.json"
            summary = run_benchmark(
                onnx_path=onnx_path,
                out_path=out_path,
                embedder="hash-stub",
                device="cpu",
                warmup=1,
                repeats=2,
                enable_source_coverage=True,
                enable_marks=True,
                marks_summary_path=summary_path,
            )
            self.assertTrue(out_path.is_file())
            self.assertEqual(summary["http_status"], 200)
            self.assertIs(summary["enable_marks"], True)
            self.assertEqual(summary["marks_summary_path"], str(summary_path))
            self.assertEqual(summary["marks_head_count"], 2)
            self.assertIn("marks_ms", summary["stage_breakdown_ms"])
            gv = summary["gate_verification"]
            self.assertTrue(gv["marks_emitted"])
            self.assertGreater(gv["marks_count"], 0)
            self.assertTrue(gv["marks_d197_clean"])
            self.assertTrue(gv["marks_i4_valid"])
            self.assertTrue(gv["single_embed_call_per_request"])
            self.assertTrue(gv["move_gated_off_under_i6"])
            self.assertEqual(len(registered_kinds()), 6)

        # CLI parser flags for serve and bench
        parser = build_parser()
        for subcmd, extra in (
            ("serve", ["--onnx-model", "tiny.onnx"]),
            ("bench", ["--onnx-model", "tiny.onnx", "--out", "/tmp/out.json"]),
        ):
            default_args = parser.parse_args([subcmd, *extra])
            self.assertIs(default_args.enable_marks, False)
            self.assertIsNone(default_args.marks_summary_json)

            opt_in_args = parser.parse_args(
                [
                    subcmd,
                    *extra,
                    "--enable-marks",
                    "--marks-summary-json",
                    "/tmp/distill_marks_summary.json",
                ]
            )
            self.assertIs(opt_in_args.enable_marks, True)
            self.assertEqual(
                opt_in_args.marks_summary_json, "/tmp/distill_marks_summary.json"
            )

        # I9 subprocess check: zero top-level torch/transformers imports
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, service.live_analysis_server; "
                    "bad = [m for m in ('torch', 'transformers') if m in sys.modules]; "
                    "assert not bad, f'unexpected top-level ML imports: {bad}'"
                ),
            ],
            cwd=str(REPO),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"I9 import check failed: {proc.stderr}")


class ScaledBenchmarkWorkloadTest(unittest.TestCase):
    def _build_multi_section_envelope(self):
        profiles = []
        for idx in range(6):
            for sec_type in SCALED_BENCH_SECTIONS:
                profiles.append(
                    SectionProfile(
                        doc_id=f"synth_pub_{idx}",
                        section_id=f"{sec_type}_{idx}",
                        section_type=sec_type,
                        word_count=800 + idx * 40,
                        sentence_count=35 + idx * 3,
                        role_counts={},
                    )
                )
        return fit_pacing_envelope(profiles, min_support=5)

    def test_build_scaled_bench_items_determinism_structure_and_validation(self):
        for bad in (0, -5, 11, True, False, 12.0, "30", None):
            with self.assertRaises(ValueError):
                build_scaled_bench_items(bad)  # type: ignore[arg-type]

        for n in (12, 30, 60):
            items_a = build_scaled_bench_items(n)
            items_b = build_scaled_bench_items(n)
            self.assertIsInstance(items_a, tuple)
            self.assertEqual(items_a, items_b)
            self.assertEqual(len(items_a), n)

            ids = [str(it["id"]) for it in items_a]
            self.assertEqual(len(set(ids)), n)

            sections_seen: dict[str, int] = {}
            for it in items_a:
                self.assertIn("id", it)
                self.assertIn("section_id", it)
                self.assertIn("text", it)
                self.assertIn("hash", it)
                sec = str(it["section_id"])
                txt = str(it["text"])
                self.assertIn(sec, SCALED_BENCH_SECTIONS)
                self.assertTrue(str(it["id"]).startswith(f"{sec}::"))
                self.assertEqual(it["hash"], node_hash(txt))
                self.assertGreaterEqual(len(txt.strip()), 20)
                sections_seen[sec] = sections_seen.get(sec, 0) + 1
                low = txt.lower()
                for banned in BANNED_WORDS:
                    self.assertNotIn(banned, low)

            self.assertEqual(set(sections_seen.keys()), set(SCALED_BENCH_SECTIONS))
            self.assertGreater(len(set(sections_seen.values())), 1)

    def test_run_benchmark_combined_6layer_marks_nli_scaled_30_offline(self):
        envelope = self._build_multi_section_envelope()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            dim = 16
            onnx_path = _export_tiny_onnx(tmp_dir / "tiny.onnx", dim=dim)
            env_path = tmp_dir / "pacing_envelope.json"
            env_path.write_text(json.dumps(envelope.to_dict()), encoding="utf-8")
            out_path = tmp_dir / "bench_6layer_marks_nli_30.json"

            class BatchedFakeNLI:
                def __call__(self, premise: str, hypothesis: str) -> EntailmentResult:
                    raise AssertionError("score_batch expected when available")

                def score_batch(
                    self, pairs: list[tuple[str, str]]
                ) -> list[EntailmentResult]:
                    out: list[EntailmentResult] = []
                    for premise, hypothesis in pairs:
                        if (
                            ("18.5 kPa" in premise and "31.2 kPa" in hypothesis)
                            or ("31.2 kPa" in premise and "18.5 kPa" in hypothesis)
                        ):
                            out.append(EntailmentResult("contradicts", 0.05, 0.10, 0.85))
                        elif premise.strip() == hypothesis.strip():
                            out.append(EntailmentResult("entails", 0.95, 0.04, 0.01))
                        else:
                            out.append(EntailmentResult("neutral", 0.05, 0.90, 0.05))
                    return out

            def fake_marks(
                nodes: tuple[DirtyNode, ...],
                vectors: list[list[float]],
            ) -> tuple[dict, ...]:
                del vectors
                emitted = []
                for idx in range(8):
                    node = nodes[idx % len(nodes)]
                    emitted.append(
                        {
                            "node_id": node.node_id,
                            "level": "sentence",
                            "kind": "mark",
                            "value": {
                                "mark": f"synthetic_mark_{idx}",
                                "present": True,
                                "prob": 0.85,
                                "threshold": 0.50,
                                "model_kind": "mlp",
                                "active_source": "candidate",
                            },
                            "confidence": 0.85,
                            "method_ref": "ds03-live-marks-onnx-r313",
                            "layer": "provisional",
                            "computed_at": "2026-12-26T00:00:00Z",
                        }
                    )
                return tuple(emitted)

            fake_marks.head_count = 8  # type: ignore[attr-defined]

            summary = run_benchmark(
                onnx_path=onnx_path,
                out_path=out_path,
                embedder="hash-stub",
                device="cpu",
                warmup=1,
                repeats=2,
                enable_contextual_density=True,
                enable_cross_section_consistency=True,
                enable_section_pacing=True,
                pacing_envelope_path=env_path,
                enable_source_coverage=True,
                enable_nli=True,
                nli_fn=BatchedFakeNLI(),
                enable_marks=True,
                marks_fn=fake_marks,
                scale_sentences=30,
            )
            self.assertTrue(out_path.is_file())
            self.assertEqual(summary["http_status"], 200)
            self.assertEqual(summary["scale_sentences"], 30)
            self.assertEqual(summary["n_sentences"], 30)
            self.assertEqual(summary["synthetic_sentences"], 30)
            self.assertEqual(summary["synthetic_sections"], 5)
            self.assertEqual(summary["marks_head_count"], 8)
            self.assertIs(summary["enable_marks"], True)
            self.assertIs(summary["enable_nli"], True)

            gv = summary["gate_verification"]
            self.assertEqual(gv["batch_size"], 30)
            self.assertTrue(gv["single_embed_call_per_request"])
            self.assertTrue(gv["source_coverage_confirmed_layer"])
            self.assertEqual(gv["marks_count"], 8)
            self.assertTrue(gv["move_gated_off_under_i6"])
            self.assertTrue(gv["i4_all_valid"])
            self.assertTrue(gv["i8_d197_all_clean"])
            self.assertTrue(gv["d198_all_symmetric"])
            self.assertEqual(len(registered_kinds()), 6)

            # Reject invalid scale_sentences in run_benchmark
            for bad_scale in (0, 11, True, False):
                with self.assertRaises(ValueError):
                    run_benchmark(
                        onnx_path=onnx_path,
                        out_path=tmp_dir / "bad_scale.json",
                        embedder="hash-stub",
                        device="cpu",
                        warmup=0,
                        repeats=1,
                        scale_sentences=bad_scale,  # type: ignore[arg-type]
                    )

    def test_cli_scale_sentences_parsing(self):
        parser = build_parser()
        default_args = parser.parse_args(
            ["bench", "--onnx-model", "tiny.onnx", "--out", "/tmp/out.json"]
        )
        self.assertIsNone(default_args.scale_sentences)

        scaled_args = parser.parse_args(
            [
                "bench",
                "--onnx-model",
                "tiny.onnx",
                "--out",
                "/tmp/out.json",
                "--scale-sentences",
                "60",
            ]
        )
        self.assertEqual(scaled_args.scale_sentences, 60)


class ModernBertLiveServerWiringTest(unittest.TestCase):
    def _make_fake_scorer(
        self,
        tmp_dir: Path,
        *,
        role_by_prefix: Mapping[str, str] | None = None,
        positive_marks_by_prefix: Mapping[str, tuple[str, ...]] | None = None,
    ):
        from analysis.modernbert_fast_path import ModernBertFastPathScorer
        from tests.test_modernbert_fast_path import (
            MARK_LABELS,
            ROLE_LABELS,
            _FakeModernBertBackend,
            _write_hf_model_dir,
        )

        mdir = _write_hf_model_dir(tmp_dir / "hf_model")
        role_map = dict(role_by_prefix or {})
        marks_map = dict(positive_marks_by_prefix or {})

        class _ConfigurableFakeBackend(_FakeModernBertBackend):
            def encode_text(self, text: str) -> list[int]:
                # Store text lookup keyed by token tuple so forward_spans can inspect it.
                toks = super().encode_text(text)
                self._tok_to_text[tuple(toks)] = text
                return toks

            def __init__(self) -> None:
                super().__init__()
                self._tok_to_text: dict[tuple[int, ...], str] = {}

            def forward_spans(
                self,
                input_ids: Sequence[int],
                span_starts: Sequence[int],
                span_ends: Sequence[int],
            ) -> tuple[list[list[float]], list[list[float]]]:
                role_logits, mark_logits = super().forward_spans(input_ids, span_starts, span_ends)
                for i, (s, e) in enumerate(zip(span_starts, span_ends, strict=True)):
                    span_text = self._tok_to_text.get(tuple(input_ids[s:e]), "")
                    for pref, rname in role_map.items():
                        if pref in span_text and rname in ROLE_LABELS:
                            row = [-2.0] * len(ROLE_LABELS)
                            row[ROLE_LABELS.index(rname)] = 4.0
                            role_logits[i] = row
                            break
                    for pref, mlist in marks_map.items():
                        if pref in span_text:
                            mrow = [-2.0] * len(MARK_LABELS)
                            for mname in mlist:
                                if mname in MARK_LABELS:
                                    mrow[MARK_LABELS.index(mname)] = 4.0
                            mark_logits[i] = mrow
                            break
                return role_logits, mark_logits

        backend = _ConfigurableFakeBackend()
        scorer = ModernBertFastPathScorer(
            mdir,
            backend=backend,
            max_live_tokens=1024,
            warmup_passes=0,
        )
        return scorer, backend

    def test_cli_fast_classifier_flags_and_onnx_rollback_defaults(self):
        parser = build_parser()

        serve_default = parser.parse_args(["serve", "--onnx-model", "tiny.onnx"])
        self.assertEqual(serve_default.fast_classifier, "onnx-mlp")
        self.assertIsNone(serve_default.hf_model_dir)
        self.assertEqual(serve_default.max_live_tokens, 1024)
        self.assertEqual(serve_default.operating_point, "strict_5pct")
        self.assertFalse(serve_default.enable_provisional_moves)

        serve_mb = parser.parse_args(
            [
                "serve",
                "--fast-classifier",
                "modernbert-hf",
                "--hf-model-dir",
                "/tmp/hf-model",
                "--max-live-tokens",
                "512",
                "--operating-point",
                "high_coverage_10pct",
            ]
        )
        self.assertEqual(serve_mb.fast_classifier, "modernbert-hf")
        self.assertEqual(serve_mb.hf_model_dir, "/tmp/hf-model")
        self.assertEqual(serve_mb.max_live_tokens, 512)
        self.assertEqual(serve_mb.operating_point, "high_coverage_10pct")
        self.assertIsNone(serve_mb.onnx_model)

        bench_mb = parser.parse_args(
            [
                "bench",
                "--fast-classifier",
                "modernbert-hf",
                "--hf-model-dir",
                "/tmp/hf-model",
                "--out",
                "/tmp/out.json",
                "--enable-marks",
            ]
        )
        self.assertEqual(bench_mb.fast_classifier, "modernbert-hf")
        self.assertEqual(bench_mb.hf_model_dir, "/tmp/hf-model")
        self.assertIsNone(bench_mb.onnx_model)
        self.assertTrue(bench_mb.enable_marks)

    def test_contextual_density_nli_threshold_default_is_090_and_substantive_marks_protect(self):
        from analysis.modernbert_fast_path import BundlePrediction
        from types import MappingProxyType

        # 1. Default entailment_threshold is 0.90 (R313/A806): 0.87 does NOT trigger, 0.92 DOES.
        nodes = (
            DirtyNode("sec1::s0", "The pressure sensor recorded 18.5 kPa across four cycles.", section_id="sec1"),
            DirtyNode("sec1::s1", "The recorded measurement remained stable throughout the test run.", section_id="sec1"),
        )
        det_087 = make_contextual_density_detector(entailment_fn=lambda p, h: 0.87)
        sigs_087 = det_087(nodes)
        self.assertFalse(
            any("contextual_restatement" in s["value"].get("reasons", []) for s in sigs_087)
        )
        det_092 = make_contextual_density_detector(entailment_fn=lambda p, h: 0.92)
        sigs_092 = det_092(nodes)
        self.assertTrue(
            any("contextual_restatement" in s["value"].get("reasons", []) for s in sigs_092)
        )

        # 2. Cached substantive mark protects a low-concrete-density sentence from being flagged.
        protected_node = DirtyNode(
            "sec1::s3",
            "In this section, we will discuss the general approach in general terms.",
            section_id="sec1",
        )
        pred_protected = BundlePrediction(
            node_id="sec1::s3",
            role_label="other",
            role_confidence=0.95,
            role_accepted=True,
            role_probs=MappingProxyType({"other": 0.95}),
            marks=MappingProxyType(
                {"cites_source": MappingProxyType({"p": 0.92, "positive": True, "threshold": 0.45})}
            ),
        )
        det_protected = make_contextual_density_detector(
            predictions_provider=lambda: {"sec1::s3": pred_protected},
        )
        self.assertEqual(det_protected((protected_node,)), ())

    def test_modernbert_fast_path_cached_embedder_v2_and_d206_gaps(self):
        from analysis.signal_contract import validate_signal_v2

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            scorer, backend = self._make_fake_scorer(
                tmp_dir,
                role_by_prefix={
                    "In this section": "other",
                    "cooling manifold pressure": "report_finding_or_observation",
                },
                positive_marks_by_prefix={
                    "cooling manifold pressure": ("quantified", "states_own_conclusion"),
                },
            )
            from analysis.fluff_pacing import SectionProfile, fit_pacing_envelope

            env = fit_pacing_envelope(
                [
                    SectionProfile(
                        doc_id=f"d{i}",
                        section_id="sec",
                        section_type="other",
                        word_count=100 + i * 20,
                        sentence_count=10 + i,
                        role_counts={},
                    )
                    for i in range(10)
                ]
            )
            env_path = tmp_dir / "pacing_envelope.json"
            env_path.write_text(json.dumps(env.to_dict()), encoding="utf-8")
            facts_path = tmp_dir / "facts.json"
            facts_path.write_text(
                json.dumps({"facts": list(SYNTHETIC_D192_SOURCE_FACTS)}),
                encoding="utf-8",
            )

            base_embed = make_hash_stub_embedder(dim=32)
            underlying_embed_texts: list[list[str]] = []

            def tracking_embed(nodes: tuple[DirtyNode, ...]) -> list[list[float]]:
                underlying_embed_texts.append([n.text for n in nodes])
                return base_embed(nodes)

            service, handler = build_live_analysis_service(
                onnx_path=None,
                fast_classifier="modernbert-hf",
                fast_scorer=scorer,
                embedder="hash-stub",
                embed_fn=tracking_embed,
                host="127.0.0.1",
                port=0,
                enable_contextual_density=True,
                enable_cross_section_consistency=True,
                enable_section_pacing=True,
                pacing_envelope_path=env_path,
                enable_source_coverage=True,
                source_facts_path=facts_path,
                enable_marks=True,
            )
            # LY-03 triage_cutoff synced with ModernBertFastPathScorer.role_accept_tau
            self.assertAlmostEqual(handler.triage_cutoff, scorer.role_accept_tau, places=6)

            with service:
                host, port = service.address
                items_v1 = [
                    {
                        "id": nid,
                        "text": txt,
                        "hash": node_hash(txt),
                        "section_id": nid.split("::", 1)[0],
                        "section_heading": f"Heading {nid.split('::', 1)[0]}",
                    }
                    for nid, txt in SYNTHETIC_D192_BENCH_ITEMS
                ]
                status1, payload1 = _post_batch(host, port, items_v1)
                self.assertEqual(status1, 200)

                # All 5 v2 signal kinds emitted and valid under stw.signal/v2!
                all_sigs = [
                    sig
                    for entry in payload1["results"]
                    for sig in entry["result"]["signals"]
                ]
                kinds = {s["kind"] for s in all_sigs}
                self.assertNotIn("move", kinds)
                self.assertTrue(
                    {
                        "redundancy",
                        "contextual_density",
                        "cross_section_consistency",
                        "section_pacing",
                        "source_coverage",
                        "mark",
                    }.issubset(kinds)
                )

                for sig in all_sigs:
                    if sig["kind"] in (
                        "redundancy",
                        "contextual_density",
                        "cross_section_consistency",
                        "section_pacing",
                        "source_coverage",
                    ):
                        validated = validate_signal_v2(sig)
                        self.assertEqual(validated["schema"], "stw.signal/v2")
                        if sig["kind"] in ("redundancy", "cross_section_consistency"):
                            pair = validated["value"]["pair"]
                            self.assertTrue(pair["anchor_a"]["context_text"])
                            self.assertTrue(pair["anchor_b"]["context_text"])
                            self.assertEqual(len(pair["anchor_a"]["highlight_span"]), 2)
                            self.assertEqual(len(pair["anchor_b"]["highlight_span"]), 2)
                    if sig["kind"] == "source_coverage":
                        # Live UI response preserves fact_text
                        self.assertTrue(sig["value"].get("fact_text"))

                # 2nd request: edit only 1 sentence in sec1 -> sec2 & sec3 hit section cache,
                # and 11/12 sentences hit CachedEmbedder LRU (only 1 dirty sentence embedded)!
                forwards_before = len(backend.forward_calls)
                embed_calls_before = len(underlying_embed_texts)
                items_v2 = [dict(it) for it in items_v1]
                edited_text = "Each titanium fixture was annealed for seven hours prior to baseline mounting."
                items_v2[2]["text"] = edited_text
                items_v2[2]["hash"] = node_hash(edited_text)
                status2, payload2 = _post_batch(host, port, items_v2)
                self.assertEqual(status2, 200)

                # Only 1 section forward call (sec1) instead of 3!
                self.assertEqual(len(backend.forward_calls) - forwards_before, 1)
                # Only 1 dirty sentence sent to underlying embedder!
                self.assertEqual(len(underlying_embed_texts) - embed_calls_before, 1)
                self.assertEqual(underlying_embed_texts[-1], [edited_text])
            handler.shutdown()

    def test_run_benchmark_modernbert_dirty_edit_counts_only_and_i9_clean(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            scorer, _ = self._make_fake_scorer(
                tmp_dir,
                role_by_prefix={
                    "In this section": "other",
                    "cooling manifold pressure": "report_finding_or_observation",
                },
                positive_marks_by_prefix={
                    "cooling manifold pressure": ("quantified", "states_own_conclusion"),
                },
            )
            from analysis.fluff_pacing import SectionProfile, fit_pacing_envelope

            env = fit_pacing_envelope(
                [
                    SectionProfile(
                        doc_id=f"d{i}",
                        section_id="sec",
                        section_type="other",
                        word_count=100 + i * 20,
                        sentence_count=10 + i,
                        role_counts={},
                    )
                    for i in range(10)
                ]
            )
            env_path = tmp_dir / "pacing_envelope.json"
            env_path.write_text(json.dumps(env.to_dict()), encoding="utf-8")
            out_path = tmp_dir / "bench_modernbert.json"
            summary = run_benchmark(
                onnx_path=None,
                fast_classifier="modernbert-hf",
                fast_scorer=scorer,
                out_path=out_path,
                embedder="hash-stub",
                device="cpu",
                warmup=1,
                repeats=3,
                enable_contextual_density=True,
                enable_cross_section_consistency=True,
                enable_section_pacing=True,
                pacing_envelope_path=env_path,
                enable_source_coverage=True,
                enable_marks=True,
            )
            self.assertEqual(summary["fast_classifier"], "modernbert-hf")
            self.assertIn("cold_initial_ms", summary)
            self.assertGreater(summary["cache_stats"]["embed_cache"]["hits"], 0)
            self.assertGreater(summary["cache_stats"]["section_cache"]["hits"], 0)
            gv = summary["gate_verification"]
            self.assertTrue(gv["single_embed_call_per_request"])
            self.assertTrue(gv["move_gated_off_under_i6"])
            self.assertTrue(gv["stw_signal_v2_valid"])
            self.assertTrue(gv["d199_paired_context_valid"])
            self.assertTrue(gv["source_coverage_fact_text_present"])
            # Counts-only summary JSON must never leak raw fact_text prose!
            raw_json = out_path.read_text(encoding="utf-8")
            self.assertNotIn("Helium mass spectrometry", raw_json)
            self.assertNotIn("Sapphire observation viewports", raw_json)

    def test_run_benchmark_shares_request_state_section_headings_and_predictions(self):
        """PR #1926 nit: bench and serve must share one threading.local request_state."""
        import service.live_analysis_server as live_mod

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            scorer, _ = self._make_fake_scorer(
                tmp_dir,
                role_by_prefix={
                    "In this section": "other",
                    "cooling manifold pressure": "report_finding_or_observation",
                },
                positive_marks_by_prefix={
                    "cooling manifold pressure": ("quantified", "states_own_conclusion"),
                },
            )
            out_path = tmp_dir / "bench_shared_state.json"
            observed_headings: list[tuple[str, str]] = []
            orig_post = live_mod._post_loopback_batch

            def post_with_headings(host, port, items):
                enriched = [
                    {
                        **it,
                        "section_heading": f"Heading {str(it['id']).split('::', 1)[0]}",
                    }
                    for it in items
                ]
                status, payload = orig_post(host, port, enriched)
                for entry in payload.get("results", []):
                    for sig in entry.get("result", {}).get("signals", []):
                        if sig.get("kind") == "cross_section_consistency":
                            pair = sig.get("value", {}).get("pair", {})
                            ha = pair.get("anchor_a", {}).get("section_heading", "")
                            hb = pair.get("anchor_b", {}).get("section_heading", "")
                            observed_headings.append((ha, hb))
                return status, payload

            with mock.patch.object(live_mod, "_post_loopback_batch", side_effect=post_with_headings):
                summary = run_benchmark(
                    onnx_path=None,
                    fast_classifier="modernbert-hf",
                    fast_scorer=scorer,
                    out_path=out_path,
                    embedder="hash-stub",
                    device="cpu",
                    warmup=0,
                    repeats=1,
                    enable_cross_section_consistency=True,
                    enable_marks=True,
                )

            self.assertEqual(summary["http_status"], 200)
            self.assertGreater(len(observed_headings), 0)
            for head_a, head_b in observed_headings:
                self.assertTrue(
                    head_a.startswith("Heading "),
                    f"expected shared request_state section_heading on anchor_a, got {head_a!r}",
                )
                self.assertTrue(
                    head_b.startswith("Heading "),
                    f"expected shared request_state section_heading on anchor_b, got {head_b!r}",
                )


class LiveDebugEndpointTest(unittest.TestCase):
    """AP-05 / CE-03 / LY-08: live read-only GET /v1/debug wiring on build_live_analysis_service."""

    @staticmethod
    def _get_debug(host: str, port: int) -> tuple[int, dict]:
        conn = http.client.HTTPConnection(host, port, timeout=10.0)
        try:
            conn.request("GET", "/v1/debug")
            resp = conn.getresponse()
            raw = resp.read()
            return resp.status, json.loads(raw.decode("utf-8"))
        finally:
            conn.close()

    def test_live_debug_endpoint_reports_caches_latency_disagreement_and_ce03_gates(self):
        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = _export_tiny_onnx(Path(tmp) / "tiny.onnx", dim=16)
            service, handler = build_live_analysis_service(
                onnx_path=onnx_path,
                fast_classifier="onnx-mlp",
                embedder="hash-stub",
                device="cpu",
                host="127.0.0.1",
                port=0,
            )
            try:
                with service:
                    host, port = service.address

                    # Before any batch: endpoint is live, read-only, with embed_cache and CE-03 gates
                    status0, snap0 = self._get_debug(host, port)
                    self.assertEqual(status0, 200)
                    self.assertIn("caches", snap0)
                    self.assertIn("latency", snap0)
                    self.assertIn("disagreement", snap0)
                    self.assertIn("gates", snap0)
                    cache_names0 = [c["name"] for c in snap0["caches"]]
                    self.assertIn("embed_cache", cache_names0)
                    embed0 = next(c for c in snap0["caches"] if c["name"] == "embed_cache")
                    self.assertEqual(embed0["lookups"], 0)
                    self.assertEqual(snap0["latency"], [])

                    # Verify CE-03 gates reflect real repo state (G-03/G-04 passed, move gated OFF under I6)
                    gates_by_id = {g["gate"]: g for g in snap0["gates"]["gates"]}
                    self.assertTrue(gates_by_id["G-03"]["passed"])
                    self.assertTrue(gates_by_id["G-04"]["passed"])
                    flags_by_name = {f["name"]: f for f in snap0["gates"]["flags"]}
                    self.assertFalse(flags_by_name["move"]["enabled"])
                    self.assertTrue(flags_by_name["move"]["compliant"])
                    self.assertEqual(snap0["gates"]["violations"], [])

                    # Run two identical batches so embed_cache records misses then hits, and latency records samples
                    items = [
                        {"id": nid, "text": text, "hash": node_hash(text)}
                        for nid, text in SYNTHETIC_BENCH_ITEMS[:4]
                    ]
                    st1, _ = _post_batch(host, port, items)
                    self.assertEqual(st1, 200)
                    st2, _ = _post_batch(host, port, items)
                    self.assertEqual(st2, 200)

                    status1, snap1 = self._get_debug(host, port)
                    self.assertEqual(status1, 200)
                    embed1 = next(c for c in snap1["caches"] if c["name"] == "embed_cache")
                    self.assertGreater(embed1["misses"], 0)
                    self.assertGreater(embed1["hits"], 0)
                    self.assertEqual(embed1["lookups"], embed1["hits"] + embed1["misses"])

                    latency_by_op = {entry["operation"]: entry for entry in snap1["latency"]}
                    self.assertIn("batch_total", latency_by_op)
                    self.assertEqual(latency_by_op["batch_total"]["count"], 2)
                    self.assertGreaterEqual(latency_by_op["batch_total"]["p50_ms"], 0.0)
                    self.assertIn("analysis_on_dirty", latency_by_op)
                    self.assertEqual(latency_by_op["analysis_on_dirty"]["count"], 2)

                    # Read-only: POST to /v1/debug returns 405
                    conn = http.client.HTTPConnection(host, port, timeout=10.0)
                    try:
                        conn.request("POST", "/v1/debug", body=b"{}", headers={"Content-Type": "application/json"})
                        resp = conn.getresponse()
                        resp.read()
                        self.assertEqual(resp.status, 405)
                    finally:
                        conn.close()
            finally:
                handler.shutdown()

    def test_live_debug_endpoint_includes_section_cache_when_modernbert_scorer_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            scorer, _ = ModernBertLiveServerWiringTest()._make_fake_scorer(
                Path(tmp),
                role_by_prefix={},
                positive_marks_by_prefix={},
            )
            service, handler = build_live_analysis_service(
                onnx_path=None,
                fast_classifier="modernbert-hf",
                fast_scorer=scorer,
                embedder="hash-stub",
                device="cpu",
                host="127.0.0.1",
                port=0,
            )
            try:
                with service:
                    host, port = service.address
                    status, snap = self._get_debug(host, port)
                    self.assertEqual(status, 200)
                    cache_names = {c["name"] for c in snap["caches"]}
                    self.assertIn("embed_cache", cache_names)
                    self.assertIn("section_cache", cache_names)
            finally:
                handler.shutdown()

    def test_import_live_analysis_server_does_not_load_torch_or_transformers(self):
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, service.live_analysis_server; "
                    "assert 'torch' not in sys.modules, 'torch imported'; "
                    "assert 'transformers' not in sys.modules, 'transformers imported'"
                ),
            ],
            cwd=str(REPO),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"I9 import check failed: {proc.stderr}")


class DirtyEditItemsSelectionTest(unittest.TestCase):
    """R313/A842: _dirty_edit_items targets methods::s2 on scaled fixtures and preserves introduction::s2."""

    def test_dirty_edit_items_targets_methods_s2_on_scaled_fixture_and_preserves_introduction_s2(self):
        from service.live_analysis_server import _dirty_edit_items

        scaled = [dict(it) for it in build_scaled_bench_items(12)]
        intro_s2_before = next(it for it in scaled if it["id"] == "introduction::s2")
        methods_s2_before = next(it for it in scaled if it["id"] == "methods::s2")

        edited = _dirty_edit_items(scaled, 7)
        intro_s2_after = next(it for it in edited if it["id"] == "introduction::s2")
        methods_s2_after = next(it for it in edited if it["id"] == "methods::s2")

        self.assertEqual(intro_s2_after["text"], intro_s2_before["text"])
        self.assertEqual(intro_s2_after["hash"], intro_s2_before["hash"])
        self.assertNotEqual(methods_s2_after["text"], methods_s2_before["text"])
        self.assertIn("cycle 7", methods_s2_after["text"])
        self.assertEqual(methods_s2_after["hash"], node_hash(methods_s2_after["text"]))

        # Built-in D-192 fixture still targets sec1::s2
        d192 = [
            {"id": nid, "text": txt, "hash": node_hash(txt)}
            for nid, txt in SYNTHETIC_D192_BENCH_ITEMS
        ]
        edited_d192 = _dirty_edit_items(d192, 3)
        sec1_s2_after = next(it for it in edited_d192 if it["id"] == "sec1::s2")
        self.assertIn("cycle 3", sec1_s2_after["text"])

        # Short list without sec1::s2 or methods::s2 falls back safely to index 0
        short = [
            {"id": "a::s0", "text": "alpha sentence text here.", "hash": node_hash("alpha sentence text here.")},
            {"id": "a::s1", "text": "beta sentence text here.", "hash": node_hash("beta sentence text here.")},
        ]
        edited_short = _dirty_edit_items(short, 2)
        self.assertIn("cycle 2", edited_short[0]["text"])
        self.assertEqual(edited_short[1]["text"], short[1]["text"])


class AsyncNliSlowPathTest(unittest.TestCase):
    """R313/A842: opt-in async background NLI slow-path routing, LY-05 staleness, LY-06 cache, clean shutdown."""

    def _get_debug(self, host: str, port: int) -> tuple[int, dict]:
        conn = http.client.HTTPConnection(host, port, timeout=10.0)
        try:
            conn.request("GET", "/v1/debug")
            resp = conn.getresponse()
            raw = resp.read()
            return resp.status, json.loads(raw.decode("utf-8"))
        finally:
            conn.close()

    def test_enable_async_nli_strict_validation_and_default_off(self):
        parser = build_parser()
        serve_default = parser.parse_args(["serve", "--onnx-model", "dummy.onnx"])
        bench_default = parser.parse_args(["bench", "--onnx-model", "dummy.onnx", "--out", "/tmp/x.json"])
        self.assertIs(serve_default.enable_async_nli, False)
        self.assertIs(bench_default.enable_async_nli, False)

        serve_opt = parser.parse_args(["serve", "--onnx-model", "dummy.onnx", "--enable-nli", "--enable-async-nli"])
        bench_opt = parser.parse_args(
            ["bench", "--onnx-model", "dummy.onnx", "--out", "/tmp/x.json", "--enable-nli", "--enable-async-nli"]
        )
        self.assertIs(serve_opt.enable_async_nli, True)
        self.assertIs(bench_opt.enable_async_nli, True)

        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = _export_tiny_onnx(Path(tmp) / "tiny.onnx", dim=16)
            for bad in (1, 0, "true", None, np.bool_(True)):
                with self.assertRaises(ValueError):
                    build_live_analysis_service(
                        onnx_path=onnx_path,
                        embedder="hash-stub",
                        device="cpu",
                        enable_nli=True,
                        enable_async_nli=bad,  # type: ignore[arg-type]
                    )
                with self.assertRaises(ValueError):
                    run_benchmark(
                        onnx_path=onnx_path,
                        out_path=Path(tmp) / "out.json",
                        embedder="hash-stub",
                        device="cpu",
                        warmup=0,
                        repeats=1,
                        enable_nli=True,
                        enable_async_nli=bad,  # type: ignore[arg-type]
                    )

            with self.assertRaises(ValueError):
                build_live_analysis_service(
                    onnx_path=onnx_path,
                    embedder="hash-stub",
                    device="cpu",
                    enable_nli=False,
                    enable_async_nli=True,
                )
            with self.assertRaises(ValueError):
                run_benchmark(
                    onnx_path=onnx_path,
                    out_path=Path(tmp) / "out.json",
                    embedder="hash-stub",
                    device="cpu",
                    warmup=0,
                    repeats=1,
                    enable_nli=False,
                    enable_async_nli=True,
                )

    def test_async_nli_non_blocking_fast_path_then_confirmed_cache_hit(self):
        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = _export_tiny_onnx(Path(tmp) / "tiny.onnx", dim=16)
            embedder = make_hash_stub_embedder(dim=16)
            embedded_facts = embed_source_facts(SYNTHETIC_D192_SOURCE_FACTS, embedder)
            nli_calls = {"count": 0}

            def slow_fake_nli(premise: str, hypothesis: str) -> EntailmentResult:
                nli_calls["count"] += 1
                if nli_calls["count"] == 1:
                    time.sleep(0.25)
                if "cooling manifold" in premise.lower() and "cooling manifold" in hypothesis.lower():
                    return EntailmentResult(
                        label="contradicts",
                        entailment_prob=0.02,
                        neutral_prob=0.05,
                        contradiction_prob=0.93,
                    )
                return EntailmentResult(
                    label="neutral",
                    entailment_prob=0.05,
                    neutral_prob=0.90,
                    contradiction_prob=0.05,
                )

            service, handler = build_live_analysis_service(
                onnx_path=onnx_path,
                embedder="hash-stub",
                device="cpu",
                enable_contextual_density=True,
                enable_cross_section_consistency=True,
                enable_source_coverage=True,
                source_facts=embedded_facts,
                enable_nli=True,
                enable_async_nli=True,
                nli_fn=slow_fake_nli,
            )
            items = [
                {"id": nid, "text": txt, "hash": node_hash(txt)}
                for nid, txt in SYNTHETIC_D192_BENCH_ITEMS
            ]
            try:
                with service:
                    host, port = service.address
                    t0 = time.perf_counter()
                    st1, body1 = _post_batch(host, port, items)
                    elapsed1_ms = (time.perf_counter() - t0) * 1000.0
                    self.assertEqual(st1, 200)
                    self.assertLess(
                        elapsed1_ms,
                        100.0,
                        f"First async-NLI /v1/batch blocked on slow NLI ({elapsed1_ms:.2f} ms)",
                    )
                    sigs1 = [s for r in body1["results"] for s in r["result"]["signals"]]
                    sc1 = [s for s in sigs1 if s["kind"] == "source_coverage"]
                    self.assertGreater(len(sc1), 0)
                    self.assertTrue(all(s["layer"] == "provisional" for s in sc1))

                    # Wait for background NLI worker to finish
                    self.assertTrue(service.async_nli.wait_idle(timeout=5.0))

                    # Second identical request hits cache with confirmed layer in < 50 ms
                    calls_before_hit = nli_calls["count"]
                    t1 = time.perf_counter()
                    st2, body2 = _post_batch(host, port, items)
                    elapsed2_ms = (time.perf_counter() - t1) * 1000.0
                    self.assertEqual(st2, 200)
                    self.assertLess(elapsed2_ms, 50.0)
                    self.assertEqual(nli_calls["count"], calls_before_hit)

                    sigs2 = [s for r in body2["results"] for s in r["result"]["signals"]]
                    sc2 = [s for s in sigs2 if s["kind"] == "source_coverage"]
                    self.assertGreater(len(sc2), 0)
                    self.assertTrue(all(s["layer"] == "confirmed" for s in sc2))
                    fc2 = [
                        s
                        for s in sigs2
                        if s["kind"] == "cross_section_consistency"
                        and s["value"].get("observation") == "factual_contradiction"
                        and s["layer"] == "confirmed"
                    ]
                    self.assertGreater(len(fc2), 0)

                    dbg_status, dbg = self._get_debug(host, port)
                    self.assertEqual(dbg_status, 200)
                    self.assertIn("async_nli", dbg)
                    stats = dbg["async_nli"]
                    self.assertGreaterEqual(stats["submitted"], 1)
                    self.assertGreaterEqual(stats["completed"], 1)
                    self.assertGreaterEqual(stats["cache_hits"], 1)
                    self.assertGreaterEqual(stats["cache_misses"], 1)
                    self.assertEqual(stats["in_flight"], 0)
                    self.assertGreaterEqual(stats["cache_size"], 1)
            finally:
                handler.shutdown()

    def test_async_nli_staleness_discard_on_inflight_edit(self):
        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = _export_tiny_onnx(Path(tmp) / "tiny.onnx", dim=16)
            embedder = make_hash_stub_embedder(dim=16)
            embedded_facts = embed_source_facts(SYNTHETIC_D192_SOURCE_FACTS, embedder)
            started = threading.Event()
            release = threading.Event()

            def gated_fake_nli(premise: str, hypothesis: str) -> EntailmentResult:
                if not started.is_set():
                    started.set()
                    release.wait(timeout=5.0)
                return EntailmentResult(
                    label="neutral",
                    entailment_prob=0.05,
                    neutral_prob=0.90,
                    contradiction_prob=0.05,
                )

            service, handler = build_live_analysis_service(
                onnx_path=onnx_path,
                embedder="hash-stub",
                device="cpu",
                enable_contextual_density=True,
                enable_cross_section_consistency=True,
                enable_source_coverage=True,
                source_facts=embedded_facts,
                enable_nli=True,
                enable_async_nli=True,
                nli_fn=gated_fake_nli,
            )
            items_a = [
                {"id": nid, "text": txt, "hash": node_hash(txt)}
                for nid, txt in SYNTHETIC_D192_BENCH_ITEMS
            ]
            items_b = [dict(it) for it in items_a]
            items_b[2]["text"] = "Each titanium fixture was annealed for nine hours prior to mounting."
            items_b[2]["hash"] = node_hash(items_b[2]["text"])

            try:
                with service:
                    host, port = service.address
                    st_a, _ = _post_batch(host, port, items_a)
                    self.assertEqual(st_a, 200)
                    self.assertTrue(started.wait(timeout=5.0))

                    # Edit while doc A is in-flight
                    st_b1, body_b1 = _post_batch(host, port, items_b)
                    self.assertEqual(st_b1, 200)
                    sc_b1 = [
                        s
                        for r in body_b1["results"]
                        for s in r["result"]["signals"]
                        if s["kind"] == "source_coverage"
                    ]
                    self.assertTrue(all(s["layer"] == "provisional" for s in sc_b1))

                    # Release doc A; its result must be stale-discarded and doc B computed
                    release.set()
                    self.assertTrue(service.async_nli.wait_idle(timeout=5.0))

                    stats = service.async_nli.stats()
                    self.assertGreaterEqual(stats["stale_discards"], 1)
                    self.assertEqual(stats["cache_size"], 1)

                    # Request doc B again -> confirmed cache hit
                    st_b2, body_b2 = _post_batch(host, port, items_b)
                    self.assertEqual(st_b2, 200)
                    sc_b2 = [
                        s
                        for r in body_b2["results"]
                        for s in r["result"]["signals"]
                        if s["kind"] == "source_coverage"
                    ]
                    self.assertTrue(all(s["layer"] == "confirmed" for s in sc_b2))
            finally:
                release.set()
                handler.shutdown()

    def test_async_nli_clean_shutdown_zero_leaked_threads_and_run_benchmark(self):
        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = _export_tiny_onnx(Path(tmp) / "tiny.onnx", dim=16)

            def fast_fake_nli(premise: str, hypothesis: str) -> EntailmentResult:
                return EntailmentResult(
                    label="neutral",
                    entailment_prob=0.05,
                    neutral_prob=0.90,
                    contradiction_prob=0.05,
                )

            service, handler = build_live_analysis_service(
                onnx_path=onnx_path,
                embedder="hash-stub",
                device="cpu",
                enable_contextual_density=True,
                enable_nli=True,
                enable_async_nli=True,
                nli_fn=fast_fake_nli,
            )
            items = [
                {"id": nid, "text": txt, "hash": node_hash(txt)}
                for nid, txt in SYNTHETIC_D192_BENCH_ITEMS
            ]
            with service:
                host, port = service.address
                st, _ = _post_batch(host, port, items)
                self.assertEqual(st, 200)
                service.async_nli.wait_idle(timeout=5.0)
            handler.shutdown()

            leaked = [
                t.name for t in threading.enumerate() if t.is_alive() and "ly01-async-nli" in t.name
            ]
            self.assertEqual(leaked, [], f"Leaked async NLI worker threads: {leaked}")

            # Also verify run_benchmark end-to-end with enable_async_nli=True
            out_path = Path(tmp) / "async_nli_bench.json"
            summary = run_benchmark(
                onnx_path=onnx_path,
                out_path=out_path,
                embedder="hash-stub",
                device="cpu",
                warmup=1,
                repeats=2,
                enable_contextual_density=True,
                enable_cross_section_consistency=True,
                enable_source_coverage=True,
                enable_nli=True,
                enable_async_nli=True,
                nli_fn=fast_fake_nli,
                scale_sentences=12,
            )
            self.assertIs(summary["enable_async_nli"], True)
            self.assertIn("async_nli_stats", summary)
            self.assertIn("confirmed_cache_hit_latency_ms", summary)
            self.assertTrue(summary["gate_verification"]["source_coverage_confirmed_layer"])
            self.assertTrue(summary["gate_verification"]["i4_all_valid"])
            self.assertTrue(summary["gate_verification"]["i8_d197_all_clean"])
            self.assertGreaterEqual(summary["async_nli_stats"]["cache_hits"], 1)

    def test_async_nli_doc_key_invalidates_on_section_id_or_heading_change(self):
        from service.live_analysis_server import _compute_async_nli_doc_key

        flags_key = (("contextual_density", True), ("cross_section_consistency", True))
        txt = "Each titanium fixture was annealed for six hours prior to mounting."
        ch = node_hash(txt)
        n_base = (DirtyNode(node_id="s1", text=txt, section_id="methods", content_hash=ch),)
        n_moved = (DirtyNode(node_id="s1", text=txt, section_id="results", content_hash=ch),)
        n_ws = (DirtyNode(node_id="s1", text=txt, section_id="  methods  ", content_hash=ch),)

        k_base = _compute_async_nli_doc_key(
            n_base, flags_key=flags_key, section_headings={"methods": "Methods"}
        )
        k_ws = _compute_async_nli_doc_key(
            n_ws, flags_key=flags_key, section_headings={"methods": "  Methods  "}
        )
        k_heading_changed = _compute_async_nli_doc_key(
            n_base, flags_key=flags_key, section_headings={"methods": "Experimental Methods"}
        )
        k_section_moved = _compute_async_nli_doc_key(
            n_moved, flags_key=flags_key, section_headings={"results": "Methods"}
        )
        self.assertEqual(k_base, k_ws)
        self.assertNotEqual(k_base, k_heading_changed)
        self.assertNotEqual(k_base, k_section_moved)

        # End-to-end HTTP /v1/batch cache invalidation on section_heading / section_id change
        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = _export_tiny_onnx(Path(tmp) / "tiny.onnx", dim=16)
            embedder = make_hash_stub_embedder(dim=16)
            embedded_facts = embed_source_facts(SYNTHETIC_D192_SOURCE_FACTS, embedder)

            def fast_fake_nli(premise: str, hypothesis: str) -> EntailmentResult:
                return EntailmentResult(
                    label="neutral",
                    entailment_prob=0.05,
                    neutral_prob=0.90,
                    contradiction_prob=0.05,
                )

            service, handler = build_live_analysis_service(
                onnx_path=onnx_path,
                embedder="hash-stub",
                device="cpu",
                enable_contextual_density=True,
                enable_source_coverage=True,
                source_facts=embedded_facts,
                enable_nli=True,
                enable_async_nli=True,
                nli_fn=fast_fake_nli,
            )
            base_items = [
                {
                    "id": nid,
                    "text": txt_i,
                    "hash": node_hash(txt_i),
                    "section_id": "methods",
                    "section_heading": "Methods",
                }
                for nid, txt_i in SYNTHETIC_D192_BENCH_ITEMS
            ]
            try:
                with service:
                    host, port = service.address
                    st1, _ = _post_batch(host, port, base_items)
                    self.assertEqual(st1, 200)
                    self.assertTrue(service.async_nli.wait_idle(timeout=5.0))
                    stats1 = service.async_nli.stats()
                    self.assertEqual(stats1["cache_misses"], 1)

                    # Same section_id + section_heading -> cache hit
                    st2, _ = _post_batch(host, port, base_items)
                    self.assertEqual(st2, 200)
                    stats2 = service.async_nli.stats()
                    self.assertEqual(stats2["cache_hits"], 1)
                    self.assertEqual(stats2["cache_misses"], 1)

                    # Change ONLY section_heading -> cache miss
                    renamed_items = [
                        {**it, "section_heading": "Experimental Setup"} for it in base_items
                    ]
                    st3, _ = _post_batch(host, port, renamed_items)
                    self.assertEqual(st3, 200)
                    self.assertTrue(service.async_nli.wait_idle(timeout=5.0))
                    stats3 = service.async_nli.stats()
                    self.assertEqual(stats3["cache_misses"], 2)

                    # Change ONLY section_id -> cache miss
                    moved_items = [{**it, "section_id": "results"} for it in renamed_items]
                    st4, _ = _post_batch(host, port, moved_items)
                    self.assertEqual(st4, 200)
                    self.assertTrue(service.async_nli.wait_idle(timeout=5.0))
                    stats4 = service.async_nli.stats()
                    self.assertEqual(stats4["cache_misses"], 3)
            finally:
                handler.shutdown()

    def test_async_nli_cache_hit_deep_copies_nested_signal_dicts(self):
        from service.live_analysis_server import AsyncNliCoordinator, _AsyncNliJobSnapshot

        def compute_nested(
            snap: _AsyncNliJobSnapshot, _is_stale: Callable[[], bool]
        ) -> tuple[dict[str, object], ...]:
            return (
                {
                    "node_id": "s1",
                    "kind": "source_coverage",
                    "layer": "confirmed",
                    "value": {"observation": "matched", "details": {"score": 0.92}},
                    "provenance": {"source": "nli", "meta": ["a", "b"]},
                    "pair": {"other_node_id": "s2", "spans": [{"start": 0, "end": 5}]},
                },
            )

        coord = AsyncNliCoordinator(compute_nested, max_entries=8, debounce_ms=0.0)
        try:
            snap = _AsyncNliJobSnapshot(
                nodes=(DirtyNode(node_id="s1", text="Sample text.", content_hash="h1"),),
                vectors=None,
                predictions={},
                section_headings={"sec1": "Methods"},
            )
            self.assertIsNone(coord.lookup_or_submit("k1", lambda: snap))
            self.assertTrue(coord.wait_idle(timeout=5.0))

            hit1 = coord.lookup_or_submit("k1", lambda: snap)
            self.assertIsNotNone(hit1)
            assert hit1 is not None
            # Mutate nested dicts and lists on returned signal
            hit1[0]["value"]["details"]["score"] = -999.0
            hit1[0]["provenance"]["meta"].append("tampered")
            hit1[0]["pair"]["spans"][0]["end"] = 999

            hit2 = coord.lookup_or_submit("k1", lambda: snap)
            self.assertIsNotNone(hit2)
            assert hit2 is not None
            self.assertEqual(hit2[0]["value"]["details"]["score"], 0.92)
            self.assertEqual(hit2[0]["provenance"]["meta"], ["a", "b"])
            self.assertEqual(hit2[0]["pair"]["spans"][0]["end"], 5)
        finally:
            coord.shutdown(wait=True)

    def test_async_nli_wrapped_handler_single_deepcopy_per_cached_signal_with_isolation(self):
        import copy as _copy
        from unittest.mock import patch
        import service.live_analysis_server as las

        nli_calls = {"count": 0}

        def fake_nli(premise: str, hypothesis: str) -> EntailmentResult:
            del premise, hypothesis
            nli_calls["count"] += 1
            return EntailmentResult(
                label="neutral",
                entailment_prob=0.05,
                neutral_prob=0.90,
                contradiction_prob=0.05,
            )

        def fake_embed(nodes):
            return [[1.0, 0.0, 0.0] for _ in nodes]

        def fake_classify(_nodes, _embs):
            return []

        source_facts = las.embed_source_facts(
            las.SYNTHETIC_D192_SOURCE_FACTS[:1], fake_embed
        )
        txt = "The experiment evaluated 60 sentences across sections."
        items = [
            {
                "id": "s1",
                "text": txt,
                "hash": node_hash(txt),
                "section_id": "sec1",
                "section_heading": "Methods",
            }
        ]
        service, handler = las.build_live_analysis_service(
            fast_classifier="onnx-mlp",
            embedder="hash-stub",
            host="127.0.0.1",
            port=0,
            enforce_gates=True,
            embed_fn=fake_embed,
            classify_fn=fake_classify,
            enable_source_coverage=True,
            source_facts=source_facts,
            enable_nli=True,
            enable_async_nli=True,
            nli_fn=fake_nli,
        )
        try:
            with service:
                host, port = service.address
                st1, _body1 = las._post_loopback_batch(host, port, items)
                self.assertEqual(st1, 200)
                self.assertIsNotNone(service.async_nli)
                assert service.async_nli is not None
                self.assertTrue(service.async_nli.wait_idle(timeout=5.0))
                self.assertGreaterEqual(nli_calls["count"], 1)

                # Count cached signals in the coordinator entry.
                with service.async_nli._lock:
                    cached_entries = list(service.async_nli._cache.values())
                self.assertEqual(len(cached_entries), 1)
                cached_sig_count = len(cached_entries[0])
                self.assertGreaterEqual(cached_sig_count, 1)

                deepcopy_calls = {"count": 0}
                real_deepcopy = _copy.deepcopy

                def counting_deepcopy(obj, memo=None):
                    deepcopy_calls["count"] += 1
                    return real_deepcopy(obj, memo)

                with patch.object(las.copy, "deepcopy", side_effect=counting_deepcopy):
                    st2, body2 = las._post_loopback_batch(host, port, items)
                self.assertEqual(st2, 200)
                self.assertEqual(
                    deepcopy_calls["count"],
                    cached_sig_count,
                    f"expected 1 deepcopy per cached signal ({cached_sig_count}), got {deepcopy_calls['count']}",
                )
                # Verify deep-copy mutation isolation on wrapped_handler output directly.
                res2 = service._handler(items)
                sc_sigs_2 = [
                    s
                    for r in res2
                    for s in r["signals"]
                    if s.get("kind") == "source_coverage"
                ]
                self.assertGreaterEqual(len(sc_sigs_2), 1)
                orig_obs = sc_sigs_2[0]["value"].get("observation")
                orig_fact_id = sc_sigs_2[0]["value"]["evidence"]["fact_id"]
                sc_sigs_2[0]["value"]["observation"] = "TAMPERED"
                sc_sigs_2[0]["value"]["evidence"]["fact_id"] = "TAMPERED"
                res3 = service._handler(items)
                sc_sigs_3 = [
                    s
                    for r in res3
                    for s in r["signals"]
                    if s.get("kind") == "source_coverage"
                ]
                self.assertEqual(sc_sigs_3[0]["value"].get("observation"), orig_obs)
                self.assertEqual(sc_sigs_3[0]["value"]["evidence"]["fact_id"], orig_fact_id)
        finally:
            handler.shutdown()


class D192ClaimRolesAndRolePacingTest(unittest.TestCase):
    """R313/A861: opt-in widened consistency claim roles, /v1/debug, CLI flag, and role-aware pacing."""

    def test_widened_consistency_claim_roles_constant_matches_a853(self):
        from service.live_analysis_server import WIDENED_CONSISTENCY_CLAIM_ROLES

        self.assertEqual(
            WIDENED_CONSISTENCY_CLAIM_ROLES,
            (
                "report_finding_or_observation",
                "explain_mechanism_or_cause",
                "propose_or_recommend",
                "state_limitation_or_caveat",
                "define_or_classify",
            ),
        )

    def test_consistency_detector_target_roles_and_marks_forwarding_and_validation(self):
        from analysis.modernbert_fast_path import BundlePrediction
        from service.live_analysis_server import (
            WIDENED_CONSISTENCY_CLAIM_ROLES,
            make_cross_section_consistency_detector,
        )

        # Validation errors on malformed target_roles / target_marks
        for bad in ([], (), "", "report_finding_or_observation", [""], ["  "], [123]):
            with self.assertRaises(ValueError):
                make_cross_section_consistency_detector(target_roles=bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                make_cross_section_consistency_detector(target_marks=bad)  # type: ignore[arg-type]

        def contra_nli(_premise: str, _hypothesis: str) -> EntailmentResult:
            return EntailmentResult(
                label="contradicts",
                entailment_prob=0.02,
                neutral_prob=0.05,
                contradiction_prob=0.93,
            )

        nodes = (
            DirtyNode(
                node_id="intro::s0",
                text="Thermal expansion drives the observed manifold valve drift during cycling.",
                section_id="intro",
                content_hash="h1",
            ),
            DirtyNode(
                node_id="discussion::s0",
                text="Thermal expansion never drives the observed manifold valve drift during cycling.",
                section_id="discussion",
                content_hash="h2",
            ),
        )
        preds = {
            "intro::s0": BundlePrediction(
                node_id="intro::s0",
                role_label="explain_mechanism_or_cause",
                role_confidence=0.91,
                role_accepted=True,
                role_probs={"explain_mechanism_or_cause": 0.91},
                marks={"states_own_conclusion": {"prob": 0.1, "tau": 0.5, "positive": False}},
            ),
            "discussion::s0": BundlePrediction(
                node_id="discussion::s0",
                role_label="explain_mechanism_or_cause",
                role_confidence=0.89,
                role_accepted=True,
                role_probs={"explain_mechanism_or_cause": 0.89},
                marks={"states_own_conclusion": {"prob": 0.1, "tau": 0.5, "positive": False}},
            ),
        }

        # Default (None) preserves DEFAULT_TARGET_ROLES: explain_mechanism_or_cause is NOT matched
        default_det = make_cross_section_consistency_detector(
            nli_fn=contra_nli,
            min_similarity=0.1,
            predictions_provider=lambda: preds,
        )
        self.assertEqual(default_det(nodes), ())

        # Widened roles match explain_mechanism_or_cause and emit symmetric factual_contradiction pair
        widened_det = make_cross_section_consistency_detector(
            nli_fn=contra_nli,
            min_similarity=0.1,
            predictions_provider=lambda: preds,
            target_roles=WIDENED_CONSISTENCY_CLAIM_ROLES,
        )
        widened_sigs = widened_det(nodes)
        self.assertEqual(len(widened_sigs), 2)
        self.assertTrue(
            all(s["value"].get("observation") == "factual_contradiction" for s in widened_sigs)
        )

        # Custom target_marks forwarding also matches when role is not in DEFAULT_TARGET_ROLES
        marked_preds = {
            nid: BundlePrediction(
                node_id=nid,
                role_label="contextualize_or_motivate",
                role_confidence=0.9,
                role_accepted=True,
                role_probs={"contextualize_or_motivate": 0.9},
                marks={"custom_claim_mark": {"prob": 0.95, "tau": 0.5, "positive": True}},
            )
            for nid in ("intro::s0", "discussion::s0")
        }
        custom_mark_det = make_cross_section_consistency_detector(
            nli_fn=contra_nli,
            min_similarity=0.1,
            predictions_provider=lambda: marked_preds,
            target_marks=("custom_claim_mark",),
        )
        mark_sigs = custom_mark_det(nodes)
        self.assertEqual(len(mark_sigs), 2)

    def test_build_live_analysis_service_forwards_consistency_filters_sync_async_and_debug(self):
        import http.client
        import json as _json
        import threading as _threading
        from analysis.cross_section_consistency import DEFAULT_TARGET_MARKS, DEFAULT_TARGET_ROLES
        from analysis.modernbert_fast_path import BundlePrediction
        from service.live_analysis_server import WIDENED_CONSISTENCY_CLAIM_ROLES

        def contra_nli(_premise: str, _hypothesis: str) -> EntailmentResult:
            return EntailmentResult(
                label="contradicts",
                entailment_prob=0.02,
                neutral_prob=0.05,
                contradiction_prob=0.93,
            )

        def fake_embed(nodes):
            return [[1.0, 0.0, 0.0, 0.0] for _ in nodes]

        items = [
            {
                "id": "intro::s0",
                "text": "Thermal expansion drives the observed manifold valve drift during cycling.",
                "hash": node_hash("Thermal expansion drives the observed manifold valve drift during cycling."),
                "section_id": "intro",
                "section_heading": "Introduction",
            },
            {
                "id": "discussion::s0",
                "text": "Thermal expansion never drives the observed manifold valve drift during cycling.",
                "hash": node_hash("Thermal expansion never drives the observed manifold valve drift during cycling."),
                "section_id": "discussion",
                "section_heading": "Discussion",
            },
        ]

        for enable_async in (False, True):
            for use_widened in (False, True):
                req_state = _threading.local()

                def fake_classify(nodes, _embs, _st=req_state):
                    _st.predictions = {
                        n.node_id: BundlePrediction(
                            node_id=n.node_id,
                            role_label="explain_mechanism_or_cause",
                            role_confidence=0.9,
                            role_accepted=True,
                            role_probs={"explain_mechanism_or_cause": 0.9},
                            marks={"states_own_conclusion": {"prob": 0.1, "tau": 0.5, "positive": False}},
                        )
                        for n in nodes
                    }
                    return []

                service, handler = build_live_analysis_service(
                    fast_classifier="onnx-mlp",
                    embedder="hash-stub",
                    host="127.0.0.1",
                    port=0,
                    enforce_gates=True,
                    request_state=req_state,
                    embed_fn=fake_embed,
                    classify_fn=fake_classify,
                    enable_cross_section_consistency=True,
                    consistency_target_roles=(
                        WIDENED_CONSISTENCY_CLAIM_ROLES if use_widened else None
                    ),
                    enable_nli=True,
                    enable_async_nli=enable_async,
                    nli_fn=contra_nli,
                )
                try:
                    with service:
                        host, port = service.address
                        st, body = _post_batch(host, port, items)
                        self.assertEqual(st, 200)
                        if enable_async:
                            self.assertIsNotNone(service.async_nli)
                            assert service.async_nli is not None
                            self.assertTrue(service.async_nli.wait_idle(timeout=5.0))
                            st, body = _post_batch(host, port, items)
                            self.assertEqual(st, 200)

                        csc_sigs = [
                            s
                            for r in body["results"]
                            for s in r["result"]["signals"]
                            if s.get("kind") == "cross_section_consistency"
                        ]
                        if use_widened:
                            self.assertEqual(
                                len(csc_sigs),
                                2,
                                f"expected 2 widened factual contradictions (async={enable_async})",
                            )
                        else:
                            self.assertEqual(
                                len(csc_sigs),
                                0,
                                f"expected 0 default factual contradictions (async={enable_async})",
                            )

                        conn = http.client.HTTPConnection(host, port, timeout=5.0)
                        try:
                            conn.request("GET", "/v1/debug")
                            resp = conn.getresponse()
                            self.assertEqual(resp.status, 200)
                            dbg = _json.loads(resp.read().decode("utf-8"))
                        finally:
                            conn.close()
                        self.assertIn("consistency_filters", dbg)
                        cf = dbg["consistency_filters"]
                        self.assertEqual(
                            cf["target_roles"],
                            list(WIDENED_CONSISTENCY_CLAIM_ROLES if use_widened else DEFAULT_TARGET_ROLES),
                        )
                        self.assertEqual(cf["target_marks"], list(DEFAULT_TARGET_MARKS))
                        self.assertIs(cf["widened_claim_roles"], use_widened)
                finally:
                    handler.shutdown()

    def test_cli_consistency_claim_roles_flag_defaults_off_and_forwards(self):
        from service.live_analysis_server import build_parser

        parser = build_parser()
        serve_default = parser.parse_args(["serve"])
        self.assertIs(serve_default.consistency_claim_roles, False)
        serve_on = parser.parse_args(["serve", "--consistency-claim-roles"])
        self.assertIs(serve_on.consistency_claim_roles, True)

        bench_default = parser.parse_args(["bench", "--out", "/tmp/out.json"])
        self.assertIs(bench_default.consistency_claim_roles, False)
        bench_on = parser.parse_args(
            ["bench", "--out", "/tmp/out.json", "--consistency-claim-roles"]
        )
        self.assertIs(bench_on.consistency_claim_roles, True)

    def test_role_aware_pacing_envelope_emits_role_share_outside_envelope_with_stubbed_modernbert(self):
        from analysis.fluff_pacing import PacingEnvelope, SectionProfile, fit_pacing_envelope
        from analysis.modernbert_fast_path import BundlePrediction
        from analysis.signal_contract import validate_signal_v2
        from service.live_analysis_server import make_section_pacing_detector

        # Build a role-aware envelope where "methods" normally has ~0.10-0.20 report_finding_or_observation
        profiles = [
            SectionProfile(
                doc_id=f"d{i}",
                section_id="methods",
                section_type="methods",
                word_count=80 + i,
                sentence_count=10,
                role_counts={
                    "describe_method_or_procedure": 8 - (i % 3),
                    "report_finding_or_observation": 2 + (i % 3),
                },
            )
            for i in range(10)
        ]
        envelope = fit_pacing_envelope(profiles, min_support=3)
        self.assertIsInstance(envelope, PacingEnvelope)

        # Live "methods" section has 90% report_finding_or_observation (far above envelope)
        nodes = tuple(
            DirtyNode(
                node_id=f"methods::s{i}",
                text=f"Sample calibration measurement number {i} recorded at steady state.",
                section_id="methods",
                content_hash=f"h{i}",
            )
            for i in range(10)
        )
        preds = {
            f"methods::s{i}": BundlePrediction(
                node_id=f"methods::s{i}",
                role_label=(
                    "report_finding_or_observation" if i < 9 else "describe_method_or_procedure"
                ),
                role_confidence=0.9,
                role_accepted=True,
                role_probs={"report_finding_or_observation": 0.9},
                marks={},
            )
            for i in range(10)
        }
        det = make_section_pacing_detector(
            envelope,
            predictions_provider=lambda: preds,
            section_headings_provider=lambda: {"methods": "Methods"},
        )
        sigs = det(nodes)
        role_share_sigs = [
            s for s in sigs if s.get("subkind") == "role_share_outside_envelope"
        ]
        self.assertGreaterEqual(len(role_share_sigs), 1)
        for sig in role_share_sigs:
            self.assertEqual(sig["kind"], "section_pacing")
            self.assertEqual(sig["value"]["observation"], "section_pacing_envelope")
            validate_signal_v2(sig)

    def test_verify_batch_response_omits_unused_consistency_target_params(self):
        import inspect
        from service.live_analysis_server import _verify_batch_response

        params = inspect.signature(_verify_batch_response).parameters
        self.assertNotIn("consistency_target_roles", params)
        self.assertNotIn("consistency_target_marks", params)

    def test_run_benchmark_forwards_validated_consistency_roles_and_marks(self):
        from unittest.mock import patch
        import service.live_analysis_server as las

        captured_detector_kwargs: dict[str, object] = {}
        captured_service_kwargs: dict[str, object] = {}

        def fake_make_csc(**kwargs):
            captured_detector_kwargs.update(kwargs)
            return lambda _nodes: ()

        class _FakeService:
            address = ("127.0.0.1", 12345)
            async_nli = None

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        class _FakeHandler:
            flags: dict[str, object] = {}

            def shutdown(self):
                return None

        def fake_build_service(**kwargs):
            captured_service_kwargs.update(kwargs)
            return _FakeService(), _FakeHandler()

        def fake_post_batch(_host, _port, items):
            return 200, {
                "results": [{"id": it["id"], "result": {"signals": []}} for it in items]
            }

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "bench_out.json"
            with (
                patch.object(las, "make_onnx_move_classifier", return_value=lambda _n, _e: []),
                patch.object(
                    las,
                    "make_cross_section_consistency_detector",
                    side_effect=fake_make_csc,
                ),
                patch.object(
                    las,
                    "build_live_analysis_service",
                    side_effect=fake_build_service,
                ),
                patch.object(las, "_post_loopback_batch", side_effect=fake_post_batch),
                patch.object(
                    las,
                    "_verify_batch_response",
                    return_value={
                        "http_status": 200,
                        "total_signals_per_request": 0,
                        "emitted_kinds": [],
                        "move_gated_off_under_i6": True,
                        "i4_all_valid": True,
                        "i8_d197_all_clean": True,
                        "single_embed_call_per_request": True,
                    },
                ),
            ):
                las.run_benchmark(
                    onnx_path=Path(tmp) / "dummy.onnx",
                    out_path=out_path,
                    fast_classifier="onnx-mlp",
                    embedder="hash-stub",
                    device="cpu",
                    warmup=0,
                    repeats=1,
                    enable_cross_section_consistency=True,
                    consistency_target_roles=["  explain_mechanism_or_cause  "],
                    consistency_target_marks=["  states_own_conclusion  "],
                )

        self.assertEqual(
            captured_detector_kwargs.get("target_roles"),
            ("explain_mechanism_or_cause",),
        )
        self.assertEqual(
            captured_detector_kwargs.get("target_marks"),
            ("states_own_conclusion",),
        )
        self.assertEqual(
            captured_service_kwargs.get("consistency_target_roles"),
            ("explain_mechanism_or_cause",),
        )
        self.assertEqual(
            captured_service_kwargs.get("consistency_target_marks"),
            ("states_own_conclusion",),
        )


class TestLiveSlowLlmServerWiring(unittest.TestCase):
    """TDD tests for LY-02/LY-03 live slow-LLM server wiring and strict I9 import isolation."""

    def test_i9_strict_import_isolation_no_ml_or_numpy(self) -> None:
        code = (
            "import sys, service.live_analysis_server, service.workbench_launcher; "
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

    def test_default_off_i6_behavior_and_cli_defaults(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["serve", "--embedder", "hash-stub", "--device", "cpu"])
        self.assertIsNone(args.slow_llm_url)
        self.assertIsNone(args.slow_llm_model)
        self.assertIsNone(args.slow_triage_cutoff)
        self.assertEqual(args.slow_timeout_s, 60.0)
        self.assertIsNone(args.candidate_labels)

        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = _export_tiny_onnx(Path(tmp) / "tiny.onnx", dim=16)
            service, handler = build_live_analysis_service(
                onnx_path=onnx_path,
                embedder="hash-stub",
                device="cpu",
            )
            try:
                self.assertIsNone(handler.slow_path)
                self.assertIsNone(handler.triage)
            finally:
                service.stop()
                handler.shutdown()

    def test_fail_closed_slow_llm_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            onnx_path = _export_tiny_onnx(tmp_path / "tiny.onnx", dim=16)
            valid_labels = tmp_path / "slow-labels.jsonl"

            # Half-configured URL/model
            with self.assertRaises(ValueError):
                build_live_analysis_service(
                    onnx_path=onnx_path,
                    embedder="hash-stub",
                    device="cpu",
                    slow_llm_url="http://127.0.0.1:9292/v1",
                )
            with self.assertRaises(ValueError):
                build_live_analysis_service(
                    onnx_path=onnx_path,
                    embedder="hash-stub",
                    device="cpu",
                    slow_llm_model="test-slow-model",
                )

            # Public URL or non-HTTP scheme refused (I9)
            for bad_url in ("https://api.openai.com/v1", "http://8.8.8.8:9292/v1", "file:///tmp/model"):
                with self.assertRaises(ValueError, msg=f"should refuse {bad_url}"):
                    build_live_analysis_service(
                        onnx_path=onnx_path,
                        embedder="hash-stub",
                        device="cpu",
                        slow_llm_url=bad_url,
                        slow_llm_model="test-slow-model",
                    )

            # Invalid slow_timeout_s
            for bad_timeout in (0, -5.0, float("nan"), float("inf"), True):
                with self.assertRaises(ValueError, msg=f"should refuse timeout={bad_timeout!r}"):
                    build_live_analysis_service(
                        onnx_path=onnx_path,
                        embedder="hash-stub",
                        device="cpu",
                        slow_timeout_s=bad_timeout,  # type: ignore[arg-type]
                    )

            # Invalid slow_triage_cutoff
            for bad_cutoff in (-0.1, 1.1, float("nan"), float("inf"), True):
                with self.assertRaises(ValueError, msg=f"should refuse cutoff={bad_cutoff!r}"):
                    build_live_analysis_service(
                        onnx_path=onnx_path,
                        embedder="hash-stub",
                        device="cpu",
                        slow_triage_cutoff=bad_cutoff,  # type: ignore[arg-type]
                    )

            # candidate_labels_path without slow path
            with self.assertRaises(ValueError):
                build_live_analysis_service(
                    onnx_path=onnx_path,
                    embedder="hash-stub",
                    device="cpu",
                    candidate_labels_path=valid_labels,
                )

            # candidate_labels_path inside tracked repo outside output/
            for bad_path in (REPO / "service" / "bad-labels.jsonl", REPO / "docs" / "bad-labels.jsonl"):
                with self.assertRaises(ValueError, msg=f"should refuse {bad_path}"):
                    build_live_analysis_service(
                        onnx_path=onnx_path,
                        embedder="hash-stub",
                        device="cpu",
                        slow_llm_url="http://127.0.0.1:9292/v1",
                        slow_llm_model="test-slow-model",
                        candidate_labels_path=bad_path,
                    )

    def test_candidate_labels_path_refuses_intra_tempdir_symlink_before_resolve(self) -> None:
        from service.live_analysis_server import _validate_candidate_labels_path

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            target = tmp_path / "real-labels.jsonl"
            target.write_text("", encoding="utf-8")
            link = tmp_path / "symlink-labels.jsonl"
            link.symlink_to(target)

            with self.assertRaises(ValueError):
                _validate_candidate_labels_path(link)

            dangling = tmp_path / "dangling-labels.jsonl"
            dangling.symlink_to(tmp_path / "nonexistent-labels.jsonl")
            with self.assertRaises(ValueError):
                _validate_candidate_labels_path(dangling)

    def test_restricted_candidate_label_store_validates_before_touching_disk(self) -> None:
        from service.live_analysis_server import _RestrictedCandidateLabelStore

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            labels_path = tmp_path / "nested" / "invalid-write.jsonl"
            store = _RestrictedCandidateLabelStore(labels_path)

            invalid_calls = [
                ("", "report_finding_or_observation", "m1", 1.0),
                ("sec1::s0", "", "m1", 1.0),
                ("sec1::s0", "report_finding_or_observation", "", 1.0),
                ("sec1::s0", "report_finding_or_observation", "m1", float("nan")),
                ("sec1::s0", "report_finding_or_observation", "m1", float("inf")),
                ("sec1::s0", "report_finding_or_observation", "m1", True),
                (None, "report_finding_or_observation", "m1", 1.0),
            ]
            for args in invalid_calls:
                with self.assertRaises((ValueError, TypeError), msg=f"should reject {args!r}"):
                    store.append(*args)
                self.assertFalse(
                    labels_path.exists(),
                    msg=f"invalid append {args!r} must not create empty file on disk",
                )

    def test_rfc1918_slow_llm_url_opts_in_only_that_lan_host_while_keeping_bind_loopback(self) -> None:
        from service.network_guard import check_host

        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = _export_tiny_onnx(Path(tmp) / "tiny.onnx", dim=16)
            # Non-loopback bind host must still be refused even when slow_llm_url is RFC1918
            with self.assertRaises(NetworkGuardError):
                build_live_analysis_service(
                    onnx_path=onnx_path,
                    embedder="hash-stub",
                    device="cpu",
                    host="192.168.0.94",
                    slow_llm_url="http://192.168.0.94:9292/v1",
                    slow_llm_model="test-slow-model",
                )

            service, handler = build_live_analysis_service(
                onnx_path=onnx_path,
                embedder="hash-stub",
                device="cpu",
                host="127.0.0.1",
                port=0,
                slow_llm_url="http://192.168.0.94:9292/v1",
                slow_llm_model="test-slow-model",
            )
            try:
                # Outbound policy allows loopback + ONLY the validated RFC1918 slow-LLM host
                check_host("127.0.0.1", 9292, service._policy)
                check_host("192.168.0.94", 9292, service._policy)
                with self.assertRaises(NetworkGuardError):
                    check_host("192.168.0.95", 9292, service._policy)
                with self.assertRaises(NetworkGuardError):
                    check_host("8.8.8.8", 443, service._policy)
            finally:
                service.stop()
                handler.shutdown()

    def test_loopback_two_layer_slow_llm_end_to_end(self) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import re
        import stat
        from analysis.label_store import CandidateLabelStore

        release_slow = threading.Event()
        slow_entered = threading.Event()
        call_lock = threading.Lock()
        call_state = {"count": 0}
        node_re = re.compile(r"^- \[([^\]]+)\]", re.MULTILINE)

        class _MockSlowLlmHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                req = json.loads(raw.decode("utf-8"))
                prompt = req["messages"][0]["content"]
                node_ids = node_re.findall(prompt)
                with call_lock:
                    call_state["count"] += 1
                slow_entered.set()
                release_slow.wait(timeout=10.0)
                items = [
                    {
                        "node_id": nid,
                        "role": "report_finding_or_observation",
                        "confidence": 0.93,
                    }
                    for nid in node_ids
                ]
                resp_body = json.dumps(
                    {
                        "choices": [
                            {"message": {"content": json.dumps(items)}}
                        ]
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp_body)))
                self.end_headers()
                self.wfile.write(resp_body)

            def log_message(self, _format: str, *_args: object) -> None:
                return

        mock_server = ThreadingHTTPServer(("127.0.0.1", 0), _MockSlowLlmHandler)
        mock_port = mock_server.server_address[1]
        mock_thread = threading.Thread(target=mock_server.serve_forever, daemon=True)
        mock_thread.start()

        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                onnx_path = _export_tiny_onnx(tmp_path / "tiny.onnx", dim=16)
                labels_path = tmp_path / "nested" / "slow-candidate-labels.jsonl"

                service, handler = build_live_analysis_service(
                    onnx_path=onnx_path,
                    embedder="hash-stub",
                    device="cpu",
                    enable_provisional_moves=True,
                    enforce_gates=False,
                    slow_llm_url=f"http://127.0.0.1:{mock_port}/v1",
                    slow_llm_model="test-slow-model",
                    slow_triage_cutoff=0.99,
                    slow_timeout_s=15.0,
                    candidate_labels_path=labels_path,
                )
                self.assertIsNotNone(handler.slow_path)
                self.assertIsNotNone(handler.triage)

                sent1 = "Thermal drift stayed below two millivolts across all four cycles."
                sent2 = "Optical interferometers recorded displacement at ten kilohertz."
                batch_items = [
                    {
                        "id": "sec1::s0",
                        "section_id": "sec1",
                        "text": sent1,
                        "hash": node_hash(sent1),
                    },
                    {
                        "id": "sec1::s1",
                        "section_id": "sec1",
                        "text": sent2,
                        "hash": node_hash(sent2),
                    },
                ]

                try:
                    with service:
                        host, port = service.address

                        # 1. LY-02: /v1/batch returns fast without blocking while mock slow server pauses
                        t0 = time.perf_counter()
                        status, payload = _post_batch(host, port, batch_items)
                        elapsed_s = time.perf_counter() - t0
                        self.assertEqual(status, 200)
                        self.assertLess(elapsed_s, 2.0)

                        # LY-03: triage submitted work
                        assert handler.triage is not None
                        self.assertGreaterEqual(handler.triage.call_count, 1)

                        # Ensure mock slow LLM actually received request, then release it
                        self.assertTrue(slow_entered.wait(timeout=5.0))
                        release_slow.set()

                        # 2. LY-04: wait for confirmed reconciliation
                        deadline = time.monotonic() + 5.0
                        cur_sig = None
                        while time.monotonic() < deadline:
                            cur_sig = handler.current_signal("sec1::s0", "sentence", "move")
                            if cur_sig is not None and cur_sig.get("layer") == "confirmed":
                                break
                            time.sleep(0.05)
                        self.assertIsNotNone(cur_sig)
                        assert cur_sig is not None
                        self.assertEqual(cur_sig["layer"], "confirmed")
                        self.assertEqual(cur_sig["value"], "report_finding_or_observation")
                        self.assertEqual(cur_sig["method_ref"], "slow_llm:test-slow-model")

                        # Wait briefly for any concurrent sentence reviews to settle
                        time.sleep(0.2)
                        with call_lock:
                            calls_after_first = call_state["count"]
                        self.assertGreaterEqual(calls_after_first, 1)

                        # 3. LY-06: repeat identical /v1/batch hits cache with zero extra slow HTTP calls
                        status2, payload2 = _post_batch(host, port, batch_items)
                        self.assertEqual(status2, 200)
                        time.sleep(0.15)
                        with call_lock:
                            calls_after_repeat = call_state["count"]
                        self.assertEqual(calls_after_repeat, calls_after_first)

                        # Check I8 cleanliness on /v1/batch
                        batch_blob = json.dumps(payload2).lower()
                        for banned in BANNED_WORDS:
                            self.assertNotIn(f'"{banned}"', batch_blob)

                        # 4. LY-08: /v1/debug exposes DisagreementMonitor with zero I8 aggregate keys
                        conn = http.client.HTTPConnection(host, port, timeout=10.0)
                        try:
                            conn.request("GET", "/v1/debug")
                            resp = conn.getresponse()
                            debug_raw = resp.read().decode("utf-8")
                            self.assertEqual(resp.status, 200)
                        finally:
                            conn.close()
                        debug_obj = json.loads(debug_raw)
                        self.assertIn("disagreement", debug_obj)
                        move_stats = [
                            entry
                            for entry in debug_obj["disagreement"]
                            if entry.get("kind") == "move"
                        ]
                        self.assertEqual(len(move_stats), 1)
                        self.assertGreaterEqual(move_stats[0]["total"], 1)
                        for banned in BANNED_WORDS:
                            self.assertNotIn(f'"{banned}"', debug_raw.lower())

                        # 5. DS-01: candidate_labels_path has 0o600 mode and valid slow_layer records
                        self.assertTrue(labels_path.is_file())
                        self.assertEqual(stat.S_IMODE(labels_path.stat().st_mode), 0o600)
                        store = CandidateLabelStore(labels_path)
                        records = list(store.iter_candidates())
                        self.assertGreaterEqual(len(records), 1)
                        for rec in records:
                            self.assertEqual(rec["source"], "slow_layer")
                            self.assertEqual(rec["model_version"], "test-slow-model")
                finally:
                    release_slow.set()
                    handler.shutdown()
        finally:
            release_slow.set()
            mock_server.shutdown()
            mock_server.server_close()

    def test_non_loopback_bind_host_with_slow_llm_shuts_down_handler_without_thread_leak(self) -> None:
        from unittest import mock
        import service.live_analysis_server as live_mod
        from service.analysis_handler import TwoLayerAnalysisHandler

        created_handlers: list[TwoLayerAnalysisHandler] = []
        orig_cls = TwoLayerAnalysisHandler

        def _tracking_handler(*args, **kwargs):
            inst = orig_cls(*args, **kwargs)
            created_handlers.append(inst)
            return inst

        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = _export_tiny_onnx(Path(tmp) / "tiny.onnx", dim=16)
            threads_before = {t.ident for t in threading.enumerate() if t.is_alive()}
            with mock.patch.object(live_mod, "TwoLayerAnalysisHandler", side_effect=_tracking_handler):
                # 1. Early host guard rejects non-loopback host before creating handler
                with self.assertRaises(NetworkGuardError):
                    build_live_analysis_service(
                        onnx_path=onnx_path,
                        embedder="hash-stub",
                        device="cpu",
                        host="0.0.0.0",
                        slow_llm_url="http://127.0.0.1:9292/v1",
                        slow_llm_model="test-slow-model",
                    )

                # 2. Rejection from check_host after handler creation still shuts down handler & SlowPath
                with mock.patch.object(
                    live_mod,
                    "check_host",
                    side_effect=NetworkGuardError("non-loopback bind host rejected"),
                ):
                    with self.assertRaises(NetworkGuardError):
                        build_live_analysis_service(
                            onnx_path=onnx_path,
                            embedder="hash-stub",
                            device="cpu",
                            host="127.0.0.1",
                            slow_llm_url="http://127.0.0.1:9292/v1",
                            slow_llm_model="test-slow-model",
                        )

            self.assertEqual(len(created_handlers), 1)
            for h in created_handlers:
                self.assertTrue(
                    h._closed,
                    "TwoLayerAnalysisHandler must be shut down when non-loopback bind host is rejected",
                )
                if h.slow_path is not None:
                    self.assertTrue(
                        h.slow_path._closed,
                        "SlowPath must be shut down when non-loopback bind host is rejected",
                    )
            threads_after = {t.ident for t in threading.enumerate() if t.is_alive()}
            leaked = [
                t.name
                for t in threading.enumerate()
                if t.is_alive() and t.ident in (threads_after - threads_before)
            ]
            self.assertEqual(leaked, [], f"unexpected leaked threads: {leaked}")

    def test_loopback_http_deleted_sections_forgets_slow_signals_and_handles_empty_items(self) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import re

        node_re = re.compile(r"^- \[([^\]]+)\]", re.MULTILINE)

        class _MockSlowLlmHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                req = json.loads(raw.decode("utf-8"))
                prompt = req["messages"][0]["content"]
                node_ids = node_re.findall(prompt)
                items = [
                    {
                        "node_id": nid,
                        "role": "report_finding_or_observation",
                        "confidence": 0.94,
                    }
                    for nid in node_ids
                ]
                resp_body = json.dumps(
                    {"choices": [{"message": {"content": json.dumps(items)}}]}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp_body)))
                self.end_headers()
                self.wfile.write(resp_body)

            def log_message(self, _format: str, *_args: object) -> None:
                return

        def _post_raw_batch(host: str, port: int, payload: dict) -> tuple[int, dict]:
            body = json.dumps(payload).encode("utf-8")
            conn = http.client.HTTPConnection(host, port, timeout=15.0)
            try:
                conn.request(
                    "POST",
                    "/v1/batch",
                    body=body,
                    headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
                )
                resp = conn.getresponse()
                return resp.status, json.loads(resp.read().decode("utf-8"))
            finally:
                conn.close()

        mock_server = ThreadingHTTPServer(("127.0.0.1", 0), _MockSlowLlmHandler)
        mock_port = mock_server.server_address[1]
        mock_thread = threading.Thread(target=mock_server.serve_forever, daemon=True)
        mock_thread.start()

        try:
            with tempfile.TemporaryDirectory() as tmp:
                onnx_path = _export_tiny_onnx(Path(tmp) / "tiny.onnx", dim=16)
                service, handler = build_live_analysis_service(
                    onnx_path=onnx_path,
                    embedder="hash-stub",
                    device="cpu",
                    enable_provisional_moves=True,
                    enforce_gates=False,
                    slow_llm_url=f"http://127.0.0.1:{mock_port}/v1",
                    slow_llm_model="test-slow-model",
                    slow_triage_cutoff=0.99,
                    slow_timeout_s=15.0,
                )
                t1 = "Thermal drift stayed below two millivolts across all four cycles."
                t2 = "Optical interferometers recorded displacement at ten kilohertz."
                item1 = {"id": "sec-1::s0", "section_id": "sec-1", "text": t1, "hash": node_hash(t1)}
                item2 = {"id": "sec-2::s0", "section_id": "sec-2", "text": t2, "hash": node_hash(t2)}

                try:
                    with service:
                        host, port = service.address
                        status, _ = _post_raw_batch(host, port, {"items": [item1, item2]})
                        self.assertEqual(status, 200)

                        deadline = time.monotonic() + 5.0
                        while time.monotonic() < deadline:
                            s1 = handler.current_signal("sec-1::s0", "sentence", "move")
                            s2 = handler.current_signal("sec-2::s0", "sentence", "move")
                            if (
                                s1 is not None
                                and s1.get("layer") == "confirmed"
                                and s2 is not None
                                and s2.get("layer") == "confirmed"
                            ):
                                break
                            time.sleep(0.05)
                        self.assertEqual(
                            handler.current_signal("sec-1::s0", "sentence", "move")["layer"],
                            "confirmed",
                        )
                        self.assertEqual(
                            handler.current_signal("sec-2::s0", "sentence", "move")["layer"],
                            "confirmed",
                        )

                        # Delete sec-2 while keeping sec-1
                        status_del, payload_del = _post_raw_batch(
                            host,
                            port,
                            {"items": [item1], "deleted_sections": ["sec-2"]},
                        )
                        self.assertEqual(status_del, 200)
                        self.assertEqual(len(payload_del["results"]), 1)
                        self.assertIsNone(handler.current_signal("sec-2::s0", "sentence", "move"))
                        self.assertEqual(
                            handler.current_signal("sec-1::s0", "sentence", "move")["layer"],
                            "confirmed",
                        )

                        # GET /v1/debug reports forgotten_sections_total >= 1 with zero I8 aggregate keys
                        conn = http.client.HTTPConnection(host, port, timeout=10.0)
                        try:
                            conn.request("GET", "/v1/debug")
                            resp = conn.getresponse()
                            debug_raw = resp.read().decode("utf-8")
                            self.assertEqual(resp.status, 200)
                        finally:
                            conn.close()
                        debug_obj = json.loads(debug_raw)
                        self.assertGreaterEqual(debug_obj.get("forgotten_sections_total", 0), 1)
                        for banned in BANNED_WORDS:
                            self.assertNotIn(f'"{banned}"', debug_raw.lower())

                        # Empty items with deleted_sections returns 200 {"results": []} and forgets sec-1
                        status_empty, payload_empty = _post_raw_batch(
                            host,
                            port,
                            {"items": [], "deleted_sections": ["sec-1"]},
                        )
                        self.assertEqual(status_empty, 200)
                        self.assertEqual(payload_empty, {"results": []})
                        self.assertIsNone(handler.current_signal("sec-1::s0", "sentence", "move"))

                        conn2 = http.client.HTTPConnection(host, port, timeout=10.0)
                        try:
                            conn2.request("GET", "/v1/debug")
                            resp2 = conn2.getresponse()
                            debug_obj2 = json.loads(resp2.read().decode("utf-8"))
                            self.assertEqual(resp2.status, 200)
                        finally:
                            conn2.close()
                        self.assertGreaterEqual(debug_obj2.get("forgotten_sections_total", 0), 2)
                finally:
                    handler.shutdown()
        finally:
            mock_server.shutdown()
            mock_server.server_close()


class TestD211M2aSourcesLoaderAndContextExport(unittest.TestCase):
    """D-211 M2a: --sources multi-format loader, SP-04 numeric mismatch surfacing, and /v1/export-context."""

    def test_load_sources_path_single_files_json_csv_tsv_md_plain_and_notes(self) -> None:
        from service.live_analysis_server import load_sources_path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # .json
            json_path = root / "facts.json"
            json_path.write_text(
                json.dumps(
                    [
                        {
                            "fact_id": "j1",
                            "text": "The target dosage was 250 mg per day.",
                            "source_id": "trial-a",
                            "heading": "dosing",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            j_specs = load_sources_path(json_path)
            self.assertEqual(len(j_specs), 1)
            self.assertEqual(j_specs[0]["fact_id"], "j1")

            # .csv
            csv_path = root / "table.csv"
            csv_path.write_text(
                "id,type,content,source\n"
                "c1,measurement,Chamber pressure reached 12 kPa.,lab-log\n",
                encoding="utf-8",
            )
            c_specs = load_sources_path(csv_path)
            self.assertEqual(len(c_specs), 1)
            self.assertEqual(c_specs[0]["fact_id"], "c1")
            self.assertEqual(c_specs[0]["text"], "Chamber pressure reached 12 kPa.")
            self.assertEqual(c_specs[0]["source_id"], "lab-log")
            self.assertEqual(c_specs[0]["heading"], "measurement")

            # .tsv
            tsv_path = root / "table.tsv"
            tsv_path.write_text(
                "id\ttype\tcontent\n"
                "t1\tobservation\tBaseline temperature stabilized at 295 K.\n",
                encoding="utf-8",
            )
            t_specs = load_sources_path(tsv_path)
            self.assertEqual(len(t_specs), 1)
            self.assertEqual(t_specs[0]["fact_id"], "t1")
            self.assertEqual(t_specs[0]["source_id"], "table.tsv")

            # .md structured notes
            notes_path = root / "notes.md"
            notes_path.write_text(
                "id: n1\n"
                "type: test_result\n"
                "source: bench-sheet\n"
                "\n"
                "Voltage ripple stayed below 4 mV.\n"
                "---\n"
                "id: n2\n"
                "type: observation\n"
                "\n"
                "Ceramic seals showed zero cracking.\n",
                encoding="utf-8",
            )
            n_specs = load_sources_path(notes_path)
            self.assertEqual([s["fact_id"] for s in n_specs], ["n1", "n2"])
            self.assertEqual(n_specs[0]["source_id"], "bench-sheet")
            self.assertEqual(n_specs[0]["heading"], "test_result")

            # .md plain markdown with headings, bullets, paragraphs, and code fence
            plain_md = root / "brief.md"
            plain_md.write_text(
                "# Thermal Envelope\n"
                "\n"
                "First paragraph about steady-state operation.\n"
                "\n"
                "```python\n"
                "x = 1\n"
                "```\n"
                "\n"
                "## Constraints\n"
                "- Coolant flow must stay above 5 L/min.\n"
                "- Peak junction temperature is 85 C.\n",
                encoding="utf-8",
            )
            p_specs = load_sources_path(plain_md)
            self.assertEqual(len(p_specs), 3)
            self.assertEqual(p_specs[0]["fact_id"], "brief-p0001")
            self.assertEqual(p_specs[0]["heading"], "Thermal Envelope")
            self.assertEqual(p_specs[0]["source_id"], "brief.md")
            self.assertEqual(p_specs[1]["heading"], "Constraints")
            self.assertIn("Coolant flow", p_specs[1]["text"])
            self.assertEqual(p_specs[2]["heading"], "Constraints")
            self.assertIn("85 C", p_specs[2]["text"])

    def test_load_sources_path_directory_and_fail_closed_errors(self) -> None:
        from service.live_analysis_server import load_sources_path

        with self.assertRaises(ValueError):
            load_sources_path("")
        with self.assertRaises(FileNotFoundError):
            load_sources_path("/nonexistent/path/sources.json")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Unsupported extension
            bad_ext = root / "report.xlsx"
            bad_ext.write_bytes(b"fake")
            with self.assertRaises(ValueError):
                load_sources_path(bad_ext)

            # Empty directory -> fail closed
            empty_dir = root / "empty"
            empty_dir.mkdir()
            with self.assertRaises(ValueError):
                load_sources_path(empty_dir)

            # Valid multi-format directory (ignores hidden files)
            pack_dir = root / "pack"
            pack_dir.mkdir()
            (pack_dir / ".hidden.md").write_text("Should be ignored.\n", encoding="utf-8")
            (pack_dir / "a.json").write_text(
                json.dumps([{"fact_id": "f-json", "text": "JSON fact text."}]),
                encoding="utf-8",
            )
            (pack_dir / "b.csv").write_text(
                "id,type,content\nf-csv,measurement,CSV fact text.\n",
                encoding="utf-8",
            )
            (pack_dir / "c.txt").write_text("Plain text fact.\n", encoding="utf-8")
            specs = load_sources_path(pack_dir)
            self.assertEqual([s["fact_id"] for s in specs], ["f-json", "f-csv", "c-p0001"])

            # Duplicate explicit fact_id across files in directory -> fail closed
            dup_dir = root / "dup"
            dup_dir.mkdir()
            (dup_dir / "a.json").write_text(
                json.dumps([{"fact_id": "dup-1", "text": "First."}]),
                encoding="utf-8",
            )
            (dup_dir / "b.csv").write_text(
                "id,type,content\ndup-1,measurement,Second.\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_sources_path(dup_dir)

    def test_cli_sources_flag_defaults_and_mutual_exclusion(self) -> None:
        from service.live_analysis_server import build_live_analysis_service, build_parser

        parser = build_parser()
        serve_args = parser.parse_args(["serve"])
        self.assertIsNone(serve_args.sources)
        bench_args = parser.parse_args(["bench", "--out", "/tmp/out.json"])
        self.assertIsNone(bench_args.sources)

        serve_with_src = parser.parse_args(["serve", "--sources", "/tmp/pack"])
        self.assertEqual(serve_with_src.sources, "/tmp/pack")
        bench_with_src = parser.parse_args(["bench", "--out", "/tmp/out.json", "--sources", "/tmp/pack"])
        self.assertEqual(bench_with_src.sources, "/tmp/pack")

        # Mutual exclusion between sources_path and source_facts_path
        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = _export_tiny_onnx(Path(tmp) / "tiny.onnx", dim=16)
            p1 = Path(tmp) / "a.json"
            p1.write_text(json.dumps([{"fact_id": "f1", "text": "Fact."}]), encoding="utf-8")
            with self.assertRaises(ValueError):
                build_live_analysis_service(
                    onnx_path=onnx_path,
                    embedder="hash-stub",
                    device="cpu",
                    sources_path=p1,
                    source_facts_path=p1,
                )

    def test_sp04_numeric_mismatch_surfaced_in_source_coverage_detector_and_live_export_context(self) -> None:
        from analysis.source_coverage import SourceFact
        from service.live_analysis_server import (
            build_live_analysis_service,
            make_source_coverage_detector,
        )

        # Direct SP-04 detector check: identical vector (cos=1.0), mismatched number (300 mg vs 250 mg)
        vec = (1.0, 0.0, 0.0, 0.0)
        fact = SourceFact(
            fact_id="dose-1",
            text="The target dosage was 250 mg per day.",
            vector=vec,
            level="sentence",
            category="dosing",
            source_ref="protocol.md",
        )
        detector = make_source_coverage_detector([fact], similarity_threshold=0.55)
        draft_node = DirtyNode(
            node_id="sec-1::s0",
            text="The target dosage was 300 mg per day.",
            level="sentence",
            section_id="sec-1",
            content_hash=node_hash("The target dosage was 300 mg per day."),
        )
        signals = detector((draft_node,), [vec])
        self.assertEqual(len(signals), 1)
        sig = signals[0]
        self.assertEqual(sig["kind"], "source_coverage")
        self.assertEqual(sig["subkind"], "partial_source_coverage")
        mismatches = sig["value"]["evidence"].get("numeric_mismatches")
        self.assertIsInstance(mismatches, list)
        self.assertEqual(len(mismatches), 1)
        self.assertEqual(mismatches[0]["claim_quantity"], "300 mg")
        self.assertEqual(mismatches[0]["source_quantity"], "250 mg")

        # Live loopback integration: --sources enables source_coverage + POST /v1/export-context works
        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = _export_tiny_onnx(Path(tmp) / "tiny.onnx", dim=16)
            src_md = Path(tmp) / "sources.md"
            src_md.write_text(
                "# Measurements\n\n"
                "Helium mass spectrometry verified leak rates below ten mbar liters per second.\n",
                encoding="utf-8",
            )
            service, handler = build_live_analysis_service(
                onnx_path=onnx_path,
                embedder="hash-stub",
                device="cpu",
                sources_path=src_md,
            )
            try:
                with service:
                    host, port = service.address
                    t0 = "Optical interferometers recorded displacement at ten kilohertz."
                    conn_b = http.client.HTTPConnection(host, port, timeout=10.0)
                    try:
                        conn_b.request(
                            "POST",
                            "/v1/batch",
                            body=json.dumps(
                                {
                                    "items": [
                                        {
                                            "id": "sec-1::s0",
                                            "section_id": "sec-1",
                                            "text": t0,
                                            "hash": node_hash(t0),
                                        }
                                    ]
                                }
                            ).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                        )
                        resp_b = conn_b.getresponse()
                        status = resp_b.status
                        batch_resp = json.loads(resp_b.read().decode("utf-8"))
                    finally:
                        conn_b.close()
                    self.assertEqual(status, 200)
                    emitted_signals = batch_resp["results"][0]["result"]["signals"]
                    sc_signals = [s for s in emitted_signals if s.get("kind") == "source_coverage"]
                    self.assertGreaterEqual(len(sc_signals), 1)

                    # Export those v2 signals via POST /v1/export-context on the same live server
                    conn = http.client.HTTPConnection(host, port, timeout=10.0)
                    try:
                        conn.request(
                            "POST",
                            "/v1/export-context",
                            body=json.dumps({"signals": sc_signals}).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                        )
                        resp = conn.getresponse()
                        export_body = json.loads(resp.read().decode("utf-8"))
                        self.assertEqual(resp.status, 200)
                    finally:
                        conn.close()
                    self.assertEqual(export_body["schema"], "stw.signal/v2")
                    self.assertEqual(len(export_body["grounding_and_consistency"]), len(sc_signals))
                    self.assertEqual(export_body["structural_awareness_only"], [])
            finally:
                handler.shutdown()


class TestR313A942ServeUnblockAndPr2028Nits(unittest.TestCase):
    """TDD tests for R313/A942: _cmd_serve provisional moves unblock + PR #2028 nits."""

    def test_cmd_serve_default_enforces_gates_and_keeps_move_disabled(self) -> None:
        from unittest import mock
        import io
        import os
        from analysis.signal_gates import DEFAULT_RESULTS_DIR, passed_gates
        from analysis.signals import registered_kinds
        from service import live_analysis_server as las

        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = _export_tiny_onnx(Path(tmp) / "tiny.onnx", dim=16)
            args = las.build_parser().parse_args(
                [
                    "serve",
                    "--onnx-model",
                    str(onnx_path),
                    "--embedder",
                    "hash-stub",
                    "--device",
                    "cpu",
                    "--port",
                    "0",
                ]
            )
            self.assertFalse(args.enable_provisional_moves)

            captured: dict[str, object] = {}
            real_build = las.build_live_analysis_service

            def _spy_build(*a: object, **kw: object):
                captured["enforce_gates"] = kw.get("enforce_gates")
                captured["enable_provisional_moves"] = kw.get("enable_provisional_moves")
                svc, h = real_build(*a, **kw)
                captured["flags"] = dict(h.flags)
                return svc, h

            class _TriggerStopStdout(io.StringIO):
                def flush(self) -> None:
                    super().flush()
                    os.kill(os.getpid(), las.signal.SIGINT)

            buf = _TriggerStopStdout()
            with (
                mock.patch.object(las, "build_live_analysis_service", side_effect=_spy_build),
                mock.patch.object(las.sys, "stdout", buf),
            ):
                rc = las._cmd_serve(args)

            self.assertEqual(rc, 0)
            self.assertTrue(captured["enforce_gates"])
            self.assertFalse(captured["enable_provisional_moves"])
            flags = captured["flags"]
            assert isinstance(flags, dict)
            self.assertFalse(flags["move"].enabled)

            kinds = registered_kinds()
            passed = passed_gates(sorted({g for k in kinds for g in k.gate}), DEFAULT_RESULTS_DIR)
            if "G-04" in passed:
                self.assertTrue(flags["redundancy"].enabled)

    def test_cmd_serve_provisional_moves_opt_in_starts_and_preserves_passed_gates(self) -> None:
        from unittest import mock
        import io
        import os
        from analysis.signal_gates import DEFAULT_RESULTS_DIR, passed_gates
        from analysis.signals import registered_kinds
        from service import live_analysis_server as las

        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = _export_tiny_onnx(Path(tmp) / "tiny.onnx", dim=16)
            args = las.build_parser().parse_args(
                [
                    "serve",
                    "--onnx-model",
                    str(onnx_path),
                    "--embedder",
                    "hash-stub",
                    "--device",
                    "cpu",
                    "--port",
                    "0",
                    "--enable-provisional-moves",
                ]
            )
            self.assertTrue(args.enable_provisional_moves)

            captured: dict[str, object] = {}
            real_build = las.build_live_analysis_service

            def _spy_build(*a: object, **kw: object):
                captured["enforce_gates"] = kw.get("enforce_gates")
                captured["enable_provisional_moves"] = kw.get("enable_provisional_moves")
                svc, h = real_build(*a, **kw)
                captured["flags"] = dict(h.flags)
                return svc, h

            class _TriggerStopStdout(io.StringIO):
                def flush(self) -> None:
                    super().flush()
                    os.kill(os.getpid(), las.signal.SIGINT)

            buf = _TriggerStopStdout()
            with (
                mock.patch.object(las, "build_live_analysis_service", side_effect=_spy_build),
                mock.patch.object(las.sys, "stdout", buf),
            ):
                rc = las._cmd_serve(args)

            self.assertEqual(rc, 0)
            self.assertFalse(captured["enforce_gates"])
            self.assertTrue(captured["enable_provisional_moves"])
            flags = captured["flags"]
            assert isinstance(flags, dict)
            self.assertTrue(flags["move"].enabled)

            kinds = registered_kinds()
            passed = passed_gates(sorted({g for k in kinds for g in k.gate}), DEFAULT_RESULTS_DIR)
            for k in kinds:
                if k.name == "move":
                    self.assertTrue(flags[k.name].enabled)
                elif all(g in passed for g in k.gate):
                    self.assertTrue(
                        flags[k.name].enabled,
                        f"passed-gate signal {k.name!r} should remain enabled",
                    )
                else:
                    self.assertFalse(
                        flags[k.name].enabled,
                        f"unpassed-gate signal {k.name!r} must remain disabled",
                    )

            ready = json.loads(buf.getvalue().strip())
            self.assertIn("move", ready["enabled_kinds"])
            if "G-04" in passed:
                self.assertIn("redundancy", ready["enabled_kinds"])

    def test_cosine_similarity_vecs_accepts_numpy_arrays(self) -> None:
        import numpy as np
        from service.live_analysis_server import _cosine_similarity_vecs

        self.assertAlmostEqual(
            _cosine_similarity_vecs(np.array([1.0, 0.0]), np.array([1.0, 0.0])),
            1.0,
            places=6,
        )
        self.assertAlmostEqual(
            _cosine_similarity_vecs(np.array([1.0, 0.0]), np.array([0.0, 1.0])),
            0.0,
            places=6,
        )
        self.assertEqual(
            _cosine_similarity_vecs(np.array([], dtype=float), np.array([], dtype=float)),
            0.0,
        )
        self.assertEqual(
            _cosine_similarity_vecs(np.array([1.0, 2.0]), np.array([1.0])),
            0.0,
        )

    def test_run_benchmark_forwards_cascade_params_to_consistency_detector(self) -> None:
        from unittest import mock
        from service import live_analysis_server as las

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            onnx_path = _export_tiny_onnx(tmp_path / "tiny.onnx", dim=16)
            out_path = tmp_path / "bench.json"

            def _fake_verifier(prompt: str) -> str:
                return json.dumps(
                    {
                        "label": "aligned",
                        "confidence": 0.9,
                        "observation": "Both statements report compatible findings.",
                    }
                )

            detector_calls: list[dict[str, object]] = []
            real_make = las.make_cross_section_consistency_detector

            def _spy_make(*a: object, **kw: object):
                detector_calls.append(dict(kw))
                return real_make(*a, **kw)

            with mock.patch.object(
                las,
                "make_cross_section_consistency_detector",
                side_effect=_spy_make,
            ):
                las.run_benchmark(
                    onnx_path=onnx_path,
                    out_path=out_path,
                    embedder="hash-stub",
                    device="cpu",
                    warmup=0,
                    repeats=1,
                    enable_cross_section_consistency=True,
                    enable_consistency_cascade=True,
                    cascade_verifier_fn=_fake_verifier,
                )

            self.assertGreaterEqual(len(detector_calls), 1)
            first_call = detector_calls[0]
            self.assertTrue(first_call.get("enable_consistency_cascade"))
            self.assertIs(first_call.get("cascade_verifier_fn"), _fake_verifier)
            self.assertIsNotNone(first_call.get("vectors_provider"))
            self.assertTrue(callable(first_call.get("vectors_provider")))

    def test_build_live_analysis_service_cascade_falls_back_to_slow_llm(self) -> None:
        from unittest import mock
        import os
        from service import live_analysis_server as las

        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = _export_tiny_onnx(Path(tmp) / "tiny.onnx", dim=16)

            def _fake_nli(premise: str, hypothesis: str) -> dict[str, float]:
                return {"entailment": 0.1, "neutral": 0.8, "contradiction": 0.1}

            detector_calls: list[dict[str, object]] = []
            real_make = las.make_cross_section_consistency_detector

            def _spy_make(*a: object, **kw: object):
                detector_calls.append(dict(kw))
                return real_make(*a, **kw)

            gateway_calls: list[dict[str, object]] = []
            real_client_cls = las.LocalGatewayClient

            def _spy_client(*a: object, **kw: object):
                gateway_calls.append(dict(kw))
                return real_client_cls(*a, **kw)

            env_without_gq = {k: v for k, v in os.environ.items() if k != "GQ_MODEL"}
            with (
                mock.patch.dict(os.environ, env_without_gq, clear=True),
                mock.patch.object(
                    las,
                    "make_cross_section_consistency_detector",
                    side_effect=_spy_make,
                ),
                mock.patch.object(
                    las,
                    "LocalGatewayClient",
                    side_effect=_spy_client,
                ),
            ):
                las.build_live_analysis_service(
                    onnx_path=onnx_path,
                    embedder="hash-stub",
                    device="cpu",
                    enable_consistency_cascade=True,
                    nli_fn=_fake_nli,
                    slow_llm_url="http://127.0.0.1:9292",
                    slow_llm_model="slow-fallback-model",
                    slow_timeout_s=17.5,
                )

            self.assertGreaterEqual(len(detector_calls), 1)
            det_kw = detector_calls[0]
            self.assertTrue(det_kw.get("enable_consistency_cascade"))
            self.assertEqual(det_kw.get("cascade_verifier_model"), "slow-fallback-model")
            cascade_client = det_kw.get("cascade_verifier_fn")
            self.assertIsInstance(cascade_client, real_client_cls)
            self.assertGreaterEqual(len(gateway_calls), 1)
            cascade_gw_call = gateway_calls[0]
            self.assertEqual(cascade_gw_call.get("base_url"), "http://127.0.0.1:9292")
            self.assertEqual(cascade_gw_call.get("model"), "slow-fallback-model")
            self.assertEqual(cascade_gw_call.get("timeout_s"), 17.5)

            # Without cascade_llm_* or slow_llm_*, error message names both fallback pairs.
            with (
                mock.patch.dict(os.environ, env_without_gq, clear=True),
                self.assertRaises(ValueError) as ctx,
            ):
                las.build_live_analysis_service(
                    onnx_path=onnx_path,
                    embedder="hash-stub",
                    device="cpu",
                    enable_consistency_cascade=True,
                    nli_fn=_fake_nli,
                )
            self.assertIn("or slow_llm_url/slow_llm_model", str(ctx.exception))


class TestR313A946ProvisionalMovesShowCautious(unittest.TestCase):
    """TDD tests for R313/A946 Part 0: enable_provisional_moves surfaces cautious moves under G-04."""

    def test_provisional_moves_opt_in_surfaces_cautious_move_signals_under_real_g04(self) -> None:
        from analysis.signals import Signal
        from analysis.visibility import load_visibility_policy
        from service import live_analysis_server as las

        # Confirm the real G-04 visibility policy marks 'move' as cautious.
        policy = load_visibility_policy(las.DEFAULT_RESULTS_DIR)
        self.assertEqual(policy.mode_for("move"), "cautious")

        def _fake_classify(nodes, _vecs):
            return [
                Signal(
                    node_id=nodes[0].node_id,
                    level="paragraph",
                    kind="move",
                    value="background",
                    confidence=0.82,
                    method_ref="test-modernbert-provisional",
                    layer="provisional",
                    computed_at="2026-12-28T00:00:00Z",
                )
            ]

        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = _export_tiny_onnx(Path(tmp) / "tiny.onnx", dim=16)
            service, handler = las.build_live_analysis_service(
                onnx_path=onnx_path,
                embedder="hash-stub",
                device="cpu",
                enable_provisional_moves=True,
                enforce_gates=False,
                classify_fn=_fake_classify,
            )
            try:
                out = handler.handle_batch(
                    [
                        {
                            "id": "sec1::p0",
                            "text": "Prior studies established a baseline for thermal annealing.",
                            "hash": las.node_hash(
                                "Prior studies established a baseline for thermal annealing."
                            ),
                        }
                    ]
                )
            finally:
                service.close()
                handler.shutdown()

        move_signals = [
            s
            for item in out
            for s in item.get("signals", [])
            if s.get("kind") == "move"
        ]
        self.assertEqual(
            len(move_signals),
            1,
            f"expected 1 provisional move signal when enable_provisional_moves=True, got {out!r}",
        )
        self.assertEqual(move_signals[0]["layer"], "provisional")
        self.assertEqual(move_signals[0]["value"], "background")

    def test_default_off_suppresses_provisional_cautious_move_signals(self) -> None:
        from analysis.signals import Signal
        from service import live_analysis_server as las

        def _fake_classify(nodes, _vecs):
            return [
                Signal(
                    node_id=nodes[0].node_id,
                    level="paragraph",
                    kind="move",
                    value="background",
                    confidence=0.82,
                    method_ref="test-modernbert-provisional",
                    layer="provisional",
                    computed_at="2026-12-28T00:00:00Z",
                )
            ]

        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = _export_tiny_onnx(Path(tmp) / "tiny.onnx", dim=16)
            service, handler = las.build_live_analysis_service(
                onnx_path=onnx_path,
                embedder="hash-stub",
                device="cpu",
                enable_provisional_moves=False,
                enforce_gates=True,
                classify_fn=_fake_classify,
            )
            try:
                out = handler.handle_batch(
                    [
                        {
                            "id": "sec1::p0",
                            "text": "Prior studies established a baseline for thermal annealing.",
                            "hash": las.node_hash(
                                "Prior studies established a baseline for thermal annealing."
                            ),
                        }
                    ]
                )
            finally:
                service.close()
                handler.shutdown()

        move_signals = [
            s
            for item in out
            for s in item.get("signals", [])
            if s.get("kind") == "move"
        ]
        self.assertEqual(move_signals, [])


if __name__ == "__main__":
    unittest.main()
