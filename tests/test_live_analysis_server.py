"""Unit and loopback integration tests for service/live_analysis_server.py (LY-01, PT-05, D-194)."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from analysis.classifier_head import LogisticRegression
from analysis.entailment import EntailmentResult
from analysis.fast_path import DirtyNode
from analysis.onnx_export import export_onnx
from analysis.signals import BANNED_WORDS, lint_non_directive_label, registered_kinds
from service.contract import node_hash
from service.live_analysis_server import (
    SYNTHETIC_BENCH_ITEMS,
    SYNTHETIC_D192_BENCH_ITEMS,
    SYNTHETIC_D192_REPEAT_PAIR,
    SYNTHETIC_REPEAT_PAIR,
    build_live_analysis_service,
    build_parser,
    main,
    make_contextual_density_detector,
    make_cross_section_consistency_detector,
    make_hash_stub_embedder,
    make_objective_redundancy_detector,
    make_onnx_move_classifier,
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


if __name__ == "__main__":
    unittest.main()
