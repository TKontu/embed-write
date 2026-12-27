"""Offline TDD unit tests for analysis.live_two_layer_ood_pilot (R313/A802)."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import tempfile
import time
import unittest

from analysis import live_two_layer_ood_pilot as mod
from analysis.signals import BANNED_WORDS
from analysis.training_set import _held_out

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "analysis" / "live_two_layer_ood_pilot.py"

FORBIDDEN_TOP_LEVEL_IMPORTS = frozenset({"torch", "transformers", "requests", "httpx", "numpy", "onnxruntime"})


class _FakeFastSectionScorer:
    """Offline zero-torch stub implementing ModernBertFastPathScorer's section scoring API."""

    def __init__(self, *, role_accept_tau: float = 0.8871) -> None:
        self.model_version = "hf:strict_5pct:d191=1:fake1234567890ab"
        self.role_accept_tau = role_accept_tau
        self.device = "cpu"
        self.precision = "fp32"
        self.model_load_seconds = 0.01
        self.calls: int = 0

    def score_section(
        self,
        section_id: str,
        nodes,
        *,
        section_heading: str = "",
        dirty_node_ids=None,
        live: bool = False,
    ):
        del section_id, section_heading, dirty_node_ids, live
        from types import MappingProxyType
        from analysis.bundle_fast_path import BundlePrediction

        self.calls += 1
        conf_cycle = (0.45, 0.62, 0.71, 0.80, 0.87, 0.93)
        preds = {}
        for idx, node in enumerate(nodes):
            conf = conf_cycle[idx % len(conf_cycle)]
            role = mod.D161_ROLES[(idx + 1) % len(mod.D161_ROLES)] if conf >= self.role_accept_tau else mod.D161_ROLES[idx % len(mod.D161_ROLES)]
            preds[node.node_id] = BundlePrediction(
                node_id=node.node_id,
                role_label=role,
                role_confidence=conf,
                role_accepted=conf >= self.role_accept_tau,
                role_probs=MappingProxyType({role: conf}),
                marks=MappingProxyType({}),
            )
        return preds


class _FakeOnnxClassifier:
    """Deterministic offline fake ONNX classifier with controllable confidences."""

    def __init__(self, dim: int = 8) -> None:
        self.kind = "mlp"
        self.dim = dim
        self.labels = mod.D161_ROLES
        self.calibrator_method = "temperature"
        self.calls: int = 0

    def predict_proba(self, vectors, *, level: str = "sentence") -> list[list[float]]:
        if level != "sentence":
            raise ValueError("sentence level only")
        self.calls += 1
        out: list[list[float]] = []
        n_labels = len(self.labels)
        for vec in vectors:
            # First element encodes deterministic target confidence in [0.40, 0.95],
            # second element encodes predicted class index.
            conf = max(0.35, min(0.95, float(vec[0])))
            cls_idx = int(abs(round(float(vec[1])))) % n_labels
            rem = (1.0 - conf) / (n_labels - 1)
            probs = [rem] * n_labels
            probs[cls_idx] = conf
            out.append(probs)
        return out


def _fake_complete_fn(prompt: str) -> str:
    """Deterministic offline LLM stub returning valid D-161 JSON for all node_ids."""
    node_ids: list[str] = []
    for line in prompt.splitlines():
        stripped = line.strip()
        if stripped.startswith("- [") and "]" in stripped:
            nid = stripped[3 : stripped.index("]")]
            if nid and nid not in node_ids:
                node_ids.append(nid)
    items = []
    for idx, nid in enumerate(node_ids):
        role = mod.D161_ROLES[(idx + 1) % len(mod.D161_ROLES)]
        items.append({"node_id": nid, "role": role, "confidence": 0.87})
    return json.dumps(items)


def _build_fixture_dataset(
    base_dir: Path,
    *,
    seed: int = 0,
    held_out_fraction: float = 0.2,
    dim: int = 8,
) -> tuple[Path, Path, set[str], set[str]]:
    """Create a synthetic public-OOD fixture under base_dir/output/ with train + held-out docs."""
    out_root = base_dir / "output"
    distill_dir = out_root / "distill-fixture"
    moves_dir = out_root / "moves"
    distill_dir.mkdir(parents=True, exist_ok=True)
    moves_dir.mkdir(parents=True, exist_ok=True)

    # Pick enough doc IDs so PT-01 split hash produces >= 6 held-out docs and >= 10 train docs.
    train_docs: set[str] = set()
    held_docs: set[str] = set()
    areas = ("arxiv_cs", "arxiv_stat", "gutenberg_essays")
    idx = 0
    while len(held_docs) < 6 or len(train_docs) < 10:
        area = areas[idx % len(areas)]
        doc_id = f"{area}__doc{idx:04d}"
        if _held_out(doc_id, seed, held_out_fraction):
            if len(held_docs) < 6:
                held_docs.add(doc_id)
        else:
            if len(train_docs) < 10:
                train_docs.add(doc_id)
        idx += 1

    all_docs = sorted(train_docs | held_docs)
    conf_cycle = [0.42, 0.60, 0.78, 0.91]

    doc_rows: list[dict[str, str]] = []
    vec_rows: list[dict[str, object]] = []
    pub_rows: list[dict[str, object]] = []

    sent_counter = 0
    for d_idx, doc_id in enumerate(all_docs):
        area = doc_id.split("__")[0]
        # Give each doc 3 sections: one natural 5-sentence, one 12-sentence (tests slicing),
        # and one 2-sentence (too short, must be excluded).
        sec_specs = (("sec-1", 5), ("sec-2", 12), ("sec-short", 2))
        for sec_id, n_sents in sec_specs:
            sents = [
                f"Public synthetic sentence {s_i} in {doc_id} {sec_id} describing neutral measurements."
                for s_i in range(n_sents)
            ]
            pub_rows.append(
                {
                    "doc": doc_id,
                    "section": sec_id,
                    "use": "main",
                    "source": "arxiv" if area.startswith("arxiv") else "gutenberg",
                    "area": area,
                    "paragraphs": [{"frame": sents}],
                }
            )
            for s_i in range(n_sents):
                node_id = f"{doc_id}__{sec_id}__p0000__s{s_i:04d}"
                doc_rows.append({"node_id": node_id, "document_id": doc_id})
                conf = conf_cycle[sent_counter % len(conf_cycle)]
                cls_idx = float((d_idx + s_i) % len(mod.D161_ROLES))
                vec = [conf, cls_idx] + [0.0] * (dim - 2)
                vec_rows.append({"node_id": node_id, "vector": vec})
                sent_counter += 1

    (distill_dir / "documents.jsonl").write_text(
        "\n".join(json.dumps(r) for r in doc_rows) + "\n", encoding="utf-8"
    )
    (distill_dir / "vectors.jsonl").write_text(
        "\n".join(json.dumps(r) for r in vec_rows) + "\n", encoding="utf-8"
    )
    public_jsonl = moves_dir / "public.jsonl"
    public_jsonl.write_text(
        "\n".join(json.dumps(r) for r in pub_rows) + "\n", encoding="utf-8"
    )
    return distill_dir, public_jsonl, train_docs, held_docs


class TestPilotImportsAndGuards(unittest.TestCase):
    def test_zero_forbidden_top_level_imports_i9(self) -> None:
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"), filename=str(MODULE_PATH))
        imported: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertEqual(imported & FORBIDDEN_TOP_LEVEL_IMPORTS, set())

    def test_safe_path_guards_reject_tracked_and_private_paths(self) -> None:
        with self.assertRaises(ValueError):
            mod.validate_pilot_output_dir(REPO_ROOT / "docs" / "bad-out")
        with self.assertRaises(ValueError):
            mod.validate_pilot_output_dir(REPO_ROOT / "analysis" / "bad-out")
        with self.assertRaises(ValueError):
            mod.validate_distill_dir(REPO_ROOT / "corpus" / "private")
        with self.assertRaises(ValueError):
            mod.validate_distill_dir(REPO_ROOT / "output" / "test_half_leak")


class TestHeldOutSectionSelection(unittest.TestCase):
    def test_deterministic_twelve_held_out_sections_zero_train_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            distill_dir, public_jsonl, train_docs, held_docs = _build_fixture_dataset(Path(tmp))
            first = mod.select_held_out_sections(
                distill_dir=distill_dir,
                public_jsonl=public_jsonl,
                n_sections=12,
                min_sentences=4,
                max_sentences=10,
                seed=0,
                held_out_fraction=0.2,
            )
            second = mod.select_held_out_sections(
                distill_dir=distill_dir,
                public_jsonl=public_jsonl,
                n_sections=12,
                min_sentences=4,
                max_sentences=10,
                seed=0,
                held_out_fraction=0.2,
            )

        self.assertEqual(len(first.sections), 12)
        self.assertEqual(
            [(s.document_id, s.section_id, tuple(x.node_id for x in s.sentences)) for s in first.sections],
            [(s.document_id, s.section_id, tuple(x.node_id for x in s.sentences)) for s in second.sections],
        )
        selected_docs = {s.document_id for s in first.sections}
        self.assertEqual(selected_docs & train_docs, set())
        self.assertTrue(selected_docs.issubset(held_docs))
        # Stratified across all 6 held-out docs in the fixture.
        self.assertEqual(selected_docs, held_docs)
        for sec in first.sections:
            self.assertGreaterEqual(len(sec.sentences), 4)
            self.assertLessEqual(len(sec.sentences), 10)
            self.assertEqual(len(sec.vectors), len(sec.sentences))


class TestEndToEndTwoLayerOodPilot(unittest.TestCase):
    def test_full_two_layer_pilot_pipeline_and_atomic_counts_only_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            distill_dir, public_jsonl, _train_docs, _held_docs = _build_fixture_dataset(tmp_path)
            out_dir = tmp_path / "output" / "ly02-ood-pilot-test"

            fake_clf = _FakeOnnxClassifier(dim=8)
            summary = mod.run_live_two_layer_ood_pilot(
                distill_dir=distill_dir,
                public_jsonl=public_jsonl,
                complete_fn=_fake_complete_fn,
                model_version="fake-gemma-26b-gguf",
                out_dir=out_dir,
                classifier=fake_clf,
                n_sections=12,
                min_sentences=4,
                max_sentences=10,
            )

            # Basic provenance & provisional framing.
            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(summary["cost_usd"], 0.0)
            self.assertTrue(summary["not_a_gate_verdict"])
            self.assertIn("provisional", summary["basis"].lower())
            self.assertIn("llm-built", summary["basis"].lower())

            # I6 default-OFF verification.
            self.assertTrue(summary["i6_default_move_flag_off"])
            self.assertEqual(summary["i6_default_visible_move_signals"], 0)

            # Section & sentence counts.
            self.assertEqual(summary["selection"]["selected_sections"], 12)
            self.assertEqual(summary["selection"]["train_doc_overlap"], 0)
            total_sents = summary["selection"]["selected_sentences"]
            self.assertGreaterEqual(total_sents, 48)
            self.assertLessEqual(total_sents, 120)

            # Fast ONNX latency metrics.
            fast_lat = summary["fast_onnx_latency_ms"]
            self.assertGreater(fast_lat["median_ms"], 0.0)
            self.assertGreaterEqual(fast_lat["p95_ms"], fast_lat["median_ms"])

            # Submit latency stats are finite and non-negative (non-blocking behavior
            # is verified deterministically in test_slow_submit_is_non_blocking_under_slow_complete_fn).
            submit_lat = summary["slow_submit_latency_ms"]
            self.assertEqual(submit_lat["count"], 12)
            for key in ("min_ms", "median_ms", "mean_ms", "p95_ms", "max_ms"):
                val = submit_lat[key]
                self.assertIsNotNone(val)
                self.assertTrue(math.isfinite(val))
                self.assertGreaterEqual(val, 0.0)
            self.assertLessEqual(submit_lat["min_ms"], submit_lat["median_ms"])
            self.assertLessEqual(submit_lat["median_ms"], submit_lat["max_ms"])

            # LY-03 triage cutoff sweep across {0.50, 0.7302, 0.85, 1.00}.
            sweep = summary["triage_cutoff_sweep"]
            self.assertEqual(
                [row["tau"] for row in sweep],
                [0.5, 0.7302, 0.85, 1.0],
            )
            # Monotonically increasing triaged_sentences with tau.
            triaged_counts = [row["triaged_sentences"] for row in sweep]
            self.assertEqual(triaged_counts, sorted(triaged_counts))
            self.assertEqual(sweep[-1]["triaged_sentences"], total_sents)
            self.assertAlmostEqual(sweep[-1]["sentence_call_reduction_rate"], 0.0)
            self.assertGreater(sweep[0]["sentence_call_reduction_rate"], 0.0)

            # Slow LLM pass & parse errors.
            self.assertEqual(summary["slow_llm"]["accepted_sections"], 12)
            self.assertEqual(summary["slow_llm"]["parse_error_count"], 0)
            self.assertTrue(summary["slow_llm"]["confirmed_replaced_provisional"])
            self.assertTrue(summary["slow_llm"]["i4_fields_valid"])
            self.assertIsNotNone(summary["slow_llm"]["latency_ms"]["warm_median_ms"])
            self.assertIsNotNone(summary["slow_llm"]["latency_ms"]["overall_median_ms"])

            # LY-06 cache warm re-submission: 100% hit rate, 0 extra LLM calls.
            cache = summary["ly06_cache"]
            self.assertEqual(cache["resubmitted_sections"], 12)
            self.assertEqual(cache["cache_hits"], 12)
            self.assertAlmostEqual(cache["cache_hit_rate"], 1.0)
            self.assertEqual(cache["extra_llm_calls"], 0)

            # LY-05 staleness discard.
            stale = summary["ly05_staleness"]
            self.assertTrue(stale["in_flight_observed"])
            self.assertEqual(stale["stale_status"], "stale")
            self.assertGreaterEqual(stale["stale_discard_count"], 1)

            # LY-08 disagreement monitor.
            dis = summary["ly08_disagreement"]
            self.assertEqual(dis["comparisons"], total_sents)
            self.assertIsNotNone(dis["rate"])
            self.assertGreaterEqual(dis["rate"], 0.0)
            self.assertLessEqual(dis["rate"], 1.0)

            # DS-01 candidate label store persistence.
            ds01 = summary["ds01_candidate_store"]
            self.assertEqual(ds01["stored_candidates"], total_sents)
            self.assertTrue(ds01["model_version_match"])

            # Atomic 0o600 counts-only summary.json with zero raw text & zero secrets.
            summary_path = out_dir / "summary.json"
            self.assertTrue(summary_path.is_file())
            mode = stat.S_IMODE(os.stat(summary_path).st_mode)
            self.assertEqual(mode, 0o600)
            raw_json = summary_path.read_text(encoding="utf-8")
            self.assertNotIn("Public synthetic sentence", raw_json)
            self.assertEqual(
                hashlib.sha256(raw_json.encode("utf-8")).hexdigest(),
                summary["summary_sha256"],
            )
            loaded = json.loads(raw_json)
            for word in BANNED_WORDS:
                self.assertNotIn(word, raw_json.lower())
            self.assertTrue(loaded["i8_d197_clean"])

    def test_parse_error_is_counted_without_leaking_raw_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            distill_dir, public_jsonl, _, _ = _build_fixture_dataset(tmp_path)
            out_dir = tmp_path / "output" / "ly02-ood-pilot-err"

            call_idx = 0

            def _flaky_complete(prompt: str) -> str:
                nonlocal call_idx
                call_idx += 1
                if call_idx == 2:
                    return "NOT VALID JSON WITH SECRET_RAW_MARKER"
                return _fake_complete_fn(prompt)

            summary = mod.run_live_two_layer_ood_pilot(
                distill_dir=distill_dir,
                public_jsonl=public_jsonl,
                complete_fn=_flaky_complete,
                model_version="fake-gemma-26b-gguf",
                out_dir=out_dir,
                classifier=_FakeOnnxClassifier(dim=8),
                n_sections=12,
                min_sentences=4,
                max_sentences=10,
            )
            self.assertEqual(summary["slow_llm"]["parse_error_count"], 1)
            self.assertEqual(summary["slow_llm"]["accepted_sections"], 11)
            raw_json = (out_dir / "summary.json").read_text(encoding="utf-8")
            self.assertNotIn("SECRET_RAW_MARKER", raw_json)

    def test_slow_submit_is_non_blocking_under_slow_complete_fn(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            distill_dir, public_jsonl, _, _ = _build_fixture_dataset(tmp_path)
            out_dir = tmp_path / "output" / "ly02-ood-pilot-nonblocking"

            def _delayed_complete(prompt: str) -> str:
                time.sleep(0.06)
                return _fake_complete_fn(prompt)

            summary = mod.run_live_two_layer_ood_pilot(
                distill_dir=distill_dir,
                public_jsonl=public_jsonl,
                complete_fn=_delayed_complete,
                model_version="fake-gemma-26b-gguf",
                out_dir=out_dir,
                classifier=_FakeOnnxClassifier(dim=8),
                n_sections=4,
                min_sentences=4,
                max_sentences=10,
            )

            submit_lat = summary["slow_submit_latency_ms"]
            slow_lat = summary["slow_llm"]["latency_ms"]
            self.assertEqual(submit_lat["count"], 4)
            for key in ("min_ms", "median_ms", "mean_ms", "p95_ms", "max_ms"):
                val = submit_lat[key]
                self.assertIsNotNone(val)
                self.assertTrue(math.isfinite(val))
                self.assertGreaterEqual(val, 0.0)
            # Slow calls each sleep 60 ms; non-blocking submit returns well before completion.
            self.assertGreaterEqual(slow_lat["overall_median_ms"], 50.0)
            self.assertLess(submit_lat["median_ms"], 50.0)
            self.assertLess(submit_lat["median_ms"], slow_lat["overall_median_ms"])

    def test_custom_triage_cutoff_is_included_in_sweep(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            distill_dir, public_jsonl, _, _ = _build_fixture_dataset(tmp_path)
            out_dir = tmp_path / "output" / "ly02-ood-pilot-custom-tau"

            summary = mod.run_live_two_layer_ood_pilot(
                distill_dir=distill_dir,
                public_jsonl=public_jsonl,
                complete_fn=_fake_complete_fn,
                model_version="fake-gemma-26b-gguf",
                out_dir=out_dir,
                classifier=_FakeOnnxClassifier(dim=8),
                n_sections=4,
                min_sentences=4,
                max_sentences=10,
                triage_cutoff=0.65,
            )
            self.assertEqual(summary["triage_default_cutoff"], 0.65)
            self.assertEqual(
                [row["tau"] for row in summary["triage_cutoff_sweep"]],
                [0.5, 0.65, 0.7302, 0.85, 1.0],
            )


class TestModernBertTwoPhasePilot(unittest.TestCase):
    def test_runtime_i9_import_isolation_in_subprocess(self) -> None:
        import subprocess
        import sys

        code = (
            "import sys; import analysis.live_two_layer_ood_pilot; "
            "bad = [m for m in ('torch', 'transformers', 'numpy', 'onnxruntime') if m in sys.modules]; "
            "assert not bad, f'Forbidden modules imported: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_two_phase_save_and_load_fast_scores_and_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            distill_dir, public_jsonl, _, _ = _build_fixture_dataset(tmp_path)
            out_dir = tmp_path / "output" / "ly02-modernbert-two-phase"
            fast_scores_path = out_dir / "fast_scores.json"

            # Refusal: tracked repo path for save_fast_scores.
            with self.assertRaises(ValueError):
                mod.collect_fast_scores(
                    distill_dir=distill_dir,
                    public_jsonl=public_jsonl,
                    save_fast_scores=REPO_ROOT / "docs" / "leak.json",
                    fast_classifier="modernbert-hf",
                    fast_section_scorer=_FakeFastSectionScorer(),
                    n_sections=12,
                )

            # Step A: collect-fast-only writes atomic 0o600 JSON with zero prose and zero LLM calls.
            scorer = _FakeFastSectionScorer()
            fast_payload = mod.collect_fast_scores(
                distill_dir=distill_dir,
                public_jsonl=public_jsonl,
                save_fast_scores=fast_scores_path,
                fast_classifier="modernbert-hf",
                fast_section_scorer=scorer,
                n_sections=12,
            )
            self.assertEqual(scorer.calls, 12)
            self.assertTrue(fast_scores_path.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(fast_scores_path).st_mode), 0o600)
            raw_fast = fast_scores_path.read_text(encoding="utf-8")
            self.assertNotIn("Public synthetic sentence", raw_fast)
            for word in BANNED_WORDS:
                self.assertNotIn(word, raw_fast.lower())
            self.assertEqual(
                hashlib.sha256(raw_fast.encode("utf-8")).hexdigest(),
                fast_payload["fast_signals_sha256"],
            )

            # Step B: run full two-layer pilot from saved fast_scores.json.
            summary = mod.run_live_two_layer_ood_pilot(
                distill_dir=distill_dir,
                public_jsonl=public_jsonl,
                complete_fn=_fake_complete_fn,
                model_version="fake-gemma-26b-gguf",
                out_dir=out_dir,
                fast_classifier="modernbert-hf",
                fast_scores_json=fast_scores_path,
                n_sections=12,
            )

            self.assertEqual(summary["fast_classifier"], "modernbert-hf")
            self.assertEqual(summary["fast_signals_source"], "fast_signals_json")
            self.assertEqual(summary["fast_signals_sha256"], fast_payload["fast_signals_sha256"])
            self.assertEqual(
                [row["tau"] for row in summary["triage_cutoff_sweep"]],
                [0.5, 0.6903, 0.7302, 0.85, 0.8871, 1.0],
            )
            self.assertTrue(summary["i6_default_move_flag_off"])
            self.assertEqual(summary["i6_default_visible_move_signals"], 0)
            self.assertTrue(summary["i8_d197_clean"])
            self.assertEqual(summary["ly06_cache"]["cache_hits"], 12)
            self.assertEqual(summary["ly06_cache"]["extra_llm_calls"], 0)
            self.assertEqual(summary["ly05_staleness"]["stale_status"], "stale")
            self.assertGreaterEqual(summary["ly05_staleness"]["stale_discard_count"], 1)
            self.assertEqual(
                summary["ds01_candidate_store"]["stored_candidates"],
                summary["selection"]["selected_sentences"],
            )

            # LY-08 tau_5pct-abstained secondary metric.
            abstained = summary["ly08_disagreement"]["tau_5pct_abstained"]
            self.assertAlmostEqual(abstained["tau_5pct"], 0.8871)
            self.assertGreater(abstained["accepted_comparisons"], 0)
            self.assertEqual(
                abstained["accepted_comparisons"] + abstained["abstained_sentences"],
                summary["ly08_disagreement"]["comparisons"],
            )
            # In _FakeFastSectionScorer, conf >= 0.8871 matches _fake_complete_fn's role!
            self.assertEqual(abstained["accepted_disagreements"], 0)
            self.assertAlmostEqual(abstained["accepted_disagreement_rate"], 0.0)

            # Refusal: node_id mismatch in fast_scores.json.
            tampered = json.loads(raw_fast)
            tampered["sections"][0]["signals"][0]["node_id"] = "wrong__node__id"
            bad_node_path = out_dir / "bad_node.json"
            bad_node_path.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(ValueError):
                mod.run_live_two_layer_ood_pilot(
                    distill_dir=distill_dir,
                    public_jsonl=public_jsonl,
                    complete_fn=_fake_complete_fn,
                    model_version="fake-gemma-26b-gguf",
                    out_dir=out_dir,
                    fast_classifier="modernbert-hf",
                    fast_scores_json=bad_node_path,
                    n_sections=12,
                )

            # Refusal: prose field injected in fast_scores.json.
            prose_tampered = json.loads(raw_fast)
            prose_tampered["sections"][0]["signals"][0]["text"] = "leaked prose"
            bad_prose_path = out_dir / "bad_prose.json"
            bad_prose_path.write_text(json.dumps(prose_tampered), encoding="utf-8")
            with self.assertRaises(ValueError):
                mod.run_live_two_layer_ood_pilot(
                    distill_dir=distill_dir,
                    public_jsonl=public_jsonl,
                    complete_fn=_fake_complete_fn,
                    model_version="fake-gemma-26b-gguf",
                    out_dir=out_dir,
                    fast_classifier="modernbert-hf",
                    fast_scores_json=bad_prose_path,
                    n_sections=12,
                )

            # Refusal: mutual exclusion of --collect-fast-only and --fast-scores-json in CLI.
            with self.assertRaises((SystemExit, ValueError)):
                mod.main(
                    [
                        "--collect-fast-only",
                        "--save-fast-scores",
                        str(fast_scores_path),
                        "--fast-scores-json",
                        str(fast_scores_path),
                        "--out-dir",
                        str(out_dir),
                    ]
                )

    def test_direct_modernbert_fast_section_scorer_single_phase(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            distill_dir, public_jsonl, _, _ = _build_fixture_dataset(tmp_path)
            out_dir = tmp_path / "output" / "ly02-modernbert-single-phase"

            scorer = _FakeFastSectionScorer()
            summary = mod.run_live_two_layer_ood_pilot(
                distill_dir=distill_dir,
                public_jsonl=public_jsonl,
                complete_fn=_fake_complete_fn,
                model_version="fake-gemma-26b-gguf",
                out_dir=out_dir,
                fast_classifier="modernbert-hf",
                fast_section_scorer=scorer,
                n_sections=12,
            )
            self.assertEqual(scorer.calls, 12)
            self.assertEqual(summary["fast_classifier"], "modernbert-hf")
            self.assertEqual(
                [row["tau"] for row in summary["triage_cutoff_sweep"]],
                [0.5, 0.6903, 0.7302, 0.85, 0.8871, 1.0],
            )
            self.assertEqual(summary["ly06_cache"]["cache_hits"], 12)
            self.assertEqual(summary["ly06_cache"]["extra_llm_calls"], 0)
            self.assertTrue(summary["slow_llm"]["i4_fields_valid"])
            self.assertTrue(summary["i8_d197_clean"])


if __name__ == "__main__":
    unittest.main()
