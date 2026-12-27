"""Offline unit tests for analysis.modernbert_fast_path (zero torch/GPU required)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from typing import Any, Sequence

from analysis.bundle_fast_path import BUNDLE_SCHEMA
from analysis.fast_path import DirtyNode, FastPath
from analysis.modernbert_fast_path import (
    CachedEmbedder,
    DEFAULT_COMPILE_BUCKETS,
    ModernBertFastPathScorer,
    SectionNode,
    compute_section_hash,
    load_modernbert_metadata,
    pad_to_bucket,
)
from analysis.signal_gates import SignalFlag, default_flags
from analysis.visibility import VisibilityPolicy
from service.vectors import Level, LevelVector


ROLE_LABELS = (
    "propose_or_recommend",
    "state_limitation_or_caveat",
    "compare_or_contrast",
    "define_or_classify",
    "describe_method_or_procedure",
    "report_finding_or_observation",
    "explain_mechanism_or_cause",
    "provide_background_or_context",
    "other",
)

MARK_LABELS = (
    "hedged",
    "cites_source",
    "quantified",
    "evaluative",
    "comparative_or_contrastive",
    "causal_or_explanatory",
    "signposting_or_metadiscourse",
    "states_own_conclusion",
)


def _write_hf_model_dir(
    model_dir: Path,
    *,
    soc_tau: float = 0.475,
    strict_tau: float = 0.8871,
    balanced_tau: float = 0.6903,
    extra_config: dict[str, Any] | None = None,
) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    calibration = {
        "schema_version": "d206-calibration-v1",
        "temperatures": {
            "role": 0.8872,
            **{m: 0.9 for m in MARK_LABELS},
        },
        "operating_points": {
            "strict_5pct": {"role_accept_tau": strict_tau, "target_error_ucb90": 0.05},
            "balanced_10pct": {"role_accept_tau": balanced_tau, "target_error_ucb90": 0.10},
        },
        "role_accept_tau": strict_tau,
        "mark_thresholds": {
            m: (soc_tau if m == "states_own_conclusion" else 0.45) for m in MARK_LABELS
        },
    }
    config: dict[str, Any] = {
        "model_type": "rhetorical_moves_modernbert",
        "architecture": "ModernBertForRhetoricalMoves",
        "architectures": ["ModernBertForRhetoricalMoves"],
        "auto_map": {
            "AutoConfig": "configuration_rhetorical_moves.RhetoricalMovesConfig",
            "AutoModel": "modeling_rhetorical_moves.ModernBertForRhetoricalMoves",
        },
        "cls_token_id": 50281,
        "sep_token_id": 50282,
        "pad_token_id": 50283,
        "max_section_tokens": 4096,
        "role_labels": list(ROLE_LABELS),
        "mark_labels": list(MARK_LABELS),
        "calibration": calibration,
    }
    if extra_config:
        config.update(extra_config)
    (model_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (model_dir / "calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    return model_dir


def _write_legacy_bundle_dir(bundle_dir: Path, *, soc_tau: float = 0.45) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": BUNDLE_SCHEMA,
        "bundle_sha256": "legacy_bundle_sha_1234567890",
        "role_classes": list(ROLE_LABELS),
        "marks": list(MARK_LABELS),
        "encoder": {"name": "ModernBERT-large", "attention": "sdpa"},
        "input": {"max_tokens": 2048},
        "dropout": 0.1,
    }
    calibration = {
        "schema": BUNDLE_SCHEMA,
        "temperatures": {"role": 1.25, **{m: 1.0 for m in MARK_LABELS}},
        "role_accept_tau": 0.7302,
        "mark_thresholds": {
            m: (soc_tau if m == "states_own_conclusion" else 0.40) for m in MARK_LABELS
        },
    }
    (bundle_dir / "bundle_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (bundle_dir / "calibration.json").write_text(json.dumps(calibration), encoding="utf-8")
    return bundle_dir


class _FakeModernBertBackend:
    """Zero-torch fake backend implementing the ModernBertFastPathScorer backend protocol."""

    def __init__(
        self,
        *,
        role_idx_fn: Any = None,
        mark_logit_fn: Any = None,
    ) -> None:
        self.cls_token_id = 50281
        self.sep_token_id = 50282
        self.pad_token_id = 50283
        self.device = "fake-cpu"
        self.precision = "fp32"
        self.model_load_seconds = 0.01
        self.warmup_calls: list[tuple[int, int]] = []
        self.forward_calls: list[dict[str, Any]] = []
        self._role_idx_fn = role_idx_fn
        self._mark_logit_fn = mark_logit_fn
        self._in_forward = False
        self.max_concurrent = 0
        self._active = 0

    def encode_text(self, text: str) -> list[int]:
        # Deterministic word-level tokenization: 1 token per whitespace-delimited word.
        words = text.split()
        return [100 + (abs(hash(w)) % 900) for w in words] or [100]

    def warmup(self, *, seq_len: int, span_count: int) -> None:
        self.warmup_calls.append((seq_len, span_count))

    def forward_spans(
        self,
        input_ids: Sequence[int],
        span_starts: Sequence[int],
        span_ends: Sequence[int],
    ) -> tuple[list[list[float]], list[list[float]]]:
        self._active += 1
        if self._active > self.max_concurrent:
            self.max_concurrent = self._active
        try:
            self.forward_calls.append(
                {
                    "n_tokens": len(input_ids),
                    "n_spans": len(span_starts),
                    "input_ids": list(input_ids),
                    "span_starts": list(span_starts),
                    "span_ends": list(span_ends),
                }
            )
            role_logits: list[list[float]] = []
            mark_logits: list[list[float]] = []
            for idx, (st, en) in enumerate(zip(span_starts, span_ends)):
                span_toks = list(input_ids[st:en])
                role_idx = (
                    int(self._role_idx_fn(idx, span_toks))
                    if self._role_idx_fn is not None
                    else (sum(span_toks) % len(ROLE_LABELS))
                )
                r_row = [-2.0] * len(ROLE_LABELS)
                r_row[role_idx] = 4.0
                role_logits.append(r_row)

                if self._mark_logit_fn is not None:
                    m_row = list(self._mark_logit_fn(idx, span_toks))
                else:
                    # states_own_conclusion is index 7; logit -0.05 with T=0.9 -> sigmoid(-0.0556) ~= 0.4861
                    # Between 0.475 (raw cal) and 0.50 (D-191 floor).
                    m_row = [-1.0] * len(MARK_LABELS)
                    m_row[7] = -0.05
                mark_logits.append(m_row)
            return role_logits, mark_logits
        finally:
            self._active -= 1


class TestImportIsolation(unittest.TestCase):
    def test_import_has_no_torch_or_transformers_in_sys_modules(self) -> None:
        code = (
            "import sys, analysis.modernbert_fast_path; "
            "bad = [m for m in ('torch', 'transformers', 'safetensors', 'tokenizers') if m in sys.modules]; "
            "assert not bad, f'unexpected eager imports: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


class TestMetadataAndD191Overrides(unittest.TestCase):
    def test_hf_layout_operating_points_and_d191_floor(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mb_meta_") as tmp_dir:
            mdir = _write_hf_model_dir(Path(tmp_dir) / "hf", soc_tau=0.475)
            meta_strict = load_modernbert_metadata(
                mdir, operating_point="strict_5pct", apply_d191_overrides=True
            )
            self.assertEqual(meta_strict.layout, "hf")
            self.assertAlmostEqual(meta_strict.role_accept_tau, 0.8871, places=6)
            self.assertAlmostEqual(meta_strict.mark_thresholds["states_own_conclusion"], 0.50, places=6)
            self.assertEqual(meta_strict.applied_overrides, {"states_own_conclusion": 0.50})

            meta_bal = load_modernbert_metadata(
                mdir, operating_point="balanced_10pct", apply_d191_overrides=True
            )
            self.assertAlmostEqual(meta_bal.role_accept_tau, 0.6903, places=6)
            self.assertNotEqual(meta_strict.model_version, meta_bal.model_version)

            meta_raw = load_modernbert_metadata(
                mdir, operating_point="strict_5pct", apply_d191_overrides=False
            )
            self.assertAlmostEqual(meta_raw.mark_thresholds["states_own_conclusion"], 0.475, places=6)
            self.assertEqual(meta_raw.applied_overrides, {})
            self.assertNotEqual(meta_strict.model_version, meta_raw.model_version)

    def test_d191_floor_preserves_higher_calibrated_threshold(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mb_floor_") as tmp_dir:
            mdir = _write_hf_model_dir(Path(tmp_dir) / "hf", soc_tau=0.62)
            meta = load_modernbert_metadata(mdir, apply_d191_overrides=True)
            self.assertAlmostEqual(meta.mark_thresholds["states_own_conclusion"], 0.62, places=6)
            self.assertEqual(meta.applied_overrides, {})

    def test_legacy_mv135_bundle_layout_supported(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mb_bundle_") as tmp_dir:
            bdir = _write_legacy_bundle_dir(Path(tmp_dir) / "bundle", soc_tau=0.45)
            meta = load_modernbert_metadata(bdir, apply_d191_overrides=True)
            self.assertEqual(meta.layout, "mv135-bundle")
            self.assertAlmostEqual(meta.role_accept_tau, 0.7302, places=6)
            self.assertAlmostEqual(meta.mark_thresholds["states_own_conclusion"], 0.50, places=6)

    def test_invalid_operating_point_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mb_bad_op_") as tmp_dir:
            mdir = _write_hf_model_dir(Path(tmp_dir) / "hf")
            with self.assertRaises(ValueError):
                load_modernbert_metadata(mdir, operating_point="invalid_op")


class TestSectionHashAndLruCache(unittest.TestCase):
    def test_section_hash_matches_canonical_spec(self) -> None:
        n1 = SectionNode("s1", "First sentence.", content_hash="h1", paragraph_id="p0")
        n2 = SectionNode("s2", "Second sentence.", content_hash="h2", paragraph_id="p0")
        got = compute_section_hash("sec-1", "Methods", (n1, n2))
        canonical = json.dumps(["sec-1", "Methods", ["h1", "h2"]], separators=(",", ":"), ensure_ascii=False)
        expected = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        self.assertEqual(got, expected)

    def test_dirty_section_cache_hit_invalidation_and_lru_eviction(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mb_lru_") as tmp_dir:
            mdir = _write_hf_model_dir(Path(tmp_dir) / "hf")
            backend = _FakeModernBertBackend()
            scorer = ModernBertFastPathScorer(
                mdir,
                backend=backend,
                max_sections=2,
                warmup_passes=2,
            )
            self.assertEqual(backend.warmup_calls, [(1024, 32), (1024, 32)])

            sec1 = [SectionNode("s1", "Alpha beta gamma.", paragraph_id="p0")]
            sec2 = [SectionNode("s2", "Delta epsilon zeta.", paragraph_id="p0")]
            sec3 = [SectionNode("s3", "Eta theta iota.", paragraph_id="p0")]

            # First score of sec1 -> miss
            r1 = scorer.score_section("sec-1", sec1, section_heading="Intro")
            self.assertEqual(len(backend.forward_calls), 1)
            self.assertIn("s1", r1)

            # Second identical score of sec1 -> cache hit
            r1_again = scorer.score_section("sec-1", sec1, section_heading="Intro")
            self.assertEqual(len(backend.forward_calls), 1)
            self.assertEqual(r1_again["s1"].role_label, r1["s1"].role_label)
            self.assertEqual(scorer.cache_stats().hits, 1)
            self.assertEqual(scorer.cache_stats().misses, 1)

            # Heading change invalidates cache
            scorer.score_section("sec-1", sec1, section_heading="Introduction")
            self.assertEqual(len(backend.forward_calls), 2)

            # Score sec2 (fills capacity=2, evicting old Intro entry)
            scorer.score_section("sec-2", sec2, section_heading="Methods")
            self.assertEqual(len(backend.forward_calls), 3)
            self.assertEqual(scorer.cache_stats().size, 2)

            # Touch sec1 ("Introduction") so sec2 becomes LRU, then insert sec3 -> evicts sec2
            scorer.score_section("sec-1", sec1, section_heading="Introduction")
            self.assertEqual(len(backend.forward_calls), 3)
            scorer.score_section("sec-3", sec3, section_heading="Results")
            self.assertEqual(len(backend.forward_calls), 4)
            self.assertEqual(scorer.cache_stats().size, 2)
            self.assertGreaterEqual(scorer.cache_stats().evictions, 2)

            # sec1 is still cached; sec2 was evicted so it misses
            scorer.score_section("sec-1", sec1, section_heading="Introduction")
            self.assertEqual(len(backend.forward_calls), 4)
            scorer.score_section("sec-2", sec2, section_heading="Methods")
            self.assertEqual(len(backend.forward_calls), 5)

    def test_d191_states_own_conclusion_threshold_enforced_in_predictions(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mb_d191_") as tmp_dir:
            mdir = _write_hf_model_dir(Path(tmp_dir) / "hf", soc_tau=0.475)
            # Fake backend outputs logit -0.05 with T=0.9 -> p ~= 0.4861 (between 0.475 and 0.50).
            scorer_on = ModernBertFastPathScorer(
                mdir, backend=_FakeModernBertBackend(), apply_d191_overrides=True, warmup_passes=0
            )
            scorer_off = ModernBertFastPathScorer(
                mdir, backend=_FakeModernBertBackend(), apply_d191_overrides=False, warmup_passes=0
            )
            nodes = [SectionNode("s1", "Therefore the result holds.", paragraph_id="p0")]
            pred_on = scorer_on.score_section("sec-1", nodes)["s1"]
            pred_off = scorer_off.score_section("sec-1", nodes)["s1"]

            self.assertFalse(pred_on.marks["states_own_conclusion"]["positive"])
            self.assertAlmostEqual(pred_on.marks["states_own_conclusion"]["threshold"], 0.50, places=6)
            self.assertTrue(pred_off.marks["states_own_conclusion"]["positive"])
            self.assertAlmostEqual(pred_off.marks["states_own_conclusion"]["threshold"], 0.475, places=6)


class TestParagraphLiveTokenWindowing(unittest.TestCase):
    def test_live_window_packs_around_dirty_paragraph_and_retains_untouched_spans(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mb_win_") as tmp_dir:
            mdir = _write_hf_model_dir(Path(tmp_dir) / "hf")
            # Role index depends on call count so we can prove untouched spans keep old predictions!
            call_counter = {"n": 0}

            def _role_idx_fn(span_i: int, span_toks: list[int]) -> int:
                return (call_counter["n"] + span_i) % len(ROLE_LABELS)

            backend = _FakeModernBertBackend(role_idx_fn=_role_idx_fn)
            scorer = ModernBertFastPathScorer(
                mdir,
                backend=backend,
                max_live_tokens=50,
                max_section_tokens=512,
                warmup_passes=0,
            )

            # 5 paragraphs, each 12 words (~13 tokens with SEP) -> ~69 tokens total > max_live_tokens=50
            def _make_nodes(mutated_p2: bool = False) -> list[SectionNode]:
                out: list[SectionNode] = []
                for p in range(5):
                    words = [f"p{p}w{k}" for k in range(12)]
                    if mutated_p2 and p == 2:
                        words[0] = "EDITED"
                    text = " ".join(words) + "."
                    out.append(SectionNode(f"s_{p}", text, paragraph_id=f"p{p}"))
                return out

            # Initial full load (live=False): scores all 5 paragraphs under max_section_tokens=512
            nodes_v1 = _make_nodes(mutated_p2=False)
            preds_v1 = scorer.score_section("sec-long", nodes_v1, section_heading="Analysis", live=False)
            self.assertEqual(len(preds_v1), 5)
            self.assertEqual(len(backend.forward_calls), 1)
            self.assertEqual(backend.forward_calls[0]["n_spans"], 5)

            # Mutate paragraph 2 in live mode (max_live_tokens=50)
            call_counter["n"] = 3
            nodes_v2 = _make_nodes(mutated_p2=True)
            preds_v2 = scorer.score_section(
                "sec-long",
                nodes_v2,
                section_heading="Analysis",
                dirty_node_ids={"s_2"},
                live=True,
            )
            self.assertEqual(len(backend.forward_calls), 2)
            live_call = backend.forward_calls[1]
            # Token budget strictly respected
            self.assertLessEqual(live_call["n_tokens"], 50)
            # Fewer than all 5 paragraphs were re-scored
            self.assertLess(live_call["n_spans"], 5)
            self.assertGreaterEqual(live_call["n_spans"], 1)

            # All 5 nodes are present in returned dict: dirty s_2 updated, far untouched spans retained!
            self.assertEqual(set(preds_v2.keys()), {"s_0", "s_1", "s_2", "s_3", "s_4"})
            self.assertNotEqual(preds_v2["s_2"].role_label, preds_v1["s_2"].role_label)
            # At least s_0 and s_4 are outside the 50-token window and retain exact v1 predictions
            self.assertEqual(preds_v2["s_0"], preds_v1["s_0"])
            self.assertEqual(preds_v2["s_4"], preds_v1["s_4"])

    def test_live_windowed_cache_does_not_shadow_full_section_refresh(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mb_isfull_") as tmp_dir:
            mdir = _write_hf_model_dir(Path(tmp_dir) / "hf")
            backend = _FakeModernBertBackend()
            scorer = ModernBertFastPathScorer(
                mdir,
                backend=backend,
                max_live_tokens=45,
                max_section_tokens=512,
                warmup_passes=0,
            )
            nodes = [
                SectionNode(
                    f"s_{p}",
                    " ".join(f"p{p}w{k}" for k in range(12)) + ".",
                    paragraph_id=f"p{p}",
                )
                for p in range(5)
            ]

            # 1. Windowed live=True pass caches partial entry (is_full=False).
            live_preds = scorer.score_section(
                "sec-long", nodes, section_heading="Results", dirty_node_ids={"s_2"}, live=True
            )
            self.assertEqual(len(backend.forward_calls), 1)
            self.assertLess(len(live_preds), 5)

            # 2. Subsequent live=True pass may hit the windowed entry.
            live_preds_2 = scorer.score_section(
                "sec-long", nodes, section_heading="Results", dirty_node_ids={"s_2"}, live=True
            )
            self.assertEqual(len(backend.forward_calls), 1)
            self.assertEqual(live_preds_2.keys(), live_preds.keys())

            # 3. Full-section live=False pass MUST miss the windowed cache and score all 5 spans.
            full_preds = scorer.score_section(
                "sec-long", nodes, section_heading="Results", live=False
            )
            self.assertEqual(len(backend.forward_calls), 2)
            self.assertEqual(set(full_preds.keys()), {f"s_{p}" for p in range(5)})

            # 4. Subsequent live=False and live=True passes both hit the is_full=True cache.
            full_preds_2 = scorer.score_section(
                "sec-long", nodes, section_heading="Results", live=False
            )
            live_after_full = scorer.score_section(
                "sec-long", nodes, section_heading="Results", dirty_node_ids={"s_2"}, live=True
            )
            self.assertEqual(len(backend.forward_calls), 2)
            self.assertEqual(set(full_preds_2.keys()), {f"s_{p}" for p in range(5)})
            self.assertEqual(set(live_after_full.keys()), {f"s_{p}" for p in range(5)})

    def test_oversized_single_dirty_paragraph_centers_fallback_on_dirty_sentence(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mb_oversize_") as tmp_dir:
            mdir = _write_hf_model_dir(Path(tmp_dir) / "hf")
            backend = _FakeModernBertBackend()
            scorer = ModernBertFastPathScorer(
                mdir,
                backend=backend,
                max_live_tokens=32,
                max_section_tokens=512,
                warmup_passes=0,
            )
            # Single paragraph with 6 sentences (~10 tokens each -> ~66 tokens > max_live_tokens=32).
            nodes = [
                SectionNode(
                    f"s_{i}",
                    " ".join(f"s{i}w{k}" for k in range(9)) + ".",
                    paragraph_id="p0",
                )
                for i in range(6)
            ]
            preds = scorer.score_section(
                "sec-big-para",
                nodes,
                section_heading="Discussion",
                dirty_node_ids={"s_4"},
                live=True,
            )
            self.assertEqual(len(backend.forward_calls), 1)
            self.assertLessEqual(backend.forward_calls[0]["n_tokens"], 32)
            self.assertIn("s_4", preds)
            self.assertNotIn("s_0", preds)

    def test_outward_paragraph_expansion_stays_contiguous(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mb_contig_") as tmp_dir:
            mdir = _write_hf_model_dir(Path(tmp_dir) / "hf")
            backend = _FakeModernBertBackend()
            scorer = ModernBertFastPathScorer(
                mdir,
                backend=backend,
                max_live_tokens=36,
                max_section_tokens=512,
                warmup_passes=0,
            )
            # p0 and p4 are tiny (4 words), p1 and p3 are huge (30 words), p2 is dirty (6 words).
            # Budget 36 fits prefix (~5) + p2 (~7) + p0 (~6) + p4 (~6) if non-contiguous,
            # but neither p1 (~31) nor p3 (~31) fits, so contiguous expansion must include ONLY p2.
            sizes = [4, 30, 6, 30, 4]
            nodes = [
                SectionNode(
                    f"s_{p}",
                    " ".join(f"p{p}w{k}" for k in range(sz)) + ".",
                    paragraph_id=f"p{p}",
                )
                for p, sz in enumerate(sizes)
            ]
            preds = scorer.score_section(
                "sec-contig",
                nodes,
                section_heading="Methods",
                dirty_node_ids={"s_2"},
                live=True,
            )
            self.assertEqual(len(backend.forward_calls), 1)
            self.assertEqual(set(preds.keys()), {"s_2"})


class TestThreadSafetyAndFastPathIntegration(unittest.TestCase):
    def test_concurrent_scoring_serialized_by_lock(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mb_lock_") as tmp_dir:
            mdir = _write_hf_model_dir(Path(tmp_dir) / "hf")
            backend = _FakeModernBertBackend()
            scorer = ModernBertFastPathScorer(mdir, backend=backend, warmup_passes=0)

            errors: list[Exception] = []

            def _worker(i: int) -> None:
                try:
                    nodes = [SectionNode(f"s_{i}", f"Worker sentence number {i}.", paragraph_id="p0")]
                    res = scorer.score_section(f"sec-{i}", nodes)
                    self.assertIn(f"s_{i}", res)
                except Exception as exc:  # pragma: no cover
                    errors.append(exc)

            threads = [threading.Thread(target=_worker, args=(i,)) for i in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(errors, [])
            self.assertEqual(backend.max_concurrent, 1)

    def test_fast_path_adapter_emits_provisional_signals_and_preserves_i6(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mb_fp_") as tmp_dir:
            mdir = _write_hf_model_dir(Path(tmp_dir) / "hf")
            backend = _FakeModernBertBackend()
            scorer = ModernBertFastPathScorer(mdir, backend=backend, warmup_passes=0)

            flags = default_flags()
            flags["move"] = SignalFlag("move", flags["move"].gates, enabled=True)
            vis = VisibilityPolicy.from_rates({"move": 0.05}, gate_passed=True)

            fp = FastPath(
                embed_fn=lambda nodes: {},
                classify_fn=scorer.make_classify_fn(method_ref="modernbert-hf-test"),
                flags=flags,
                visibility=vis,
            )
            dn = DirtyNode("s1", "We measure the effect directly.", level="sentence", section_id="sec-1")
            res = fp.on_dirty((dn,))
            self.assertEqual(len(res.emitted), 1)
            self.assertEqual(res.emitted[0].kind, "move")
            self.assertEqual(res.emitted[0].layer, "provisional")
            self.assertEqual(res.emitted[0].method_ref, "modernbert-hf-test")
            for f in default_flags().values():
                self.assertFalse(f.enabled)


class TestCachedEmbedder(unittest.TestCase):
    def test_miss_only_batching_deduplication_and_lru_eviction(self) -> None:
        calls: list[list[str]] = []

        def _batch_embed(texts: list[str]) -> list[LevelVector]:
            calls.append(list(texts))
            return [LevelVector(Level.SENTENCE, (float(len(t)), 1.0)) for t in texts]

        ce = CachedEmbedder(_batch_embed, model_id="bge-m3-test", max_entries=3)

        # Batch with duplicate text "a": underlying embedder sees ["a", "b"] only once.
        vecs1 = ce.embed_texts(["a", "b", "a"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0], ["a", "b"])
        self.assertEqual(vecs1[0], vecs1[2])
        st = ce.stats()
        self.assertEqual(st.embed_calls, 1)
        self.assertEqual(st.misses, 2)
        self.assertEqual(st.hits, 1)
        self.assertEqual(st.size, 2)

        # Pure cache hit -> 0 underlying calls
        vecs2 = ce.embed_texts(["b", "a"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(vecs2[0], vecs1[1])
        self.assertEqual(vecs2[1], vecs1[0])
        self.assertEqual(ce.stats().hits, 3)

        # Mixed hit + miss -> encodes only ["c"]
        ce.embed_texts(["a", "c"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1], ["c"])
        self.assertEqual(ce.stats().size, 3)

        # Insert "d" -> evicts LRU ("b", since "a" and "c" were touched more recently)
        ce.embed_texts(["d"])
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[2], ["d"])
        self.assertEqual(ce.stats().size, 3)
        self.assertEqual(ce.stats().evictions, 1)

        # "a" is still cached, "b" was evicted so it misses
        ce.embed_texts(["a", "b"])
        self.assertEqual(len(calls), 4)
        self.assertEqual(calls[3], ["b"])

    def test_model_id_isolation(self) -> None:
        calls: list[list[str]] = []

        def _batch_embed(texts: list[str]) -> list[tuple[float, ...]]:
            calls.append(list(texts))
            return [(1.0, 0.0) for _ in texts]

        ce1 = CachedEmbedder(_batch_embed, model_id="model-A", max_entries=16)
        ce2 = CachedEmbedder(_batch_embed, model_id="model-B", max_entries=16)
        ce1.embed_sentence("same text")
        ce2.embed_sentence("same text")
        self.assertEqual(len(calls), 2)


class TestPadToBucket(unittest.TestCase):
    def test_bucket_selection_and_attention_mask(self) -> None:
        self.assertEqual(DEFAULT_COMPILE_BUCKETS, (256, 512, 1024))
        pad_id = 50283

        for orig_len, expected_len in (
            (10, 256),
            (256, 256),
            (257, 512),
            (1024, 1024),
            (1500, 1500),
        ):
            src = list(range(100, 100 + orig_len))
            padded, mask = pad_to_bucket(src, pad_id)
            self.assertEqual(len(padded), expected_len)
            self.assertEqual(len(mask), expected_len)
            self.assertEqual(padded[:orig_len], src)
            self.assertEqual(padded[orig_len:], [pad_id] * (expected_len - orig_len))
            self.assertEqual(mask[:orig_len], [1] * orig_len)
            self.assertEqual(mask[orig_len:], [0] * (expected_len - orig_len))

    def test_invalid_inputs_and_buckets_rejected(self) -> None:
        with self.assertRaises(ValueError):
            pad_to_bucket([], 50283)
        for bad_buckets in (
            (),
            (0, 256),
            (-16, 256),
            (256, 256),
            (512, 256),
            (True, 256),
        ):
            with self.assertRaises(ValueError):
                pad_to_bucket([1, 2, 3], 50283, buckets=bad_buckets)  # type: ignore[arg-type]
        for bad_pad in (-1, True, "0"):
            with self.assertRaises(ValueError):
                pad_to_bucket([1, 2, 3], bad_pad)  # type: ignore[arg-type]


class TestCompileModelOptions(unittest.TestCase):
    def test_compile_model_validation_and_default_stats(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mb_comp_val_") as tmp_dir:
            mdir = _write_hf_model_dir(Path(tmp_dir) / "hf")
            for bad_flag in (1, 0, "true", None):
                with self.assertRaises(ValueError):
                    ModernBertFastPathScorer(
                        mdir,
                        backend=_FakeModernBertBackend(),
                        compile_model=bad_flag,  # type: ignore[arg-type]
                        warmup_passes=0,
                    )
            for bad_mode in ("fast", "", "eager", 123):
                with self.assertRaises(ValueError):
                    ModernBertFastPathScorer(
                        mdir,
                        backend=_FakeModernBertBackend(),
                        compile_model=False,
                        compile_mode=bad_mode,  # type: ignore[arg-type]
                        warmup_passes=0,
                    )
            with self.assertRaises(ValueError):
                ModernBertFastPathScorer(
                    mdir,
                    backend=_FakeModernBertBackend(),
                    compile_buckets=(512, 256),
                    warmup_passes=0,
                )

            backend = _FakeModernBertBackend()
            scorer = ModernBertFastPathScorer(mdir, backend=backend, warmup_passes=1)
            self.assertEqual(backend.warmup_calls, [(1024, 32)])
            st = scorer.stats()
            self.assertFalse(st["compiled"])
            self.assertEqual(st["compile_mode"], "default")
            self.assertEqual(st["compile_buckets"], (256, 512, 1024))
            self.assertEqual(st["compile_warmup_seconds"], 0.0)
            self.assertIsNone(st["compile_fallback_reason"])

    def test_compiled_fake_backend_warms_configured_buckets_and_reports_stats(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mb_comp_warm_") as tmp_dir:
            mdir = _write_hf_model_dir(Path(tmp_dir) / "hf")
            backend = _FakeModernBertBackend()
            backend.compiled = True  # type: ignore[attr-defined]
            backend.compile_fallback_reason = None  # type: ignore[attr-defined]
            scorer = ModernBertFastPathScorer(
                mdir,
                backend=backend,
                compile_model=True,
                compile_mode="reduce-overhead",
                compile_buckets=(256, 512, 1024),
                max_live_tokens=512,
                warmup_passes=1,
            )
            self.assertEqual([seq for seq, _ in backend.warmup_calls], [256, 512])
            st = scorer.stats()
            self.assertTrue(st["compiled"])
            self.assertEqual(st["compile_mode"], "reduce-overhead")
            self.assertEqual(st["compile_buckets"], (256, 512, 1024))
            self.assertGreaterEqual(st["compile_warmup_seconds"], 0.0)
            self.assertIsNone(st["compile_fallback_reason"])

    def test_fallback_reason_exposed_in_stats(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mb_comp_fb_") as tmp_dir:
            mdir = _write_hf_model_dir(Path(tmp_dir) / "hf")
            backend = _FakeModernBertBackend()
            backend.compiled = False  # type: ignore[attr-defined]
            backend.compile_fallback_reason = "cpu_eager_only"  # type: ignore[attr-defined]
            scorer = ModernBertFastPathScorer(
                mdir,
                backend=backend,
                compile_model=True,
                warmup_passes=0,
            )
            st = scorer.stats()
            self.assertFalse(st["compiled"])
            self.assertEqual(st["compile_fallback_reason"], "cpu_eager_only")


if __name__ == "__main__":
    unittest.main()
