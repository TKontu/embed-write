"""Unit tests for analysis.live_fluff_same_section_pilot (D-192 P1 same-section NLI contrast)."""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from analysis import live_fluff_same_section_pilot as pilot
from analysis.fluff_pacing import (
    DEFAULT_FLUFF_FLAG,
    FLUFF_DISPLAY_NAME,
    FLUFF_METHOD_REF,
)
from analysis.signals import (
    BANNED_WORDS,
    lint_non_directive_label,
    registered_kinds,
)


def _make_synthetic_fixtures(
    root: Path,
    *,
    use: str = "main",
) -> tuple[Path, Path, list[str], dict[str, str]]:
    """Build temporary public.jsonl (6 sections, 1 extra unrelated) and candidates.jsonl (6 records).

    Section 0..4 have 6 sentences each with anchor at index 3 (so index 4 is paired next sentence).
    Section 5 has 4 sentences with anchor at index 3 (final sentence -> fallback/counted).
    """
    pub_path = root / "public.jsonl"
    cand_path = root / "candidates.jsonl"

    topics = [
        ("interferometric laser alignment", "titanium mirrors", "photodiode arrays"),
        ("superconducting niobium cavities", "cryostat coils", "microwave couplers"),
        ("catalytic membrane reactors", "ceramic monoliths", "syngas manifolds"),
        ("acoustic waveguide dispersion", "piezoelectric transducers", "baffle chambers"),
        ("photovoltaic perovskite lattices", "halide thinfilms", "solar simulators"),
        ("microfluidic droplet sorting", "elastomer channels", "syringe pumps"),
    ]
    paraphrases = [
        "Optical equipment monitored vibration steadiness across every trial.",
        "Chilled metallic resonators held operating warmth inside strict bounds.",
        "Porous vessels processed gaseous feedstocks continuously with minimal error.",
        "Pressure pulses moved through baffled passages as detectors logged decay.",
        "Solar photovoltaic perovskite lattices used halide thinfilms and solar simulators at 17 kHz.",
        "Microfluidic droplet sorting used elastomer channels and syringe pumps during campaign run 4.",
    ]

    pub_lines: list[str] = []
    cand_lines: list[str] = []
    all_raw_texts: list[str] = []
    paired_next_by_sec: dict[str, str] = {}

    # Add an unrelated extra section to confirm streaming keeps only target sections
    extra_sent = "Unrelated astronomical catalog entry observed at 420 nm."
    all_raw_texts.append(extra_sent)
    pub_lines.append(
        json.dumps(
            {
                "doc": "unrelated_doc_99",
                "section": "sec-99",
                "area": "arxiv_astro",
                "use": use,
                "heading": "Background",
                "paragraphs": [{"text": extra_sent, "frame": [extra_sent]}],
                "stretch": [0, 1],
                "source": "arxiv",
            }
        )
    )

    for d_idx in range(6):
        doc_id = f"synth_doc_{d_idx:02d}"
        sec_raw = "sec-1"
        sec_id = f"{doc_id}::{sec_raw}"
        topic, hardware, sensor = topics[d_idx]
        n_sents = 4 if d_idx == 5 else 6
        sents: list[str] = []
        nids: list[str] = []
        for s_idx in range(n_sents):
            text = (
                f"Campaign run {s_idx + 1} for {doc_id} examined {topic} using "
                f"{hardware} and {sensor} at {10 + d_idx + s_idx} kHz."
            )
            sents.append(text)
            all_raw_texts.append(text)
            nids.append(f"{doc_id}__{sec_raw}__p0000__s{s_idx:04d}")

        pub_lines.append(
            json.dumps(
                {
                    "doc": doc_id,
                    "section": sec_raw,
                    "area": "arxiv_physics",
                    "use": use,
                    "heading": "Results",
                    "paragraphs": [{"text": " ".join(sents), "frame": sents}],
                    "stretch": [0, n_sents],
                    "source": "arxiv",
                }
            )
        )

        anchor_idx = 3
        if anchor_idx + 1 < n_sents:
            paired_next_by_sec[sec_id] = sents[anchor_idx + 1]

        para_text = paraphrases[d_idx]
        all_raw_texts.append(para_text)

        # Context sentences match the first 4 sentences (anchor is at index 3, within last 3)
        ctx_sents = [
            {
                "node_id": nids[i],
                "section_id": sec_id,
                "section_type": "results",
                "text": sents[i],
                "role": "provide_background_or_context",
            }
            for i in range(4)
        ]

        cand_lines.append(
            json.dumps(
                {
                    "index": d_idx,
                    "doc_id": doc_id,
                    "section_id": sec_id,
                    "section_type": "results",
                    "area": "arxiv_physics",
                    "source": "arxiv",
                    "anchor_node_id": nids[anchor_idx],
                    "anchor_text": sents[anchor_idx],
                    "paraphrase_node_id": f"{sec_id}__paraphrase_{d_idx:03d}",
                    "paraphrase_text": para_text,
                    "accepted": True,
                    "status_reason": "ok",
                    "token_jaccard": 0.12 if d_idx < 4 else 0.45,
                    "attempts": 1,
                    "retried": False,
                    "novel_node_id": f"{sec_id}__novel_{d_idx:03d}",
                    "novel_source_doc_id": f"synth_doc_{(d_idx + 1) % 6:02d}",
                    "novel_text": "Placeholder cross-doc novel sentence.",
                    "context_sentences": ctx_sents,
                }
            )
        )

    pub_path.write_text("\n".join(pub_lines) + "\n", encoding="utf-8")
    cand_path.write_text("\n".join(cand_lines) + "\n", encoding="utf-8")
    return pub_path, cand_path, all_raw_texts, paired_next_by_sec


class _FakeBatchedNli:
    """Deterministic offline batched NLI callable keyed by hypothesis text."""

    def __init__(
        self,
        prob_by_hypothesis: dict[str, float],
        *,
        default_prob: float = 0.05,
    ) -> None:
        self._prob_by_hypothesis = prob_by_hypothesis
        self._default_prob = default_prob
        self.batch_calls: int = 0
        self.single_calls: int = 0
        self.pairs_scored: int = 0

    def _prob(self, premise: str, hypothesis: str) -> float:
        return self._prob_by_hypothesis.get(hypothesis, self._default_prob)

    def __call__(self, premise: str, hypothesis: str) -> float:
        self.single_calls += 1
        self.pairs_scored += 1
        return self._prob(premise, hypothesis)

    def score_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.batch_calls += 1
        self.pairs_scored += len(pairs)
        return [self._prob(p, h) for p, h in pairs]


class ModuleInvariantsTest(unittest.TestCase):
    def test_zero_top_level_ml_or_numpy_imports(self) -> None:
        """I9: analysis/live_fluff_same_section_pilot.py has zero top-level ML/numpy imports."""
        src_path = Path(pilot.__file__).resolve()
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        forbidden = {"numpy", "torch", "transformers", "onnxruntime"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    self.assertNotIn(top, forbidden, f"Forbidden top-level import: {top}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                self.assertNotIn(top, forbidden, f"Forbidden top-level import: {top}")
        repo_root = Path(__file__).resolve().parent.parent
        code = (
            "import sys, analysis.live_fluff_same_section_pilot; "
            "bad = [m for m in ('torch', 'transformers', 'onnxruntime') if m in sys.modules]; "
            "assert not bad, f'I9 violation: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr!r} stdout={proc.stdout!r}")

    def test_i6_flag_remains_off_and_registry_unchanged(self) -> None:
        self.assertFalse(DEFAULT_FLUFF_FLAG.enabled)
        self.assertEqual(len(registered_kinds()), 6)
        self.assertEqual(lint_non_directive_label(FLUFF_DISPLAY_NAME), FLUFF_DISPLAY_NAME)
        self.assertEqual(lint_non_directive_label(FLUFF_METHOD_REF), FLUFF_METHOD_REF)


class PathGuardTest(unittest.TestCase):
    def test_rejects_private_and_forbidden_input_paths(self) -> None:
        for bad in (
            "/work/embed-write/corpus/doc.jsonl",
            "/work/embed-write/output/test_half/public.jsonl",
            "/work/embed-write/output/private/candidates.jsonl",
            "/work/embed-write/annotations/expert.jsonl",
            "/work/embed-write/.env",
            "/work/embed-write/edit_log/events.jsonl",
            "/work/embed-write/output/mv33/public.jsonl",
        ):
            with self.assertRaises(ValueError, msg=f"Should refuse {bad}"):
                pilot.validate_public_input_path(bad)

    def test_rejects_tracked_repo_output_paths(self) -> None:
        repo_root = Path(pilot.__file__).resolve().parent.parent
        for bad in (
            repo_root / "analysis" / "summary.json",
            repo_root / "docs" / "summary.json",
            repo_root / "tests" / "summary.json",
        ):
            with self.assertRaises(ValueError, msg=f"Should refuse tracked path {bad}"):
                pilot.validate_output_path(bad)

    def test_stream_rejects_forbidden_use_record(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pub_path, cand_path, _, _ = _make_synthetic_fixtures(
                Path(td), use="test_half"
            )
            with self.assertRaises(ValueError):
                pilot.run_same_section_contrast_pilot(
                    candidates_path=cand_path,
                    public_jsonl=pub_path,
                    out_dir=Path(td) / "out",
                    nli_fn=_FakeBatchedNli({}),
                )


class ExtractionAndRunOfflineTest(unittest.TestCase):
    def test_deterministic_streaming_extraction_keeps_only_targets_and_counts_final_anchor(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pub_path, cand_path, _, paired_next = _make_synthetic_fixtures(root)
            candidates, _, _ = pilot.load_accepted_candidates(cand_path)
            target_keys = {(c["doc_id"], c["section_id"]) for c in candidates}
            sections_by_key, _ = pilot.stream_target_public_sections(
                pub_path, target_keys
            )

            # Unrelated section must NOT be retained in memory
            self.assertEqual(len(sections_by_key), 6)
            self.assertNotIn(("unrelated_doc_99", "unrelated_doc_99::sec-99"), sections_by_key)

            extracted = pilot.extract_same_section_continuations(
                candidates, sections_by_key
            )
            self.assertEqual(extracted.n_matched_sections, 6)
            self.assertEqual(extracted.n_paired_next, 5)
            self.assertEqual(extracted.n_anchor_final_sentence, 1)
            self.assertEqual(extracted.n_missing_anchor, 0)
            # 5 sections * 5 non-initial + 1 section * 3 non-initial = 28
            self.assertEqual(extracted.n_full_section_non_initial, 28)

            for item in extracted.items:
                if item.section_id in paired_next:
                    self.assertIsNotNone(item.paired_next_sentence)
                    self.assertEqual(
                        item.paired_next_sentence.text, paired_next[item.section_id]
                    )
                else:
                    self.assertIsNone(item.paired_next_sentence)

    def test_run_computes_exact_contrast_a_and_b_metrics_and_0o600_counts_only_summary(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pub_path, cand_path, raw_texts, paired_next = _make_synthetic_fixtures(root)
            out_dir = root / "same_section_out"

            # Load candidate paraphrase texts to assign exact probabilities
            cands = [
                json.loads(line)
                for line in cand_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            # 6 paraphrases: 4 low-Jaccard (<0.35), 2 moderate-Jaccard (>=0.35)
            prob_map: dict[str, float] = {
                cands[0]["paraphrase_text"]: 0.96,  # low-Jaccard
                cands[1]["paraphrase_text"]: 0.92,  # low-Jaccard
                cands[2]["paraphrase_text"]: 0.87,  # low-Jaccard
                cands[3]["paraphrase_text"]: 0.78,  # low-Jaccard (between 0.75 and 0.85)
                cands[4]["paraphrase_text"]: 0.95,  # moderate-Jaccard
                cands[5]["paraphrase_text"]: 0.91,  # moderate-Jaccard (anchor is final sent)
            }
            # Paired next sentences (5 of them): make 1 high FP (0.90), 1 borderline (0.80), 3 low
            paired_list = list(paired_next.values())
            prob_map[paired_list[0]] = 0.90  # FP at 0.85 and 0.90
            prob_map[paired_list[1]] = 0.80  # FP at 0.75, TN at 0.85
            prob_map[paired_list[2]] = 0.20
            prob_map[paired_list[3]] = 0.10
            prob_map[paired_list[4]] = 0.05

            fake_nli = _FakeBatchedNli(prob_map, default_prob=0.04)

            with mock.patch.dict(os.environ, {"GQ_LEASE_ID": "env-lease-806"}):
                summary = pilot.run_same_section_contrast_pilot(
                    candidates_path=cand_path,
                    public_jsonl=pub_path,
                    out_dir=out_dir,
                    nli_fn=fake_nli,
                    nli_meta={
                        "model_id": "fake-batched-nli",
                        "device": "cpu",
                        "precision": "fp32",
                        "load_s": 0.0,
                        "batch_size": 32,
                    },
                )

            # Batched NLI path exercised through detect_fluff
            self.assertGreater(fake_nli.batch_calls, 0)
            self.assertEqual(fake_nli.single_calls, 0)

            # Lease ID from GQ_LEASE_ID
            self.assertEqual(summary["gq_lease_id"], "env-lease-806")

            # Provisional / LLM-built metadata
            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(summary["api_spend_usd"], 0.0)
            self.assertFalse(summary["is_gate_verdict"])
            self.assertIn("LLM-built", summary["basis"])
            self.assertIn("provisional", summary["basis"].lower())

            # Extraction counts
            ext = summary["extraction"]
            self.assertEqual(ext["n_accepted_candidates"], 6)
            self.assertEqual(ext["n_matched_sections"], 6)
            self.assertEqual(ext["n_paired_next"], 5)
            self.assertEqual(ext["n_anchor_final_sentence"], 1)
            self.assertEqual(ext["n_missing_anchor"], 0)
            self.assertEqual(ext["n_full_section_non_initial"], 28)

            # Contrast A (paired next sentence) exact Mann-Whitney AUROC check:
            # positives = [0.96, 0.92, 0.87, 0.78, 0.95, 0.91] (6)
            # negatives = [0.90, 0.80, 0.20, 0.10, 0.05] (5)
            # Pairs (pos > neg): 0.96>all(5), 0.92>all(5), 0.87>4, 0.78>3, 0.95>all(5), 0.91>all(5) => 27 / 30 = 0.9
            ca = summary["contrast_a_paired_next"]
            self.assertEqual(ca["n_paraphrase"], 6)
            self.assertEqual(ca["n_natural_paired_next"], 5)
            self.assertAlmostEqual(ca["auroc"], 0.9, places=6)
            # At 0.85: TP=5 (0.96,0.92,0.87,0.95,0.91), FN=1 (0.78), FP=1 (0.90), TN=4
            self.assertEqual(ca["default_threshold_metrics"]["tp"], 5)
            self.assertEqual(ca["default_threshold_metrics"]["fn"], 1)
            self.assertEqual(ca["default_threshold_metrics"]["fp"], 1)
            self.assertEqual(ca["default_threshold_metrics"]["tn"], 4)
            self.assertEqual(len(ca["threshold_sweep"]), 10)
            # Low-Jaccard (< 0.35) subgroup: [0.96, 0.92, 0.87, 0.78] vs [0.90, 0.80, 0.20, 0.10, 0.05]
            # wins: 5 + 5 + 4 + 3 = 17 / 20 = 0.85
            self.assertEqual(ca["low_jaccard_subgroup_lt_0_35"]["n_paraphrase"], 4)
            self.assertAlmostEqual(
                ca["low_jaccard_subgroup_lt_0_35"]["auroc"], 0.85, places=6
            )

            # Contrast B (full-section natural pool, N=28: 1 at 0.90, 1 at 0.80, 1 at 0.20, 1 at 0.10, 1 at 0.05, 23 at 0.04)
            cb = summary["contrast_b_full_section_pool"]
            self.assertEqual(cb["n_paraphrase"], 6)
            self.assertEqual(cb["n_natural_pool"], 28)
            # At 0.85: FP=1 / 28, TN=27
            self.assertEqual(cb["default_threshold_metrics"]["tp"], 5)
            self.assertEqual(cb["default_threshold_metrics"]["fp"], 1)
            self.assertEqual(cb["default_threshold_metrics"]["tn"], 27)
            self.assertAlmostEqual(
                cb["default_threshold_metrics"]["fp_rate"], round(1 / 28, 6), places=6
            )
            # Sweep at 0.75: TP=6, FP=2 (0.90 and 0.80), fp_rate=2/28
            sweep_by_thr = {row["threshold"]: row for row in cb["threshold_sweep"]}
            self.assertEqual(sweep_by_thr[0.75]["tp"], 6)
            self.assertEqual(sweep_by_thr[0.75]["fp"], 2)
            self.assertAlmostEqual(
                sweep_by_thr[0.75]["fp_rate"], round(2 / 28, 6), places=6
            )
            self.assertIn("low_jaccard_subgroup_lt_0_35", cb)
            self.assertEqual(cb["low_jaccard_subgroup_lt_0_35"]["n_paraphrase"], 4)

            # Invariants I4, I6, I8, D-197, I9
            inv = summary["invariants"]
            self.assertTrue(inv["i4_diagnostic_signal_metadata_valid"])
            self.assertTrue(inv["i6_default_flag_off"])
            self.assertTrue(inv["d197_non_directive_labels_clean"])
            self.assertTrue(inv["i8_zero_aggregate_terms"])
            self.assertTrue(inv["i9_offline_public_only"])

            # Atomic counts-only summary.json with 0o600 permissions & zero raw text
            summary_path = out_dir / "summary.json"
            self.assertTrue(summary_path.is_file())
            self.assertEqual(stat.S_IMODE(summary_path.stat().st_mode), 0o600)
            raw_json = summary_path.read_text(encoding="utf-8")
            self.assertEqual(
                hashlib.sha256(summary_path.read_bytes()).hexdigest(),
                summary["output_sha256"],
            )
            for sent in raw_texts:
                self.assertNotIn(sent, raw_json)

            self._assert_no_i8_banned_words(json.loads(raw_json))

    def _assert_no_i8_banned_words(self, obj: object) -> None:
        if isinstance(obj, str):
            low = obj.lower()
            for word in BANNED_WORDS:
                self.assertNotIn(word, low, f"I8 banned word {word!r} in {obj!r}")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                self._assert_no_i8_banned_words(k)
                self._assert_no_i8_banned_words(v)
        elif isinstance(obj, list):
            for item in obj:
                self._assert_no_i8_banned_words(item)


class ModernBertMarksAblationOfflineTest(unittest.TestCase):
    """TDD tests for opt-in ModernBERT (role_label, active_marks) ablation mode."""

    def _assert_no_i8_banned_words(self, obj: object) -> None:
        if isinstance(obj, str):
            low = obj.lower()
            for word in BANNED_WORDS:
                self.assertNotIn(word, low, f"I8 banned word {word!r} in {obj!r}")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                self._assert_no_i8_banned_words(k)
                self._assert_no_i8_banned_words(v)
        elif isinstance(obj, list):
            for item in obj:
                self._assert_no_i8_banned_words(item)

    def test_ablation_measures_substantive_marks_suppression_structural_counts_and_exact_deltas(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pub_path, cand_path, raw_texts, paired_next = _make_synthetic_fixtures(root)
            out_dir = root / "ablation_out"

            # Inject a low-density framing sentence and a signposting sentence into section 0
            # by rewriting public.jsonl line 1 (synth_doc_00) with extra known sentences.
            pub_lines = [
                json.loads(line)
                for line in pub_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            # Find synth_doc_00 and replace its final sentence (index 5) with a framing sentence
            # and index 2 with a plain low-density sentence (no quantities/proper nouns).
            framing_sent = "It is important to note that this section provides an overview of the work."
            plain_signpost_sent = "The next part walks through the remaining ideas in simple terms."
            raw_texts.extend([framing_sent, plain_signpost_sent])
            for rec in pub_lines:
                if rec["doc"] == "synth_doc_00":
                    sents = list(rec["paragraphs"][0]["frame"])
                    sents[2] = plain_signpost_sent
                    sents[5] = framing_sent
                    rec["paragraphs"][0]["frame"] = sents
                    rec["paragraphs"][0]["text"] = " ".join(sents)
            pub_path.write_text(
                "\n".join(json.dumps(r) for r in pub_lines) + "\n", encoding="utf-8"
            )

            cands = [
                json.loads(line)
                for line in cand_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            prob_map: dict[str, float] = {
                cands[0]["paraphrase_text"]: 0.96,  # low-Jaccard
                cands[1]["paraphrase_text"]: 0.92,  # low-Jaccard
                cands[2]["paraphrase_text"]: 0.87,  # low-Jaccard (flagged at 0.85, not 0.90)
                cands[3]["paraphrase_text"]: 0.78,  # low-Jaccard (not flagged)
                cands[4]["paraphrase_text"]: 0.95,  # moderate-Jaccard
                cands[5]["paraphrase_text"]: 0.91,  # moderate-Jaccard
            }
            paired_list = list(paired_next.values())
            prob_map[paired_list[0]] = 0.93  # FP at 0.85 and 0.90; will get quantified mark
            prob_map[paired_list[1]] = 0.88  # FP at 0.85 only; will get cites_source + hedged marks
            prob_map[paired_list[2]] = 0.20
            prob_map[paired_list[3]] = 0.10
            prob_map[paired_list[4]] = 0.05

            fake_nli = _FakeBatchedNli(prob_map, default_prob=0.04)

            # Deterministic injectable role_mark_scorer:
            # - paired_list[0] gets ("report_results", ("quantified",))
            # - paired_list[1] gets ("provide_background_or_context", ("cites_source", "hedged"))
            # - cands[0] paraphrase gets ("provide_background_or_context", ("hedged",))
            # - plain_signpost_sent gets ("signposting_or_metadiscourse", ()) -> fires low_concrete_density
            # - framing_sent gets ("other", ("cites_source",)) -> structural framing suppressed by cites_source!
            role_mark_calls: list[str] = []

            def fake_role_mark_scorer(
                section_id: str, texts: list[str]
            ) -> list[tuple[str, tuple[str, ...]]]:
                role_mark_calls.append(section_id)
                out: list[tuple[str, tuple[str, ...]]] = []
                for t in texts:
                    if t == paired_list[0]:
                        out.append(("report_results", ("quantified",)))
                    elif t == paired_list[1]:
                        out.append(("provide_background_or_context", ("cites_source", "hedged")))
                    elif t == cands[0]["paraphrase_text"]:
                        out.append(("provide_background_or_context", ("hedged",)))
                    elif t == plain_signpost_sent:
                        out.append(("signposting_or_metadiscourse", ()))
                    elif t == framing_sent:
                        out.append(("other", ("cites_source",)))
                    else:
                        out.append(("provide_background_or_context", ()))
                return out

            summary = pilot.run_modernbert_marks_ablation(
                candidates_path=cand_path,
                public_jsonl=pub_path,
                out_dir=out_dir,
                nli_fn=fake_nli,
                nli_meta={"model_id": "fake-nli", "device": "cpu"},
                role_mark_scorer=fake_role_mark_scorer,
                role_mark_meta={"model_dir": "fake-hf", "device": "cpu"},
                lease_id="lease-a849-test",
            )

            # NLI scored once (reused identically for both arms and both thresholds)
            self.assertEqual(summary["gq_lease_id"], "lease-a849-test")
            self.assertEqual(len(role_mark_calls), 12)  # 6 natural sections + 6 paraphrase contexts
            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(summary["api_spend_usd"], 0.0)
            self.assertFalse(summary["is_gate_verdict"])

            arm_no = summary["arm_no_marks"]
            arm_mb = summary["arm_modernbert_marks"]
            delta = summary["paired_delta"]

            # Structural detections:
            # arm_no_marks: role="other", marks=() -> framing_sent triggers framing_metadiscourse (1),
            #   low_concrete_density = 0 (since role != signposting_or_metadiscourse).
            # arm_modernbert_marks: framing_sent has cites_source -> suppressed (0);
            #   plain_signpost_sent has role=signposting_or_metadiscourse, marks=() -> low_concrete_density = 1.
            self.assertEqual(arm_no["structural"]["natural_full_section"]["framing_metadiscourse"], 1)
            self.assertEqual(arm_no["structural"]["natural_full_section"]["low_concrete_density"], 0)
            self.assertEqual(arm_mb["structural"]["natural_full_section"]["framing_metadiscourse"], 0)
            self.assertEqual(arm_mb["structural"]["natural_full_section"]["low_concrete_density"], 1)
            self.assertEqual(
                arm_mb["structural"]["suppression_by_mark"]["natural_full_section"]["cites_source"],
                1,
            )

            # Threshold 0.85 & 0.90 exact checks:
            # arm_no_marks at 0.85: TP=5, FP(A)=2, FP(B)=2
            self.assertEqual(arm_no["thresholds"]["0.85"]["contrast_a"]["tp"], 5)
            self.assertEqual(arm_no["thresholds"]["0.85"]["contrast_a"]["fp"], 2)
            self.assertEqual(arm_no["thresholds"]["0.85"]["contrast_b"]["fp"], 2)
            # arm_no_marks at 0.90: TP=4, FP(A)=1, FP(B)=1
            self.assertEqual(arm_no["thresholds"]["0.90"]["contrast_a"]["tp"], 4)
            self.assertEqual(arm_no["thresholds"]["0.90"]["contrast_a"]["fp"], 1)

            # Counterfactual SUBSTANTIVE_MARKS suppression on contextual_restatement:
            # At 0.85: paired_list[0] (quantified) and paired_list[1] (cites_source, hedged) are suppressed -> FP drops 2 -> 0!
            # cands[0] paraphrase (hedged) is suppressed -> TP drops 5 -> 4!
            cf_85 = arm_mb["substantive_marks_restatement_gated"]["0.85"]
            self.assertEqual(cf_85["contrast_a"]["tp"], 4)
            self.assertEqual(cf_85["contrast_a"]["fp"], 0)
            self.assertEqual(cf_85["contrast_b"]["fp"], 0)
            self.assertEqual(cf_85["per_mark_suppression"]["natural_pool"]["quantified"], 1)
            self.assertEqual(cf_85["per_mark_suppression"]["natural_pool"]["cites_source"], 1)
            self.assertEqual(cf_85["per_mark_suppression"]["natural_pool"]["hedged"], 1)
            self.assertEqual(cf_85["per_mark_suppression"]["paraphrase"]["hedged"], 1)

            # Paired delta math is exact:
            d_cf_85_b = delta["substantive_marks_restatement_gated"]["0.85"]["contrast_b"]
            self.assertAlmostEqual(
                d_cf_85_b["fp_rate"],
                round(cf_85["contrast_b"]["fp_rate"] - arm_no["thresholds"]["0.85"]["contrast_b"]["fp_rate"], 6),
                places=6,
            )
            self.assertEqual(d_cf_85_b["fp"], -2)
            self.assertEqual(d_cf_85_b["tp"], -1)

            # Invariants I4, I6, I8, D-197, I9
            inv = summary["invariants"]
            self.assertTrue(inv["i4_diagnostic_signal_metadata_valid"])
            self.assertTrue(inv["i6_default_flag_off"])
            self.assertTrue(inv["d197_non_directive_labels_clean"])
            self.assertTrue(inv["i8_zero_aggregate_terms"])
            self.assertTrue(inv["i9_offline_public_only"])

            # 0o600 counts-only JSON with zero raw prose and zero I8 banned words
            summary_path = out_dir / "summary.json"
            self.assertTrue(summary_path.is_file())
            self.assertEqual(stat.S_IMODE(summary_path.stat().st_mode), 0o600)
            raw_json = summary_path.read_text(encoding="utf-8")
            self.assertEqual(
                hashlib.sha256(summary_path.read_bytes()).hexdigest(),
                summary["output_sha256"],
            )
            for sent in raw_texts:
                self.assertNotIn(sent, raw_json)
            self._assert_no_i8_banned_words(json.loads(raw_json))

    def test_cli_flags_and_fail_closed_path_refusal(self) -> None:
        parser = pilot._build_parser()
        # Backward-compatible `run` subcommand
        args_run = parser.parse_args(["run", "--out", "/tmp/pilot_out"])
        self.assertEqual(args_run.command, "run")
        self.assertFalse(args_run.ablate_modernbert_marks)
        self.assertEqual(args_run.out, Path("/tmp/pilot_out"))

        # New opt-in `--ablate-modernbert-marks` top-level invocation (no subcommand required)
        args_abl = parser.parse_args(
            [
                "--ablate-modernbert-marks",
                "--hf-model-dir",
                "/tmp/hf-model",
                "--device",
                "cpu",
                "--out-dir",
                "/tmp/ablation_out",
            ]
        )
        self.assertTrue(args_abl.ablate_modernbert_marks)
        self.assertEqual(args_abl.hf_model_dir, Path("/tmp/hf-model"))
        self.assertEqual(args_abl.device, "cpu")
        self.assertEqual(args_abl.out_dir, Path("/tmp/ablation_out"))

        # Fail-closed tracked repo output path refusal in ablation mode
        repo_root = Path(pilot.__file__).resolve().parent.parent
        with self.assertRaises(ValueError):
            pilot.run_modernbert_marks_ablation(
                out_dir=repo_root / "docs" / "bad_out",
                nli_fn=_FakeBatchedNli({}),
                role_mark_scorer=lambda _sid, texts: [("other", ()) for _ in texts],
            )

    def test_i9_import_isolation_after_ablation_helpers(self) -> None:
        self.assertTrue(callable(pilot.make_modernbert_role_mark_scorer))
        self.assertTrue(callable(pilot.run_modernbert_marks_ablation))
        repo_root = Path(__file__).resolve().parent.parent
        code = (
            "import sys; "
            "from analysis import live_fluff_same_section_pilot as p; "
            "assert callable(p.make_modernbert_role_mark_scorer); "
            "assert callable(p.run_modernbert_marks_ablation); "
            "bad = [m for m in ('torch', 'transformers', 'onnxruntime') if m in sys.modules]; "
            "assert not bad, f'I9 violation: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr!r} stdout={proc.stdout!r}")


if __name__ == "__main__":
    unittest.main()
