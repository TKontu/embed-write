"""Unit tests for analysis.live_fluff_pilot (D-192 P1 live NLI validation pilot)."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

from analysis import live_fluff_pilot as pilot
from analysis.fluff_pacing import (
    DEFAULT_FLUFF_FLAG,
    FLUFF_DISPLAY_NAME,
    FLUFF_METHOD_REF,
    SentenceInfo,
)
from analysis.signals import (
    BANNED_WORDS,
    NON_DIRECTIVE_BANNED_TERMS,
    lint_non_directive_label,
    registered_kinds,
)


def _make_synthetic_public_jsonl(
    root: Path,
    *,
    n_docs: int = 6,
    sents_per_section: int = 5,
    use: str = "main",
) -> tuple[Path, Path, list[str]]:
    """Create a temporary synthetic public-style JSONL + labels JSONL fixture."""
    pub_path = root / "public.jsonl"
    labels_path = root / "labels.jsonl"

    topics = [
        ("interferometric laser alignment", "titanium mirrors", "photodiode arrays"),
        ("superconducting niobium cavities", "cryostat coils", "microwave couplers"),
        ("catalytic membrane reactors", "ceramic monoliths", "syngas manifolds"),
        ("acoustic waveguide dispersion", "piezoelectric transducers", "baffle chambers"),
        ("photovoltaic perovskite lattices", "halide thinfilms", "solar simulators"),
        ("microfluidic droplet sorting", "elastomer channels", "syringe pumps"),
    ]
    pub_lines: list[str] = []
    label_lines: list[str] = []
    all_raw_texts: list[str] = []

    for d_idx in range(n_docs):
        doc_id = f"synth_doc_{d_idx:02d}"
        topic, hardware, sensor = topics[d_idx % len(topics)]
        sec_id = "sec-1"
        sents: list[str] = []
        for s_idx in range(sents_per_section):
            if s_idx == 0:
                text = (
                    f"Apparatus alpha{d_idx} recorded {topic} using {hardware} at "
                    f"{10 + d_idx}.{s_idx} kHz, while {sensor} tracked baseline stability."
                )
            elif s_idx == 1:
                text = (
                    f"Because thermal drift in {topic} perturbs {hardware}, "
                    f"the dedicated {sensor} maintained {20 + d_idx} K within tolerances."
                )
            elif s_idx == 2:
                text = (
                    f"Dedicated {sensor} sampled {topic} across {hardware} every "
                    f"{5 + d_idx} milliseconds; residuals stayed below {1 + s_idx} percent."
                )
            else:
                text = (
                    f"Campaign beta{d_idx} verified {topic} with {hardware} and "
                    f"{sensor} across run {s_idx + 1}."
                )
            sents.append(text)
            all_raw_texts.append(text)
            nid = f"{doc_id}__{sec_id}__p0000__s{s_idx:04d}"
            label_lines.append(
                json.dumps(
                    {
                        "node_id": nid,
                        "label": "report_finding_or_observation"
                        if s_idx % 2 == 0
                        else "provide_background_or_context",
                        "source": "llm_consensus",
                        "model_version": "test-bundle:0000",
                        "timestamp": 1700000000.0,
                    }
                )
            )

        pub_lines.append(
            json.dumps(
                {
                    "doc": doc_id,
                    "section": sec_id,
                    "area": "arxiv_physics",
                    "use": use,
                    "heading": "Results",
                    "paragraphs": [{"text": " ".join(sents), "frame": sents}],
                    "stretch": [0, sents_per_section],
                    "source": "arxiv",
                }
            )
        )

    pub_path.write_text("\n".join(pub_lines) + "\n", encoding="utf-8")
    labels_path.write_text("\n".join(label_lines) + "\n", encoding="utf-8")
    return pub_path, labels_path, all_raw_texts


class _FakeBatchedNliScorer:
    """Deterministic offline batched NLI scorer based on lexical token overlap."""

    def __init__(self) -> None:
        self.batch_calls: int = 0
        self.single_calls: int = 0
        self.pairs_scored: int = 0

    @staticmethod
    def _overlap_prob(premise: str, hypothesis: str) -> float:
        p_toks = {t.lower().strip(".,;:!?()") for t in premise.split() if len(t) > 2}
        h_toks = {t.lower().strip(".,;:!?()") for t in hypothesis.split() if len(t) > 2}
        if not h_toks:
            return 0.05
        coverage = len(h_toks & p_toks) / len(h_toks)
        if coverage >= 0.75:
            return min(0.98, 0.86 + 0.12 * coverage)
        return max(0.02, 0.25 * coverage)

    def __call__(self, premise: str, hypothesis: str) -> float:
        self.single_calls += 1
        self.pairs_scored += 1
        return self._overlap_prob(premise, hypothesis)

    def score_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.batch_calls += 1
        self.pairs_scored += len(pairs)
        return [self._overlap_prob(p, h) for p, h in pairs]


class ModuleInvariantsTest(unittest.TestCase):
    def test_zero_top_level_ml_imports(self) -> None:
        """I9: analysis/live_fluff_pilot.py has zero top-level numpy/torch/transformers imports."""
        src_path = Path(pilot.__file__).resolve()
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        forbidden = {"numpy", "torch", "transformers"}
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
            "import sys, analysis.live_fluff_pilot; "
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
            "/work/embed-write/output/private/labels.jsonl",
            "/work/embed-write/annotations/expert.jsonl",
            "/work/embed-write/.env",
            "/work/embed-write/edit_log/events.jsonl",
        ):
            with self.assertRaises(ValueError, msg=f"Should refuse {bad}"):
                pilot.validate_public_input_path(bad)

    def test_accepts_public_input_paths(self) -> None:
        p = pilot.validate_public_input_path(pilot.DEFAULT_PUBLIC_JSONL)
        self.assertEqual(p.name, "public.jsonl")
        lp = pilot.validate_public_input_path(pilot.DEFAULT_LABELS_JSONL)
        self.assertEqual(lp.name, "labels.jsonl")

    def test_rejects_tracked_repo_output_paths(self) -> None:
        repo_root = Path(pilot.__file__).resolve().parent.parent
        for bad in (
            repo_root / "analysis" / "summary.json",
            repo_root / "docs" / "summary.json",
            repo_root / "tests" / "summary.json",
        ):
            with self.assertRaises(ValueError, msg=f"Should refuse tracked path {bad}"):
                pilot.validate_output_path(bad)

    def test_accepts_output_dir_and_temp_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = pilot.validate_output_path(Path(td) / "summary.json")
            self.assertEqual(out.name, "summary.json")
        out2 = pilot.validate_output_path(pilot.DEFAULT_OUTPUT_DIR / "summary.json")
        self.assertEqual(out2.name, "summary.json")

    def test_loader_rejects_forbidden_use_record(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pub_path, labels_path, _ = _make_synthetic_public_jsonl(
                Path(td), n_docs=2, sents_per_section=3, use="test_half"
            )
            with self.assertRaises(ValueError):
                pilot.load_public_sections(pub_path, labels_path=labels_path)


class PerturbationGeneratorsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.pub_path, self.labels_path, _ = _make_synthetic_public_jsonl(
            self.root, n_docs=6, sents_per_section=5
        )
        self.sections, _, _ = pilot.load_public_sections(
            self.pub_path, labels_path=self.labels_path
        )
        self.sampled = pilot.sample_public_sections(
            self.sections, n_sections=4, max_sentences=4, seed=42
        )

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_sampling_is_deterministic_and_bounded(self) -> None:
        sampled2 = pilot.sample_public_sections(
            self.sections, n_sections=4, max_sentences=4, seed=42
        )
        self.assertEqual(
            [(s.doc_id, s.section_id, len(s.sentences)) for s in self.sampled],
            [(s.doc_id, s.section_id, len(s.sentences)) for s in sampled2],
        )
        self.assertEqual(len(self.sampled), 4)
        for sec in self.sampled:
            self.assertLessEqual(len(sec.sentences), 4)
            self.assertGreaterEqual(len(sec.sentences), 2)

    def test_metadiscourse_insertion_does_not_mutate_input(self) -> None:
        snapshot = [
            (s.doc_id, s.section_id, tuple(s.sentences)) for s in self.sampled
        ]
        inserted = pilot.build_metadiscourse_inserted_sections(self.sampled)
        self.assertEqual(len(inserted), len(self.sampled))
        for orig, item in zip(self.sampled, inserted):
            self.assertEqual(len(item.sentences), len(orig.sentences) + 1)
            target_sents = [s for s in item.sentences if s.node_id == item.inserted_node_id]
            self.assertEqual(len(target_sents), 1)
            self.assertEqual(target_sents[0].role, "signposting_or_metadiscourse")
            self.assertEqual(target_sents[0].marks, ())
        # Original input unchanged
        self.assertEqual(
            [(s.doc_id, s.section_id, tuple(s.sentences)) for s in self.sampled],
            snapshot,
        )

    def test_restatement_vs_novel_does_not_mutate_input(self) -> None:
        snapshot = [
            (s.doc_id, s.section_id, tuple(s.sentences)) for s in self.sampled
        ]
        pairs = pilot.build_restatement_vs_novel_sections(
            self.sampled, self.sections, seed=42
        )
        self.assertEqual(len(pairs), len(self.sampled))
        for orig, pair in zip(self.sampled, pairs):
            self.assertEqual(len(pair.restatement_sentences), len(orig.sentences) + 1)
            self.assertEqual(len(pair.novel_sentences), len(orig.sentences) + 1)
            self.assertNotEqual(pair.novel_source_doc_id, orig.doc_id)
            rest_target = pair.restatement_sentences[-1]
            novel_target = pair.novel_sentences[-1]
            self.assertEqual(rest_target.node_id, pair.restatement_node_id)
            self.assertEqual(novel_target.node_id, pair.novel_node_id)
            self.assertTrue(rest_target.text.strip())
            self.assertTrue(novel_target.text.strip())
            self.assertIsInstance(rest_target, SentenceInfo)
        self.assertEqual(
            [(s.doc_id, s.section_id, tuple(s.sentences)) for s in self.sampled],
            snapshot,
        )


class OfflinePilotRunTest(unittest.TestCase):
    def test_run_pilot_with_fake_batched_nli_and_counts_only_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pub_path, labels_path, raw_texts = _make_synthetic_public_jsonl(
                root, n_docs=6, sents_per_section=5
            )
            out_dir = root / "pilot_out"
            fake_nli = _FakeBatchedNliScorer()

            summary = pilot.run_pilot(
                public_jsonl=pub_path,
                labels_jsonl=labels_path,
                out_dir=out_dir,
                n_sections=6,
                max_sentences=5,
                seed=192101,
                nli_scorer=fake_nli,
                nli_meta={
                    "model_id": "fake-batched-nli",
                    "device": "cpu",
                    "precision": "fp32",
                    "load_s": 0.0,
                    "batch_size": 32,
                },
            )

            # Batched NLI path was actually exercised
            self.assertGreater(fake_nli.batch_calls, 0)
            self.assertEqual(fake_nli.single_calls, 0)

            # Provenance & provisional labeling
            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(summary["api_spend_usd"], 0.0)
            self.assertFalse(summary["is_gate_verdict"])
            self.assertIn("LLM-built", summary["basis"])
            self.assertIn("provisional", summary["basis"].lower())

            # Condition 1: unperturbed_baseline
            c1 = summary["conditions"]["unperturbed_baseline"]
            self.assertEqual(c1["n_sections"], 6)
            self.assertEqual(c1["n_sentences"], 30)
            self.assertGreater(c1["n_nli_pairs"], 0)
            self.assertIn("metadiscourse_low_density_rate", c1)
            self.assertIn("contextual_restatement_rate", c1)

            # Condition 2: metadiscourse_inserted
            c2 = summary["conditions"]["metadiscourse_inserted"]
            self.assertEqual(c2["n_inserted"], 6)
            self.assertEqual(c2["inserted_recall"], 1.0)
            self.assertEqual(c2["surrounding_false_positives"], 0)
            self.assertEqual(c2["surrounding_false_positive_rate"], 0.0)

            # Condition 3: restatement_vs_novel
            c3 = summary["conditions"]["restatement_vs_novel"]
            self.assertEqual(c3["n_restatement"], 6)
            self.assertEqual(c3["n_novel"], 6)
            self.assertEqual(c3["auroc"], 1.0)
            self.assertEqual(c3["default_threshold_metrics"]["recall"], 1.0)
            self.assertEqual(c3["default_threshold_metrics"]["precision"], 1.0)
            self.assertEqual(c3["default_threshold_metrics"]["f1"], 1.0)
            sweep = c3["threshold_sweep"]
            self.assertEqual(len(sweep), 10)
            self.assertAlmostEqual(sweep[0]["threshold"], 0.50)
            self.assertAlmostEqual(sweep[-1]["threshold"], 0.95)

            # Invariants block
            inv = summary["invariants"]
            self.assertTrue(inv["i6_default_flag_off"])
            self.assertTrue(inv["d197_non_directive_labels_clean"])
            self.assertTrue(inv["i8_zero_aggregate_terms"])
            self.assertTrue(inv["i9_offline_public_only"])

            # Atomic counts-only summary.json with 0o600 permissions & zero raw text
            summary_path = out_dir / "summary.json"
            self.assertTrue(summary_path.is_file())
            mode = stat.S_IMODE(summary_path.stat().st_mode)
            self.assertEqual(mode, 0o600)

            raw_json = summary_path.read_text(encoding="utf-8")
            self.assertEqual(
                hashlib.sha256(summary_path.read_bytes()).hexdigest(),
                summary["output_sha256"],
            )
            # Zero raw document sentence text in summary.json
            for sent in raw_texts:
                self.assertNotIn(sent, raw_json)

            # Zero I8 banned words in summary JSON
            parsed = json.loads(raw_json)
            self._assert_no_i8_banned_words(parsed)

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


if __name__ == "__main__":
    unittest.main()
