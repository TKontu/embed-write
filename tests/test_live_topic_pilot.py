"""TDD unit tests for analysis.live_topic_pilot (R313/A779, TP-01/G-11)."""

from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import stat
import tempfile
import unittest

import analysis.live_topic_pilot as ltp
from analysis.topic_overlay import CrossLevelError, METHOD_REF, TopicUnit


def _make_public_jsonl(path: Path) -> None:
    rows = [
        {
            "doc": "arxiv_cs__2612.00001",
            "section": "sec-1",
            "area": "arxiv_cs",
            "use": "main",
            "heading": "1 Introduction",
            "source": "arxiv",
            "paragraphs": [
                {
                    "frame": [
                        "Neural networks optimize representation geometry across layers.",
                        "Gradient descent updates parameters using mini-batch loss.",
                    ]
                },
                {
                    "frame": [
                        "Sparse attention reduces quadratic memory cost in transformers.",
                        "Quantization compresses model weights to lower bit widths.",
                    ]
                },
            ],
        },
        {
            "doc": "arxiv_cs__2612.00001",
            "section": "sec-2",
            "area": "arxiv_cs",
            "use": "main",
            "heading": "2 Experiments",
            "source": "arxiv",
            "paragraphs": [
                {
                    "frame": [
                        "Benchmark latency was measured on local hardware without network.",
                        "Throughput scaled linearly with batch size up to thirty two.",
                    ]
                }
            ],
        },
        {
            "doc": "gutenberg_essays__00002",
            "section": "sec-1",
            "area": "gutenberg_essays_humanities",
            "use": "main",
            "heading": "Chapter I",
            "source": "gutenberg",
            "paragraphs": [
                {
                    "frame": [
                        "Classical rhetoric examines persuasion through civic deliberation.",
                        "Historical archives preserve treaties and parliamentary speeches.",
                        "Constitutional traditions balance legislative and judicial authority.",
                        "Civic discourse depends on shared vocabulary and public memory.",
                    ]
                },
                {
                    "frame": [
                        "Botanical gardens catalog alpine flora from mountain valleys.",
                        "Seasonal rainfall shapes soil moisture and root development.",
                    ]
                },
            ],
        },
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def _synthetic_vector(seed_idx: int, dim: int = 16) -> list[float]:
    raw = [math.sin((seed_idx + 1) * (d + 1) * 0.37) + 0.1 * ((seed_idx + d) % 3) for d in range(dim)]
    norm = math.sqrt(sum(v * v for v in raw))
    return [v / norm for v in raw]


class TestLiveTopicPilotInvariants(unittest.TestCase):
    def test_i9_zero_top_level_ml_imports(self) -> None:
        source_path = Path(ltp.__file__).resolve()
        tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
        forbidden = {"torch", "transformers", "numpy", "scipy", "sklearn", "safetensors"}
        top_level_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_level_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_level_imports.add(node.module.split(".")[0])
        self.assertEqual(top_level_imports & forbidden, set())

    def test_i9_safe_path_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good_in = root / "output" / "pilot" / "public.jsonl"
            good_in.parent.mkdir(parents=True, exist_ok=True)
            good_in.write_text("{}\n", encoding="utf-8")
            self.assertEqual(ltp.validate_public_input_path(good_in), good_in.resolve())

            for bad_name in ("private_data", "test_half_split", "corpus_raw", "annotations"):
                bad_in = root / "output" / bad_name / "public.jsonl"
                bad_in.parent.mkdir(parents=True, exist_ok=True)
                bad_in.write_text("{}\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    ltp.validate_public_input_path(bad_in)

            outside_output = root / "not_out" / "public.jsonl"
            outside_output.parent.mkdir(parents=True, exist_ok=True)
            outside_output.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                ltp.validate_public_input_path(outside_output)

            repo_tracked = Path(ltp.__file__).resolve().parents[1] / "docs" / "bad_out"
            with self.assertRaises(ValueError):
                ltp.validate_safe_out_dir(repo_tracked)

            for bad_out_name in ("private", "test_half", "corpus"):
                with self.assertRaises(ValueError):
                    ltp.validate_safe_out_dir(root / "output" / bad_out_name)

    def test_i8_forbidden_key_guard_rejects_aggregate_and_coherence_keys(self) -> None:
        for bad_key in ("quality_metric", "coherence_index", "overall_score", "correctness"):
            with self.assertRaises(ValueError):
                ltp.assert_no_i8_keys({"nested": {bad_key: 0.5}})
        ltp.assert_no_i8_keys({"ari": {"median": 0.7}, "latency_ms": {"p95": 12.3}})


class TestBlockGroupingAndARI(unittest.TestCase):
    def test_group_sentences_by_paragraph_and_fixed_window_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pub = Path(tmp) / "output" / "public.jsonl"
            _make_public_jsonl(pub)
            sents, stats = ltp.load_public_sentences(pub)
            self.assertEqual(stats["documents"], 2)
            self.assertEqual(stats["sentences"], 12)

            blocks = ltp.group_sentences_into_blocks(sents, window_size=4)
            self.assertEqual(len(blocks), 5)
            self.assertTrue(all(b.level == "block" for b in blocks))
            self.assertEqual(sum(b.sentence_count for b in blocks), len(sents))

            # Fallback when paragraph_index is None: fixed window of 4 per (doc, section)
            no_para_sents = [
                ltp.PublicSentence(
                    node_id=s.node_id,
                    document_id=s.document_id,
                    section_id=s.section_id,
                    paragraph_index=None,
                    sentence_index=idx,
                    text=s.text,
                    use=s.use,
                    source=s.source,
                )
                for idx, s in enumerate(sents)
            ]
            win_blocks = ltp.group_sentences_into_blocks(no_para_sents, window_size=4)
            # doc1 sec-1: 4 sents -> 1 block; doc1 sec-2: 2 sents -> 1 block;
            # doc2 sec-1: 6 sents -> 2 blocks (4 + 2) => 4 blocks total
            self.assertEqual(len(win_blocks), 4)
            self.assertEqual([b.sentence_count for b in win_blocks], [4, 2, 4, 2])
            self.assertTrue(all(b.level == "block" for b in win_blocks))

    def test_adjusted_rand_index_exact_values(self) -> None:
        # Identical up to label permutation -> 1.0
        self.assertAlmostEqual(
            ltp.adjusted_rand_index([0, 0, 1, 1, 2, 2], [2, 2, 0, 0, 1, 1]),
            1.0,
            places=12,
        )
        # Single cluster in both -> 1.0
        self.assertAlmostEqual(
            ltp.adjusted_rand_index([0, 0, 0, 0], [5, 5, 5, 5]),
            1.0,
            places=12,
        )
        # Known hand-computed case: A=[0,0,1,1], B=[0,1,0,1] -> ARI = -0.5
        self.assertAlmostEqual(
            ltp.adjusted_rand_index([0, 0, 1, 1], [0, 1, 0, 1]),
            -0.5,
            places=12,
        )
        with self.assertRaises(ValueError):
            ltp.adjusted_rand_index([0, 1], [0])
        with self.assertRaises(ValueError):
            ltp.adjusted_rand_index([], [])


class TestEndToEndPilotRun(unittest.TestCase):
    def test_run_pilot_enforces_i2_i4_i6_i8_pca_and_zero_raw_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "output" / "pilot"
            pub_path = root / "public.jsonl"
            sent_vec_path = root / "sentence_vectors.jsonl"
            blk_vec_path = root / "block_vectors.jsonl"
            out_dir = root / "run_out"

            _make_public_jsonl(pub_path)
            sents, _ = ltp.load_public_sentences(pub_path)
            blocks = ltp.group_sentences_into_blocks(sents, window_size=4)

            sent_vec_path.parent.mkdir(parents=True, exist_ok=True)
            with sent_vec_path.open("w", encoding="utf-8") as fh:
                for idx, s in enumerate(sents):
                    fh.write(
                        json.dumps({"node_id": s.node_id, "vector": _synthetic_vector(idx, dim=16)})
                        + "\n"
                    )
            with blk_vec_path.open("w", encoding="utf-8") as fh:
                for idx, b in enumerate(blocks):
                    fh.write(
                        json.dumps(
                            {
                                "node_id": b.node_id,
                                "document_id": b.document_id,
                                "section_id": b.section_id,
                                "level": "block",
                                "sentence_count": b.sentence_count,
                                "vector": _synthetic_vector(idx + 100, dim=16),
                            }
                        )
                        + "\n"
                    )

            summary = ltp.run_topic_pilot(
                public_jsonl=pub_path,
                sentence_vectors_jsonl=sent_vec_path,
                block_vectors_jsonl=blk_vec_path,
                out_dir=out_dir,
                k_values=(2, 3),
                pca_dims=4,
                seed=0,
            )

            summary_path = out_dir / "summary.json"
            self.assertTrue(summary_path.is_file())
            mode = stat.S_IMODE(os.stat(summary_path).st_mode)
            self.assertEqual(mode, 0o600)

            # Basis & provenance
            self.assertEqual(summary["basis"]["expert_count"], 0)
            self.assertEqual(summary["basis"]["cost_usd"], 0.0)
            self.assertFalse(summary["basis"]["is_gate_verdict"])

            # I2 cross-level check
            self.assertTrue(summary["invariants"]["i2_cross_level_error_raised"])

            # I6 default-OFF + I4 counterfactual checks
            i6 = summary["invariants"]["i6_default_off"]
            self.assertFalse(i6["g11_gate_passed"])
            self.assertEqual(i6["default_emitted_signal_count"], 0)
            i4 = summary["invariants"]["i4_counterfactual_emission"]
            self.assertGreater(i4["emitted_signal_count"], 0)
            self.assertTrue(i4["all_layer_provisional"])
            self.assertTrue(i4["all_method_ref_matches"])
            self.assertTrue(i4["all_confidence_finite_unit_interval"])
            self.assertEqual(i4["method_ref"], METHOD_REF)

            # I8 no aggregate / coherence keys
            ltp.assert_no_i8_keys(summary)
            self.assertTrue(summary["invariants"]["i8_clean"])

            # PCA vs full comparison present for each k
            self.assertIn("2", summary["pca_vs_full_sentence"])
            self.assertIn("3", summary["pca_vs_full_sentence"])
            for k_str in ("2", "3"):
                entry = summary["pca_vs_full_sentence"][k_str]
                self.assertEqual(entry["documents_compared"], 2)
                self.assertTrue(-1.0 <= entry["ari"]["median"] <= 1.0)
                self.assertGreater(entry["speedup_median_x"], 0.0)

            # Zero raw document text leaked in summary.json
            raw_summary_text = summary_path.read_text(encoding="utf-8")
            for sentinel in (
                "Neural networks optimize",
                "Classical rhetoric examines",
                "Botanical gardens catalog",
                "Gradient descent updates",
            ):
                self.assertNotIn(sentinel, raw_summary_text)

    def test_verify_i2_cross_level_helper(self) -> None:
        s_unit = TopicUnit(node_id="s1", level="sentence", text="alpha beta", vector=(1.0, 0.0))
        b_unit = TopicUnit(node_id="b1", level="block", text="gamma delta", vector=(0.0, 1.0))
        self.assertTrue(ltp.verify_i2_cross_level_error(s_unit, b_unit))


if __name__ == "__main__":
    unittest.main()
