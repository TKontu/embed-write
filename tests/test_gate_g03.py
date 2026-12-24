"""Tests for G-03 formal gate runner (experiments/gates/g03.py) and preregistration."""

from __future__ import annotations

import copy
import hashlib
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

from experiments.preregistration import load as load_prereg
from experiments.runner import run_gate, serialize
from scripts.lint_result import lint as lint_result_md


def _synthetic_bm06() -> dict:
    return {
        "row": "BM-06",
        "freeze_sha256": "1" * 64,
        "read_sentences": 3375,
        "read_abstracts": 521,
        "pool": 11099,
        "draws": 2000,
        "seed": 91000105,
        "candidates": {
            "qwen3-embedding-0.6b": {
                "task1": {
                    "difference": -0.0172,
                    "interval": [-0.0362, 0.0026],
                    "left_out": 0,
                    "reading": "no better than BGE-M3",
                },
                "task2": {
                    "difference": -0.0304,
                    "interval": [-0.0408, -0.0204],
                    "left_out": 0,
                    "reading": "no better than BGE-M3",
                },
                "consequence": "no better on both: it leaves the list of G-03.1 unless a decision gives a new reason",
            },
            "modernbert-embed-base": {
                "task1": {
                    "difference": -0.0018,
                    "interval": [-0.0203, 0.0159],
                    "left_out": 0,
                    "reading": "no better than BGE-M3",
                },
                "task2": {
                    "difference": -0.0301,
                    "interval": [-0.0390, -0.0213],
                    "left_out": 0,
                    "reading": "no better than BGE-M3",
                },
                "consequence": "no better on both: it leaves the list of G-03.1 unless a decision gives a new reason",
            },
        },
        "arms": {
            "bge-m3": {
                "task1": {"macro_f1": 0.5794, "kappa": 0.4419},
                "task2": {"p_at_5": 0.4744},
            },
            "qwen3-embedding-0.6b": {
                "task1": {"macro_f1": 0.5622, "kappa": 0.4254},
                "task2": {"p_at_5": 0.4440},
            },
            "modernbert-embed-base": {
                "task1": {"macro_f1": 0.5776, "kappa": 0.4370},
                "task2": {"p_at_5": 0.4443},
            },
        },
    }


def _synthetic_bm07() -> dict:
    return {
        "row": "BM-07",
        "freeze_sha256": "2" * 64,
        "read_sentences": 3375,
        "read_abstracts": 521,
        "pool": 11099,
        "draws": 2000,
        "seed": 91000106,
        "readings": {
            "P minus S": {
                "task1": {
                    "difference": -0.0406,
                    "interval": [-0.0581, -0.0234],
                    "left_out": 0,
                    "reading": "no better than the sentence alone",
                },
                "task2": {
                    "difference": -0.0004,
                    "interval": [-0.0110, 0.0101],
                    "left_out": 0,
                    "reading": "no better than the sentence alone",
                },
            },
            "L minus S": {
                "task1": {
                    "difference": 0.0061,
                    "interval": [-0.0111, 0.0245],
                    "left_out": 0,
                    "reading": "no better than the sentence alone",
                },
                "task2": {
                    "difference": 0.0349,
                    "interval": [0.0231, 0.0478],
                    "left_out": 0,
                    "reading": "better than the sentence alone",
                },
            },
        },
        "arms": {
            "S": {"task1": {"macro_f1": 0.6329, "kappa": 0.5398}, "task2": {"p_at_5": 0.4744}},
            "P": {"task1": {"macro_f1": 0.5923, "kappa": 0.5189}, "task2": {"p_at_5": 0.4740}},
            "L": {"task1": {"macro_f1": 0.6390, "kappa": 0.5564}, "task2": {"p_at_5": 0.5093}},
            "M": {"task1": {"macro_f1": 0.6371, "kappa": 0.5522}, "task2": {"p_at_5": 0.4356}},
        },
    }


def _synthetic_bm08(*, d128_t1_lo: float = -0.0011, d128_t2_lo: float = -0.0048) -> dict:
    return {
        "row": "BM-08",
        "freeze_sha256": "3" * 64,
        "read_sentences": 3375,
        "read_abstracts": 521,
        "pool": 11099,
        "draws": 2000,
        "seed": 91000107,
        "smallest_that_keeps_the_role": "D128",
        "readings": {
            "W minus C": {
                "task1": {
                    "difference": -0.0163,
                    "interval": [-0.0276, -0.0057],
                    "left_out": 0,
                    "reading": "no better than the plain vector",
                },
                "task2": {
                    "difference": -0.0674,
                    "interval": [-0.0777, -0.0571],
                    "left_out": 0,
                    "reading": "no better than the plain vector",
                },
            },
            "T minus C": {
                "task1": {
                    "difference": -0.0129,
                    "interval": [-0.0229, -0.0028],
                    "left_out": 0,
                    "reading": "no better than the plain vector",
                },
                "task2": {
                    "difference": -0.0201,
                    "interval": [-0.0262, -0.0137],
                    "left_out": 0,
                    "reading": "no better than the plain vector",
                },
            },
            "D512 minus C": {
                "task1": {
                    "difference": -0.0015,
                    "interval": [-0.0098, 0.0066],
                    "left_out": 0,
                    "reading": "keeps the role",
                },
                "task2": {
                    "difference": -0.0014,
                    "interval": [-0.0031, 0.0003],
                    "left_out": 0,
                    "reading": "keeps the role",
                },
            },
            "D256 minus C": {
                "task1": {
                    "difference": 0.0154,
                    "interval": [0.0038, 0.0271],
                    "left_out": 0,
                    "reading": "keeps the role",
                },
                "task2": {
                    "difference": -0.0063,
                    "interval": [-0.0105, -0.0022],
                    "left_out": 0,
                    "reading": "keeps the role",
                },
            },
            "D128 minus C": {
                "task1": {
                    "difference": 0.0117,
                    "interval": [d128_t1_lo, 0.0256],
                    "left_out": 0,
                    "reading": "keeps the role",
                },
                "task2": {
                    "difference": 0.0014,
                    "interval": [d128_t2_lo, 0.0074],
                    "left_out": 0,
                    "reading": "keeps the role",
                },
            },
        },
        "arms": {
            "C": {"task1": {"macro_f1": 0.6329, "kappa": 0.5398}, "task2": {"p_at_5": 0.4744}},
            "W": {"task1": {"macro_f1": 0.6166, "kappa": 0.5215}, "task2": {"p_at_5": 0.4071}},
            "T": {"task1": {"macro_f1": 0.6200, "kappa": 0.5257}, "task2": {"p_at_5": 0.4543}},
            "D512": {"task1": {"macro_f1": 0.6314, "kappa": 0.5427}, "task2": {"p_at_5": 0.4731}},
            "D256": {"task1": {"macro_f1": 0.6483, "kappa": 0.5632}, "task2": {"p_at_5": 0.4681}},
            "D128": {"task1": {"macro_f1": 0.6446, "kappa": 0.5636}, "task2": {"p_at_5": 0.4758}},
        },
    }


def _synthetic_bm09() -> dict:
    return {
        "row": "BM-09",
        "freeze_sha256": "4" * 64,
        "read_sentences": 3375,
        "read_abstracts": 521,
        "pool": 11099,
        "draws": 2000,
        "seed": 91000108,
        "readings": {
            "L' minus S'": {
                "difference": -0.0224,
                "interval": [-0.0310, -0.0132],
                "left_out": 0,
                "reading": "no better at the same place",
                "consequence": "late chunking leaves the list of G-03.2 for BGE-M3 unless a decision gives a new reason",
            }
        },
        "arms": {
            "S": {"p_at_5": 0.4744},
            "L": {"p_at_5": 0.5093},
            "M": {"p_at_5": 0.4356},
            "S'": {"p_at_5": 0.5621},
            "L'": {"p_at_5": 0.5397},
            "M'": {"p_at_5": 0.5411},
        },
    }


def _synthetic_mv137(*, d128_t1_lo: float = -0.0161, d128_t2_lo: float = -0.0028) -> dict:
    return {
        "row": "MV-137",
        "freeze_sha256": "5" * 64,
        "read_sentences": 4165,
        "read_documents": 24,
        "draws": 2000,
        "seed": 137001,
        "smallest_that_keeps_the_role": "D128",
        "readings": {
            "D256 minus C": {
                "task1": {
                    "difference": -0.0109,
                    "interval": [-0.0266, 0.0070],
                    "reading": "keeps the role",
                },
                "task2": {
                    "difference": 0.00005,
                    "interval": [-0.0027, 0.0029],
                    "reading": "keeps the role",
                },
            },
            "D128 minus C": {
                "task1": {
                    "difference": 0.0101,
                    "interval": [d128_t1_lo, 0.0381],
                    "reading": "keeps the role",
                },
                "task2": {
                    "difference": 0.0024,
                    "interval": [d128_t2_lo, 0.0078],
                    "reading": "keeps the role",
                },
            },
        },
        "index_bytes": {
            "C": {"vector": 4096, "vectors": 24727552, "axes": 0},
            "D256": {"vector": 1024, "vectors": 6181888, "axes": 1052672},
            "D128": {"vector": 512, "vectors": 3090944, "axes": 528384},
        },
        "arms": {
            "C": {"task1": {"macro_f1": 0.4729}, "task2": {"p_at_5": 0.3903}},
            "D256": {"task1": {"macro_f1": 0.4620}, "task2": {"p_at_5": 0.3903}},
            "D128": {"task1": {"macro_f1": 0.4830}, "task2": {"p_at_5": 0.3927}},
        },
    }


def _synthetic_bench(
    *,
    cold_s_per_1k: float = 1.45,
    warm_median_s_per_1k: float = 0.055,
    warm_p95_s_per_1k: float = 0.062,
    i9_violations: object = 0,
    offline: bool = True,
    synthetic_only: bool = True,
) -> dict:
    return {
        "schema": "g03-bge-m3-bench/1",
        "model": "BAAI/bge-m3",
        "revision": "5617a9f61b028005a4858fdac845db406aefb181",
        "precision": "bf16",
        "device": "cuda",
        "card": "NVIDIA GeForce RTX 3090",
        "word_count": 1000,
        "sentence_count": 63,
        "embedding_dim": 1024,
        "model_load_seconds": round(max(0.0, cold_s_per_1k - warm_median_s_per_1k), 6),
        "cold_embed_seconds": cold_s_per_1k,
        "cold_s_per_1k_words": cold_s_per_1k,
        "first_forward_s_per_1k_words": warm_p95_s_per_1k,
        "warm_s_per_1k_words": {
            "median": warm_median_s_per_1k,
            "p95": warm_p95_s_per_1k,
            "mean": warm_median_s_per_1k,
            "min": warm_median_s_per_1k * 0.95,
            "max": warm_p95_s_per_1k * 1.05,
        },
        "peak_vram_mb": 1450.5,
        "peak_rss_mb": 1820.25,
        "warmup": 3,
        "repeats": 10,
        "batch_size": 32,
        "i9_violations": i9_violations,
        "offline": offline,
        "synthetic_only": synthetic_only,
        "gq_lease_id": "test-lease-123",
        "computed_at": "2026-12-24T00:00:00Z",
    }


def _synthetic_config(**bench_kwargs) -> dict:
    return {
        "bm06": _synthetic_bm06(),
        "bm07": _synthetic_bm07(),
        "bm08": _synthetic_bm08(),
        "bm09": _synthetic_bm09(),
        "mv137": _synthetic_mv137(),
        "bench": _synthetic_bench(**bench_kwargs),
    }


class TestG03Preregistration(unittest.TestCase):
    def test_preregistration_loads_and_matches_schema(self) -> None:
        rec = load_prereg("g03")
        self.assertEqual(rec["gate"], "g03")
        self.assertIn("D-191", rec["confirmed_by"])
        self.assertIn("D-191", rec["decision_refs"])
        policy = rec["policy"]
        self.assertEqual(policy["candidate_default"]["model"], "BAAI/bge-m3")
        self.assertEqual(policy["candidate_default"]["full_dim"], 1024)
        self.assertEqual(policy["candidate_default"]["pca_index_candidate_dim"], 128)
        self.assertEqual(policy["thresholds"]["pca_128_max_loss"], 0.03)
        self.assertEqual(policy["thresholds"]["cold_latency_max_s_per_1k_words"], 2.0)
        self.assertTrue(policy["g03_6_requirement"]["operator_verdict_owed"])
        self.assertTrue(policy["fail_closed"]["require_i9_violations_zero"])
        self.assertTrue(policy["fail_closed"]["refuse_cli_write_to_experiments_results"])
        self.assertTrue(policy["fail_closed"]["refuse_bench_tracked_paths"])


class TestG03GateRunner(unittest.TestCase):
    def test_import_has_zero_top_level_torch_or_transformers(self) -> None:
        from experiments.gates import g03

        self.assertEqual(g03.gate_id, "g03")
        for forbidden in ("torch", "transformers", "sentence_transformers"):
            self.assertNotIn(
                forbidden,
                sys.modules,
                f"experiments.gates.g03 must not import {forbidden} at top level",
            )

    def test_synthetic_document_is_deterministic_and_approx_1000_words(self) -> None:
        from experiments.gates import g03

        sents_a = g03.make_synthetic_1000_word_sentences()
        sents_b = g03.make_synthetic_1000_word_sentences()
        self.assertEqual(sents_a, sents_b)
        total_words = sum(len(s.split()) for s in sents_a)
        self.assertEqual(total_words, 1000)
        self.assertGreaterEqual(len(sents_a), 40)

    def test_run_gate_compatible_and_deterministic(self) -> None:
        from experiments.gates import g03

        cfg = _synthetic_config()
        out1 = run_gate(g03.run, seed=0, config=cfg)
        out2 = run_gate(g03.run, seed=0, config=cfg)
        self.assertEqual(out1["manifest"]["gate"], "g03")
        self.assertEqual(out1["manifest"]["preregistration"]["gate"], "g03")
        self.assertEqual(serialize(out1["result"]), serialize(out2["result"]))

        res = out1["result"]
        self.assertEqual(res["gate"], "g03")
        self.assertEqual(res["candidate_default"]["model"], "BAAI/bge-m3")
        self.assertTrue(res["checks"]["all_candidates_eliminated"])
        self.assertTrue(res["checks"]["all_arms_eliminated"])
        self.assertTrue(res["checks"]["pca_128_retains_role"])
        self.assertTrue(res["checks"]["cold_latency_clears_2s"])
        self.assertTrue(res["checks"]["warm_latency_clears_2s"])
        self.assertEqual(res["verdict_hint"], "ready_for_operator_verdict")

    def test_run_accepts_prereg_and_inputs_signature(self) -> None:
        from experiments.gates import g03

        prereg = load_prereg("g03")
        res = g03.run(prereg, _synthetic_config())
        self.assertEqual(res["gate"], "g03")
        self.assertTrue(res["checks"]["pca_128_retains_role"])

    def test_pca_128_failure_flagged_when_ci_drops_below_minus_003(self) -> None:
        from experiments.gates import g03

        cfg = _synthetic_config()
        cfg["mv137"] = _synthetic_mv137(d128_t1_lo=-0.035)
        res = g03.run(cfg)
        self.assertFalse(res["checks"]["pca_128_retains_role"])

    def test_cold_latency_above_2s_reported_honestly(self) -> None:
        from experiments.gates import g03

        cfg = _synthetic_config(cold_s_per_1k=3.25, warm_median_s_per_1k=0.05)
        res = g03.run(cfg)
        self.assertFalse(res["checks"]["cold_latency_clears_2s"])
        self.assertTrue(res["checks"]["warm_latency_clears_2s"])
        self.assertEqual(res["verdict_hint"], "ready_for_operator_verdict_cold_load_caveat")

    def test_fail_closed_i9_violations_and_offline_guards(self) -> None:
        from experiments.gates import g03

        for bad_i9 in (1, -1, True, False, "0", None):
            cfg = _synthetic_config(i9_violations=bad_i9)
            with self.assertRaises(ValueError):
                g03.run(cfg)

        cfg_no_offline = _synthetic_config(offline=False)
        with self.assertRaises(ValueError):
            g03.run(cfg_no_offline)

        cfg_not_synth = _synthetic_config(synthetic_only=False)
        with self.assertRaises(ValueError):
            g03.run(cfg_not_synth)

        cfg_bm06_i9 = _synthetic_config()
        cfg_bm06_i9["bm06"]["i9_violations"] = 1
        with self.assertRaises(ValueError):
            g03.run(cfg_bm06_i9)

    def test_sha256_digest_verification_fail_closed(self) -> None:
        from experiments.gates import g03

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = {}
            digests = {}
            for key, payload in _synthetic_config().items():
                p = root / f"{key}.json"
                raw = json.dumps(payload, indent=2).encode("utf-8")
                p.write_bytes(raw)
                cfg[key] = p
                digests[key] = hashlib.sha256(raw).hexdigest()

            cfg_ok = dict(cfg, expected_sha256=digests)
            res = g03.run(cfg_ok)
            self.assertEqual(res["artifact_digests"]["bm06"], digests["bm06"])
            self.assertEqual(res["artifact_digests"]["bench"], digests["bench"])

            bad_digests = copy.deepcopy(digests)
            bad_digests["bm06"] = "0" * 64
            with self.assertRaises(ValueError):
                g03.run(dict(cfg, expected_sha256=bad_digests))

    def test_render_markdown_passes_lint_result_and_states_provenance(self) -> None:
        from experiments.gates import g03

        res = g03.run(_synthetic_config())
        md = g03.render_markdown(res)
        problems = lint_result_md(md)
        self.assertEqual(problems, [], f"lint_result problems: {problems}")
        self.assertIn("LLM-built / crowd-labelled public abstracts, no expert judgment", md)
        self.assertIn("BAAI/bge-m3", md)

    def test_cli_run_refuses_experiments_results_and_writes_draft(self) -> None:
        from experiments.gates import g03

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = {}
            for key, payload in _synthetic_config().items():
                p = root / f"{key}.json"
                p.write_text(json.dumps(payload), encoding="utf-8")
                paths[key] = p

            repo_results = Path(__file__).resolve().parents[1] / "experiments" / "results"
            g03_result_path = repo_results / "G-03.md"
            g03_before = g03_result_path.read_bytes()
            rc_bad = g03.main([
                "run",
                "--prereg",
                "experiments/preregistration/g03.json",
                "--out-dir",
                str(repo_results),
                "--bench",
                str(paths["bench"]),
                "--bm06",
                str(paths["bm06"]),
                "--bm07",
                str(paths["bm07"]),
                "--bm08",
                str(paths["bm08"]),
                "--bm09",
                str(paths["bm09"]),
                "--mv137",
                str(paths["mv137"]),
            ])
            self.assertEqual(rc_bad, 2)
            self.assertFalse((repo_results / "g03_draft.md").exists())
            self.assertEqual(g03_result_path.read_bytes(), g03_before)

            out_dir = root / "draft-out"
            rc_ok = g03.main([
                "run",
                "--prereg",
                "experiments/preregistration/g03.json",
                "--out-dir",
                str(out_dir),
                "--bench",
                str(paths["bench"]),
                "--bm06",
                str(paths["bm06"]),
                "--bm07",
                str(paths["bm07"]),
                "--bm08",
                str(paths["bm08"]),
                "--bm09",
                str(paths["bm09"]),
                "--mv137",
                str(paths["mv137"]),
            ])
            self.assertEqual(rc_ok, 0)
            draft_json = out_dir / "g03_draft.json"
            draft_md = out_dir / "g03_draft.md"
            self.assertTrue(draft_json.is_file())
            self.assertTrue(draft_md.is_file())
            self.assertEqual(lint_result_md(draft_md.read_text(encoding="utf-8")), [])

    def test_bench_refuses_tracked_repo_paths(self) -> None:
        from experiments.gates import g03

        tracked_out = Path(__file__).resolve().parents[1] / "experiments" / "bge_m3_bench.json"
        with self.assertRaises(ValueError):
            g03.benchmark_bge_m3_gpu(tracked_out)

        rc = g03.main(["bench", "--out", str(tracked_out)])
        self.assertEqual(rc, 2)
        self.assertFalse(tracked_out.exists())


if __name__ == "__main__":
    unittest.main()
