"""TDD unit tests for EX-03 / MT-03 live exemplar retrieval benchmark."""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
from pathlib import Path
import random
import stat
import subprocess
import sys
import tempfile
import unittest

from analysis.live_retrieval_bench import (
    BENCH_BASIS,
    DEFAULT_MAX_PER_DOCUMENT_GRID,
    main,
    run_bench,
    validate_public_input_path,
    validate_safe_out_dir,
)
from analysis.signals import BANNED_WORDS
from analysis.signal_gates import default_flags


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def _make_synthetic_dataset(
    root: Path,
    *,
    n_docs: int = 15,
    sents_per_doc: int = 8,
    dim: int = 16,
    label_source: str = "llm_consensus",
    seed: int = 11,
) -> tuple[Path, Path, dict[str, list[float]]]:
    """Build a synthetic public-only distill + public.jsonl fixture under root/output/."""
    rng = random.Random(seed)
    distill_dir = root / "output" / "distill-synth"
    public_path = root / "output" / "moves" / "synth" / "public.jsonl"

    labels_rows: list[dict[str, object]] = []
    docs_rows: list[dict[str, object]] = []
    vec_rows: list[dict[str, object]] = []
    public_rows: list[dict[str, object]] = []
    text_to_vec: dict[str, list[float]] = {}

    moves = ["provide_background_or_context", "report_finding_or_observation"]
    headings = ["1. Introduction", "4. Experimental Results"]

    move_bases = {
        m: [rng.gauss(0.0, 1.0) for _ in range(dim)]
        for m in moves
    }

    for d_idx in range(n_docs):
        doc_id = f"arxiv_cs__2612.{20000 + d_idx}"
        doc_shift = [rng.gauss(0.0, 0.35) for _ in range(dim)]
        for sec_idx, heading in enumerate(headings):
            sec_id = f"sec-{sec_idx + 1}"
            per_sec = sents_per_doc // len(headings)
            para_frame: list[str] = []
            for s_idx in range(per_sec):
                node_id = f"{doc_id}__{sec_id}__p0000__s{s_idx:04d}"
                move = moves[(sec_idx + s_idx) % len(moves)]
                base = move_bases[move]
                # Make first document's sentences tightly clustered so uncapped
                # retrieval concentrates on it, exercising EX-03 diversity caps.
                noise_scale = 0.02 if d_idx == 0 else 0.12
                raw = [
                    base[j] + (0.0 if d_idx == 0 else doc_shift[j]) + rng.gauss(0.0, noise_scale)
                    for j in range(dim)
                ]
                norm = math.sqrt(sum(x * x for x in raw))
                vec = [x / norm for x in raw]
                sent_text = f"SYNTHETIC_SENTENCE_TOKEN_{d_idx}_{sec_idx}_{s_idx}."
                para_frame.append(sent_text)
                text_to_vec[sent_text] = vec

                labels_rows.append(
                    {
                        "node_id": node_id,
                        "label": move,
                        "source": label_source,
                        "model_version": "synth-bundle:0000",
                        "timestamp": 1700000000.0,
                    }
                )
                docs_rows.append({"node_id": node_id, "document_id": doc_id})
                vec_rows.append({"node_id": node_id, "vector": vec})

            public_rows.append(
                {
                    "doc": doc_id,
                    "section": sec_id,
                    "area": "arxiv_cs",
                    "use": "main",
                    "heading": heading,
                    "source": "arxiv",
                    "paragraphs": [{"frame": para_frame}],
                }
            )

    _write_jsonl(distill_dir / "labels.jsonl", labels_rows)
    _write_jsonl(distill_dir / "documents.jsonl", docs_rows)
    _write_jsonl(distill_dir / "vectors.jsonl", vec_rows)
    _write_jsonl(public_path, public_rows)
    return distill_dir, public_path, text_to_vec


def _iter_all_keys(obj: object) -> list[str]:
    keys: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.append(str(k))
            keys.extend(_iter_all_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.extend(_iter_all_keys(item))
    return keys


class TestGuardsAndImports(unittest.TestCase):
    def test_zero_heavy_top_level_imports(self) -> None:
        """Importing analysis.live_retrieval_bench must not import torch/transformers/numpy."""
        code = (
            "import sys\n"
            "import analysis.live_retrieval_bench\n"
            "bad = [m for m in ('torch', 'transformers', 'numpy') if m in sys.modules]\n"
            "assert not bad, f'unexpected top-level imports: {bad}'\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_public_input_path_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root / "labels.jsonl"
            outside.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_public_input_path(outside)

            for bad_name in ("corpus", "private", "test_half", "annotations", "edit_log"):
                bad_file = root / "output" / bad_name / "labels.jsonl"
                bad_file.parent.mkdir(parents=True, exist_ok=True)
                bad_file.write_text("{}\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    validate_public_input_path(bad_file)

            ok_file = root / "output" / "distill-ok" / "labels.jsonl"
            ok_file.parent.mkdir(parents=True, exist_ok=True)
            ok_file.write_text("{}\n", encoding="utf-8")
            self.assertEqual(validate_public_input_path(ok_file), ok_file.resolve())

    def test_safe_out_dir_refuses_tracked_repo_and_private_paths(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        with self.assertRaises(ValueError):
            validate_safe_out_dir(repo_root / "docs" / "bench-out")
        with self.assertRaises(ValueError):
            validate_safe_out_dir(repo_root / "analysis" / "bench-out")
        with self.assertRaises(ValueError):
            validate_safe_out_dir(repo_root / "output" / "private-bench")
        ok = validate_safe_out_dir(repo_root / "output" / "ex03-test-out")
        self.assertEqual(ok, (repo_root / "output" / "ex03-test-out").resolve())

    def test_refuses_expert_label_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            distill_dir, public_path, text_to_vec = _make_synthetic_dataset(
                root, label_source="expert"
            )
            out_dir = root / "output" / "bench-out"

            def fake_embedder(texts: list[str]) -> tuple[list[list[float]], dict[str, object]]:
                vecs = [text_to_vec[t] for t in texts]
                return vecs, {
                    "model_id": "fake-bge-m3",
                    "dim": len(vecs[0]),
                    "precision": "bf16",
                    "device": "fake-cuda",
                    "card": "Fake RTX 3090",
                    "load_s": 0.01,
                    "infer_s": 0.02,
                    "peak_vram_mb": 128.0,
                    "warmup_queries": 0,
                    "per_query_latency_ms": [0.2 for _ in texts],
                }

            with self.assertRaises(ValueError):
                run_bench(
                    distill_dir=distill_dir,
                    public_jsonl=public_path,
                    out_dir=out_dir,
                    n_queries=8,
                    pca_dims=4,
                    embedder=fake_embedder,
                )


class TestRunBenchOffline(unittest.TestCase):
    def test_run_bench_six_configs_diversity_mt03_and_invariants(self) -> None:
        flags_before = dict(default_flags())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            distill_dir, public_path, text_to_vec = _make_synthetic_dataset(
                root, n_docs=20, sents_per_doc=12, dim=16, seed=11
            )
            out_dir = root / "output" / "bench-out"

            def fake_embedder(texts: list[str]) -> tuple[list[list[float]], dict[str, object]]:
                vecs = [text_to_vec[t] for t in texts]
                return vecs, {
                    "model_id": "BAAI/bge-m3",
                    "dim": 16,
                    "precision": "bf16",
                    "device": "cuda",
                    "card": "Fake RTX 3090",
                    "load_s": 0.05,
                    "infer_s": 0.04,
                    "peak_vram_mb": 512.25,
                    "warmup_queries": 2,
                    "per_query_latency_ms": [0.5 + 0.01 * i for i in range(len(texts))],
                }

            summary = run_bench(
                distill_dir=distill_dir,
                public_jsonl=public_path,
                out_dir=out_dir,
                n_queries=10,
                pca_dims=4,
                bucket_limit=5,
                global_k_values=(5, 10),
                max_per_document_grid=DEFAULT_MAX_PER_DOCUMENT_GRID,
                held_out_fraction=0.2,
                seed=0,
                embedder=fake_embedder,
            )

            # I6: default flags untouched
            self.assertEqual(dict(default_flags()), flags_before)

            # Attribution & invariants (I2, I6, I8, I9, D-170)
            self.assertEqual(summary["reference_provenance"], "llm_built")
            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(summary["level"], "sentence")
            self.assertEqual(summary["monetary_cost_usd"], 0.0)
            self.assertFalse(summary["signal_flags_changed"])
            self.assertTrue(summary["zero_doc_leakage"])
            self.assertEqual(summary["basis"], BENCH_BASIS)

            # Split check: train and held_out docs disjoint
            ds = summary["dataset"]
            self.assertGreater(ds["train_documents"], 0)
            self.assertGreater(ds["held_out_documents"], 0)
            self.assertEqual(ds["train_documents"] + ds["held_out_documents"], 20)
            self.assertEqual(ds["queries_evaluated"], 10)

            # Explicit EX-02 train self-exclusion check
            self.assertEqual(summary["ex02_train_self_exclusion"]["same_document_leaks"], 0)
            self.assertGreater(summary["ex02_train_self_exclusion"]["queries_checked"], 0)

            # All 6 (dim, max_per_document) configurations present
            configs = summary["configurations"]
            self.assertEqual(len(configs), 6)
            expected_keys = {
                "full_16_uncapped",
                "full_16_cap2",
                "full_16_cap1",
                "pca_4_uncapped",
                "pca_4_cap2",
                "pca_4_cap1",
            }
            self.assertEqual(set(configs.keys()), expected_keys)

            for cfg_name, cfg in configs.items():
                bucketed = cfg["bucketed"]
                glob = cfg["global_mt03"]
                self.assertEqual(bucketed["same_document_leaks"], 0, cfg_name)
                self.assertEqual(bucketed["diversity_violations"], 0, cfg_name)
                self.assertEqual(glob["same_document_leaks"], 0, cfg_name)
                self.assertEqual(glob["diversity_violations"], 0, cfg_name)

                # MT-03 metrics bounds
                self.assertGreaterEqual(glob["same_move_rate_at_5"], 0.0)
                self.assertLessEqual(glob["same_move_rate_at_5"], 1.0)
                self.assertGreaterEqual(glob["recall_at_5"], 0.0)
                self.assertLessEqual(glob["recall_at_5"], 1.0)
                self.assertGreaterEqual(glob["recall_at_10"], glob["recall_at_5"])

                # Diversity cap enforcement
                cap = cfg["max_per_document"]
                if cap == 1:
                    self.assertLessEqual(bucketed["max_hits_per_doc_max"], 1)
                    self.assertEqual(bucketed["queries_with_duplicate_doc"], 0)
                    self.assertAlmostEqual(bucketed["unique_doc_ratio"], 1.0, places=4)
                    self.assertLessEqual(glob["max_hits_per_doc_max_at_5"], 1)
                elif cap == 2:
                    self.assertLessEqual(bucketed["max_hits_per_doc_max"], 2)
                    self.assertLessEqual(glob["max_hits_per_doc_max_at_5"], 2)

            # Diversity ratio should be monotonically non-decreasing as cap tightens
            for prefix in ("full_16", "pca_4"):
                u_uncapped = configs[f"{prefix}_uncapped"]["bucketed"]["unique_doc_ratio"]
                u_cap2 = configs[f"{prefix}_cap2"]["bucketed"]["unique_doc_ratio"]
                u_cap1 = configs[f"{prefix}_cap1"]["bucketed"]["unique_doc_ratio"]
                self.assertLessEqual(u_uncapped, u_cap2 + 1e-9)
                self.assertLessEqual(u_cap2, u_cap1 + 1e-9)

            # Summary file exists, mode 0o600, counts-only (zero raw text), zero I8 keys
            summary_path = out_dir / "summary.json"
            self.assertTrue(summary_path.is_file())
            mode = stat.S_IMODE(os.stat(summary_path).st_mode)
            self.assertEqual(mode, 0o600)

            raw_text = summary_path.read_text(encoding="utf-8")
            self.assertNotIn("SYNTHETIC_SENTENCE_TOKEN_", raw_text)
            loaded = json.loads(raw_text)
            for key in _iter_all_keys(loaded):
                low = key.lower()
                for banned in BANNED_WORDS:
                    self.assertNotIn(banned, low, f"I8 banned token {banned!r} in key {key!r}")

    def test_cli_run_subcommand_parses_out_flag(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as ctx:
                main(["run", "--help"])
        self.assertEqual(ctx.exception.code, 0)
        self.assertIn("--out", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
