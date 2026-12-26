"""Offline unit tests for service.live_gpu_embed_bench (EM-05 / CA-05 / SV-02)."""

from __future__ import annotations

from collections.abc import Sequence
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

from service.embedder import HashEmbedder
from service.live_gpu_embed_bench import (
    SentenceRecord,
    load_public_ood_sentences,
    run_determinism_suite,
    run_lmdb_scale_benchmark,
    sample_determinism_sentences,
    validate_public_input_path,
    validate_safe_out_dir,
    write_summary_json,
)
from service.normalize import l2_normalize
from service.vectors import Level, LevelVector


class _DriftingStubEmbedder:
    """Deterministic-per-call stub that injects controlled batch/call drift for EM-05 tests."""

    def __init__(self, *, dims: int = 16, call_drift: float = 0.0, batch1_drift: float = 0.0):
        self.model_id = "stub-drifting"
        self.model_version = "v1"
        self.dims = dims
        self._base = HashEmbedder(model_id="stub-drifting", dims=dims, model_version="v1")
        self._call_drift = call_drift
        self._batch1_drift = batch1_drift
        self._calls = 0

    def embed(self, texts: Sequence[str], level: Level) -> list[LevelVector]:
        self._calls += 1
        base_vecs = self._base.embed(texts, level)
        delta = 0.0
        if self._call_drift > 0.0 and self._calls > 1:
            delta += self._call_drift
        if self._batch1_drift > 0.0 and len(texts) == 1:
            delta += self._batch1_drift
        if delta == 0.0:
            return base_vecs
        out: list[LevelVector] = []
        for vec in base_vecs:
            shifted = list(vec.values)
            shifted[0] += delta
            out.append(LevelVector(level, l2_normalize(shifted)))
        return out


def _make_public_jsonl(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "doc": "arxiv_cs__synth001",
            "use": "main",
            "source": "arxiv",
            "area": "arxiv_cs",
            "section": "introduction",
            "paragraphs": [
                {
                    "frame": [
                        "First synthetic public sentence for testing.",
                        "Second synthetic public sentence for testing.",
                    ]
                },
                {
                    "text": "Third synthetic sentence. Fourth synthetic sentence."
                },
            ],
        },
        {
            "doc": "gutenberg_essays__synth002",
            "use": "main",
            "source": "gutenberg",
            "area": "gutenberg_essays",
            "section": "results",
            "paragraphs": [
                {
                    "frame": [
                        "Fifth synthetic public sentence for testing.",
                        "First synthetic public sentence for testing.",
                    ]
                }
            ],
        },
    ]
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return path


class LiveGpuEmbedBenchTests(unittest.TestCase):
    def test_lazy_imports_keep_module_stdlib_only(self):
        code = (
            "import sys, service.live_gpu_embed_bench; "
            "bad = [m for m in ('torch', 'transformers', 'numpy', 'lmdb') if m in sys.modules]; "
            "assert not bad, f'forbidden top-level imports: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_determinism_suite_exact_pass(self):
        embedder = HashEmbedder(model_id="hash-stub", dims=16, model_version="1")
        texts = [f"Synthetic deterministic sentence number {i}." for i in range(12)]
        report = run_determinism_suite(embedder, texts, level=Level.SENTENCE, batch_size=4)

        self.assertEqual(report["sample_size"], 12)
        self.assertEqual(report["level"], "sentence")
        self.assertTrue(report["exact_bit_identity_passed"])
        self.assertIsNone(report["exact_error"])
        self.assertTrue(report["all_exact_bit_identical"])
        self.assertEqual(report["worst_max_abs_element_drift"], 0.0)
        self.assertEqual(report["worst_max_cosine_drift"], 0.0)
        self.assertTrue(report["all_within_1e_5"])
        self.assertTrue(report["all_within_1e_4"])
        self.assertTrue(report["all_within_1e_3"])

        for key in ("run1_vs_run2", "forward_vs_reversed", "batch1_vs_batchN"):
            pair = report["comparisons"][key]
            self.assertTrue(pair["exact_bit_identical"])
            self.assertEqual(pair["exact_mismatched_sentences"], 0)
            self.assertEqual(pair["max_abs_element_drift"], 0.0)
            self.assertEqual(pair["max_cosine_drift"], 0.0)

    def test_determinism_suite_detects_controlled_drift(self):
        embedder = _DriftingStubEmbedder(dims=16, call_drift=0.0, batch1_drift=5e-4)
        texts = [f"Synthetic drift test sentence number {i}." for i in range(8)]
        report = run_determinism_suite(embedder, texts, level=Level.SENTENCE, batch_size=4)

        self.assertFalse(report["exact_bit_identity_passed"])
        self.assertIsInstance(report["exact_error"], str)
        self.assertIn("Determinism mismatch", report["exact_error"])
        self.assertTrue(report["comparisons"]["run1_vs_run2"]["exact_bit_identical"])
        self.assertTrue(report["comparisons"]["forward_vs_reversed"]["exact_bit_identical"])
        b1 = report["comparisons"]["batch1_vs_batchN"]
        self.assertFalse(b1["exact_bit_identical"])
        self.assertEqual(b1["exact_mismatched_sentences"], 8)
        self.assertGreater(b1["max_abs_element_drift"], 1e-5)
        self.assertLess(b1["max_abs_element_drift"], 1e-2)
        self.assertFalse(b1["within_1e_5"])
        self.assertFalse(report["all_within_1e_5"])

    def test_lmdb_scale_benchmark_roundtrip_and_cleanup(self):
        embedder = HashEmbedder(model_id="hash-stub", dims=16, model_version="1")
        records = [
            SentenceRecord(
                node_id=f"d0__s{i}",
                document_id="doc_0",
                text=f"Alpha sentence {i}.",
                word_count=3,
            )
            for i in range(10)
        ] + [
            SentenceRecord(
                node_id="d1__s0",
                document_id="doc_1",
                text="Alpha sentence 0.",
                word_count=3,
            ),
            SentenceRecord(
                node_id="d1__s1",
                document_id="doc_1",
                text="Beta unique sentence.",
                word_count=3,
            ),
        ]
        with tempfile.TemporaryDirectory() as td:
            tmp_root = Path(td) / "lmdb_work"
            result = run_lmdb_scale_benchmark(
                embedder,
                records,
                batch_size=4,
                temp_parent=tmp_root,
            )
            self.assertEqual(result["level"], "sentence")
            self.assertEqual(result["total_sentences"], 12)
            self.assertEqual(result["total_documents"], 2)
            self.assertEqual(result["total_words"], 36)
            self.assertEqual(result["unique_lmdb_keys"], 11)
            self.assertEqual(result["duplicate_content_hashes"], 1)
            self.assertEqual(result["warm_hits"], 12)
            self.assertEqual(result["warm_misses"], 0)
            self.assertEqual(result["warm_hit_rate"], 1.0)
            self.assertEqual(result["corrupt_errors"], 0)
            self.assertGreater(result["lmdb_disk_bytes"], 0)
            self.assertGreater(result["lmdb_logical_bytes"], 0)
            self.assertGreaterEqual(result["cold_embed_s"], 0.0)
            self.assertGreaterEqual(result["lmdb_write_s"], 0.0)
            self.assertGreaterEqual(result["warm_read_s"], 0.0)
            self.assertTrue(result["temp_lmdb_deleted"])
            if tmp_root.exists():
                self.assertEqual(list(tmp_root.iterdir()), [])

    def test_public_input_and_safe_out_guards(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            pub = _make_public_jsonl(tmp_path / "output" / "moves" / "public.jsonl")
            records, stats = load_public_ood_sentences(pub)
            self.assertEqual(len(records), 6)
            self.assertEqual(stats["total_documents"], 2)
            self.assertEqual(stats["total_sentences"], 6)
            self.assertGreater(stats["total_words"], 0)

            sampled = sample_determinism_sentences(records, sample_size=4)
            self.assertEqual(len(sampled), 4)
            self.assertEqual(sampled, sample_determinism_sentences(records, sample_size=4))

            for bad in (
                tmp_path / "output" / "corpus" / "private.jsonl",
                tmp_path / "output" / "test_half" / "data.jsonl",
                tmp_path / "not_in_out_dir" / "public.jsonl",
            ):
                with self.assertRaises(ValueError):
                    validate_public_input_path(bad)

            repo_root = Path(__file__).resolve().parents[1]
            with self.assertRaises(ValueError):
                validate_safe_out_dir(repo_root / "service" / "bad_out")
            with self.assertRaises(ValueError):
                validate_safe_out_dir(tmp_path / "output" / "private_dump")

    def test_write_summary_json_atomic_0600_and_counts_only(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "output" / "bench-out"
            summary_path = out_dir / "summary.json"
            payload = {
                "schema": "em05-live-gpu-embed-bench/1",
                "expert_count": 0,
                "cost_usd": 0.0,
                "gate_verdict": False,
                "offline": True,
            }
            sha = write_summary_json(summary_path, payload)
            self.assertTrue(summary_path.is_file())
            self.assertEqual(len(sha), 64)
            mode = stat.S_IMODE(os.stat(summary_path).st_mode)
            self.assertEqual(mode, 0o600)
            loaded = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded, payload)

    def test_lmdb_scale_benchmark_batch_mode_and_duplicate_drift_handling(self):
        records = [
            SentenceRecord(
                node_id=f"d0__s{i}",
                document_id="doc_0",
                text=f"Alpha sentence {i}.",
                word_count=3,
            )
            for i in range(6)
        ] + [
            # Duplicate of "Alpha sentence 0." in a later batch
            SentenceRecord(
                node_id="d1__s0",
                document_id="doc_1",
                text="Alpha sentence 0.",
                word_count=3,
            ),
            # Intra-batch duplicate of "Beta unique sentence."
            SentenceRecord(
                node_id="d1__s1",
                document_id="doc_1",
                text="Beta unique sentence.",
                word_count=3,
            ),
            SentenceRecord(
                node_id="d1__s2",
                document_id="doc_1",
                text="Beta unique sentence.",
                word_count=3,
            ),
        ]

        # Single mode with drifting embedder hits AppendOnlyError on cross-batch duplicate
        single_embedder = _DriftingStubEmbedder(dims=16, call_drift=1e-3, batch1_drift=0.0)
        with tempfile.TemporaryDirectory() as td:
            res_single = run_lmdb_scale_benchmark(
                single_embedder,
                records,
                batch_size=4,
                put_mode="single",
                temp_parent=Path(td) / "single_work",
            )
            self.assertEqual(res_single["put_mode"], "single")
            self.assertEqual(res_single["unique_lmdb_keys"], 7)
            self.assertEqual(res_single["duplicate_content_hashes"], 2)
            self.assertEqual(res_single["duplicate_append_only_drifts"], 1)
            self.assertEqual(res_single["warm_hits"], 9)
            self.assertEqual(res_single["warm_misses"], 0)
            self.assertEqual(res_single["corrupt_errors"], 0)
            self.assertTrue(res_single["temp_lmdb_deleted"])

        # Batch mode deduplicates in-batch and checks get_many before embedding -> 0 drifts
        batch_embedder = _DriftingStubEmbedder(dims=16, call_drift=1e-3, batch1_drift=0.0)
        with tempfile.TemporaryDirectory() as td:
            res_batch = run_lmdb_scale_benchmark(
                batch_embedder,
                records,
                batch_size=4,
                put_mode="batch",
                temp_parent=Path(td) / "batch_work",
            )
            self.assertEqual(res_batch["put_mode"], "batch")
            self.assertEqual(res_batch["unique_lmdb_keys"], 7)
            self.assertEqual(res_batch["duplicate_content_hashes"], 2)
            self.assertEqual(res_batch["duplicate_append_only_drifts"], 0)
            self.assertEqual(res_batch["cold_embed_sentences"], 7)
            self.assertEqual(res_batch["cold_cache_hits_skipped"], 2)
            self.assertEqual(res_batch["warm_hits"], 9)
            self.assertEqual(res_batch["warm_misses"], 0)
            self.assertEqual(res_batch["warm_hit_rate"], 1.0)
            self.assertEqual(res_batch["corrupt_errors"], 0)
            self.assertTrue(res_batch["temp_lmdb_deleted"])

        with self.assertRaises(ValueError):
            run_lmdb_scale_benchmark(
                HashEmbedder(model_id="hash-stub", dims=16, model_version="1"),
                records,
                batch_size=4,
                put_mode="invalid",
            )


if __name__ == "__main__":
    unittest.main()
