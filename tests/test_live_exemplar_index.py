"""Unit tests for EX-01 / EX-02 live 128-dim document-centered PCA exemplar index."""

from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import unittest

from analysis.exemplar_index import DEFAULT_PCA_DIMS
from analysis.live_exemplar_index import (
    FORBIDDEN_I8_KEY_TOKENS,
    build_and_benchmark_exemplar_index,
    main,
    normalize_section_type,
    validate_public_input_path,
    validate_safe_out_dir,
)


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def _make_synthetic_dataset(
    root: Path,
    *,
    n_docs: int = 12,
    sents_per_doc: int = 8,
    dim: int = 16,
    label_source: str = "llm_consensus",
    seed: int = 7,
) -> tuple[Path, Path]:
    """Create a synthetic public-only distill + public.jsonl fixture under root/output/."""
    rng = random.Random(seed)
    distill_dir = root / "output" / "distill-synth"
    public_path = root / "output" / "moves" / "synth" / "public.jsonl"

    labels_rows: list[dict[str, object]] = []
    docs_rows: list[dict[str, object]] = []
    vec_rows: list[dict[str, object]] = []
    public_rows: list[dict[str, object]] = []

    moves = ["provide_background_or_context", "report_finding_or_observation"]
    headings = ["1. Introduction", "4. Experimental Results"]

    # Create base move prototypes so cosine neighbours are meaningful
    move_bases = {
        m: [rng.gauss(0.0, 1.0) for _ in range(dim)]
        for m in moves
    }

    for d_idx in range(n_docs):
        doc_id = f"arxiv_cs__2612.{10000 + d_idx}"
        doc_shift = [rng.gauss(0.0, 0.5) for _ in range(dim)]
        for sec_idx, heading in enumerate(headings):
            sec_id = f"sec-{sec_idx + 1}"
            public_rows.append(
                {
                    "doc": doc_id,
                    "section": sec_id,
                    "area": "arxiv_cs",
                    "use": "main",
                    "heading": heading,
                    "source": "arxiv",
                    "paragraphs": [{"text": f"Synthetic placeholder {d_idx}-{sec_idx}."}],
                }
            )
            per_sec = sents_per_doc // len(headings)
            for s_idx in range(per_sec):
                node_id = f"{doc_id}__{sec_id}__p0000__s{s_idx:04d}"
                move = moves[(sec_idx + s_idx) % len(moves)]
                base = move_bases[move]
                raw = [
                    base[j] + doc_shift[j] + rng.gauss(0.0, 0.15)
                    for j in range(dim)
                ]
                norm = math.sqrt(sum(x * x for x in raw))
                vec = [x / norm for x in raw]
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

    _write_jsonl(distill_dir / "labels.jsonl", labels_rows)
    _write_jsonl(distill_dir / "documents.jsonl", docs_rows)
    _write_jsonl(distill_dir / "vectors.jsonl", vec_rows)
    _write_jsonl(public_path, public_rows)
    return distill_dir, public_path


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


class TestGuardsAndNormalization(unittest.TestCase):
    def test_no_torch_imported(self) -> None:
        self.assertNotIn("torch", sys.modules)

    def test_normalize_section_type(self) -> None:
        self.assertEqual(normalize_section_type("1. Introduction"), "introduction")
        self.assertEqual(normalize_section_type("Related Work"), "background")
        self.assertEqual(normalize_section_type("3.2 Problem Formulation"), "methods")
        self.assertEqual(normalize_section_type("Numerical Results"), "results")
        self.assertEqual(normalize_section_type("Discussion and Limitations"), "discussion")
        self.assertEqual(normalize_section_type("Conclusions"), "conclusion")
        self.assertEqual(normalize_section_type("PART II. (Part 2)"), "body")
        self.assertEqual(normalize_section_type(""), "body")
        self.assertEqual(normalize_section_type(None), "body")

    def test_validate_public_input_path_rejects_private_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for token in ("corpus", "private", "test_half", "mv33", "annotations", ".env"):
                bad = root / "output" / token / "labels.jsonl"
                bad.parent.mkdir(parents=True, exist_ok=True)
                bad.write_text("{}\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    validate_public_input_path(bad)

            outside = root / "not_out" / "labels.jsonl"
            outside.parent.mkdir(parents=True, exist_ok=True)
            outside.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_public_input_path(outside)

    def test_validate_safe_out_dir_rejects_tracked_repo_and_private_tokens(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        with self.assertRaises(ValueError):
            validate_safe_out_dir(repo_root / "analysis")
        with self.assertRaises(ValueError):
            validate_safe_out_dir(repo_root / "docs" / "discovery")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for token in ("corpus", "private", "test_half", "mv33", "annotations", ".env"):
                with self.assertRaises(ValueError):
                    validate_safe_out_dir(root / "output" / token)
            ok_dir = validate_safe_out_dir(root / "output" / "ex01-test")
            self.assertEqual(ok_dir, (root / "output" / "ex01-test").resolve())


class TestBuildAndBenchmark(unittest.TestCase):
    def test_end_to_end_pca_index_benchmark_and_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            distill_dir, public_path = _make_synthetic_dataset(
                root, n_docs=14, sents_per_doc=8, dim=16, seed=42
            )
            out_dir = root / "output" / "ex01-synth"

            summary = build_and_benchmark_exemplar_index(
                distill_dir=distill_dir,
                public_jsonl=public_path,
                out_dir=out_dir,
                n_components=8,
                n_queries=20,
                limit=5,
                max_per_document=2,
                held_out_fraction=0.25,
                seed=0,
            )

            # Atomic JSON summary exists and matches returned payload
            summary_path = out_dir / "ex01_summary.json"
            self.assertTrue(summary_path.is_file())
            loaded = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded, summary)

            # Provenance and invariants (I2, I6, I8, I9)
            self.assertEqual(summary["reference_provenance"], "llm_built")
            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(summary["level"], "sentence")
            self.assertFalse(summary["signal_flags_changed"])
            self.assertTrue(summary["unwired_by_design"])
            self.assertFalse(summary["scale_bound_100k_tested"])
            self.assertIn("LLM-built", summary["basis"])

            # I8 check: no forbidden quality/score/coherence/correct keys
            all_keys = _iter_all_keys(summary)
            for key in all_keys:
                low = key.lower()
                for bad in FORBIDDEN_I8_KEY_TOKENS:
                    self.assertNotIn(
                        bad,
                        low,
                        f"Forbidden I8 token {bad!r} found in summary key {key!r}",
                    )

            # Zero raw text leaked into summary
            raw_json = summary_path.read_text(encoding="utf-8")
            self.assertNotIn("Synthetic placeholder", raw_json)

            # PCA compression and dimensions
            pca_info = summary["pca"]
            self.assertEqual(pca_info["input_dim"], 16)
            self.assertEqual(pca_info["output_dim"], 8)
            self.assertTrue(pca_info["center_by_document"])
            self.assertAlmostEqual(pca_info["compression_ratio"], 2.0)
            self.assertGreaterEqual(pca_info["fit_seconds"], 0.0)
            self.assertEqual(pca_info["float32_bytes_per_vector_full"], 16 * 4)
            self.assertEqual(pca_info["float32_bytes_per_vector_pca"], 8 * 4)

            # Retrieval checks: 0 leaks, 0 diversity violations, valid overlap@5 & latency
            bench = summary["benchmark"]
            self.assertGreater(bench["queries_evaluated"], 0)
            self.assertEqual(bench["same_document_leaks"], 0)
            self.assertEqual(bench["diversity_violations"], 0)
            self.assertEqual(bench["limit"], 5)
            self.assertEqual(bench["max_per_document"], 2)

            overlap = bench["overlap_at_k"]
            self.assertGreaterEqual(overlap["mean"], 0.0)
            self.assertLessEqual(overlap["mean"], 1.0)
            self.assertGreater(overlap["non_empty_queries"], 0)

            for arm in ("pca", "full"):
                lat = bench["latency_ms"][arm]
                self.assertGreaterEqual(lat["min_ms"], 0.0)
                self.assertGreaterEqual(lat["median_ms"], lat["min_ms"])
                self.assertGreaterEqual(lat["p95_ms"], lat["median_ms"])
                self.assertGreaterEqual(lat["max_ms"], lat["p95_ms"])

    def test_refuses_expert_labels_to_enforce_llm_built_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            distill_dir, public_path = _make_synthetic_dataset(
                root, n_docs=6, sents_per_doc=4, dim=8, label_source="expert"
            )
            out_dir = root / "output" / "ex01-expert-reject"
            with self.assertRaises(ValueError):
                build_and_benchmark_exemplar_index(
                    distill_dir=distill_dir,
                    public_jsonl=public_path,
                    out_dir=out_dir,
                    n_components=4,
                    n_queries=5,
                )

    def test_cli_entrypoint_writes_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            distill_dir, public_path = _make_synthetic_dataset(
                root, n_docs=10, sents_per_doc=6, dim=12, seed=11
            )
            out_dir = root / "output" / "ex01-cli"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main(
                    [
                        "--distill-dir",
                        str(distill_dir),
                        "--public-jsonl",
                        str(public_path),
                        "--out-dir",
                        str(out_dir),
                        "--pca-dims",
                        "6",
                        "--n-queries",
                        "10",
                        "--limit",
                        "5",
                        "--max-per-document",
                        "2",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "ex01_summary.json").is_file())
            cli_out = json.loads(buf.getvalue())
            self.assertEqual(cli_out["same_document_leaks"], 0)
            self.assertEqual(cli_out["diversity_violations"], 0)
            self.assertEqual(DEFAULT_PCA_DIMS, 128)

    def test_refuses_forbidden_public_metadata(self) -> None:
        for field, bad_val in (
            ("use", "test_half"),
            ("source", "private"),
            ("doc", "my_corpus_doc_1"),
        ):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                distill_dir, public_path = _make_synthetic_dataset(
                    root, n_docs=6, sents_per_doc=4, dim=8
                )
                rows = [
                    json.loads(line)
                    for line in public_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                rows[0][field] = bad_val
                _write_jsonl(public_path, rows)
                with self.assertRaises(ValueError):
                    build_and_benchmark_exemplar_index(
                        distill_dir=distill_dir,
                        public_jsonl=public_path,
                        out_dir=root / "output" / "ex01-bad-meta",
                        n_components=4,
                        n_queries=5,
                    )


if __name__ == "__main__":
    unittest.main()
