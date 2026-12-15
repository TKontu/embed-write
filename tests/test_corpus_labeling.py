"""Tests for analysis.corpus_labeling (LB-02 corpus labeling & LB-03 consistency pass).

All fixtures are synthetic in-memory or temporary-directory data; zero network
calls (invariant I9) and zero private corpus material.
"""

from __future__ import annotations

import ast
import io
import json
import math
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from analysis import corpus_labeling
from analysis.signal_gates import DEFAULT_RESULTS_DIR
from experiments.prelabel import PROMPT_VERSION, valid_labels
from service.genre import load_genre, version_key

GENRE_PATH = Path(__file__).resolve().parent / "fixtures" / "genre_synthetic.json"
GENRE = load_genre(GENRE_PATH)
MOVE_IDS = [m["id"] for m in GENRE["moves"]]
ALLOWED_LABELS = tuple(valid_labels(GENRE))
FORBIDDEN_SCORE_KEYS = {
    "aggregate_score",
    "overall_score",
    "combined_score",
    "composite_score",
    "total_score",
    "score_sum",
    "score_total",
    "score_mean",
    "score_avg",
    "weighted_sum",
    "weighted_score",
}


def make_items(n: int = 5) -> list[dict]:
    return [
        {
            "sentence_id": f"s{i}",
            "doc_id": f"d{i % 2}",
            "section_type": "intro" if i % 2 == 0 else "methods",
            "text": f"PRIVATE_SENTINEL_TEXT_{i}: Synthetic sentence number {i}.",
            "context": {
                "heading": f"Section {i}",
                "previous": f"Prev {i}",
                "next": f"Next {i}",
            },
        }
        for i in range(n)
    ]


def write_passed_g01(results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "G-01.md").write_text(
        "# Gate G-01\n\n## Verdict\n\npassed — synthetic test fixture\n",
        encoding="utf-8",
    )


def write_unpassed_g01(results_dir: Path, verdict: str = "failed — not ready") -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "G-01.md").write_text(
        f"# Gate G-01\n\n## Verdict\n\n{verdict}\n",
        encoding="utf-8",
    )


def _walk_keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _walk_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            yield from _walk_keys(item)


class ParseLabelAndConfidenceTests(unittest.TestCase):
    def test_accepts_mapping_and_json_string(self):
        label, conf = corpus_labeling.parse_label_and_confidence(
            {"label": MOVE_IDS[0], "confidence": 0.85},
            ALLOWED_LABELS,
        )
        self.assertEqual(label, MOVE_IDS[0])
        self.assertAlmostEqual(conf, 0.85)

        label2, conf2 = corpus_labeling.parse_label_and_confidence(
            json.dumps({"label": "other", "confidence": 1}),
            ALLOWED_LABELS,
        )
        self.assertEqual(label2, "other")
        self.assertIsInstance(conf2, float)
        self.assertEqual(conf2, 1.0)

        label3, conf3 = corpus_labeling.parse_label_and_confidence(
            {"label": MOVE_IDS[-1], "confidence": 0.0},
            ALLOWED_LABELS,
        )
        self.assertEqual(label3, MOVE_IDS[-1])
        self.assertEqual(conf3, 0.0)

    def test_rejects_out_of_inventory_and_bad_confidence(self):
        bad_cases = [
            {"label": "not_in_inventory", "confidence": 0.5},
            {"label": MOVE_IDS[0]},
            {"confidence": 0.5},
            {"label": MOVE_IDS[0], "confidence": True},
            {"label": MOVE_IDS[0], "confidence": False},
            {"label": MOVE_IDS[0], "confidence": "0.5"},
            {"label": MOVE_IDS[0], "confidence": None},
            {"label": MOVE_IDS[0], "confidence": float("nan")},
            {"label": MOVE_IDS[0], "confidence": float("inf")},
            {"label": MOVE_IDS[0], "confidence": float("-inf")},
            {"label": MOVE_IDS[0], "confidence": -0.01},
            {"label": MOVE_IDS[0], "confidence": 1.01},
            '{"label": "other", "confidence": NaN}',
            "not json",
            '["list", "not", "object"]',
            12345,
        ]
        for raw in bad_cases:
            with self.subTest(raw=raw):
                with self.assertRaises(corpus_labeling.CorpusLabelingError):
                    corpus_labeling.parse_label_and_confidence(raw, ALLOWED_LABELS)


class LabelCorpusTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.results_dir = self.root / "results"
        write_passed_g01(self.results_dir)
        self.out_path = self.root / "out" / "corpus_labels.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def test_full_corpus_labeling_roundtrip_and_privacy(self):
        items = make_items(5)
        labels_by_idx = [MOVE_IDS[0], MOVE_IDS[1], "other", MOVE_IDS[0], "other"]
        confs_by_idx = [0.91, 0.75, 0.5, 1.0, 0.0]

        def fake_labeler(prompt: str):
            for idx in range(len(items)):
                if f"Synthetic sentence number {idx}." in prompt:
                    if idx % 2 == 0:
                        return {"label": labels_by_idx[idx], "confidence": confs_by_idx[idx]}
                    return json.dumps(
                        {"label": labels_by_idx[idx], "confidence": confs_by_idx[idx]}
                    )
            raise AssertionError("Unexpected prompt")

        records, coverage = corpus_labeling.label_corpus(
            items,
            GENRE,
            self.out_path,
            labeler=fake_labeler,
            model_version="local-test-v1",
            results_dir=self.results_dir,
            require_gate=True,
        )

        self.assertEqual(len(records), 5)
        self.assertEqual(coverage.total_items, 5)
        self.assertEqual(coverage.labelled_count, 5)
        self.assertEqual(coverage.missing_ids, ())
        self.assertEqual(coverage.invalid_label_ids, ())
        self.assertEqual(coverage.invalid_confidence_ids, ())
        self.assertEqual(coverage.coverage_ratio, 1.0)
        self.assertTrue(coverage.complete)
        self.assertTrue(coverage.all_in_inventory)

        vkey = version_key(GENRE)
        for idx, rec in enumerate(records):
            self.assertEqual(rec.sentence_id, f"s{idx}")
            self.assertEqual(rec.doc_id, f"d{idx % 2}")
            self.assertEqual(rec.label, labels_by_idx[idx])
            self.assertAlmostEqual(rec.confidence, confs_by_idx[idx])
            self.assertEqual(rec.model_version, "local-test-v1")
            self.assertEqual(rec.genre_version, vkey["genre_version"])
            self.assertEqual(rec.genre_hash, vkey["genre_hash"])
            self.assertEqual(rec.prompt_version, PROMPT_VERSION)
            self.assertEqual(len(rec.prompt_hash), 64)
            self.assertEqual(rec.pass_name, "pass_1")
            self.assertEqual(rec.order_index, idx)

        streamed = tuple(corpus_labeling.iter_corpus_labels(self.out_path))
        self.assertEqual(streamed, records)

        raw_jsonl = self.out_path.read_text(encoding="utf-8")
        self.assertNotIn("PRIVATE_SENTINEL_TEXT", raw_jsonl)
        self.assertNotIn("Synthetic sentence number", raw_jsonl)

    def test_empty_items_handled_cleanly(self):
        called = []

        def labeler(prompt: str):
            called.append(prompt)
            return {"label": "other", "confidence": 0.5}

        records, coverage = corpus_labeling.label_corpus(
            [],
            GENRE,
            self.out_path,
            labeler=labeler,
            model_version="local-test-v1",
            results_dir=self.results_dir,
            require_gate=True,
        )
        self.assertEqual(records, ())
        self.assertEqual(called, [])
        self.assertEqual(coverage.total_items, 0)
        self.assertEqual(coverage.labelled_count, 0)
        self.assertEqual(coverage.coverage_ratio, 1.0)
        self.assertTrue(coverage.complete)
        self.assertTrue(coverage.all_in_inventory)

    def test_rejects_duplicate_sentence_ids(self):
        items = make_items(2)
        items[1]["sentence_id"] = items[0]["sentence_id"]
        with self.assertRaises(corpus_labeling.CorpusLabelingError):
            corpus_labeling.label_corpus(
                items,
                GENRE,
                self.out_path,
                labeler=lambda _p: {"label": "other", "confidence": 0.5},
                model_version="local-test-v1",
                results_dir=self.results_dir,
            )
        self.assertFalse(self.out_path.exists())

    def test_rejects_empty_model_version_and_bool_prompt_version(self):
        items = make_items(1)
        for bad_model in ("", "   ", None, 123):
            with self.subTest(model_version=bad_model):
                with self.assertRaises(corpus_labeling.CorpusLabelingError):
                    corpus_labeling.label_corpus(
                        items,
                        GENRE,
                        self.out_path,
                        labeler=lambda _p: {"label": "other", "confidence": 0.5},
                        model_version=bad_model,
                        results_dir=self.results_dir,
                    )
        with self.assertRaises(corpus_labeling.CorpusLabelingError):
            corpus_labeling.label_corpus(
                items,
                GENRE,
                self.out_path,
                labeler=lambda _p: {"label": "other", "confidence": 0.5},
                model_version="local-test-v1",
                prompt_version=True,
                results_dir=self.results_dir,
            )

    def test_rejects_symlink_directory_and_remote_url_out_path(self):
        items = make_items(1)
        target = self.root / "real.jsonl"
        target.write_text("", encoding="utf-8")
        link = self.root / "link.jsonl"
        link.symlink_to(target)

        for bad_path in (link, self.root, "https://example.com/labels.jsonl"):
            with self.subTest(out_path=bad_path):
                with self.assertRaises(corpus_labeling.CorpusLabelingError):
                    corpus_labeling.label_corpus(
                        items,
                        GENRE,
                        bad_path,
                        labeler=lambda _p: {"label": "other", "confidence": 0.5},
                        model_version="local-test-v1",
                        results_dir=self.results_dir,
                    )

    def test_rejects_out_of_inventory_label_from_labeler(self):
        items = make_items(1)
        with self.assertRaises(corpus_labeling.CorpusLabelingError):
            corpus_labeling.label_corpus(
                items,
                GENRE,
                self.out_path,
                labeler=lambda _p: {"label": "bogus_move", "confidence": 0.8},
                model_version="local-test-v1",
                results_dir=self.results_dir,
            )

    def test_iter_corpus_labels_rejects_corrupt_symlink_and_bad_confidence(self):
        corrupt = self.root / "corrupt.jsonl"
        corrupt.write_text("{not valid json\n", encoding="utf-8")
        with self.assertRaises(corpus_labeling.CorpusLabelingError):
            list(corpus_labeling.iter_corpus_labels(corrupt))

        bad_conf = self.root / "bad_conf.jsonl"
        vkey = version_key(GENRE)
        bad_conf.write_text(
            json.dumps(
                {
                    "sentence_id": "s0",
                    "doc_id": "d0",
                    "section_type": "intro",
                    "label": MOVE_IDS[0],
                    "confidence": 1.5,
                    "model_version": "m1",
                    "genre_version": vkey["genre_version"],
                    "genre_hash": vkey["genre_hash"],
                    "prompt_version": PROMPT_VERSION,
                    "prompt_hash": "a" * 64,
                    "pass_name": "pass_1",
                    "order_index": 0,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        with self.assertRaises(corpus_labeling.CorpusLabelingError):
            list(corpus_labeling.iter_corpus_labels(bad_conf))

        link = self.root / "labels_link.jsonl"
        link.symlink_to(bad_conf)
        with self.assertRaises(corpus_labeling.CorpusLabelingError):
            corpus_labeling.iter_corpus_labels(link)

        with self.assertRaises(corpus_labeling.CorpusLabelingError):
            corpus_labeling.iter_corpus_labels(self.root)


class VerifyCoverageTests(unittest.TestCase):
    def _rec(self, sid: str, label: str, confidence: float = 0.9, order_index: int = 0):
        vkey = version_key(GENRE)
        return corpus_labeling.CorpusLabelRecord(
            sentence_id=sid,
            doc_id="d0",
            section_type="intro",
            label=label,
            confidence=confidence,
            model_version="local-v1",
            genre_version=vkey["genre_version"],
            genre_hash=vkey["genre_hash"],
            prompt_version=PROMPT_VERSION,
            prompt_hash="0" * 64,
            pass_name="pass_1",
            order_index=order_index,
        )

    def test_detects_missing_ids(self):
        items = make_items(4)
        records = [self._rec("s0", MOVE_IDS[0], 0.9, 0), self._rec("s2", "other", 0.8, 1)]
        report = corpus_labeling.verify_coverage(items, records, GENRE)
        self.assertEqual(report.total_items, 4)
        self.assertEqual(report.labelled_count, 2)
        self.assertEqual(report.missing_ids, ("s1", "s3"))
        self.assertAlmostEqual(report.coverage_ratio, 0.5)
        self.assertFalse(report.complete)
        self.assertTrue(report.all_in_inventory)

    def test_detects_out_of_inventory_labels_and_bad_confidence(self):
        items = make_items(3)
        records = [
            self._rec("s0", MOVE_IDS[0], 0.9, 0),
            self._rec("s1", "invented_move", 0.7, 1),
            self._rec("s2", "other", math.nan, 2),
        ]
        report = corpus_labeling.verify_coverage(items, records, GENRE)
        self.assertTrue(report.complete)
        self.assertFalse(report.all_in_inventory)
        self.assertEqual(report.invalid_label_ids, ("s1",))
        self.assertEqual(report.invalid_confidence_ids, ("s2",))


class ConsistencyPassTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.results_dir = self.root / "results"
        write_passed_g01(self.results_dir)

    def tearDown(self):
        self.tmp.cleanup()

    def test_different_order_indices_strategies_and_validation(self):
        self.assertEqual(corpus_labeling.different_order_indices(0), ())
        self.assertEqual(corpus_labeling.different_order_indices(1), (0,))
        self.assertEqual(
            corpus_labeling.different_order_indices(5, strategy="reverse"),
            (4, 3, 2, 1, 0),
        )
        for n in (2, 3, 7):
            for seed in (0, 1, 42, 99):
                order = corpus_labeling.different_order_indices(
                    n, strategy="seeded_shuffle", seed=seed
                )
                self.assertEqual(sorted(order), list(range(n)))
                self.assertNotEqual(order, tuple(range(n)))
                self.assertEqual(
                    order,
                    corpus_labeling.different_order_indices(
                        n, strategy="seeded_shuffle", seed=seed
                    ),
                )

        with self.assertRaises(corpus_labeling.CorpusLabelingError):
            corpus_labeling.different_order_indices(4, strategy="random")
        with self.assertRaises(corpus_labeling.CorpusLabelingError):
            corpus_labeling.different_order_indices(4, strategy="seeded_shuffle", seed=True)
        with self.assertRaises(corpus_labeling.CorpusLabelingError):
            corpus_labeling.different_order_indices(-1)

    def test_order_invariant_labeler_zero_disagreements(self):
        items = make_items(5)
        seen_prompts: list[str] = []

        def invariant_labeler(prompt: str):
            seen_prompts.append(prompt)
            for idx in range(len(items)):
                if f"Synthetic sentence number {idx}." in prompt:
                    return {
                        "label": MOVE_IDS[idx % len(MOVE_IDS)],
                        "confidence": 0.9,
                    }
            raise AssertionError("Unexpected prompt")

        out_dir = self.root / "consistency_invariant"
        report = corpus_labeling.run_consistency_pass(
            items,
            GENRE,
            labeler=invariant_labeler,
            model_version="local-v1",
            out_dir=out_dir,
            strategy="reverse",
            results_dir=self.results_dir,
            require_gate=True,
        )

        self.assertEqual(report.total_items, 5)
        self.assertEqual(report.agreed_count, 5)
        self.assertEqual(report.disagreed_count, 0)
        self.assertEqual(report.agreement_rate, 1.0)
        self.assertEqual(report.pass_a_order, (0, 1, 2, 3, 4))
        self.assertEqual(report.pass_b_order, (4, 3, 2, 1, 0))
        self.assertEqual(report.disagreements, ())

        # Verify Pass B actually received prompts in reversed order.
        self.assertEqual(len(seen_prompts), 10)
        for pos, expected_idx in enumerate((0, 1, 2, 3, 4)):
            self.assertIn(f"Synthetic sentence number {expected_idx}.", seen_prompts[pos])
        for pos, expected_idx in enumerate((4, 3, 2, 1, 0)):
            self.assertIn(f"Synthetic sentence number {expected_idx}.", seen_prompts[5 + pos])

        self.assertTrue((out_dir / "pass_a.jsonl").is_file())
        self.assertTrue((out_dir / "pass_b.jsonl").is_file())
        self.assertTrue((out_dir / "disagreements.jsonl").is_file())
        self.assertEqual((out_dir / "disagreements.jsonl").read_text(encoding="utf-8"), "")

    def test_order_sensitive_labeler_records_exact_disagreements_seeded_shuffle(self):
        items = make_items(5)
        call_count = 0

        def position_dependent_labeler(prompt: str):
            nonlocal call_count
            pos_in_pass = call_count % len(items)
            call_count += 1
            # Assign label based on position in the current pass so permuted items disagree.
            label = MOVE_IDS[0] if pos_in_pass < 2 else "other"
            conf = round(0.5 + 0.1 * pos_in_pass, 2)
            return {"label": label, "confidence": conf}

        out_dir = self.root / "consistency_sensitive"
        report = corpus_labeling.run_consistency_pass(
            items,
            GENRE,
            labeler=position_dependent_labeler,
            model_version="local-v2",
            out_dir=out_dir,
            strategy="seeded_shuffle",
            seed=7,
            results_dir=self.results_dir,
            require_gate=True,
        )

        self.assertEqual(report.total_items, 5)
        self.assertNotEqual(report.pass_b_order, report.pass_a_order)
        self.assertGreater(report.disagreed_count, 0)
        self.assertEqual(report.agreed_count + report.disagreed_count, report.total_items)
        self.assertAlmostEqual(report.agreement_rate, report.agreed_count / report.total_items)

        disagreements_raw = (out_dir / "disagreements.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("PRIVATE_SENTINEL_TEXT", disagreements_raw)
        lines = [json.loads(line) for line in disagreements_raw.splitlines() if line.strip()]
        self.assertEqual(len(lines), report.disagreed_count)
        for row, rec in zip(lines, report.disagreements):
            self.assertEqual(row["sentence_id"], rec.sentence_id)
            self.assertEqual(row["label_a"], rec.label_a)
            self.assertEqual(row["label_b"], rec.label_b)
            self.assertNotEqual(rec.label_a, rec.label_b)
            self.assertEqual(row["order_index_a"], rec.order_index_a)
            self.assertEqual(row["order_index_b"], rec.order_index_b)


class GateAndInvariantTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_refuses_against_real_results_dir_zero_side_effects(self):
        items = make_items(3)
        calls = 0

        def counting_labeler(_prompt: str):
            nonlocal calls
            calls += 1
            return {"label": "other", "confidence": 0.5}

        out_path = self.root / "should_not_exist.jsonl"
        with self.assertRaises(corpus_labeling.GateNotPassedError):
            corpus_labeling.label_corpus(
                items,
                GENRE,
                out_path,
                labeler=counting_labeler,
                model_version="local-v1",
                results_dir=DEFAULT_RESULTS_DIR,
                require_gate=True,
            )
        self.assertEqual(calls, 0)
        self.assertFalse(out_path.exists())

        out_dir = self.root / "should_not_exist_dir"
        with self.assertRaises(corpus_labeling.GateNotPassedError):
            corpus_labeling.run_consistency_pass(
                items,
                GENRE,
                labeler=counting_labeler,
                model_version="local-v1",
                out_dir=out_dir,
                results_dir=DEFAULT_RESULTS_DIR,
                require_gate=True,
            )
        self.assertEqual(calls, 0)
        self.assertFalse(out_dir.exists())

    def test_refuses_against_temp_unpassed_g01_zero_side_effects(self):
        results_dir = self.root / "temp_results"
        write_unpassed_g01(results_dir, "pending — not yet run")
        items = make_items(2)
        calls = 0

        def counting_labeler(_prompt: str):
            nonlocal calls
            calls += 1
            return {"label": "other", "confidence": 0.5}

        out_path = self.root / "blocked.jsonl"
        with self.assertRaises(corpus_labeling.GateNotPassedError):
            corpus_labeling.label_corpus(
                items,
                GENRE,
                out_path,
                labeler=counting_labeler,
                model_version="local-v1",
                results_dir=results_dir,
                require_gate=True,
            )
        self.assertEqual(calls, 0)
        self.assertFalse(out_path.exists())

        out_dir = self.root / "blocked_dir"
        with self.assertRaises(corpus_labeling.GateNotPassedError):
            corpus_labeling.run_consistency_pass(
                items,
                GENRE,
                labeler=counting_labeler,
                model_version="local-v1",
                out_dir=out_dir,
                results_dir=results_dir,
                require_gate=True,
            )
        self.assertEqual(calls, 0)
        self.assertFalse(out_dir.exists())

    def test_i8_no_aggregate_score_keys_and_i9_no_network_imports(self):
        results_dir = self.root / "passed_results"
        write_passed_g01(results_dir)
        items = make_items(3)
        records, cov = corpus_labeling.label_corpus(
            items,
            GENRE,
            self.root / "labels.jsonl",
            labeler=lambda _p: {"label": MOVE_IDS[0], "confidence": 0.8},
            model_version="local-v1",
            results_dir=results_dir,
        )
        cons = corpus_labeling.run_consistency_pass(
            items,
            GENRE,
            labeler=lambda _p: {"label": MOVE_IDS[0], "confidence": 0.8},
            model_version="local-v1",
            out_dir=self.root / "cons",
            results_dir=results_dir,
        )
        cov_dict = corpus_labeling.coverage_to_dict(cov)
        cons_dict = corpus_labeling.consistency_to_dict(cons)
        for payload in (cov_dict, cons_dict):
            dumped = json.dumps(payload, allow_nan=False)
            self.assertNotIn("PRIVATE_SENTINEL_TEXT", dumped)
            keys = {k.lower() for k in _walk_keys(payload)}
            self.assertTrue(keys.isdisjoint(FORBIDDEN_SCORE_KEYS))

        # Invariant I9: module imports stdlib + local modules only, zero network modules.
        mod_path = Path(corpus_labeling.__file__)
        tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
        forbidden_net = {"urllib", "http", "socket", "requests", "httpx", "aiohttp"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden_net)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], forbidden_net)


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.results_dir = self.root / "results"
        write_passed_g01(self.results_dir)
        self.items = make_items(4)
        self.items_path = self.root / "items.jsonl"
        self.items_path.write_text(
            "\n".join(json.dumps(it) for it in self.items) + "\n",
            encoding="utf-8",
        )

    def tearDown(self):
        self.tmp.cleanup()

    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = corpus_labeling.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_cli_exit_0_on_complete_valid_labels_and_pass_b(self):
        out_dir = self.root / "cons"
        corpus_labeling.run_consistency_pass(
            self.items,
            GENRE,
            labeler=lambda _p: {"label": MOVE_IDS[0], "confidence": 0.9},
            model_version="local-v1",
            out_dir=out_dir,
            strategy="reverse",
            results_dir=self.results_dir,
        )
        code, stdout, stderr = self._run_cli(
            [
                "--genre",
                str(GENRE_PATH),
                "--items",
                str(self.items_path),
                "--labels",
                str(out_dir / "pass_a.jsonl"),
                "--pass-b",
                str(out_dir / "pass_b.jsonl"),
                "--json",
            ]
        )
        self.assertEqual(code, 0, msg=stderr)
        data = json.loads(stdout)
        self.assertTrue(data["coverage"]["complete"])
        self.assertTrue(data["coverage"]["all_in_inventory"])
        self.assertEqual(data["consistency"]["agreement_rate"], 1.0)
        self.assertEqual(data["consistency"]["disagreed_count"], 0)
        self.assertNotIn("PRIVATE_SENTINEL_TEXT", stdout)

    def test_cli_exit_3_on_incomplete_coverage(self):
        partial_path = self.root / "partial.jsonl"
        corpus_labeling.label_corpus(
            self.items[:2],
            GENRE,
            partial_path,
            labeler=lambda _p: {"label": MOVE_IDS[0], "confidence": 0.8},
            model_version="local-v1",
            results_dir=self.results_dir,
        )
        code, stdout, stderr = self._run_cli(
            [
                "--genre",
                str(GENRE_PATH),
                "--items",
                str(self.items_path),
                "--labels",
                str(partial_path),
                "--json",
            ]
        )
        self.assertEqual(code, 3, msg=stderr)
        data = json.loads(stdout)
        self.assertFalse(data["coverage"]["complete"])
        self.assertEqual(data["coverage"]["missing_ids"], ["s2", "s3"])

    def test_cli_exit_2_on_invalid_genre_or_missing_path(self):
        bad_genre = self.root / "bad_genre.json"
        bad_genre.write_text('{"genre": "broken"}', encoding="utf-8")
        labels_path = self.root / "labels.jsonl"
        labels_path.write_text("", encoding="utf-8")

        code, _stdout, stderr = self._run_cli(
            [
                "--genre",
                str(bad_genre),
                "--items",
                str(self.items_path),
                "--labels",
                str(labels_path),
            ]
        )
        self.assertEqual(code, 2)
        self.assertNotIn("PRIVATE_SENTINEL_TEXT", stderr)

        code2, _stdout2, stderr2 = self._run_cli(
            [
                "--genre",
                str(GENRE_PATH),
                "--items",
                str(self.root / "missing.jsonl"),
                "--labels",
                str(labels_path),
            ]
        )
        self.assertEqual(code2, 2)
        self.assertNotIn("PRIVATE_SENTINEL_TEXT", stderr2)


if __name__ == "__main__":
    unittest.main()
