import dataclasses
import math
import subprocess
import sys
import time
import unittest

from analysis.register_features import (
    FEATURES,
    FeatureComparison,
    FeatureReport,
    SetSummary,
    compare,
    sentence_features,
)
from analysis.signals import BANNED_WORDS


class FeatureCountTests(unittest.TestCase):
    def test_word_count(self):
        self.assertEqual(sentence_features("The cat sat on the mat.")["words"], 6)
        self.assertEqual(sentence_features("")["words"], 0)

    def test_hedges_case_insensitive_and_word_boundary(self):
        f = sentence_features("It MAY rain; results Suggest it could possibly work.")
        self.assertEqual(f["hedges"], 4)
        self.assertEqual(sentence_features("The mayor appeared likely.")["hedges"], 2)
        self.assertEqual(sentence_features("The mayor spoke.")["hedges"], 0)

    def test_passive_positive_and_negative(self):
        self.assertEqual(sentence_features("The plan was approved.")["passive"], 1)
        self.assertEqual(sentence_features("This method is widely used.")["passive"], 1)
        self.assertEqual(sentence_features("The paper was written by her.")["passive"], 1)
        self.assertEqual(sentence_features("She was happy.")["passive"], 0)
        self.assertEqual(sentence_features("They approved the plan.")["passive"], 0)

    def test_numbers(self):
        self.assertEqual(sentence_features("Rates rose 3.5% to 12 units in 2020.")["numbers"], 3)
        self.assertEqual(sentence_features("No figures here.")["numbers"], 0)

    def test_connectives_multiword_and_punctuation(self):
        f = sentence_features("However, prices fell. As a result, demand rose; therefore it ended.")
        self.assertEqual(f["connectives"], 3)
        self.assertEqual(sentence_features("In addition, MOREOVER we left.")["connectives"], 2)
        self.assertEqual(sentence_features("Thereforex is not a word.")["connectives"], 0)


class CompareTests(unittest.TestCase):
    def test_means_medians_diffs_and_d(self):
        a = ["one two", "one two three four"]  # words 2, 4
        b = ["a b c d e f", "a b c d e f g h", "a b c d e f g h i j"]  # 6, 8, 10
        report = compare(iter(a), (s for s in b))
        w = report.feature("words")
        self.assertEqual((w.a.n, w.b.n), (2, 3))
        self.assertAlmostEqual(w.a.mean, 3.0)
        self.assertAlmostEqual(w.a.median, 3.0)
        self.assertAlmostEqual(w.b.mean, 8.0)
        self.assertAlmostEqual(w.b.median, 8.0)
        self.assertAlmostEqual(w.mean_diff, 5.0)
        # pooled var = ((1*2) + (2*4)) / 3 = 10/3
        self.assertAlmostEqual(w.cohens_d, 5.0 / (10 / 3) ** 0.5)

    def test_d_none_cases_and_empty(self):
        same = compare(["a b", "c d"], ["a b c", "d e f"])
        self.assertIsNone(same.feature("words").cohens_d)
        self.assertAlmostEqual(same.feature("words").mean_diff, 1.0)
        small = compare(["a b"], ["a b c", "d e f g"])
        self.assertIsNone(small.feature("words").cohens_d)
        empty = compare([], ["a b"])
        w = empty.feature("words")
        self.assertEqual(w.a.n, 0)
        self.assertIsNone(w.a.mean)
        self.assertIsNone(w.a.median)
        self.assertIsNone(w.mean_diff)
        self.assertIsNone(w.cohens_d)

    def test_no_aggregate_score_field(self):
        names = {f.name for f in dataclasses.fields(FeatureReport)}
        self.assertEqual(names, {"features"})
        for cls in (FeatureComparison, SetSummary):
            for field in dataclasses.fields(cls):
                self.assertNotIn(field.name, {"score", "total", "aggregate", "verdict"})

    def test_sorted_by_abs_d_display_only(self):
        report = compare(["a b", "a b c d", "x"], ["a b c d e f", "a b c d e f g h", "y z"])
        self.assertEqual({c.name for c in report.features}, set(FEATURES))
        ordered = report.sorted_by_effect()
        ds = [abs(c.cohens_d) for c in ordered if c.cohens_d is not None]
        self.assertEqual(ds, sorted(ds, reverse=True))
        self.assertEqual(len(ordered), len(FEATURES))

    def test_i9_import_hygiene_clean_subprocess(self) -> None:
        code = (
            "import sys, analysis.register_features; "
            "bad = {'numpy', 'torch', 'transformers', 'onnxruntime'} & set(sys.modules); "
            "assert not bad, f'unexpected modules: {sorted(bad)}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_input_hardening_rejects_non_str_and_bare_strings(self) -> None:
        for bad_sentence in (None, 123, b"bytes", bytearray(b"bytes"), ["word"]):
            with self.subTest(bad_sentence=type(bad_sentence).__name__):
                with self.assertRaises(TypeError):
                    sentence_features(bad_sentence)  # type: ignore[arg-type]

        for bad_set in ("hello world", b"hello", bytearray(b"hello")):
            with self.subTest(bad_set=type(bad_set).__name__):
                with self.assertRaises(TypeError):
                    compare(bad_set, ["world"])  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    compare(["world"], bad_set)  # type: ignore[arg-type]

    def test_compare_100k_streaming_scale(self) -> None:
        corpus_templates = (
            "The model was trained on 42 samples.",
            "Results may suggest a 3.5% gain; however, variance remains.",
            "The baseline was evaluated across 10 trials.",
            "Data were collected carefully and analyzed in detail.",
        )
        llm_templates = (
            "However, the method might possibly yield 12.5% better recall; moreover, it was written cleanly.",
            "In addition, it appears likely that 8 cases were improved.",
            "Furthermore, this approach could potentially reduce 25 errors.",
            "On the other hand, results seem roughly consistent across 5 runs.",
        )

        def _gen(templates: tuple[str, ...], count: int):
            n = len(templates)
            for i in range(count):
                yield templates[i % n]

        t0 = time.perf_counter()
        report = compare(_gen(corpus_templates, 50_000), _gen(llm_templates, 50_000))
        elapsed = time.perf_counter() - t0

        self.assertLess(elapsed, 10.0, msg=f"100k streaming compare took {elapsed:.3f}s")
        self.assertEqual({c.name for c in report.features}, set(FEATURES))

        for comp in report.features:
            self.assertEqual(comp.a.n, 50_000)
            self.assertEqual(comp.b.n, 50_000)
            for val in (
                comp.a.mean,
                comp.a.median,
                comp.b.mean,
                comp.b.median,
                comp.mean_diff,
                comp.cohens_d,
            ):
                self.assertIsNotNone(val)
                self.assertTrue(math.isfinite(val))  # type: ignore[arg-type]

        # Strict I8 check on report field names and feature names
        report_terms = [c.name for c in report.features]
        for cls in (FeatureReport, FeatureComparison, SetSummary):
            report_terms.extend(f.name for f in dataclasses.fields(cls))
        for term in report_terms:
            lowered = term.lower()
            for banned in BANNED_WORDS:
                self.assertNotIn(banned, lowered)


if __name__ == "__main__":
    unittest.main()
