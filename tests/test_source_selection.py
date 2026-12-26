import ast
import math
from pathlib import Path
import unittest

import service.source_selection as source_selection
from service.source_items import Provenance, SourceItem
from service.source_selection import (
    MoveRequest,
    MoveSelection,
    Selected,
    lexical_score,
    make_embedding_scorer,
    select_sources,
)

_PROV = Provenance(source="synthetic", locator=None, recorded_by="test", recorded_at=None)


def item(item_id, content="alpha"):
    return SourceItem(id=item_id, type="observation", content=content, units=(), provenance=_PROV)


def table(scores):
    """Scorer from {(query, item_id): score}; missing pairs score 0.0."""
    return lambda q, it: scores.get((q, it.id), 0.0)


class SelectSourcesTest(unittest.TestCase):
    def test_two_moves_sorted_ties_by_input_order(self):
        items = [item("a"), item("b"), item("c"), item("d")]
        score = table({("q1", "a"): 0.2, ("q1", "b"): 0.9, ("q1", "c"): 0.2,
                       ("q2", "d"): 0.7, ("q2", "a"): 0.5})
        rep = select_sources([MoveRequest("m1", "q1"), MoveRequest("m2", "q2")], items, score,
                             k=3, min_score=0.1)
        self.assertEqual(rep.moves[0], MoveSelection(
            "m1", (Selected("b", 0.9), Selected("a", 0.2), Selected("c", 0.2))))
        self.assertEqual(rep.moves[1], MoveSelection(
            "m2", (Selected("d", 0.7), Selected("a", 0.5))))

    def test_k_caps_and_ties_keep_first(self):
        items = [item(x) for x in "abcde"]
        rep = select_sources([MoveRequest("m", "q")], items, lambda q, it: 1.0, k=2)
        self.assertEqual([s.item_id for s in rep.moves[0].selected], ["a", "b"])

    def test_min_score_and_empty_moves(self):
        items = [item("a"), item("b")]
        score = table({("q1", "a"): 0.6, ("q1", "b"): 0.3, ("q2", "a"): 0.1})
        rep = select_sources([MoveRequest("m1", "q1"), MoveRequest("m2", "q2")], items, score,
                             min_score=0.5)
        self.assertEqual(rep.moves[0].selected, (Selected("a", 0.6),))
        self.assertEqual(rep.moves[1], MoveSelection("m2", ()))
        self.assertEqual(rep.empty_moves, ("m2",))
        self.assertEqual([m.move for m in rep.moves], ["m1", "m2"])

    def test_unused_ids_in_input_order(self):
        items = [item("z"), item("a"), item("y"), item("b")]
        score = table({("q", "a"): 1.0, ("q", "b"): 1.0})
        rep = select_sources([MoveRequest("m", "q")], items, score, min_score=0.5)
        self.assertEqual(rep.unused_ids, ("z", "y"))

    def test_generator_iterated_once(self):
        calls = []

        def gen():
            calls.append(1)
            yield item("a")
            yield item("b")

        g = gen()
        rep = select_sources([MoveRequest("m1", "q"), MoveRequest("m2", "q")], g,
                             lambda q, it: 1.0)
        self.assertEqual(calls, [1])
        self.assertEqual(list(g), [])
        self.assertEqual(len(rep.moves[1].selected), 2)

    def test_errors(self):
        ok = [MoveRequest("m", "q")]
        one = lambda q, it: 1.0
        for kwargs in ({"k": 0}, {"k": -1}):
            with self.assertRaises(ValueError):
                select_sources(ok, [item("a")], one, **kwargs)
        for bad in ([MoveRequest(" ", "q")], [MoveRequest("m", "")], [MoveRequest("m", "\t")],
                    [MoveRequest("m", "q"), MoveRequest("m", "r")]):
            with self.assertRaises(ValueError):
                select_sources(bad, [item("a")], one)
        with self.assertRaises(ValueError):
            select_sources(ok, [item("a"), item("a")], one)
        for val in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                select_sources(ok, [item("a")], lambda q, it, v=val: v)
        with self.assertRaises(TypeError):
            select_sources([("m", "q")], [item("a")], one)
        with self.assertRaises(TypeError):
            select_sources(ok, ["a"], one)


class LexicalScoreTest(unittest.TestCase):
    def test_scores(self):
        it = item("a", "The beam deflected 12 mm under load.")
        self.assertEqual(lexical_score("beam LOAD", it), 1.0)
        self.assertEqual(lexical_score("beam crack beam", it), 0.5)
        self.assertEqual(lexical_score("crack", it), 0.0)
        self.assertEqual(lexical_score("  ...  ", it), 0.0)
        self.assertEqual(lexical_score("", it), 0.0)


class EmbeddingScorerTest(unittest.TestCase):
    def test_zero_top_level_ml_or_numpy_imports(self):
        src = Path(source_selection.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden = {"torch", "transformers", "numpy", "scipy", "sklearn"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertNotIn(top, forbidden)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                self.assertNotIn(top, forbidden)

    def test_cosine_similarity_and_zero_norm(self):
        scorer = make_embedding_scorer(
            {
                "q_x": [1.0, 0.0],
                "q_zero": [0.0, 0.0],
            },
            {
                "same": [2.0, 0.0],
                "orth": [0.0, 3.0],
                "opp": [-1.0, 0.0],
                "diag": [1.0, 1.0],
                "zero": [0.0, 0.0],
            },
        )
        self.assertAlmostEqual(scorer("q_x", item("same")), 1.0, places=7)
        self.assertAlmostEqual(scorer("q_x", item("orth")), 0.0, places=7)
        self.assertAlmostEqual(scorer("q_x", item("opp")), -1.0, places=7)
        self.assertAlmostEqual(scorer("q_x", item("diag")), math.sqrt(0.5), places=7)
        self.assertEqual(scorer("q_zero", item("same")), 0.0)
        self.assertEqual(scorer("q_x", item("zero")), 0.0)
        self.assertEqual(scorer("q_zero", item("zero")), 0.0)

    def test_validation_errors(self):
        # Empty vector
        with self.assertRaises(ValueError):
            make_embedding_scorer({"q": []}, {"a": [1.0]})
        with self.assertRaises(ValueError):
            make_embedding_scorer({"q": [1.0]}, {"a": []})
        # Dim mismatch
        with self.assertRaises(ValueError):
            make_embedding_scorer({"q": [1.0, 0.0]}, {"a": [1.0]})
        with self.assertRaises(ValueError):
            make_embedding_scorer({"q1": [1.0, 0.0], "q2": [1.0]}, {"a": [1.0, 0.0]})
        # Bool elements rejected
        with self.assertRaises(ValueError):
            make_embedding_scorer({"q": [True, 0.0]}, {"a": [1.0, 0.0]})
        with self.assertRaises(ValueError):
            make_embedding_scorer({"q": [1.0, 0.0]}, {"a": [1.0, False]})
        # Non-finite values rejected
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                make_embedding_scorer({"q": [bad, 0.0]}, {"a": [1.0, 0.0]})
            with self.assertRaises(ValueError):
                make_embedding_scorer({"q": [1.0, 0.0]}, {"a": [0.0, bad]})

    def test_missing_query_or_item_raises_cleanly(self):
        scorer = make_embedding_scorer({"q1": [1.0, 0.0]}, {"a": [1.0, 0.0]})
        with self.assertRaises((KeyError, ValueError)):
            scorer("missing_q", item("a"))
        with self.assertRaises((KeyError, ValueError)):
            scorer("q1", item("missing_item"))

    def test_integrates_with_select_sources_single_pass_and_tie_breaking(self):
        # Single-pass generator + deterministic tie-breaking + top-k=5
        calls = []

        def gen():
            calls.append(1)
            for idx in range(7):
                yield item(f"i{idx}", f"text {idx}")

        q_vecs = {"m1_q": [1.0, 0.0], "m2_q": [0.0, 1.0]}
        # i0 and i1 tie at 1.0 for m1_q; i2..i5 have descending positive scores; i6 is negative
        i_vecs = {
            "i0": [1.0, 0.0],
            "i1": [2.0, 0.0],
            "i2": [0.9, 0.4],
            "i3": [0.8, 0.6],
            "i4": [0.6, 0.8],
            "i5": [0.4, 0.9],
            "i6": [-1.0, 0.0],
        }
        scorer = make_embedding_scorer(q_vecs, i_vecs)
        g = gen()
        rep = select_sources(
            [MoveRequest("m1", "m1_q"), MoveRequest("m2", "m2_q")],
            g,
            scorer,
            k=5,
            min_score=0.0,
        )
        self.assertEqual(calls, [1])
        self.assertEqual(list(g), [])
        # For m1_q: i0 and i1 tie at 1.0 (i0 first), then i2, i3, i4 (top 5); i6 excluded (<0)
        self.assertEqual(
            [s.item_id for s in rep.moves[0].selected],
            ["i0", "i1", "i2", "i3", "i4"],
        )
        # For m2_q: i5 highest, then i4, i3, i2, i0 (tie with i1 at 0.0, i0 first)
        self.assertEqual(
            [s.item_id for s in rep.moves[1].selected],
            ["i5", "i4", "i3", "i2", "i0"],
        )
        self.assertEqual(rep.unused_ids, ("i6",))


class CoverageAwareSelectionTest(unittest.TestCase):
    def test_zero_penalty_matches_default_single_pass_identically(self):
        items = [item(f"i{idx}") for idx in range(6)]
        score = table(
            {
                ("q1", "i0"): 0.9,
                ("q1", "i1"): 0.8,
                ("q1", "i2"): 0.7,
                ("q1", "i3"): 0.6,
                ("q2", "i0"): 0.9,
                ("q2", "i1"): 0.8,
                ("q2", "i2"): 0.7,
                ("q2", "i3"): 0.6,
            }
        )
        reqs = [MoveRequest("m1", "q1"), MoveRequest("m2", "q2")]
        rep_default = select_sources(reqs, items, score, k=2, min_score=0.1)
        rep_zero = select_sources(reqs, items, score, k=2, min_score=0.1, coverage_penalty=0.0)
        self.assertEqual(rep_default, rep_zero)

    def test_coverage_penalty_validation_rejects_bool_nonfinite_and_negative(self):
        reqs = [MoveRequest("m1", "q1")]
        items = [item("a")]
        one = lambda q, it: 1.0
        for bad in (True, False, "0.2"):
            with self.assertRaises((TypeError, ValueError)):
                select_sources(reqs, items, one, coverage_penalty=bad)  # type: ignore[arg-type]
        for bad in (-0.01, -1.0, math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                select_sources(reqs, items, one, coverage_penalty=bad)

    def test_coverage_penalty_reduces_unused_ids_and_preserves_raw_scores(self):
        # 3 moves competing for overlapping top items:
        # i0..i5 all score high; without penalty all 3 moves pick (i0, i1), leaving 4 unused.
        # With penalty=0.35:
        #   m1 picks i0 (0.95), i1 (0.90) -> counts: i0=1, i1=1
        #   m2 effective scores: i0=0.60, i1=0.55, i2=0.85, i3=0.80, i4=0.75, i5=0.70
        #      -> m2 picks i2 (0.85), i3 (0.80) -> counts: i0=1, i1=1, i2=1, i3=1
        #   m3 effective scores: i0=0.60, i1=0.55, i2=0.50, i3=0.45, i4=0.75, i5=0.70
        #      -> m3 picks i4 (0.75), i5 (0.70) -> 0 unused!
        items = [item(f"i{idx}") for idx in range(6)]
        raw_scores = {"i0": 0.95, "i1": 0.90, "i2": 0.85, "i3": 0.80, "i4": 0.75, "i5": 0.70}
        score = lambda q, it: raw_scores[it.id]
        reqs = [MoveRequest("m1", "q1"), MoveRequest("m2", "q2"), MoveRequest("m3", "q3")]

        rep_indep = select_sources(reqs, items, score, k=2, min_score=0.1, coverage_penalty=0.0)
        rep_cov = select_sources(reqs, items, score, k=2, min_score=0.1, coverage_penalty=0.35)

        self.assertEqual(len(rep_indep.unused_ids), 4)
        self.assertEqual(len(rep_cov.unused_ids), 0)
        self.assertLess(len(rep_cov.unused_ids), len(rep_indep.unused_ids))

        # Exact selections in request order, and Selected.score holds raw_score (not penalized)
        self.assertEqual(rep_cov.moves[0].selected, (Selected("i0", 0.95), Selected("i1", 0.90)))
        self.assertEqual(rep_cov.moves[1].selected, (Selected("i2", 0.85), Selected("i3", 0.80)))
        self.assertEqual(rep_cov.moves[2].selected, (Selected("i4", 0.75), Selected("i5", 0.70)))

    def test_coverage_penalty_min_score_and_tie_breaking_and_repeat_count(self):
        # Verify:
        # 1) Items with raw_score < min_score are never selected even if unpenalized.
        # 2) Deterministic tie-breaking: (-effective_score, -raw_score, pos).
        # 3) Penalty scales linearly with prior selection count c (raw_score - penalty * c).
        items = [item("a"), item("b"), item("c"), item("below")]
        score = table(
            {
                ("q1", "a"): 1.0,
                ("q1", "b"): 0.7,
                ("q1", "c"): 0.7,
                ("q1", "below"): 0.05,
                ("q2", "a"): 1.0,  # eff = 1.0 - 0.3 = 0.7 (raw 1.0 beats b/c raw 0.7 on tie!)
                ("q2", "b"): 0.7,  # eff = 0.7, raw = 0.7, pos = 1
                ("q2", "c"): 0.7,  # eff = 0.7, raw = 0.7, pos = 2
                ("q2", "below"): 0.05,
                ("q3", "a"): 1.0,  # selected twice -> eff = 1.0 - 0.6 = 0.4
                ("q3", "b"): 0.7,  # eff = 0.7, pos = 1 -> beats c (pos = 2) and a (eff = 0.4)
                ("q3", "c"): 0.7,  # eff = 0.7, pos = 2
                ("q3", "below"): 0.05,
            }
        )
        reqs = [MoveRequest("m1", "q1"), MoveRequest("m2", "q2"), MoveRequest("m3", "q3")]
        rep = select_sources(reqs, items, score, k=1, min_score=0.1, coverage_penalty=0.3)

        self.assertEqual(rep.moves[0].selected, (Selected("a", 1.0),))
        # In m2, a has eff=0.7 (raw=1.0) vs b/c eff=0.7 (raw=0.7) -> tie-break picks higher raw_score (a)
        self.assertEqual(rep.moves[1].selected, (Selected("a", 1.0),))
        # In m3, a has c=2 so eff=0.4; b and c tie at eff=0.7, raw=0.7 -> pos picks b
        self.assertEqual(rep.moves[2].selected, (Selected("b", 0.7),))
        self.assertEqual(rep.unused_ids, ("c", "below"))

    def test_coverage_penalty_generator_iterated_once(self):
        calls = []

        def gen():
            calls.append(1)
            for idx in range(5):
                yield item(f"x{idx}")

        g = gen()
        rep = select_sources(
            [MoveRequest("m1", "q1"), MoveRequest("m2", "q2")],
            g,
            lambda q, it: 1.0,
            k=2,
            coverage_penalty=0.5,
        )
        self.assertEqual(calls, [1])
        self.assertEqual(list(g), [])
        self.assertEqual([s.item_id for s in rep.moves[0].selected], ["x0", "x1"])
        self.assertEqual([s.item_id for s in rep.moves[1].selected], ["x2", "x3"])
        self.assertEqual(rep.unused_ids, ("x4",))


if __name__ == "__main__":
    unittest.main()
