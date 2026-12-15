"""Offline, synthetic EX-01/EX-02 exemplar index and retrieval tests."""

from __future__ import annotations

import math
import unittest

from analysis.exemplar_index import (
    CrossLevelError,
    ExemplarIndex,
    IndexedPassage,
    RetrievedExemplar,
)
from generation.exemplars import Exemplar


def make_passage(
    pid: str = "p1",
    document_id: str = "doc_a",
    genre: str = "technical_report",
    section_type: str = "results",
    move: str = "claim",
    level: str = "sentence",
    text: str = "Synthetic passage text.",
    vector: tuple[float, ...] = (1.0, 0.0),
) -> IndexedPassage:
    return IndexedPassage(
        id=pid,
        document_id=document_id,
        genre=genre,
        section_type=section_type,
        move=move,
        level=level,
        text=text,
        vector=vector,
    )


class IndexedPassageValidationTests(unittest.TestCase):
    def test_valid_passage_normalizes_vector_to_float_tuple(self):
        passage = make_passage(vector=[1, 2])  # type: ignore[arg-type]
        self.assertEqual(passage.vector, (1.0, 2.0))
        self.assertTrue(all(type(v) is float for v in passage.vector))

    def test_empty_or_non_string_metadata_rejected(self):
        for field in ("pid", "document_id", "genre", "section_type", "move", "level"):
            for bad in ("", "   ", None, 42):
                with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                    make_passage(**{field: bad})

    def test_non_string_text_rejected(self):
        for bad in (None, 123, ["a"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                make_passage(text=bad)  # type: ignore[arg-type]

    def test_invalid_vectors_rejected(self):
        bad_vectors = [
            (),
            [],
            (True, 1.0),
            (1.0, False),
            (math.nan, 1.0),
            (math.inf, 0.0),
            (-math.inf, 0.0),
            (0.0, 0.0),
            ("1.0", "0.0"),
            "10",
            b"10",
            None,
        ]
        for vec in bad_vectors:
            with self.subTest(vec=vec), self.assertRaises(ValueError):
                make_passage(vector=vec)  # type: ignore[arg-type]


class ExemplarIndexBuildTests(unittest.TestCase):
    def test_indexing_by_genre_section_type_and_move(self):
        passages = [
            make_passage("p1", "d1", "report", "results", "claim", vector=(1.0, 0.0)),
            make_passage("p2", "d2", "report", "results", "claim", vector=(0.0, 1.0)),
            make_passage("p3", "d2", "report", "methods", "procedure", vector=(1.0, 1.0)),
            make_passage("p4", "d3", "brief", "results", "claim", vector=(1.0, 0.0)),
        ]
        calls = 0

        def stream():
            nonlocal calls
            calls += 1
            yield from passages

        index = ExemplarIndex.from_passages(stream())
        self.assertEqual(calls, 1)
        self.assertEqual(len(index), 4)
        self.assertEqual(index.dimension, 2)
        self.assertEqual(index.count(), 4)
        self.assertEqual(index.count(genre="report"), 3)
        self.assertEqual(index.count(section_type="results"), 3)
        self.assertEqual(index.count(move="claim"), 3)
        self.assertEqual(index.count(genre="report", section_type="results", move="claim"), 2)
        self.assertEqual(index.count(genre="missing"), 0)
        self.assertEqual(
            index.buckets(),
            (
                ("brief", "results", "claim"),
                ("report", "methods", "procedure"),
                ("report", "results", "claim"),
            ),
        )

    def test_duplicate_id_rejected_across_buckets_without_mutating_index(self):
        index = ExemplarIndex()
        index.add(make_passage("p1", "d1", "report", "results", "claim"))
        with self.assertRaises(ValueError):
            index.add(make_passage("p1", "d2", "brief", "methods", "other"))
        self.assertEqual(index.count(), 1)
        self.assertEqual(index.buckets(), (("report", "results", "claim"),))

    def test_from_passages_rejects_duplicate_id(self):
        with self.assertRaises(ValueError):
            ExemplarIndex.from_passages([
                make_passage("p1", "d1"),
                make_passage("p1", "d2"),
            ])

    def test_mixed_vector_dimensions_rejected_without_mutating_index(self):
        index = ExemplarIndex()
        index.add(make_passage("p1", vector=(1.0, 0.0)))
        with self.assertRaises(ValueError):
            index.add(make_passage("p2", vector=(1.0, 0.0, 0.0)))
        self.assertEqual(index.count(), 1)
        self.assertEqual(index.dimension, 2)

    def test_non_indexed_passage_rejected(self):
        index = ExemplarIndex()
        with self.assertRaises(TypeError):
            index.add({"id": "p1"})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ExemplarIndex.from_passages(["not-a-passage"])  # type: ignore[list-item]


class ExemplarIndexRetrieveTests(unittest.TestCase):
    def test_nearest_neighbour_ranking_and_deterministic_tie_breaking(self):
        index = ExemplarIndex.from_passages([
            make_passage("p_far", "d1", vector=(0.0, 1.0)),
            make_passage("p_neg", "d2", vector=(-1.0, 0.0)),
            make_passage("p_tie_b", "d3", vector=(2.0, 2.0)),
            make_passage("p_tie_a", "d4", vector=(1.0, 1.0)),
            make_passage("p_near", "d5", vector=(10.0, 0.0)),
        ])
        results = index.retrieve(
            genre="technical_report",
            section_type="results",
            move="claim",
            query_vector=(1.0, 0.0),
            query_level="sentence",
            current_document_id="current",
            limit=5,
        )
        self.assertEqual(
            [r.passage.id for r in results],
            ["p_near", "p_tie_a", "p_tie_b", "p_far", "p_neg"],
        )
        self.assertAlmostEqual(results[0].similarity, 1.0, places=12)
        self.assertAlmostEqual(results[1].similarity, math.sqrt(0.5), places=12)
        self.assertAlmostEqual(results[2].similarity, math.sqrt(0.5), places=12)
        self.assertAlmostEqual(results[3].similarity, 0.0, places=12)
        self.assertAlmostEqual(results[4].similarity, -1.0, places=12)

    def test_strict_exclusion_of_current_document_even_when_identical(self):
        index = ExemplarIndex.from_passages([
            make_passage("own_exact", "current", vector=(1.0, 0.0)),
            make_passage("own_other", "current", vector=(0.9, 0.1)),
            make_passage("ext_1", "doc_ext", vector=(0.0, 1.0)),
        ])
        results = index.retrieve(
            genre="technical_report",
            section_type="results",
            move="claim",
            query_vector=(1.0, 0.0),
            query_level="sentence",
            current_document_id="current",
            limit=5,
        )
        self.assertEqual([r.passage.id for r in results], ["ext_1"])
        self.assertTrue(all(r.passage.document_id != "current" for r in results))

    def test_only_current_document_in_bucket_returns_empty(self):
        index = ExemplarIndex.from_passages([
            make_passage("own", "current", vector=(1.0, 0.0)),
        ])
        results = index.retrieve(
            genre="technical_report",
            section_type="results",
            move="claim",
            query_vector=(1.0, 0.0),
            query_level="sentence",
            current_document_id="current",
        )
        self.assertEqual(results, ())

    def test_bucket_isolation_ignores_other_buckets(self):
        # Other bucket even has a different level; querying the clean bucket must not scan it.
        index = ExemplarIndex.from_passages([
            make_passage("target", "d1", "report", "results", "claim", level="sentence", vector=(1.0, 0.0)),
            make_passage("other_genre", "d2", "brief", "results", "claim", level="section", vector=(1.0, 0.0)),
            make_passage("other_section", "d3", "report", "methods", "claim", level="block", vector=(1.0, 0.0)),
            make_passage("other_move", "d4", "report", "results", "evidence", level="section", vector=(1.0, 0.0)),
        ])
        results = index.retrieve(
            genre="report",
            section_type="results",
            move="claim",
            query_vector=(1.0, 0.0),
            query_level="sentence",
            current_document_id="current",
        )
        self.assertEqual([r.passage.id for r in results], ["target"])

    def test_cross_level_refusal_invariant_i2(self):
        index = ExemplarIndex.from_passages([
            make_passage("p_sent", "d1", level="sentence", vector=(1.0, 0.0)),
            make_passage("p_block", "d2", level="block", vector=(0.0, 1.0)),
        ])
        with self.assertRaises(CrossLevelError):
            index.retrieve(
                genre="technical_report",
                section_type="results",
                move="claim",
                query_vector=(1.0, 0.0),
                query_level="sentence",
                current_document_id="current",
            )

    def test_cross_level_refusal_checks_current_doc_and_zero_limit(self):
        index = ExemplarIndex.from_passages([
            make_passage("own_block", "current", level="block", vector=(1.0, 0.0)),
        ])
        with self.assertRaises(CrossLevelError):
            index.retrieve(
                genre="technical_report",
                section_type="results",
                move="claim",
                query_vector=(1.0, 0.0),
                query_level="sentence",
                current_document_id="current",
                limit=0,
            )

    def test_max_per_document_diversity_cap(self):
        index = ExemplarIndex.from_passages([
            make_passage("a1", "doc_a", vector=(1.0, 0.0)),
            make_passage("a2", "doc_a", vector=(0.99, 0.01)),
            make_passage("a3", "doc_a", vector=(0.98, 0.02)),
            make_passage("b1", "doc_b", vector=(0.8, 0.6)),
            make_passage("c1", "doc_c", vector=(0.6, 0.8)),
        ])
        capped = index.retrieve(
            genre="technical_report",
            section_type="results",
            move="claim",
            query_vector=(1.0, 0.0),
            query_level="sentence",
            current_document_id="current",
            limit=3,
            max_per_document=1,
        )
        self.assertEqual([r.passage.id for r in capped], ["a1", "b1", "c1"])

        capped_two = index.retrieve(
            genre="technical_report",
            section_type="results",
            move="claim",
            query_vector=(1.0, 0.0),
            query_level="sentence",
            current_document_id="current",
            limit=3,
            max_per_document=2,
        )
        self.assertEqual([r.passage.id for r in capped_two], ["a1", "a2", "b1"])

        uncapped = index.retrieve(
            genre="technical_report",
            section_type="results",
            move="claim",
            query_vector=(1.0, 0.0),
            query_level="sentence",
            current_document_id="current",
            limit=3,
            max_per_document=None,
        )
        self.assertEqual([r.passage.id for r in uncapped], ["a1", "a2", "a3"])

    def test_min_similarity_threshold_is_inclusive(self):
        index = ExemplarIndex.from_passages([
            make_passage("p_exact", "d1", vector=(1.0, 0.0)),
            make_passage("p_ortho", "d2", vector=(0.0, 1.0)),
            make_passage("p_opp", "d3", vector=(-1.0, 0.0)),
        ])
        results = index.retrieve(
            genre="technical_report",
            section_type="results",
            move="claim",
            query_vector=(1.0, 0.0),
            query_level="sentence",
            current_document_id="current",
            min_similarity=0.0,
        )
        self.assertEqual([r.passage.id for r in results], ["p_exact", "p_ortho"])

    def test_limit_zero_and_empty_bucket_and_empty_index(self):
        empty = ExemplarIndex()
        self.assertEqual(
            empty.retrieve(
                genre="technical_report",
                section_type="results",
                move="claim",
                query_vector=(1.0, 0.0),
                query_level="sentence",
                current_document_id="current",
            ),
            (),
        )
        index = ExemplarIndex.from_passages([make_passage("p1", "d1", vector=(1.0, 0.0))])
        self.assertEqual(
            index.retrieve(
                genre="technical_report",
                section_type="results",
                move="claim",
                query_vector=(1.0, 0.0),
                query_level="sentence",
                current_document_id="current",
                limit=0,
            ),
            (),
        )
        self.assertEqual(
            index.retrieve(
                genre="technical_report",
                section_type="methods",
                move="claim",
                query_vector=(1.0, 0.0),
                query_level="sentence",
                current_document_id="current",
            ),
            (),
        )

    def test_to_exemplar_conversion_matches_generation_exemplar(self):
        passage = make_passage(
            pid="doc_ext:s4",
            document_id="doc_ext",
            genre="technical_report",
            section_type="results",
            move="claim",
            level="sentence",
            text="Measured output rose by 12%.",
            vector=(1.0, 0.0),
        )
        index = ExemplarIndex.from_passages([passage])
        results = index.retrieve(
            genre="technical_report",
            section_type="results",
            move="claim",
            query_vector=(1.0, 0.0),
            query_level="sentence",
            current_document_id="current",
        )
        self.assertEqual(len(results), 1)
        self.assertIsInstance(results[0], RetrievedExemplar)
        exemplar = results[0].to_exemplar()
        self.assertIsInstance(exemplar, Exemplar)
        self.assertEqual(
            exemplar,
            Exemplar(
                id="doc_ext:s4",
                document_id="doc_ext",
                section_type="results",
                move="claim",
                text="Measured output rose by 12%.",
            ),
        )

    def test_retrieve_input_validation_refusals(self):
        index = ExemplarIndex.from_passages([make_passage("p1", "d1", vector=(1.0, 0.0))])
        base = dict(
            genre="technical_report",
            section_type="results",
            move="claim",
            query_vector=(1.0, 0.0),
            query_level="sentence",
            current_document_id="current",
        )
        for bad_limit in (-1, True, False, 1.5, "2", None):
            with self.subTest(limit=bad_limit), self.assertRaises(ValueError):
                index.retrieve(**base, limit=bad_limit)  # type: ignore[arg-type]

        for bad_cap in (0, -1, True, False, 1.5, "1"):
            with self.subTest(max_per_document=bad_cap), self.assertRaises(ValueError):
                index.retrieve(**base, max_per_document=bad_cap)  # type: ignore[arg-type]

        for bad_min in (True, False, math.nan, math.inf, -math.inf, "0.5", None):
            with self.subTest(min_similarity=bad_min), self.assertRaises(ValueError):
                index.retrieve(**base, min_similarity=bad_min)  # type: ignore[arg-type]

        for bad_vec in ((), (0.0, 0.0), (True, 1.0), (math.nan, 0.0), (1.0, 0.0, 0.0)):
            with self.subTest(query_vector=bad_vec), self.assertRaises(ValueError):
                index.retrieve(**{**base, "query_vector": bad_vec})  # type: ignore[arg-type]

        for field in ("genre", "section_type", "move", "query_level", "current_document_id"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                index.retrieve(**{**base, field: ""})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
