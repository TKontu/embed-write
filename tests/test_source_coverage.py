"""Unit tests for D-192 Priority 3 source-coverage / omission check library."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import unittest
from typing import Any
from unittest import mock

from analysis.entailment import (
    EntailmentResult,
    LABEL_CONTRADICTS,
    LABEL_ENTAILS,
    LABEL_NEUTRAL,
)
from analysis.signals import lint_non_directive_label
from analysis.source_coverage import (
    CandidateMatch,
    DEFAULT_SOURCE_COVERAGE_FLAG,
    DraftUnit,
    LAYER_CONFIRMED,
    LAYER_PROVISIONAL,
    METHOD_REF_RETRIEVAL_ONLY,
    METHOD_REF_SOURCE_COVERAGE,
    OBSERVATION_ADDRESSED,
    OBSERVATION_PARTIAL,
    OBSERVATION_UNADDRESSED,
    SourceCoverageItem,
    SourceCoverageReport,
    SourceFact,
    _top_k_matches_numpy,
    _top_k_matches_stdlib,
    _try_import_numpy,
    check_source_coverage,
    from_source_item,
)
from service.source_items import Provenance, SourceItem
from service.vectors import CrossLevelError


def _unit(node_id: str, vec: tuple[float, ...], *, section_id: str = "sec-1",
          text: str = "Draft sentence.", level: str = "sentence") -> DraftUnit:
    return DraftUnit(
        node_id=node_id,
        section_id=section_id,
        text=text,
        vector=vec,
        level=level,
    )


def _fact(fact_id: str, vec: tuple[float, ...], *, text: str = "Source fact.",
          level: str = "sentence", category: str = "note",
          source_ref: str = "brief.md") -> SourceFact:
    return SourceFact(
        fact_id=fact_id,
        text=text,
        vector=vec,
        level=level,
        category=category,
        source_ref=source_ref,
    )


class TestTopKRetrievalAndParity(unittest.TestCase):
    """Top-k cosine retrieval ranking, tie-breaking, and NumPy/stdlib parity."""

    def test_top_3_ranking_and_deterministic_tie_break(self) -> None:
        draft = [
            _unit("n-c", (1.0, 0.0, 0.0), text="Draft C"),
            _unit("n-a", (1.0, 0.0, 0.0), text="Draft A"),
            _unit("n-b", (0.8, 0.6, 0.0), text="Draft B"),
            _unit("n-d", (0.0, 1.0, 0.0), text="Draft D"),
        ]
        facts = [_fact("f-1", (1.0, 0.0, 0.0), text="Fact 1")]
        report = check_source_coverage(facts, draft, top_k=3)
        self.assertEqual(len(report.items), 1)
        matches = report.items[0].top_matches
        self.assertEqual(len(matches), 3)
        # Tied at cosine=1.0: n-a must come before n-c, then n-b (0.8).
        self.assertEqual([m.node_id for m in matches], ["n-a", "n-c", "n-b"])
        self.assertAlmostEqual(matches[0].cosine_similarity, 1.0, places=12)
        self.assertAlmostEqual(matches[1].cosine_similarity, 1.0, places=12)
        self.assertAlmostEqual(matches[2].cosine_similarity, 0.8, places=12)

    def test_numpy_and_stdlib_parity(self) -> None:
        np = _try_import_numpy()
        if np is None:
            self.skipTest("numpy not installed in environment")

        # Non-trivial 8-d vectors including large/small scales.
        raw_drafts = [
            _unit("d1", (1e150, 2e150, -3e150, 4e150, 0.5e150, -1e150, 2e150, 1e150)),
            _unit("d2", (1e-150, -2e-150, 3e-150, 1e-150, 4e-150, 0.5e-150, -1e-150, 2e-150)),
            _unit("d3", (0.2, 0.4, 0.6, 0.8, -0.2, -0.4, 0.1, 0.3)),
            _unit("d4", (-0.5, 0.3, 0.7, -0.1, 0.9, 0.2, -0.4, 0.6)),
            _unit("d5", (0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1)),
        ]
        query = (0.3, -0.7, 0.2, 0.5, 0.8, -0.1, 0.4, -0.6)

        from analysis.source_coverage import _normalize_vector

        norm_drafts = tuple(_normalize_vector(u.vector) for u in raw_drafts)
        norm_query = _normalize_vector(query)
        matrix = np.asarray(norm_drafts, dtype=np.float64)

        stdlib_matches = _top_k_matches_stdlib(norm_query, raw_drafts, norm_drafts, top_k=4)
        numpy_matches = _top_k_matches_numpy(norm_query, raw_drafts, matrix, top_k=4, np=np)

        self.assertEqual(
            [m.node_id for m in stdlib_matches],
            [m.node_id for m in numpy_matches],
        )
        for sm, nm in zip(stdlib_matches, numpy_matches):
            self.assertLessEqual(abs(sm.cosine_similarity - nm.cosine_similarity), 1e-12)


class TestDirectionalEntailmentAndClassification(unittest.TestCase):
    """Retrieval-only vs NLI-confirmed classification and directional argument order."""

    def test_retrieval_only_classification_bands(self) -> None:
        draft = [_unit("d1", (1.0, 0.0), text="Draft alpha.")]
        facts = [
            _fact("f-addr", (1.0, 0.0), text="Addressed fact"),       # cos = 1.0 >= 0.55
            _fact("f-part", (0.45, math.sqrt(1 - 0.45**2)), text="Partial fact"),  # cos = 0.45 in [0.35, 0.55)
            _fact("f-unad", (0.0, 1.0), text="Unaddressed fact"),     # cos = 0.0 < 0.35
        ]
        report = check_source_coverage(
            facts,
            draft,
            similarity_threshold=0.55,
            partial_similarity_threshold=0.35,
        )
        self.assertEqual(report.layer, LAYER_PROVISIONAL)
        self.assertEqual(report.method_ref, METHOD_REF_RETRIEVAL_ONLY)
        self.assertIsNone(report.entailment_threshold)
        self.assertEqual(report.total_facts, 3)
        self.assertEqual(report.total_draft_units, 1)
        self.assertEqual(report.addressed_count, 1)
        self.assertEqual(report.partial_count, 1)
        self.assertEqual(report.unaddressed_count, 1)
        self.assertEqual([i.fact_id for i in report.unaddressed], ["f-unad"])

        by_id = {i.fact_id: i for i in report.items}
        self.assertEqual(by_id["f-addr"].observation, OBSERVATION_ADDRESSED)
        self.assertEqual(by_id["f-part"].observation, OBSERVATION_PARTIAL)
        self.assertEqual(by_id["f-unad"].observation, OBSERVATION_UNADDRESSED)
        for item in report.items:
            self.assertEqual(item.layer, LAYER_PROVISIONAL)
            self.assertEqual(item.method_ref, METHOD_REF_RETRIEVAL_ONLY)
            self.assertIsNone(item.best_entailment)
            self.assertGreaterEqual(item.confidence, 0.0)
            self.assertLessEqual(item.confidence, 1.0)

    def test_entailment_argument_order_and_float_return(self) -> None:
        calls: list[tuple[str, str]] = []
        draft = [
            _unit("d1", (1.0, 0.0), text="PREMISE_DRAFT_1"),
            _unit("d2", (0.9, 0.1), text="PREMISE_DRAFT_2"),
        ]
        facts = [
            _fact("f1", (1.0, 0.0), text="HYPOTHESIS_FACT_1"),
            _fact("f2", (1.0, 0.0), text="HYPOTHESIS_FACT_2"),
            _fact("f3", (1.0, 0.0), text="HYPOTHESIS_FACT_3"),
        ]

        def fake_nli(premise: str, hypothesis: str) -> float:
            calls.append((premise, hypothesis))
            if hypothesis == "HYPOTHESIS_FACT_1":
                return 0.85 if premise == "PREMISE_DRAFT_1" else 0.10
            if hypothesis == "HYPOTHESIS_FACT_2":
                return 0.45
            return 0.12

        report = check_source_coverage(
            facts,
            draft,
            top_k=2,
            entailment_fn=fake_nli,
            entailment_threshold=0.60,
            partial_entailment_threshold=0.35,
        )
        # Verify premise=draft_sentence, hypothesis=input_fact!
        self.assertIn(("PREMISE_DRAFT_1", "HYPOTHESIS_FACT_1"), calls)
        self.assertIn(("PREMISE_DRAFT_2", "HYPOTHESIS_FACT_1"), calls)
        for premise, hypothesis in calls:
            self.assertTrue(premise.startswith("PREMISE_DRAFT_"))
            self.assertTrue(hypothesis.startswith("HYPOTHESIS_FACT_"))

        self.assertEqual(report.layer, LAYER_CONFIRMED)
        self.assertEqual(report.method_ref, METHOD_REF_SOURCE_COVERAGE)
        self.assertEqual(report.entailment_threshold, 0.60)
        by_id = {i.fact_id: i for i in report.items}
        self.assertEqual(by_id["f1"].observation, OBSERVATION_ADDRESSED)
        self.assertAlmostEqual(by_id["f1"].best_entailment, 0.85)
        self.assertEqual(by_id["f2"].observation, OBSERVATION_PARTIAL)
        self.assertAlmostEqual(by_id["f2"].best_entailment, 0.45)
        self.assertEqual(by_id["f3"].observation, OBSERVATION_UNADDRESSED)
        self.assertAlmostEqual(by_id["f3"].best_entailment, 0.12)

    def test_entailment_result_object_return(self) -> None:
        draft = [_unit("d1", (1.0, 0.0), text="Sample draft sentence.")]
        facts = [
            _fact("f-ent", (1.0, 0.0), text="Entailed fact"),
            _fact("f-neu", (1.0, 0.0), text="Neutral fact"),
            _fact("f-con", (1.0, 0.0), text="Contradicted fact"),
        ]

        def nli_obj(premise: str, hypothesis: str) -> EntailmentResult:
            if hypothesis == "Entailed fact":
                return EntailmentResult(LABEL_ENTAILS, 0.82, 0.15, 0.03, "matches")
            if hypothesis == "Neutral fact":
                return EntailmentResult(LABEL_NEUTRAL, 0.40, 0.55, 0.05, "partial")
            return EntailmentResult(LABEL_CONTRADICTS, 0.05, 0.10, 0.85, "opposite")

        report = check_source_coverage(facts, draft, entailment_fn=nli_obj)
        by_id = {i.fact_id: i for i in report.items}
        self.assertEqual(by_id["f-ent"].observation, OBSERVATION_ADDRESSED)
        self.assertEqual(by_id["f-ent"].top_matches[0].entailment_verdict, LABEL_ENTAILS)
        self.assertEqual(by_id["f-neu"].observation, OBSERVATION_PARTIAL)
        self.assertEqual(by_id["f-neu"].top_matches[0].entailment_verdict, LABEL_NEUTRAL)
        self.assertEqual(by_id["f-con"].observation, OBSERVATION_UNADDRESSED)
        self.assertEqual(by_id["f-con"].top_matches[0].entailment_verdict, LABEL_CONTRADICTS)
        self.assertEqual(by_id["f-con"].best_entailment, 0.0)


class TestSourceItemAdapter(unittest.TestCase):
    """from_source_item adapter with a real service.source_items.SourceItem."""

    def test_from_source_item(self) -> None:
        item = SourceItem(
            id="src-001",
            type="measurement",
            content="Sample mass was 12.4 g.",
            units=("g",),
            provenance=Provenance(
                source="lab-notebook-01",
                locator="p. 14",
                recorded_by="analyst",
                recorded_at="2026-01-15",
            ),
        )
        fact = from_source_item(item, [0.6, 0.8], level="sentence")
        self.assertIsInstance(fact, SourceFact)
        self.assertEqual(fact.fact_id, "src-001")
        self.assertEqual(fact.text, "Sample mass was 12.4 g.")
        self.assertEqual(fact.category, "measurement")
        self.assertEqual(fact.source_ref, "lab-notebook-01")
        self.assertEqual(fact.level, "sentence")
        self.assertEqual(fact.vector, (0.6, 0.8))

    def test_from_source_item_rejects_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            from_source_item({"id": "x"}, [1.0, 0.0])  # type: ignore[arg-type]


class TestEdgeCasesAndValidation(unittest.TestCase):
    """Edge cases, streaming max_facts, I2 cross-level, and input validation."""

    def test_empty_draft_units_skips_entailment(self) -> None:
        called = False

        def should_not_run(p: str, h: str) -> float:
            nonlocal called
            called = True
            return 1.0

        facts = [_fact("f1", (1.0, 0.0)), _fact("f2", (0.0, 1.0))]
        report = check_source_coverage(facts, [], entailment_fn=should_not_run)
        self.assertFalse(called)
        self.assertEqual(report.total_facts, 2)
        self.assertEqual(report.total_draft_units, 0)
        self.assertEqual(report.unaddressed_count, 2)
        self.assertEqual(len(report.unaddressed), 2)
        for item in report.items:
            self.assertEqual(item.top_matches, ())
            self.assertEqual(item.best_similarity, 0.0)
            self.assertEqual(item.observation, OBSERVATION_UNADDRESSED)

    def test_empty_facts(self) -> None:
        draft = [_unit("d1", (1.0, 0.0))]
        report = check_source_coverage([], draft)
        self.assertEqual(report.items, ())
        self.assertEqual(report.unaddressed, ())
        self.assertEqual(report.total_facts, 0)
        self.assertEqual(report.total_draft_units, 1)
        self.assertEqual(report.unaddressed_count, 0)
        self.assertEqual(report.partial_count, 0)
        self.assertEqual(report.addressed_count, 0)

    def test_max_facts_cap_streams_iterable(self) -> None:
        yielded = 0

        def fact_gen():
            nonlocal yielded
            for i in range(100):
                yielded += 1
                yield _fact(f"f-{i}", (1.0, 0.0))

        report = check_source_coverage(fact_gen(), [_unit("d1", (1.0, 0.0))], max_facts=3)
        self.assertEqual(report.total_facts, 3)
        self.assertEqual(yielded, 3)

    def test_duplicate_ids_raise(self) -> None:
        draft = [_unit("d1", (1.0, 0.0)), _unit("d1", (0.0, 1.0))]
        with self.assertRaises(ValueError):
            check_source_coverage([_fact("f1", (1.0, 0.0))], draft)

        facts = [_fact("f1", (1.0, 0.0)), _fact("f1", (0.0, 1.0))]
        with self.assertRaises(ValueError):
            check_source_coverage(facts, [_unit("d1", (1.0, 0.0))])

    def test_cross_level_raises_cross_level_error(self) -> None:
        with self.assertRaises(CrossLevelError):
            check_source_coverage(
                [_fact("f1", (1.0, 0.0), level="sentence")],
                [_unit("d1", (1.0, 0.0), level="block")],
            )
        with self.assertRaises(CrossLevelError):
            check_source_coverage(
                [_fact("f1", (1.0, 0.0), level="sentence"), _fact("f2", (1.0, 0.0), level="section")],
                [],
            )
        with self.assertRaises(CrossLevelError):
            check_source_coverage(
                [],
                [_unit("d1", (1.0, 0.0), level="sentence"), _unit("d2", (1.0, 0.0), level="block")],
            )

    def test_invalid_vectors_and_dimensions(self) -> None:
        # Zero-norm
        with self.assertRaises(ValueError):
            _fact("f1", (0.0, 0.0))
        # Non-finite
        with self.assertRaises(ValueError):
            _unit("d1", (float("nan"), 1.0))
        with self.assertRaises(ValueError):
            _unit("d1", (float("inf"), 1.0))
        # Bool in vector
        with self.assertRaises(ValueError):
            _fact("f1", (True, 0.0))  # type: ignore[arg-type]
        # Empty vector
        with self.assertRaises(ValueError):
            _fact("f1", ())
        # Mismatched dimensions
        with self.assertRaises(ValueError):
            check_source_coverage(
                [_fact("f1", (1.0, 0.0))],
                [_unit("d1", (1.0, 0.0, 0.0))],
            )

    def test_invalid_parameters_and_entailment_return(self) -> None:
        draft = [_unit("d1", (1.0, 0.0))]
        facts = [_fact("f1", (1.0, 0.0))]
        with self.assertRaises(ValueError):
            check_source_coverage(facts, draft, top_k=0)
        with self.assertRaises(ValueError):
            check_source_coverage(facts, draft, top_k=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            check_source_coverage(facts, draft, similarity_threshold=0.3, partial_similarity_threshold=0.5)
        with self.assertRaises(ValueError):
            check_source_coverage(facts, draft, entailment_threshold=1.5)
        with self.assertRaises(ValueError):
            check_source_coverage(facts, draft, max_facts=0)
        with self.assertRaises(ValueError):
            check_source_coverage(facts, draft, max_facts=False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            check_source_coverage(facts, draft, entailment_fn=lambda p, h: True)  # type: ignore[arg-type, return-value]
        with self.assertRaises(ValueError):
            check_source_coverage(facts, draft, entailment_fn=lambda p, h: float("nan"))
        with self.assertRaises(ValueError):
            check_source_coverage(facts, draft, entailment_fn=lambda p, h: 1.2)


class TestInvariantsI4I6I8I9(unittest.TestCase):
    """Invariants I4, I6, I8/D-197, and I9."""

    def test_i6_flag_constant_and_unwired_registry(self) -> None:
        self.assertEqual(DEFAULT_SOURCE_COVERAGE_FLAG, "source_coverage")
        from analysis.signals import registered_kinds
        names = {k.name for k in registered_kinds()}
        self.assertNotIn("source_coverage", names)

    def test_i8_d197_labels_and_summary_dict_zero_raw_text_zero_scores(self) -> None:
        for const in (
            METHOD_REF_SOURCE_COVERAGE,
            METHOD_REF_RETRIEVAL_ONLY,
            OBSERVATION_UNADDRESSED,
            OBSERVATION_PARTIAL,
            OBSERVATION_ADDRESSED,
        ):
            lint_non_directive_label(const)

        secret_fact = "UNIQUE_PRIVATE_FACT_TOKEN_991"
        secret_draft = "UNIQUE_PRIVATE_DRAFT_TOKEN_882"
        report = check_source_coverage(
            [_fact("f1", (1.0, 0.0), text=secret_fact, source_ref="SECRET_REF_773")],
            [_unit("d1", (1.0, 0.0), text=secret_draft)],
        )
        for item in report.items:
            lint_non_directive_label(item.observation)
            lint_non_directive_label(item.method_ref)
            lint_non_directive_label(item.reason)
            payload = item.to_payload()
            json.dumps(payload)  # must be JSON-serializable
            for key in payload:
                self.assertNotIn("score", key.lower())
                self.assertNotIn("quality", key.lower())
                self.assertNotIn("coherence", key.lower())

        summary = report.to_summary_dict()
        serialized = json.dumps(summary)
        self.assertNotIn(secret_fact, serialized)
        self.assertNotIn(secret_draft, serialized)
        self.assertNotIn("SECRET_REF_773", serialized)
        for key in summary:
            self.assertNotIn("score", key.lower())
            self.assertNotIn("quality", key.lower())
            self.assertNotIn("coherence", key.lower())

    def test_i8_d197_dataclass_rejects_directive_label(self) -> None:
        with self.assertRaises(ValueError):
            SourceCoverageItem(
                fact_id="f1",
                category="note",
                source_ref="",
                fact_text="Fact.",
                observation=OBSERVATION_UNADDRESSED,
                top_matches=(),
                best_similarity=0.0,
                best_entailment=None,
                confidence=1.0,
                layer=LAYER_PROVISIONAL,
                method_ref=METHOD_REF_RETRIEVAL_ONLY,
                reason="rewrite this section immediately",
            )

    def test_i9_zero_heavy_ml_imports_on_load(self) -> None:
        code = (
            "import sys; import analysis.source_coverage; "
            "heavy = [m for m in ('torch', 'transformers', 'numpy') if m in sys.modules]; "
            "print(','.join(heavy))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), "")


class TestVectorizedNumPyFastPathAndParity(unittest.TestCase):
    """D-192 P3 lazy-NumPy vectorized validation/normalization/scoring and stdlib parity."""

    def test_end_to_end_parity_including_extreme_magnitudes(self) -> None:
        np = _try_import_numpy()
        if np is None:
            self.skipTest("numpy not installed in environment")

        raw_draft_vecs = [
            (1e200, 2e200, -3e200, 4e200, 0.5e200, -1e200, 2e200, 1e200),
            (1e-200, -2e-200, 3e-200, 1e-200, 4e-200, 0.5e-200, -1e-200, 2e-200),
            (0.2, 0.4, 0.6, 0.8, -0.2, -0.4, 0.1, 0.3),
            (-0.5, 0.3, 0.7, -0.1, 0.9, 0.2, -0.4, 0.6),
            (0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1),
        ]
        raw_fact_vecs = [
            (3e200, -7e200, 2e200, 5e200, 8e200, -1e200, 4e200, -6e200),
            (3e-200, 6e-200, -9e-200, 12e-200, 1.5e-200, -3e-200, 6e-200, 3e-200),
            (0.3, -0.7, 0.2, 0.5, 0.8, -0.1, 0.4, -0.6),
        ]

        # NumPy path using ndarray inputs directly (zero Python float conversion).
        np_drafts = [
            _unit(f"d{i}", np.asarray(v, dtype=np.float64))
            for i, v in enumerate(raw_draft_vecs)
        ]
        np_facts = [
            _fact(f"f{i}", np.asarray(v, dtype=np.float64))
            for i, v in enumerate(raw_fact_vecs)
        ]
        np_report = check_source_coverage(np_facts, np_drafts, top_k=4)

        # Pure-stdlib fallback path via monkeypatching _try_import_numpy -> None.
        with mock.patch("analysis.source_coverage._try_import_numpy", return_value=None):
            std_drafts = [_unit(f"d{i}", v) for i, v in enumerate(raw_draft_vecs)]
            std_facts = [_fact(f"f{i}", v) for i, v in enumerate(raw_fact_vecs)]
            std_report = check_source_coverage(std_facts, std_drafts, top_k=4)

        self.assertEqual(np_report.total_facts, std_report.total_facts)
        self.assertEqual(np_report.total_draft_units, std_report.total_draft_units)
        self.assertEqual(np_report.unaddressed_count, std_report.unaddressed_count)
        self.assertEqual(np_report.partial_count, std_report.partial_count)
        self.assertEqual(np_report.addressed_count, std_report.addressed_count)

        for ni, si in zip(np_report.items, std_report.items):
            self.assertEqual(ni.fact_id, si.fact_id)
            self.assertEqual(ni.observation, si.observation)
            self.assertLessEqual(abs(ni.best_similarity - si.best_similarity), 1e-12)
            self.assertEqual(
                [m.node_id for m in ni.top_matches],
                [m.node_id for m in si.top_matches],
            )
            for nm, sm in zip(ni.top_matches, si.top_matches):
                self.assertLessEqual(
                    abs(nm.cosine_similarity - sm.cosine_similarity), 1e-12
                )

    def test_ndarray_vector_immutability_and_sequence_compat(self) -> None:
        np = _try_import_numpy()
        if np is None:
            self.skipTest("numpy not installed in environment")

        src = np.array([0.6, 0.8], dtype=np.float32)
        unit = _unit("d1", src)
        # Mutating caller's source array must not mutate unit.vector.
        src[0] = 999.0
        self.assertEqual(len(unit.vector), 2)
        self.assertAlmostEqual(unit.vector[0], 0.6, places=6)
        self.assertAlmostEqual(unit.vector[1], 0.8, places=6)
        self.assertEqual(tuple(round(x, 6) for x in unit.vector), (0.6, 0.8))

        fact = _fact("f1", np.array([0.6, 0.8], dtype=np.float64))
        self.assertEqual(fact.vector, (0.6, 0.8))
        self.assertEqual(hash(fact), hash(_fact("f1", (0.6, 0.8))))

    def test_validation_parity_numpy_and_stdlib(self) -> None:
        np = _try_import_numpy()
        if np is None:
            self.skipTest("numpy not installed in environment")

        bad_python_inputs: list[Any] = [
            [True, 1.0],
            [1.0, False],
            (True, False),
            [float("nan"), 1.0],
            [float("inf"), 1.0],
            [float("-inf"), 1.0],
            [0.0, 0.0],
            [],
            (),
            "123",
            b"123",
            [1.0, "2.0"],
            [1.0, None],
            [[1.0], [2.0]],
        ]
        bad_numpy_inputs: list[Any] = [
            np.array([True, False]),
            np.array([1.0, True], dtype=object),
            [np.bool_(True), 1.0],
            np.array([float("nan"), 1.0]),
            np.array([float("inf"), 1.0]),
            np.zeros(4, dtype=np.float64),
            np.array([], dtype=np.float64),
            np.array(["1.0", "2.0"]),
            np.ones((2, 2), dtype=np.float64),
            np.array(1.0),
        ]

        # NumPy path rejects all bad Python and NumPy inputs with ValueError.
        for bad in bad_python_inputs + bad_numpy_inputs:
            with self.subTest(path="numpy", bad=repr(bad)):
                with self.assertRaises(ValueError):
                    _fact("f-bad", bad)
                with self.assertRaises(ValueError):
                    _unit("d-bad", bad)

        # Stdlib path rejects all bad Python inputs with identical ValueError.
        with mock.patch("analysis.source_coverage._try_import_numpy", return_value=None):
            for bad in bad_python_inputs:
                with self.subTest(path="stdlib", bad=repr(bad)):
                    with self.assertRaises(ValueError):
                        _fact("f-bad", bad)
                    with self.assertRaises(ValueError):
                        _unit("d-bad", bad)

    def test_scale_200_drafts_20_facts_1024_dim_parity(self) -> None:
        np = _try_import_numpy()
        if np is None:
            self.skipTest("numpy not installed in environment")

        rng = np.random.default_rng(192313)
        draft_mat = rng.standard_normal((200, 1024), dtype=np.float64)
        fact_mat = rng.standard_normal((20, 1024), dtype=np.float64)

        np_drafts = [_unit(f"d-{i:03d}", draft_mat[i]) for i in range(200)]
        np_facts = [_fact(f"f-{i:02d}", fact_mat[i]) for i in range(20)]
        np_report = check_source_coverage(np_facts, np_drafts, top_k=3)

        # Compare against pure-stdlib fallback on the same 200x1024 + 20x1024 data.
        draft_tuples = [tuple(row.tolist()) for row in draft_mat]
        fact_tuples = [tuple(row.tolist()) for row in fact_mat]
        with mock.patch("analysis.source_coverage._try_import_numpy", return_value=None):
            std_drafts = [_unit(f"d-{i:03d}", draft_tuples[i]) for i in range(200)]
            std_facts = [_fact(f"f-{i:02d}", fact_tuples[i]) for i in range(20)]
            std_report = check_source_coverage(std_facts, std_drafts, top_k=3)

        self.assertEqual(np_report.total_facts, 20)
        self.assertEqual(np_report.total_draft_units, 200)
        self.assertEqual(np_report.addressed_count, std_report.addressed_count)
        self.assertEqual(np_report.partial_count, std_report.partial_count)
        self.assertEqual(np_report.unaddressed_count, std_report.unaddressed_count)

        for ni, si in zip(np_report.items, std_report.items):
            self.assertEqual(ni.observation, si.observation)
            self.assertEqual(
                [m.node_id for m in ni.top_matches],
                [m.node_id for m in si.top_matches],
            )
            self.assertLessEqual(abs(ni.best_similarity - si.best_similarity), 1e-12)
            for nm, sm in zip(ni.top_matches, si.top_matches):
                self.assertLessEqual(
                    abs(nm.cosine_similarity - sm.cosine_similarity), 1e-12
                )

    def test_score_batch_called_once_and_matches_per_pair_exactly(self) -> None:
        drafts = [
            _unit("d1", (1.0, 0.0, 0.0), text="Optical interferometers measured axial displacement."),
            _unit("d2", (0.0, 1.0, 0.0), text="Acoustic dampers isolated floor vibration."),
            _unit("d3", (0.0, 0.0, 1.0), text="Power dissipation scaled with coil current."),
        ]
        facts = [
            _fact("f1", (0.98, 0.20, 0.0), text="Optical interferometers measured axial displacement."),
            _fact("f2", (0.10, 0.99, 0.0), text="Helium spectrometry verified vacuum leak rates."),
            _fact("f3", (0.0, 0.15, 0.98), text="Power dissipation scaled with coil current."),
        ]

        def score_pair(draft_text: str, fact_text: str) -> EntailmentResult:
            if draft_text == fact_text:
                return EntailmentResult(LABEL_ENTAILS, 0.92, 0.06, 0.02)
            if "Acoustic" in draft_text and "Helium" in fact_text:
                return EntailmentResult(LABEL_NEUTRAL, 0.45, 0.50, 0.05)
            return EntailmentResult(LABEL_NEUTRAL, 0.08, 0.85, 0.07)

        # Plain lambda (no score_batch) baseline
        per_pair_calls: list[tuple[str, str]] = []
        plain_fn = lambda d, f: (per_pair_calls.append((d, f)), score_pair(d, f))[1]
        expected = check_source_coverage(facts, drafts, top_k=2, entailment_fn=plain_fn)
        self.assertEqual(len(per_pair_calls), 6)  # 3 facts * top_k=2

        # Batched scorer: single-pair __call__ must NOT be invoked when score_batch exists
        batch_calls: list[list[tuple[str, str]]] = []

        class BatchedEntailment:
            def __call__(self, d: str, f: str) -> EntailmentResult:
                raise AssertionError("per-pair __call__ must not be used when score_batch exists")

            def score_batch(self, pairs: list[tuple[str, str]]) -> list[EntailmentResult]:
                batch_calls.append(list(pairs))
                return [score_pair(d, f) for d, f in pairs]

        batched = check_source_coverage(facts, drafts, top_k=2, entailment_fn=BatchedEntailment())
        self.assertEqual(len(batch_calls), 1)
        self.assertEqual(batch_calls[0], per_pair_calls)
        self.assertEqual(batched, expected)

        # Fail-closed when score_batch returns mismatched length
        class BadLenEntailment:
            def __call__(self, d: str, f: str) -> EntailmentResult:
                return score_pair(d, f)

            def score_batch(self, pairs: list[tuple[str, str]]) -> list[EntailmentResult]:
                return []

        with self.assertRaises(ValueError):
            check_source_coverage(facts, drafts, top_k=2, entailment_fn=BadLenEntailment())


class TestSp04NumericDiffInSourceCoverage(unittest.TestCase):
    """SP-04 numeric diff via analysis.numbers.check_consistency in source_coverage."""

    def test_matching_numbers_stay_addressed_with_empty_numeric_mismatches(self) -> None:
        draft = [
            _unit("d1", (1.0, 0.0), text="The target dosage was 250 mg per day."),
            _unit("d2", (0.0, 1.0), text="The sample mass measured 0.25 g after drying."),
        ]
        facts = [
            _fact("f1", (1.0, 0.0), text="The target dosage was 250 mg per day."),
            _fact("f2", (0.0, 1.0), text="The sample mass measured 250 mg after drying."),
        ]
        report = check_source_coverage(facts, draft, similarity_threshold=0.55)
        self.assertEqual(report.addressed_count, 2)
        self.assertEqual(report.partial_count, 0)
        self.assertEqual(report.unaddressed_count, 0)
        for item in report.items:
            self.assertEqual(item.observation, OBSERVATION_ADDRESSED)
            self.assertEqual(item.numeric_mismatches, ())
            payload = item.to_payload()
            self.assertEqual(payload["numeric_mismatches"], [])
            self.assertEqual(item.to_dict(), payload)

    def test_mismatched_numbers_downgrade_addressed_to_partial_retrieval_and_entailment(self) -> None:
        draft = [
            _unit("d1", (1.0, 0.0), text="The target dosage was 300 mg per day."),
            _unit("d2", (0.0, 1.0), text="Thermal efficiency rose by 12% across cycles."),
        ]
        facts = [
            _fact("f1", (1.0, 0.0), text="The target dosage was 250 mg per day."),
            _fact("f2", (0.0, 1.0), text="Thermal efficiency rose by 18% across cycles."),
        ]

        # Retrieval-only path (high cosine = 1.0)
        ret_report = check_source_coverage(facts, draft, similarity_threshold=0.55)
        self.assertEqual(ret_report.addressed_count, 0)
        self.assertEqual(ret_report.partial_count, 2)
        self.assertEqual(ret_report.unaddressed_count, 0)
        for item in ret_report.items:
            self.assertEqual(item.observation, OBSERVATION_PARTIAL)
            self.assertGreaterEqual(len(item.numeric_mismatches), 1)
            lint_non_directive_label(item.reason)
            mismatch = item.numeric_mismatches[0]
            self.assertIn("claim_quantity", mismatch)
            self.assertIn("source_quantity", mismatch)
            self.assertIn("reason", mismatch)
            self.assertIn("draft_node_id", mismatch)
            lint_non_directive_label(str(mismatch["reason"]))
            payload = item.to_payload()
            self.assertEqual(payload["numeric_mismatches"], list(item.numeric_mismatches))

        by_id = {item.fact_id: item for item in ret_report.items}
        self.assertEqual(by_id["f1"].numeric_mismatches[0]["claim_quantity"], "300 mg")
        self.assertEqual(by_id["f1"].numeric_mismatches[0]["source_quantity"], "250 mg")
        self.assertEqual(by_id["f1"].numeric_mismatches[0]["draft_node_id"], "d1")
        self.assertEqual(by_id["f2"].numeric_mismatches[0]["claim_quantity"], "12%")
        self.assertEqual(by_id["f2"].numeric_mismatches[0]["source_quantity"], "18%")
        self.assertEqual(by_id["f2"].numeric_mismatches[0]["draft_node_id"], "d2")

        # High-entailment NLI path (both per-pair and batched)
        def always_entails(_premise: str, _hypothesis: str) -> EntailmentResult:
            return EntailmentResult(LABEL_ENTAILS, 0.95, 0.03, 0.02)

        ent_report = check_source_coverage(
            facts, draft, entailment_fn=always_entails, entailment_threshold=0.60
        )
        self.assertEqual(ent_report.addressed_count, 0)
        self.assertEqual(ent_report.partial_count, 2)
        for item in ent_report.items:
            self.assertEqual(item.observation, OBSERVATION_PARTIAL)
            self.assertGreaterEqual(len(item.numeric_mismatches), 1)

        class BatchedAlwaysEntails:
            def __call__(self, _p: str, _h: str) -> EntailmentResult:
                raise AssertionError("score_batch expected")

            def score_batch(self, pairs: list[tuple[str, str]]) -> list[EntailmentResult]:
                return [EntailmentResult(LABEL_ENTAILS, 0.95, 0.03, 0.02) for _ in pairs]

        batched_report = check_source_coverage(
            facts, draft, entailment_fn=BatchedAlwaysEntails(), entailment_threshold=0.60
        )
        self.assertEqual(batched_report, ent_report)

    def test_clean_subprocess_i9_import_hygiene(self) -> None:
        code = (
            "import sys, analysis.source_coverage; "
            "heavy = {'torch', 'transformers', 'numpy', 'onnxruntime'} & set(sys.modules); "
            "assert not heavy, f'heavy imports leaked: {heavy}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main()
