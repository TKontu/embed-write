"""Tests for TP-01 within-level topic overlay clustering and keyword labelling."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import random
import unittest
import analysis.topic_overlay as topic_overlay_mod

from analysis.signal_gates import SignalFlag, default_flags
from analysis.signals import Signal
from analysis.topic_overlay import (
    DEFAULT_MAX_ITER,
    DEFAULT_TOP_K_KEYWORDS,
    METHOD_REF,
    VALID_LEVELS,
    TopicAssignment,
    TopicCluster,
    TopicOverlay,
    TopicUnit,
    cluster_topics,
    emit_topic_signals,
)
from service.vectors import CrossLevelError


def _separable_units(level: str = "sentence") -> list[TopicUnit]:
    """Build synthetic cleanly separable 3-cluster units at a single level."""
    return [
        TopicUnit(
            node_id="u1",
            level=level,
            text="The reactor turbine coolant pressure rose during testing.",
            vector=(1.0, 0.05, 0.0),
        ),
        TopicUnit(
            node_id="u2",
            level=level,
            text="The turbine coolant valve and reactor core stabilized.",
            vector=(0.98, 0.1, 0.02),
        ),
        TopicUnit(
            node_id="u3",
            level=level,
            text="The botanical orchard harvest yielded crisp apples.",
            vector=(0.0, 1.0, 0.05),
        ),
        TopicUnit(
            node_id="u4",
            level=level,
            text="Orchard irrigation improved botanical blossom growth.",
            vector=(0.05, 0.99, 0.0),
        ),
        TopicUnit(
            node_id="u5",
            level=level,
            text="The orbital telescope captured distant nebula spectra.",
            vector=(0.0, 0.05, 1.0),
        ),
        TopicUnit(
            node_id="u6",
            level=level,
            text="Nebula photometry from the orbital mirror revealed dust.",
            vector=(0.02, 0.0, 0.98),
        ),
        TopicUnit(
            node_id="u7",
            level=level,
            text="Reactor coolant telemetry confirmed steady turbine output.",
            vector=(0.99, 0.0, 0.04),
        ),
    ]


class TestTopicOverlayConstantsAndDataclasses(unittest.TestCase):
    def test_constants(self) -> None:
        self.assertEqual(VALID_LEVELS, ("sentence", "block", "section"))
        self.assertEqual(METHOD_REF, "tp-01-topic-overlay")
        self.assertEqual(DEFAULT_MAX_ITER, 25)
        self.assertEqual(DEFAULT_TOP_K_KEYWORDS, 3)

    def test_topic_unit_stores_float_tuple(self) -> None:
        unit = TopicUnit("n1", "sentence", "hello world", [1, 2, 3])
        self.assertEqual(unit.vector, (1.0, 2.0, 3.0))
        self.assertIsInstance(unit.vector, tuple)

    def test_topic_unit_validation_refusals(self) -> None:
        with self.assertRaises(ValueError):
            TopicUnit("", "sentence", "text", (1.0, 0.0))
        with self.assertRaises(ValueError):
            TopicUnit("   ", "sentence", "text", (1.0, 0.0))
        with self.assertRaises(ValueError):
            TopicUnit("n1", "paragraph", "text", (1.0, 0.0))
        with self.assertRaises(ValueError):
            TopicUnit("n1", "sentence", "", (1.0, 0.0))
        with self.assertRaises(ValueError):
            TopicUnit("n1", "sentence", "   ", (1.0, 0.0))
        with self.assertRaises(ValueError):
            TopicUnit("n1", "sentence", "text", ())
        with self.assertRaises(ValueError):
            TopicUnit("n1", "sentence", "text", (0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            TopicUnit("n1", "sentence", "text", (1.0, math.nan))
        with self.assertRaises(ValueError):
            TopicUnit("n1", "sentence", "text", (1.0, math.inf))
        with self.assertRaises(ValueError):
            TopicUnit("n1", "sentence", "text", (1.0, -math.inf))
        with self.assertRaises(ValueError):
            TopicUnit("n1", "sentence", "text", (True, 1.0))
        with self.assertRaises(ValueError):
            TopicUnit("n1", "sentence", "text", "not-a-vector")  # type: ignore[arg-type]


class TestClusterTopics(unittest.TestCase):
    def test_within_level_clustering_all_levels(self) -> None:
        for level in ("sentence", "block", "section"):
            with self.subTest(level=level):
                units = _separable_units(level=level)
                overlay = cluster_topics(units, n_clusters=3, seed=7)
                self.assertEqual(overlay.level, level)
                self.assertEqual(len(overlay.clusters), 3)
                self.assertEqual(len(overlay.assignments), len(units))

                # Preserves input unit order in assignments
                self.assertEqual(
                    [a.node_id for a in overlay.assignments],
                    [u.node_id for u in units],
                )

                # Recovers exact separable groups
                groups = {frozenset(c.member_ids) for c in overlay.clusters}
                expected = {
                    frozenset({"u1", "u2", "u7"}),
                    frozenset({"u3", "u4"}),
                    frozenset({"u5", "u6"}),
                }
                self.assertEqual(groups, expected)

                # Canonical cluster ordering: (-len(member_ids), member_ids[0])
                self.assertEqual([c.cluster_id for c in overlay.clusters], [0, 1, 2])
                self.assertEqual(overlay.clusters[0].member_ids, ("u1", "u2", "u7"))
                self.assertEqual(overlay.clusters[1].member_ids, ("u3", "u4"))
                self.assertEqual(overlay.clusters[2].member_ids, ("u5", "u6"))

                # Similarity and confidence bounds
                for a in overlay.assignments:
                    self.assertEqual(a.level, level)
                    self.assertGreaterEqual(a.similarity, -1.0)
                    self.assertLessEqual(a.similarity, 1.0)
                    self.assertAlmostEqual(
                        a.confidence, max(0.0, min(1.0, a.similarity)), places=12
                    )
                    self.assertGreater(a.similarity, 0.95)

    def test_determinism_with_same_seed_and_generator_input(self) -> None:
        units = _separable_units("block")
        first = cluster_topics((u for u in units), n_clusters=3, seed=42)
        second = cluster_topics((u for u in units), n_clusters=3, seed=42)
        self.assertEqual(first, second)
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_edge_cases_single_cluster_and_singleton_clusters(self) -> None:
        units = _separable_units("sentence")[:4]
        single = cluster_topics(units, n_clusters=1, seed=0)
        self.assertEqual(len(single.clusters), 1)
        self.assertEqual(single.clusters[0].cluster_id, 0)
        self.assertEqual(single.clusters[0].member_ids, ("u1", "u2", "u3", "u4"))
        self.assertTrue(all(a.cluster_id == 0 for a in single.assignments))

        each = cluster_topics(units, n_clusters=len(units), seed=0)
        self.assertEqual(len(each.clusters), len(units))
        self.assertEqual(
            [c.member_ids for c in each.clusters],
            [("u1",), ("u2",), ("u3",), ("u4",)],
        )
        for a in each.assignments:
            self.assertAlmostEqual(a.similarity, 1.0, places=9)
            self.assertAlmostEqual(a.confidence, 1.0, places=9)

    def test_empty_cluster_recovery_with_duplicate_vectors(self) -> None:
        units = [
            TopicUnit("a", "sentence", "alpha quartz crystal", (1.0, 0.0)),
            TopicUnit("b", "sentence", "beta granite basalt", (1.0, 0.0)),
            TopicUnit("c", "sentence", "gamma feldspar mica", (0.0, 1.0)),
        ]
        overlay = cluster_topics(units, n_clusters=3, seed=0)
        self.assertEqual(len(overlay.clusters), 3)
        self.assertTrue(all(len(c.member_ids) == 1 for c in overlay.clusters))


class TestKeywordLabelling(unittest.TestCase):
    def test_distinctive_terms_outrank_shared_and_stopwords(self) -> None:
        units = [
            TopicUnit(
                "s1",
                "sentence",
                "The report discusses report glacier moraine glacier ice.",
                (1.0, 0.0),
            ),
            TopicUnit(
                "s2",
                "sentence",
                "The report discusses report glacier meltwater.",
                (0.99, 0.01),
            ),
            TopicUnit(
                "s3",
                "sentence",
                "The report discusses report volcano caldera volcano ash.",
                (0.0, 1.0),
            ),
            TopicUnit(
                "s4",
                "sentence",
                "The report discusses report volcano magma.",
                (0.01, 0.99),
            ),
        ]
        overlay = cluster_topics(units, n_clusters=2, top_k_keywords=2, seed=0)
        by_first_member = {c.member_ids[0]: c for c in overlay.clusters}
        c_glacier = by_first_member["s1"]
        c_volcano = by_first_member["s3"]

        # "report" and "discusses" appear in both clusters -> idf weight 0,
        # so distinctive terms outrank them.
        self.assertEqual(c_glacier.keywords[0], "glacier")
        self.assertNotIn("report", c_glacier.keywords)
        self.assertNotIn("the", c_glacier.keywords)
        self.assertEqual(c_glacier.label, ", ".join(c_glacier.keywords))

        self.assertEqual(c_volcano.keywords[0], "volcano")
        self.assertNotIn("report", c_volcano.keywords)
        self.assertEqual(c_volcano.label, ", ".join(c_volcano.keywords))

    def test_alphabetical_tie_breaking(self) -> None:
        units = [
            TopicUnit("a1", "block", "zebra mango apple", (1.0, 0.0)),
            TopicUnit("b1", "block", "delta gamma beta", (0.0, 1.0)),
        ]
        overlay = cluster_topics(units, n_clusters=2, top_k_keywords=2, seed=0)
        by_first = {c.member_ids[0]: c for c in overlay.clusters}
        self.assertEqual(by_first["a1"].keywords, ("apple", "mango"))
        self.assertEqual(by_first["a1"].label, "apple, mango")
        self.assertEqual(by_first["b1"].keywords, ("beta", "delta"))
        self.assertEqual(by_first["b1"].label, "beta, delta")

    def test_fallback_label_when_only_stopwords_or_numbers(self) -> None:
        units = [
            TopicUnit("x1", "sentence", "the and for 12345 in on to of", (1.0, 0.0)),
            TopicUnit("x2", "sentence", "99999 a b is are was were", (0.0, 1.0)),
        ]
        overlay = cluster_topics(units, n_clusters=2, seed=0)
        for cluster in overlay.clusters:
            self.assertEqual(cluster.keywords, ())
            self.assertEqual(cluster.label, f"topic-{cluster.cluster_id}")
        for assignment in overlay.assignments:
            self.assertEqual(assignment.keywords, ())
            self.assertEqual(assignment.label, f"topic-{assignment.cluster_id}")


class TestInvariantI2CrossLevel(unittest.TestCase):
    def test_mixed_levels_raise_cross_level_error(self) -> None:
        pairs = [
            ("sentence", "block"),
            ("block", "section"),
            ("sentence", "section"),
        ]
        for level_a, level_b in pairs:
            with self.subTest(level_a=level_a, level_b=level_b):
                units = [
                    TopicUnit("u1", level_a, "alpha topic", (1.0, 0.0)),
                    TopicUnit("u2", level_b, "beta topic", (0.0, 1.0)),
                ]
                with self.assertRaises(CrossLevelError):
                    cluster_topics(units, n_clusters=2, seed=0)


class TestSerializationRoundTrip(unittest.TestCase):
    def test_to_dict_from_dict_json_round_trip(self) -> None:
        overlay = cluster_topics(_separable_units("section"), n_clusters=3, seed=3)
        payload = overlay.to_dict()
        encoded = json.dumps(payload)
        decoded = json.loads(encoded)
        restored = TopicOverlay.from_dict(decoded)
        self.assertEqual(restored, overlay)

    def test_from_dict_refuses_malformed_payloads(self) -> None:
        overlay = cluster_topics(_separable_units("sentence"), n_clusters=2, seed=1)
        base = overlay.to_dict()

        with self.assertRaises(ValueError):
            TopicOverlay.from_dict("not-a-mapping")  # type: ignore[arg-type]

        # Missing top-level key
        bad_missing = dict(base)
        del bad_missing["clusters"]
        with self.assertRaises(ValueError):
            TopicOverlay.from_dict(bad_missing)

        # Extra top-level key
        bad_extra = dict(base)
        bad_extra["overall_score"] = 0.9
        with self.assertRaises(ValueError):
            TopicOverlay.from_dict(bad_extra)

        # Bad level
        bad_level = dict(base)
        bad_level["level"] = "document"
        with self.assertRaises(ValueError):
            TopicOverlay.from_dict(bad_level)

        # Empty clusters
        bad_empty_clusters = dict(base)
        bad_empty_clusters["clusters"] = []
        with self.assertRaises(ValueError):
            TopicOverlay.from_dict(bad_empty_clusters)

        # Malformed cluster entry (extra key)
        bad_cluster = json.loads(json.dumps(base))
        bad_cluster["clusters"][0]["unexpected"] = 1
        with self.assertRaises(ValueError):
            TopicOverlay.from_dict(bad_cluster)

        # Non-unit centroid
        bad_centroid = json.loads(json.dumps(base))
        bad_centroid["clusters"][0]["centroid"] = [3.0, 4.0, 0.0]
        with self.assertRaises(ValueError):
            TopicOverlay.from_dict(bad_centroid)

        # Malformed assignment (similarity out of range)
        bad_sim = json.loads(json.dumps(base))
        bad_sim["assignments"][0]["similarity"] = 1.5
        with self.assertRaises(ValueError):
            TopicOverlay.from_dict(bad_sim)

        # Mismatched assignment cluster_id vs cluster member_ids
        bad_membership = json.loads(json.dumps(base))
        bad_membership["assignments"][0]["cluster_id"] = (
            1 - bad_membership["assignments"][0]["cluster_id"]
        )
        with self.assertRaises(ValueError):
            TopicOverlay.from_dict(bad_membership)


class TestEmitTopicSignals(unittest.TestCase):
    def test_default_flags_suppress_signals_invariant_i6(self) -> None:
        overlay = cluster_topics(_separable_units("sentence"), n_clusters=2, seed=0)
        self.assertFalse(default_flags()["topic"].enabled)
        signals = emit_topic_signals(overlay, computed_at="2026-12-15T10:00:00Z")
        self.assertEqual(signals, [])

        # Missing "topic" flag also returns []
        self.assertEqual(
            emit_topic_signals(
                overlay, computed_at="2026-12-15T10:00:00Z", flags={}
            ),
            [],
        )

    def test_enabled_flag_emits_provisional_topic_signals(self) -> None:
        overlay = cluster_topics(_separable_units("block"), n_clusters=3, seed=0)
        flags = dict(default_flags())
        flags["topic"] = SignalFlag("topic", ("G-11",), enabled=True)

        signals = emit_topic_signals(
            overlay,
            computed_at="2026-12-15T10:00:00Z",
            flags=flags,
        )
        self.assertEqual(len(signals), len(overlay.assignments))
        for sig, assignment in zip(signals, overlay.assignments):
            self.assertIsInstance(sig, Signal)
            self.assertEqual(sig.node_id, assignment.node_id)
            self.assertEqual(sig.level, "block")
            self.assertEqual(sig.kind, "topic")
            self.assertEqual(sig.layer, "provisional")
            self.assertEqual(sig.method_ref, METHOD_REF)
            self.assertEqual(sig.computed_at, "2026-12-15T10:00:00Z")
            self.assertEqual(sig.confidence, assignment.confidence)
            self.assertEqual(
                sig.value,
                {
                    "cluster_id": assignment.cluster_id,
                    "label": assignment.label,
                    "keywords": list(assignment.keywords),
                    "similarity": assignment.similarity,
                },
            )

    def test_emit_topic_signals_validation(self) -> None:
        overlay = cluster_topics(_separable_units("sentence"), n_clusters=2, seed=0)
        with self.assertRaises(TypeError):
            emit_topic_signals("not-an-overlay", computed_at="2026-12-15T10:00:00Z")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            emit_topic_signals(overlay, computed_at="")
        with self.assertRaises(ValueError):
            emit_topic_signals(overlay, computed_at="   ")
        with self.assertRaises(ValueError):
            emit_topic_signals(overlay, computed_at="2026-12-15T10:00:00Z", method_ref="")
        with self.assertRaises(ValueError):
            emit_topic_signals(overlay, computed_at="2026-12-15T10:00:00Z", method_ref="  ")


class TestClusterTopicsValidationRefusals(unittest.TestCase):
    def test_empty_units(self) -> None:
        with self.assertRaises(ValueError):
            cluster_topics([], n_clusters=1)

    def test_non_topic_unit_element_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            cluster_topics(["not-a-unit"], n_clusters=1)  # type: ignore[list-item]

    def test_duplicate_node_id(self) -> None:
        units = [
            TopicUnit("dup", "sentence", "alpha", (1.0, 0.0)),
            TopicUnit("dup", "sentence", "beta", (0.0, 1.0)),
        ]
        with self.assertRaises(ValueError):
            cluster_topics(units, n_clusters=1)

    def test_dimension_mismatch(self) -> None:
        units = [
            TopicUnit("u1", "sentence", "alpha", (1.0, 0.0)),
            TopicUnit("u2", "sentence", "beta", (0.0, 1.0, 0.0)),
        ]
        with self.assertRaises(ValueError):
            cluster_topics(units, n_clusters=1)

    def test_invalid_hyperparameters(self) -> None:
        units = _separable_units("sentence")[:3]
        for bad_k in (0, -1, 4, True, False, 1.5):
            with self.subTest(n_clusters=bad_k):
                with self.assertRaises(ValueError):
                    cluster_topics(units, n_clusters=bad_k)  # type: ignore[arg-type]
        for bad_iter in (0, -5, True, 2.0):
            with self.subTest(max_iter=bad_iter):
                with self.assertRaises(ValueError):
                    cluster_topics(units, n_clusters=2, max_iter=bad_iter)  # type: ignore[arg-type]
        for bad_top_k in (0, -2, False, 3.0):
            with self.subTest(top_k_keywords=bad_top_k):
                with self.assertRaises(ValueError):
                    cluster_topics(units, n_clusters=2, top_k_keywords=bad_top_k)  # type: ignore[arg-type]
        for bad_seed in (True, False, 1.5, "0"):
            with self.subTest(seed=bad_seed):
                with self.assertRaises(ValueError):
                    cluster_topics(units, n_clusters=2, seed=bad_seed)  # type: ignore[arg-type]
        for bad_use_np in (0, 1, "yes", 1.0):
            with self.subTest(_use_numpy=bad_use_np):
                with self.assertRaises(ValueError):
                    cluster_topics(units, n_clusters=2, _use_numpy=bad_use_np)  # type: ignore[arg-type]


class TestVectorizedNumpyParity(unittest.TestCase):
    def test_i9_zero_top_level_numpy_import(self) -> None:
        source_path = Path(topic_overlay_mod.__file__).resolve()
        tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
        forbidden = {"numpy", "scipy", "sklearn", "torch", "transformers"}
        top_level_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_level_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_level_imports.add(node.module.split(".")[0])
        self.assertEqual(top_level_imports & forbidden, set())

    def test_numpy_and_stdlib_exact_parity_across_sizes_k_seeds(self) -> None:
        vocab = [
            "glacier", "moraine", "volcano", "caldera", "turbine", "coolant",
            "orchard", "botanical", "nebula", "telescope", "quantum", "lattice",
            "archive", "treaty", "syntax", "rhetoric", "spectra", "isotope",
        ]
        for n_units, dim, k_vals in ((12, 8, (1, 2, 3, 5)), (45, 32, (3, 5, 8))):
            rng = random.Random(1000 + n_units * 17 + dim)
            units: list[TopicUnit] = []
            for i in range(n_units):
                vec = tuple(rng.gauss(0.0, 1.0) for _ in range(dim))
                words = [vocab[(i * 3 + j) % len(vocab)] for j in range(4)]
                units.append(
                    TopicUnit(
                        node_id=f"u_{i:03d}",
                        level="sentence",
                        text=" ".join(words),
                        vector=vec,
                    )
                )
            for k in k_vals:
                for seed in (0, 7, 42):
                    with self.subTest(n_units=n_units, dim=dim, k=k, seed=seed):
                        ov_std = cluster_topics(
                            units, n_clusters=k, seed=seed, _use_numpy=False
                        )
                        ov_np = cluster_topics(
                            units, n_clusters=k, seed=seed, _use_numpy=True
                        )
                        self.assertEqual(ov_std.level, ov_np.level)
                        self.assertEqual(len(ov_std.clusters), len(ov_np.clusters))
                        for c_std, c_np in zip(ov_std.clusters, ov_np.clusters, strict=True):
                            self.assertEqual(c_std.cluster_id, c_np.cluster_id)
                            self.assertEqual(c_std.member_ids, c_np.member_ids)
                            self.assertEqual(c_std.keywords, c_np.keywords)
                            self.assertEqual(c_std.label, c_np.label)
                            for x, y in zip(c_std.centroid, c_np.centroid, strict=True):
                                self.assertLessEqual(abs(x - y), 1e-12)
                        for a_std, a_np in zip(
                            ov_std.assignments, ov_np.assignments, strict=True
                        ):
                            self.assertEqual(a_std.node_id, a_np.node_id)
                            self.assertEqual(a_std.cluster_id, a_np.cluster_id)
                            self.assertEqual(a_std.keywords, a_np.keywords)
                            self.assertEqual(a_std.label, a_np.label)
                            self.assertLessEqual(
                                abs(a_std.similarity - a_np.similarity), 1e-12
                            )
                            self.assertLessEqual(
                                abs(a_std.confidence - a_np.confidence), 1e-12
                            )

    def test_numpy_and_stdlib_parity_ties_and_empty_cluster_recovery(self) -> None:
        # Exact duplicate vectors + orthogonal tie vectors
        units = [
            TopicUnit("a", "sentence", "alpha quartz crystal", (1.0, 0.0, 0.0)),
            TopicUnit("b", "sentence", "beta granite basalt", (1.0, 0.0, 0.0)),
            TopicUnit("c", "sentence", "gamma feldspar mica", (0.0, 1.0, 0.0)),
            TopicUnit("d", "sentence", "delta obsidian pumice", (1.0, 1.0, 0.0)),
            TopicUnit("e", "sentence", "epsilon slate shale", (0.0, 0.0, 1.0)),
        ]
        for k in (2, 3, 5):
            for seed in (0, 1, 2):
                with self.subTest(k=k, seed=seed):
                    ov_std = cluster_topics(
                        units, n_clusters=k, seed=seed, _use_numpy=False
                    )
                    ov_np = cluster_topics(
                        units, n_clusters=k, seed=seed, _use_numpy=True
                    )
                    self.assertEqual(
                        [a.cluster_id for a in ov_std.assignments],
                        [a.cluster_id for a in ov_np.assignments],
                    )
                    self.assertEqual(
                        [c.keywords for c in ov_std.clusters],
                        [c.keywords for c in ov_np.clusters],
                    )
                    for a_std, a_np in zip(ov_std.assignments, ov_np.assignments, strict=True):
                        self.assertLessEqual(abs(a_std.confidence - a_np.confidence), 1e-12)

    def test_numpy_path_enforces_i2_and_validation_refusals(self) -> None:
        mixed = [
            TopicUnit("u1", "sentence", "alpha topic", (1.0, 0.0)),
            TopicUnit("u2", "block", "beta topic", (0.0, 1.0)),
        ]
        with self.assertRaises(CrossLevelError):
            cluster_topics(mixed, n_clusters=2, seed=0, _use_numpy=True)

        dim_mismatch = [
            TopicUnit("u1", "sentence", "alpha", (1.0, 0.0)),
            TopicUnit("u2", "sentence", "beta", (0.0, 1.0, 0.0)),
        ]
        with self.assertRaises(ValueError):
            cluster_topics(dim_mismatch, n_clusters=1, seed=0, _use_numpy=True)

        # Default _use_numpy=None runs cleanly and matches stdlib
        units = _separable_units("sentence")
        ov_default = cluster_topics(units, n_clusters=3, seed=7)
        ov_std = cluster_topics(units, n_clusters=3, seed=7, _use_numpy=False)
        self.assertEqual(
            [a.cluster_id for a in ov_default.assignments],
            [a.cluster_id for a in ov_std.assignments],
        )


if __name__ == "__main__":
    unittest.main()
