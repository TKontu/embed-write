"""Offline unit tests for VF-04 register-fit check (R313/A382).

All tests run offline with zero network calls and zero skips, using synthetic
``GenreRegisterProfile`` fixtures built via ``analysis.register_profile.build_genre_profile``,
real ``VerificationPanel``/``AxisEntry`` (VF-07), real
``service.proposal_rerank.extract_register_fit``/``rerank_filtered`` (VF-09),
and ``scripts/lint_no_aggregate.py`` (VF-10).
"""

from __future__ import annotations

import dataclasses
import json
import math
import tempfile
import unittest
from pathlib import Path

from analysis.register_profile import (
    CrossLevelError,
    GenreRegisterProfile,
    StyleSample,
    build_genre_profile,
)
from scripts import lint_no_aggregate
from service.proposal_filter import FilteredCandidate, FilteredProposal
from service.proposal_rerank import (
    REGISTER_AXIS as RERANK_REGISTER_AXIS,
    extract_register_fit,
    rerank_filtered,
)
from service.register_fit_check import (
    G06_GATE,
    IMPLEMENTATION,
    METHOD_LINK,
    REGISTER_AXIS,
    RegisterFitComparison,
    compare_register_fit,
    register_fit_axis_entry,
)
from service.verify_panel import (
    ARCHITECTURE_ANCHOR,
    AxisEntry,
    VerificationPanel,
    build_panel,
)


def _build_dispersed_profile(
    *,
    genre: str = "report",
    level: str = "sentence",
    min_support: int = 3,
) -> GenreRegisterProfile:
    """Build a synthetic profile with non-zero dispersion (std_distance > 0)."""
    samples = [
        StyleSample("doc-1", genre, "claim", level, (1.0, 0.0, 0.0)),
        StyleSample("doc-2", genre, "claim", level, (0.95, 0.31, 0.0)),
        StyleSample("doc-3", genre, "claim", level, (0.90, -0.43, 0.0)),
        StyleSample("doc-4", genre, "evidence", level, (0.0, 1.0, 0.0)),
    ]
    return build_genre_profile(
        samples,
        genre=genre,
        level=level,
        min_support=min_support,
    )


def _build_zero_std_profile(
    *,
    genre: str = "report",
    level: str = "sentence",
    min_support: int = 2,
) -> GenreRegisterProfile:
    """Build a synthetic profile whose samples are identical (std_distance == 0)."""
    samples = [
        StyleSample("doc-1", genre, "claim", level, (1.0, 0.0, 0.0)),
        StyleSample("doc-2", genre, "claim", level, (1.0, 0.0, 0.0)),
    ]
    return build_genre_profile(
        samples,
        genre=genre,
        level=level,
        min_support=min_support,
    )


def _write_g06(directory: Path, verdict_line: str) -> Path:
    path = directory / f"{G06_GATE}.md"
    path.write_text(
        f"# Gate {G06_GATE}\n\n## Verdict\n\n{verdict_line}\n",
        encoding="utf-8",
    )
    return path


def _panel_with_register(entry: AxisEntry) -> VerificationPanel:
    base = build_panel("The rig weighs 5 kg.", "The rig weighs 5 kg.")
    axes = tuple(entry if ax.axis == REGISTER_AXIS else ax for ax in base.axes)
    return VerificationPanel(axes=axes, methods=base.methods)


class TestConstantsAndTypes(unittest.TestCase):
    def test_constants_match_contract(self) -> None:
        self.assertEqual(G06_GATE, "G-06")
        self.assertEqual(REGISTER_AXIS, "Register fit")
        self.assertEqual(REGISTER_AXIS, RERANK_REGISTER_AXIS)
        self.assertEqual(IMPLEMENTATION, "service/register_fit_check.py")
        self.assertEqual(METHOD_LINK, ARCHITECTURE_ANCHOR)


class TestCompareRegisterFit(unittest.TestCase):
    def test_candidate_closer_to_centroid(self) -> None:
        profile = _build_dispersed_profile()
        centroid = profile.profile_for("claim").centroid  # type: ignore[union-attr]
        original = (0.0, 1.0, 0.0)  # nearly orthogonal to claim centroid
        candidate = centroid  # exact centroid

        comp = compare_register_fit(
            profile,
            level="sentence",
            move="claim",
            original_vector=original,
            candidate_vector=candidate,
        )
        self.assertIsInstance(comp, RegisterFitComparison)
        assert comp is not None
        self.assertTrue(dataclasses.is_dataclass(comp))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            comp.delta = 0.0  # type: ignore[misc]

        self.assertEqual(comp.genre, "report")
        self.assertEqual(comp.move, "claim")
        self.assertEqual(comp.level, "sentence")
        self.assertGreater(comp.distance_before, comp.distance_after)
        self.assertAlmostEqual(comp.distance_after, 0.0, places=9)
        self.assertLess(comp.delta, 0.0)
        self.assertGreater(comp.improvement, 0.0)
        self.assertAlmostEqual(comp.delta, comp.distance_after - comp.distance_before, places=12)
        self.assertAlmostEqual(comp.improvement, comp.distance_before - comp.distance_after, places=12)
        self.assertAlmostEqual(comp.delta, -comp.improvement, places=12)
        self.assertIsNotNone(comp.z_distance_before)
        self.assertIsNotNone(comp.z_distance_after)
        assert comp.z_distance_before is not None and comp.z_distance_after is not None
        self.assertGreater(comp.z_distance_before, comp.z_distance_after)
        self.assertEqual(comp.document_support, 3)
        self.assertTrue(comp.sufficient_support)
        self.assertAlmostEqual(comp.confidence, 1.0, places=9)

    def test_candidate_farther_from_centroid(self) -> None:
        profile = _build_dispersed_profile()
        centroid = profile.profile_for("claim").centroid  # type: ignore[union-attr]

        comp = compare_register_fit(
            profile,
            level="sentence",
            move="claim",
            original_vector=centroid,
            candidate_vector=(0.0, 0.0, 1.0),
        )
        assert comp is not None
        self.assertLess(comp.distance_before, comp.distance_after)
        self.assertGreater(comp.delta, 0.0)
        self.assertLess(comp.improvement, 0.0)
        self.assertAlmostEqual(comp.delta, -comp.improvement, places=12)

    def test_identical_vectors_zero_delta_and_improvement(self) -> None:
        profile = _build_dispersed_profile()
        vec = (0.7, 0.7, 0.1)

        comp = compare_register_fit(
            profile,
            level="sentence",
            move="claim",
            original_vector=vec,
            candidate_vector=vec,
        )
        assert comp is not None
        self.assertEqual(comp.distance_before, comp.distance_after)
        self.assertEqual(comp.delta, 0.0)
        self.assertEqual(comp.improvement, 0.0)
        self.assertEqual(comp.z_distance_before, comp.z_distance_after)

    def test_low_support_and_zero_std_z_distance_none(self) -> None:
        profile = _build_zero_std_profile(min_support=5)
        comp = compare_register_fit(
            profile,
            level="sentence",
            move="claim",
            original_vector=(0.0, 1.0, 0.0),
            candidate_vector=(1.0, 0.0, 0.0),
        )
        assert comp is not None
        self.assertIsNone(comp.z_distance_before)
        self.assertIsNone(comp.z_distance_after)
        self.assertEqual(comp.document_support, 2)
        self.assertFalse(comp.sufficient_support)
        self.assertAlmostEqual(comp.confidence, 2 / 5, places=9)

    def test_to_dict_json_serializable_and_complete(self) -> None:
        profile = _build_dispersed_profile()
        comp = compare_register_fit(
            profile,
            level="sentence",
            move="claim",
            original_vector=(0.5, 0.5, 0.0),
            candidate_vector=(1.0, 0.0, 0.0),
        )
        assert comp is not None
        payload = comp.to_dict()
        expected_keys = {
            "genre",
            "move",
            "level",
            "distance_before",
            "distance_after",
            "delta",
            "improvement",
            "z_distance_before",
            "z_distance_after",
            "confidence",
            "document_support",
            "sufficient_support",
        }
        self.assertEqual(set(payload.keys()), expected_keys)
        encoded = json.dumps(payload)
        self.assertEqual(json.loads(encoded), payload)

    def test_unknown_move_returns_none(self) -> None:
        profile = _build_dispersed_profile()
        result = compare_register_fit(
            profile,
            level="sentence",
            move="nonexistent_move",
            original_vector=(1.0, 0.0, 0.0),
            candidate_vector=(0.0, 1.0, 0.0),
        )
        self.assertIsNone(result)


class TestRegisterFitAxisEntry(unittest.TestCase):
    def test_default_gate_blocks_emission_i6(self) -> None:
        profile = _build_dispersed_profile()
        entry = register_fit_axis_entry(
            profile,
            level="sentence",
            move="claim",
            original_vector=(0.0, 1.0, 0.0),
            candidate_vector=(1.0, 0.0, 0.0),
        )
        self.assertIsInstance(entry, AxisEntry)
        self.assertEqual(entry.axis, REGISTER_AXIS)
        self.assertEqual(entry.status, "not_available")
        self.assertIsNone(entry.value)
        self.assertIsNone(entry.confidence)
        self.assertEqual(entry.method_link, METHOD_LINK)
        self.assertEqual(entry.implementation, IMPLEMENTATION)
        self.assertEqual(entry.note, "gate G-06 has not passed (I6)")

    def test_gate_failed_or_missing_in_temp_dir_blocks_emission(self) -> None:
        profile = _build_dispersed_profile()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            entry_missing = register_fit_axis_entry(
                profile,
                level="sentence",
                move="claim",
                original_vector=(0.0, 1.0, 0.0),
                candidate_vector=(1.0, 0.0, 0.0),
                results_dir=tmp_path,
            )
            self.assertEqual(entry_missing.status, "not_available")
            self.assertIsNone(entry_missing.value)
            self.assertEqual(entry_missing.note, "gate G-06 has not passed (I6)")

            _write_g06(tmp_path, "failed — insufficient separation")
            entry_failed = register_fit_axis_entry(
                profile,
                level="sentence",
                move="claim",
                original_vector=(0.0, 1.0, 0.0),
                candidate_vector=(1.0, 0.0, 0.0),
                results_dir=tmp_path,
            )
            self.assertEqual(entry_failed.status, "not_available")
            self.assertIsNone(entry_failed.value)
            self.assertEqual(entry_failed.note, "gate G-06 has not passed (I6)")

    def test_gate_passed_in_temp_dir_emits_ok_entry(self) -> None:
        profile = _build_dispersed_profile()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _write_g06(tmp_path, "passed — register separation confirmed")
            entry = register_fit_axis_entry(
                profile,
                level="sentence",
                move="claim",
                original_vector=(0.0, 1.0, 0.0),
                candidate_vector=(1.0, 0.0, 0.0),
                results_dir=tmp_path,
            )
        self.assertEqual(entry.axis, REGISTER_AXIS)
        self.assertEqual(entry.status, "ok")
        self.assertEqual(entry.confidence, "1.0000")
        self.assertEqual(entry.method_link, METHOD_LINK)
        self.assertEqual(entry.implementation, IMPLEMENTATION)
        self.assertIsInstance(entry.value, dict)
        assert entry.value is not None
        for key in (
            "distance_before",
            "distance_after",
            "improvement",
            "delta",
            "z_distance_before",
            "z_distance_after",
            "genre",
            "move",
            "level",
            "document_support",
            "sufficient_support",
        ):
            self.assertIn(key, entry.value)
        self.assertGreater(entry.value["improvement"], 0.0)
        self.assertLess(entry.value["delta"], 0.0)

    def test_require_gate_false_emits_ok_without_passed_gate(self) -> None:
        profile = _build_dispersed_profile()
        entry = register_fit_axis_entry(
            profile,
            level="sentence",
            move="evidence",
            original_vector=(1.0, 0.0, 0.0),
            candidate_vector=(0.0, 1.0, 0.0),
            require_gate=False,
        )
        self.assertEqual(entry.status, "ok")
        self.assertEqual(entry.confidence, f"{1 / 3:.4f}")
        assert entry.value is not None
        self.assertEqual(entry.value["document_support"], 1)
        self.assertFalse(entry.value["sufficient_support"])

    def test_missing_profile_returns_not_available(self) -> None:
        entry = register_fit_axis_entry(
            None,
            level="sentence",
            move="claim",
            original_vector=(1.0, 0.0, 0.0),
            candidate_vector=(0.0, 1.0, 0.0),
            require_gate=False,
        )
        self.assertEqual(entry.axis, REGISTER_AXIS)
        self.assertEqual(entry.status, "not_available")
        self.assertIsNone(entry.value)
        self.assertIsNone(entry.confidence)
        self.assertEqual(entry.method_link, METHOD_LINK)
        self.assertEqual(entry.implementation, IMPLEMENTATION)
        self.assertIn("profile", entry.note.lower())

    def test_unknown_move_returns_not_available(self) -> None:
        profile = _build_dispersed_profile()
        entry = register_fit_axis_entry(
            profile,
            level="sentence",
            move="unseen_move",
            original_vector=(1.0, 0.0, 0.0),
            candidate_vector=(0.0, 1.0, 0.0),
            require_gate=False,
        )
        self.assertEqual(entry.axis, REGISTER_AXIS)
        self.assertEqual(entry.status, "not_available")
        self.assertIsNone(entry.value)
        self.assertIsNone(entry.confidence)
        self.assertEqual(entry.method_link, METHOD_LINK)
        self.assertEqual(entry.implementation, IMPLEMENTATION)
        self.assertIn("unseen_move", entry.note)


class TestInteropWithVerifyPanelAndRerank(unittest.TestCase):
    def test_extract_register_fit_and_rerank_filtered(self) -> None:
        profile = _build_zero_std_profile(min_support=2)
        original = (0.0, 1.0, 0.0)  # distance 1.0 from (1, 0, 0)

        # Candidate 0: farther (orthogonal/opposite-ish)
        entry_far = register_fit_axis_entry(
            profile,
            level="sentence",
            move="claim",
            original_vector=original,
            candidate_vector=(-0.5, 0.8660254, 0.0),
            node_id="cand-0",
            require_gate=False,
        )
        # Candidate 1: closest (exact centroid)
        entry_close = register_fit_axis_entry(
            profile,
            level="sentence",
            move="claim",
            original_vector=original,
            candidate_vector=(1.0, 0.0, 0.0),
            node_id="cand-1",
            require_gate=False,
        )
        # Candidate 2: medium distance
        entry_mid = register_fit_axis_entry(
            profile,
            level="sentence",
            move="claim",
            original_vector=original,
            candidate_vector=(0.70710678, 0.70710678, 0.0),
            node_id="cand-2",
            require_gate=False,
        )

        panels = [
            _panel_with_register(entry_far),
            _panel_with_register(entry_close),
            _panel_with_register(entry_mid),
        ]

        for entry, panel in zip((entry_far, entry_close, entry_mid), panels):
            assert entry.value is not None
            dist, impr = extract_register_fit(panel)
            self.assertAlmostEqual(dist, entry.value["distance_after"], places=12)  # type: ignore[arg-type]
            self.assertAlmostEqual(impr, entry.value["improvement"], places=12)  # type: ignore[arg-type]

        filtered = FilteredProposal(
            visible=tuple(
                FilteredCandidate(index=i, text=f"cand-{i}", panel=p, hidden=False, reason=None)
                for i, p in enumerate(panels)
            ),
            hidden=(),
            hidden_count=0,
            gate_active=False,
            threshold=0.5,
        )
        reranked = rerank_filtered(filtered)
        ordered_indices = [rc.candidate.index for rc in reranked.visible]
        self.assertEqual(ordered_indices, [1, 2, 0])
        self.assertAlmostEqual(reranked.visible[0].register_distance, 0.0, places=9)  # type: ignore[arg-type]
        self.assertAlmostEqual(reranked.visible[0].register_improvement, 1.0, places=9)  # type: ignore[arg-type]

    def test_gated_not_available_panel_extracts_none(self) -> None:
        profile = _build_dispersed_profile()
        entry = register_fit_axis_entry(
            profile,
            level="sentence",
            move="claim",
            original_vector=(0.0, 1.0, 0.0),
            candidate_vector=(1.0, 0.0, 0.0),
        )
        panel = _panel_with_register(entry)
        self.assertEqual(extract_register_fit(panel), (None, None))


class TestValidationAndInvariants(unittest.TestCase):
    def test_cross_level_error_i2(self) -> None:
        profile = _build_dispersed_profile(level="sentence")
        with self.assertRaises(CrossLevelError):
            compare_register_fit(
                profile,
                level="block",
                move="claim",
                original_vector=(1.0, 0.0, 0.0),
                candidate_vector=(0.0, 1.0, 0.0),
            )
        with self.assertRaises(CrossLevelError):
            register_fit_axis_entry(
                profile,
                level="section",
                move="claim",
                original_vector=(1.0, 0.0, 0.0),
                candidate_vector=(0.0, 1.0, 0.0),
                require_gate=False,
            )

    def test_type_errors(self) -> None:
        profile = _build_dispersed_profile()
        with self.assertRaises(TypeError):
            compare_register_fit(
                "not-a-profile",  # type: ignore[arg-type]
                level="sentence",
                move="claim",
                original_vector=(1.0, 0.0, 0.0),
                candidate_vector=(0.0, 1.0, 0.0),
            )
        with self.assertRaises(TypeError):
            register_fit_axis_entry(
                "not-a-profile",  # type: ignore[arg-type]
                level="sentence",
                move="claim",
                original_vector=(1.0, 0.0, 0.0),
                candidate_vector=(0.0, 1.0, 0.0),
                require_gate=False,
            )
        for bad_flag in (1, 0, "true", None):
            with self.assertRaises(TypeError):
                register_fit_axis_entry(
                    profile,
                    level="sentence",
                    move="claim",
                    original_vector=(1.0, 0.0, 0.0),
                    candidate_vector=(0.0, 1.0, 0.0),
                    require_gate=bad_flag,  # type: ignore[arg-type]
                )

    def test_vector_and_string_value_errors(self) -> None:
        profile = _build_dispersed_profile()
        bad_vectors = [
            (1.0, 0.0),  # wrong dimension
            (0.0, 0.0, 0.0),  # zero vector
            (),  # empty vector
            (math.nan, 1.0, 0.0),  # NaN
            (math.inf, 1.0, 0.0),  # Inf
            (True, 0.0, 0.0),  # bool component
        ]
        for bad in bad_vectors:
            with self.assertRaises(ValueError):
                compare_register_fit(
                    profile,
                    level="sentence",
                    move="claim",
                    original_vector=bad,
                    candidate_vector=(1.0, 0.0, 0.0),
                )
            with self.assertRaises(ValueError):
                compare_register_fit(
                    profile,
                    level="sentence",
                    move="claim",
                    original_vector=(1.0, 0.0, 0.0),
                    candidate_vector=bad,
                )

        # Invalid candidate_vector still raises ValueError even for an unknown move.
        with self.assertRaises(ValueError):
            compare_register_fit(
                profile,
                level="sentence",
                move="unknown_move",
                original_vector=(1.0, 0.0, 0.0),
                candidate_vector=(0.0, 0.0, 0.0),
            )

        for bad_node_id in ("", "   ", 123):
            with self.assertRaises(ValueError):
                compare_register_fit(
                    profile,
                    level="sentence",
                    move="claim",
                    original_vector=(1.0, 0.0, 0.0),
                    candidate_vector=(1.0, 0.0, 0.0),
                    node_id=bad_node_id,  # type: ignore[arg-type]
                )

        for bad_move in ("", "   "):
            with self.assertRaises(ValueError):
                compare_register_fit(
                    profile,
                    level="sentence",
                    move=bad_move,
                    original_vector=(1.0, 0.0, 0.0),
                    candidate_vector=(1.0, 0.0, 0.0),
                )

    def test_lint_no_aggregate_clean_i8_vf10(self) -> None:
        target = Path(__file__).resolve().parent.parent / "service" / "register_fit_check.py"
        source = target.read_text(encoding="utf-8")
        self.assertEqual(lint_no_aggregate.findings(source, str(target)), [])


if __name__ == "__main__":
    unittest.main()
