"""Unit tests for RG-01 and RG-05 (analysis.register_profile)."""

from __future__ import annotations

import dataclasses
import json
import math
import time
import unittest

from analysis.register_profile import (
    DEFAULT_MIN_SUPPORT,
    LEVELS,
    METHOD_REF,
    GenreRegisterProfile,
    MoveStyleProfile,
    RegisterFitAssessment,
    StyleSample,
    assess_register_fit,
    build_genre_profile,
    emit_register_signal,
)
from analysis.signal_gates import SignalFlag, default_flags
from analysis.signals import Signal
from service.vectors import CrossLevelError, Level, LevelVector


def _sample(
    doc: str = "doc-1",
    genre: str = "clinical_report",
    move: str = "background",
    level: str = "sentence",
    vector: tuple[float, ...] = (1.0, 0.0, 0.0),
) -> StyleSample:
    return StyleSample(
        document_id=doc,
        genre=genre,
        move=move,
        level=level,
        vector=vector,
    )


class StyleSampleValidationTests(unittest.TestCase):
    def test_constants(self) -> None:
        self.assertEqual(LEVELS, frozenset({"sentence", "block", "section"}))
        self.assertEqual(METHOD_REF, "rg-01-rg-05-genre-register-profile")
        self.assertEqual(DEFAULT_MIN_SUPPORT, 5)

    def test_valid_sample_converts_sequence_to_float_tuple(self) -> None:
        sample = StyleSample(
            document_id="d1",
            genre="policy",
            move="finding",
            level="sentence",
            vector=[1, 2, 3],  # type: ignore[arg-type]
        )
        self.assertEqual(sample.vector, (1.0, 2.0, 3.0))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            sample.move = "other"  # type: ignore[misc]

    def test_rejects_empty_strings_and_bad_level(self) -> None:
        for field in ("document_id", "genre", "move"):
            for bad in ("", "   ", None):
                kwargs = dict(
                    document_id="d1",
                    genre="policy",
                    move="finding",
                    level="sentence",
                    vector=(1.0, 0.0),
                )
                kwargs[field] = bad
                with self.subTest(field=field, bad=bad):
                    with self.assertRaises(ValueError):
                        StyleSample(**kwargs)  # type: ignore[arg-type]

        for bad_level in ("", "document", "SENTENCE", None):
            with self.subTest(bad_level=bad_level):
                with self.assertRaises(ValueError):
                    _sample(level=bad_level)  # type: ignore[arg-type]

    def test_rejects_bad_vectors(self) -> None:
        bad_vectors = [
            (),
            (0.0, 0.0),
            (float("nan"), 1.0),
            (float("inf"), 1.0),
            (float("-inf"), 1.0),
            (True, 1.0),
            (False, 1.0),
            ("1.0", 2.0),
            "123",
            b"123",
            None,
        ]
        for bad in bad_vectors:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    _sample(vector=bad)  # type: ignore[arg-type]


class BuildGenreProfileTests(unittest.TestCase):
    def test_builds_from_single_pass_generator_across_moves_and_docs(self) -> None:
        def gen():
            # background: two identical vectors from two docs -> exact unit (1,0), mean_distance 0, std 0
            yield _sample(doc="d1", move="background", vector=(2.0, 0.0))
            yield _sample(doc="d2", move="background", vector=(5.0, 0.0))
            # finding: (1, 0) and (0, 1) across 2 docs (3 samples total)
            yield _sample(doc="d1", move="finding", vector=(1.0, 0.0))
            yield _sample(doc="d1", move="finding", vector=(0.0, 1.0))
            yield _sample(doc="d3", move="finding", vector=(1.0, 1.0))

        profile = build_genre_profile(
            gen(),
            genre="clinical_report",
            level="sentence",
            min_support=3,
        )
        self.assertIsInstance(profile, GenreRegisterProfile)
        self.assertEqual(profile.genre, "clinical_report")
        self.assertEqual(profile.level, "sentence")
        self.assertEqual(profile.dimension, 2)
        self.assertEqual(profile.min_support, 3)
        self.assertEqual(profile.moves(), ("background", "finding"))

        bg = profile.profile_for("background")
        self.assertIsNotNone(bg)
        assert bg is not None
        self.assertEqual(bg.sample_count, 2)
        self.assertEqual(bg.document_support, 2)
        self.assertAlmostEqual(bg.centroid[0], 1.0, places=9)
        self.assertAlmostEqual(bg.centroid[1], 0.0, places=9)
        self.assertAlmostEqual(bg.mean_distance, 0.0, places=9)
        self.assertAlmostEqual(bg.std_distance, 0.0, places=9)

        fn = profile.profile_for("finding")
        self.assertIsNotNone(fn)
        assert fn is not None
        self.assertEqual(fn.sample_count, 3)
        self.assertEqual(fn.document_support, 2)
        # Unit vectors: (1,0), (0,1), (1/sqrt(2), 1/sqrt(2))
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        sx = 1.0 + 0.0 + inv_sqrt2
        sy = 0.0 + 1.0 + inv_sqrt2
        norm_s = math.hypot(sx, sy)
        self.assertAlmostEqual(fn.centroid[0], sx / norm_s, places=9)
        self.assertAlmostEqual(fn.centroid[1], sy / norm_s, places=9)
        self.assertAlmostEqual(math.hypot(*fn.centroid), 1.0, places=9)
        expected_mean_dist = 1.0 - (norm_s / 3.0)
        self.assertAlmostEqual(fn.mean_distance, expected_mean_dist, places=9)
        self.assertGreaterEqual(fn.std_distance, 0.0)

        self.assertIsNone(profile.profile_for("unknown_move"))

    def test_cross_level_sample_raises_cross_level_error(self) -> None:
        samples = [
            _sample(doc="d1", level="sentence", vector=(1.0, 0.0)),
            _sample(doc="d2", level="block", vector=(0.0, 1.0)),
        ]
        with self.assertRaises(CrossLevelError):
            build_genre_profile(samples, genre="clinical_report", level="sentence")

    def test_refusals_empty_genre_dim_cancelling_and_params(self) -> None:
        with self.assertRaises(ValueError):
            build_genre_profile([], genre="clinical_report")

        with self.assertRaises(ValueError):
            build_genre_profile([_sample(genre="other")], genre="clinical_report")

        with self.assertRaises(ValueError):
            build_genre_profile(
                [_sample(vector=(1.0, 0.0)), _sample(doc="d2", vector=(1.0, 0.0, 0.0))],
                genre="clinical_report",
            )

        with self.assertRaises(ValueError):
            build_genre_profile(
                [_sample(doc="d1", vector=(1.0, 0.0)), _sample(doc="d2", vector=(-1.0, 0.0))],
                genre="clinical_report",
            )

        for bad_support in (0, -1, True, False, 1.5, "5"):
            with self.subTest(bad_support=bad_support):
                with self.assertRaises(ValueError):
                    build_genre_profile(
                        [_sample()],
                        genre="clinical_report",
                        min_support=bad_support,  # type: ignore[arg-type]
                    )

        with self.assertRaises(ValueError):
            build_genre_profile([_sample()], genre="", level="sentence")

        with self.assertRaises(ValueError):
            build_genre_profile([_sample()], genre="clinical_report", level="paragraph")

        with self.assertRaises(TypeError):
            build_genre_profile(["not-a-sample"], genre="clinical_report")  # type: ignore[list-item]

    def test_rejects_bare_str_bytes_bytearray_samples(self) -> None:
        for bad_samples in ("", "abc", b"", b"abc", bytearray(), bytearray(b"abc")):
            with self.subTest(bad_samples=bad_samples):
                with self.assertRaises(TypeError):
                    build_genre_profile(bad_samples, genre="clinical_report")  # type: ignore[arg-type]

    def test_level_vector_i2_in_style_sample(self) -> None:
        raw_vec = (1.0, 2.0, -3.0)
        for level_enum in (Level.SENTENCE, Level.BLOCK, Level.SECTION):
            lv = LevelVector(level_enum, raw_vec)
            from_lv = _sample(level=level_enum.value, vector=lv)  # type: ignore[arg-type]
            from_tuple = _sample(level=level_enum.value, vector=raw_vec)
            self.assertEqual(from_lv, from_tuple)
            self.assertEqual(from_lv.vector, raw_vec)

        for sample_level, vec_level in (
            ("sentence", Level.BLOCK),
            ("sentence", Level.SECTION),
            ("block", Level.SENTENCE),
            ("section", Level.BLOCK),
        ):
            with self.subTest(sample_level=sample_level, vec_level=vec_level):
                with self.assertRaises(CrossLevelError):
                    _sample(
                        level=sample_level,
                        vector=LevelVector(vec_level, (1.0, 0.0)),  # type: ignore[arg-type]
                    )

    def test_streaming_scale_100k_samples(self) -> None:
        moves = ("background", "method", "finding", "discussion", "limitation")
        num_docs = 500
        sents_per_move = 40
        dim = 8

        def sample_stream():
            move_bases: list[tuple[str, list[tuple[float, ...]]]] = []
            for move_idx, move in enumerate(moves):
                variants: list[tuple[float, ...]] = []
                for variant in range(3):
                    base = [0.1] * dim
                    base[move_idx] = 1.0
                    base[(move_idx + 1) % dim] += 0.005 * variant
                    variants.append(tuple(base))
                move_bases.append((move, variants))

            for doc_idx in range(num_docs):
                doc_id = f"doc-{doc_idx:04d}"
                for move, variants in move_bases:
                    for sent_idx in range(sents_per_move):
                        yield StyleSample(
                            document_id=doc_id,
                            genre="clinical_report",
                            move=move,
                            level="sentence",
                            vector=variants[sent_idx % 3],
                        )

        t0 = time.perf_counter()
        profile = build_genre_profile(
            sample_stream(),
            genre="clinical_report",
            level="sentence",
            min_support=5,
        )
        elapsed = time.perf_counter() - t0

        self.assertEqual(profile.dimension, dim)
        self.assertEqual(profile.moves(), tuple(sorted(moves)))
        total_samples = sum(mp.sample_count for mp in profile.profiles.values())
        self.assertEqual(total_samples, 100_000)
        for move in moves:
            mp = profile.profile_for(move)
            self.assertIsNotNone(mp)
            assert mp is not None
            self.assertEqual(mp.sample_count, num_docs * sents_per_move)
            self.assertEqual(mp.document_support, num_docs)
            self.assertTrue(all(math.isfinite(c) for c in mp.centroid))
            norm = math.sqrt(math.fsum(c * c for c in mp.centroid))
            self.assertAlmostEqual(norm, 1.0, places=6)
        self.assertLess(elapsed, 10.0)


class SerializationTests(unittest.TestCase):
    def test_json_round_trip(self) -> None:
        profile = build_genre_profile(
            [
                _sample(doc="d1", move="finding", vector=(1.0, 0.0)),
                _sample(doc="d2", move="background", vector=(0.0, 1.0)),
                _sample(doc="d3", move="finding", vector=(0.8, 0.6)),
            ],
            genre="clinical_report",
            level="sentence",
            min_support=4,
        )
        raw = json.dumps(profile.to_dict())
        loaded = GenreRegisterProfile.from_dict(json.loads(raw))
        self.assertEqual(loaded, profile)
        self.assertEqual(loaded.moves(), ("background", "finding"))

    def test_from_dict_strict_validation(self) -> None:
        valid = build_genre_profile([_sample(vector=(1.0, 0.0))], genre="clinical_report").to_dict()

        with self.assertRaises(ValueError):
            GenreRegisterProfile.from_dict("not-a-dict")  # type: ignore[arg-type]

        # Missing top-level field
        missing = dict(valid)
        del missing["genre"]
        with self.assertRaises(ValueError):
            GenreRegisterProfile.from_dict(missing)

        # Non-unit centroid rejected
        bad_centroid = json.loads(json.dumps(valid))
        bad_centroid["profiles"]["background"]["centroid"] = [3.0, 4.0]
        with self.assertRaises(ValueError):
            GenreRegisterProfile.from_dict(bad_centroid)

        # Genre mismatch inside move profile rejected
        bad_genre = json.loads(json.dumps(valid))
        bad_genre["profiles"]["background"]["genre"] = "other"
        with self.assertRaises(ValueError):
            GenreRegisterProfile.from_dict(bad_genre)

        # Level mismatch inside move profile rejected
        bad_level = json.loads(json.dumps(valid))
        bad_level["profiles"]["background"]["level"] = "block"
        with self.assertRaises(ValueError):
            GenreRegisterProfile.from_dict(bad_level)

        # Empty profiles rejected
        empty_profiles = json.loads(json.dumps(valid))
        empty_profiles["profiles"] = {}
        with self.assertRaises(ValueError):
            GenreRegisterProfile.from_dict(empty_profiles)

        # Move key mismatch rejected
        bad_move_key = json.loads(json.dumps(valid))
        bad_move_key["profiles"]["wrong_key"] = bad_move_key["profiles"].pop("background")
        with self.assertRaises(ValueError):
            GenreRegisterProfile.from_dict(bad_move_key)

        # Non-finite / negative distance rejected
        bad_mean = json.loads(json.dumps(valid))
        bad_mean["profiles"]["background"]["mean_distance"] = -0.1
        with self.assertRaises(ValueError):
            GenreRegisterProfile.from_dict(bad_mean)

        bad_std = json.loads(json.dumps(valid))
        bad_std["profiles"]["background"]["std_distance"] = -0.1
        with self.assertRaises(ValueError):
            GenreRegisterProfile.from_dict(bad_std)


class AssessRegisterFitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = build_genre_profile(
            [
                _sample(doc="d1", move="background", vector=(1.0, 0.0)),
                _sample(doc="d2", move="background", vector=(1.0, 0.0)),
                _sample(doc="d3", move="background", vector=(1.0, 0.0)),
                _sample(doc="d4", move="background", vector=(1.0, 0.0)),
                _sample(doc="d1", move="finding", vector=(1.0, 0.0)),
                _sample(doc="d2", move="finding", vector=(0.6, 0.8)),
            ],
            genre="clinical_report",
            level="sentence",
            min_support=4,
        )

    def test_identical_orthogonal_and_opposite_distances(self) -> None:
        identical = assess_register_fit(
            self.profile,
            node_id="s1",
            level="sentence",
            move="background",
            vector=(5.0, 0.0),
        )
        self.assertIsNotNone(identical)
        assert identical is not None
        self.assertAlmostEqual(identical.distance, 0.0, places=9)
        self.assertIsNone(identical.z_distance)  # std_distance is 0.0
        self.assertEqual(identical.confidence, 1.0)
        self.assertEqual(identical.document_support, 4)
        self.assertTrue(identical.sufficient_support)

        orthogonal = assess_register_fit(
            self.profile,
            node_id="s2",
            level="sentence",
            move="background",
            vector=(0.0, 3.0),
        )
        assert orthogonal is not None
        self.assertAlmostEqual(orthogonal.distance, 1.0, places=9)

        opposite = assess_register_fit(
            self.profile,
            node_id="s3",
            level="sentence",
            move="background",
            vector=(-2.0, 0.0),
        )
        assert opposite is not None
        self.assertAlmostEqual(opposite.distance, 2.0, places=9)

    def test_unknown_move_returns_none(self) -> None:
        res = assess_register_fit(
            self.profile,
            node_id="s1",
            level="sentence",
            move="limitation",
            vector=(1.0, 0.0),
        )
        self.assertIsNone(res)

    def test_confidence_scales_with_document_support_and_z_distance(self) -> None:
        res = assess_register_fit(
            self.profile,
            node_id="s4",
            level="sentence",
            move="finding",
            vector=(0.0, 1.0),
        )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.document_support, 2)
        self.assertAlmostEqual(res.confidence, 2.0 / 4.0, places=9)
        self.assertFalse(res.sufficient_support)
        self.assertIsNotNone(res.z_distance)

    def test_cross_level_and_validation_errors(self) -> None:
        with self.assertRaises(CrossLevelError):
            assess_register_fit(
                self.profile,
                node_id="b1",
                level="block",
                move="background",
                vector=(1.0, 0.0),
            )

        with self.assertRaises(ValueError):
            assess_register_fit(
                self.profile,
                node_id="s1",
                level="sentence",
                move="background",
                vector=(1.0, 0.0, 0.0),
            )

        with self.assertRaises(ValueError):
            assess_register_fit(
                self.profile,
                node_id="",
                level="sentence",
                move="background",
                vector=(1.0, 0.0),
            )

        with self.assertRaises(ValueError):
            assess_register_fit(
                self.profile,
                node_id="s1",
                level="sentence",
                move="background",
                vector=(0.0, 0.0),
            )

        with self.assertRaises(ValueError):
            assess_register_fit(
                self.profile,
                node_id="s1",
                level="invalid",
                move="background",
                vector=(1.0, 0.0),
            )

    def test_level_vector_i2_in_assess_register_fit(self) -> None:
        raw_vec = (0.6, 0.8)
        from_tuple = assess_register_fit(
            self.profile,
            node_id="s-lv",
            level="sentence",
            move="finding",
            vector=raw_vec,
        )
        from_lv = assess_register_fit(
            self.profile,
            node_id="s-lv",
            level="sentence",
            move="finding",
            vector=LevelVector(Level.SENTENCE, raw_vec),
        )
        self.assertIsNotNone(from_lv)
        self.assertEqual(from_lv, from_tuple)

        for wrong_level in (Level.BLOCK, Level.SECTION):
            with self.subTest(wrong_level=wrong_level):
                with self.assertRaises(CrossLevelError):
                    assess_register_fit(
                        self.profile,
                        node_id="s-lv",
                        level="sentence",
                        move="finding",
                        vector=LevelVector(wrong_level, raw_vec),
                    )


class EmitRegisterSignalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.supported = RegisterFitAssessment(
            node_id="s1",
            genre="clinical_report",
            move="background",
            level="sentence",
            distance=0.25,
            z_distance=1.5,
            confidence=1.0,
            document_support=5,
            sufficient_support=True,
        )
        self.low_support = RegisterFitAssessment(
            node_id="s2",
            genre="clinical_report",
            move="finding",
            level="sentence",
            distance=0.4,
            z_distance=None,
            confidence=0.4,
            document_support=2,
            sufficient_support=False,
        )
        self.enabled_flags = {
            **default_flags(),
            "register_fit": SignalFlag("register_fit", ("G-06",), enabled=True),
        }

    def test_suppressed_under_default_flags_invariant_i6(self) -> None:
        self.assertIsNone(
            emit_register_signal(self.supported, computed_at="2026-12-15T00:00:00Z")
        )
        self.assertIsNone(
            emit_register_signal(
                self.supported,
                computed_at="2026-12-15T00:00:00Z",
                flags={},
            )
        )

    def test_emits_signal_when_flag_enabled(self) -> None:
        sig = emit_register_signal(
            self.supported,
            computed_at="2026-12-15T00:00:00Z",
            flags=self.enabled_flags,
        )
        self.assertIsInstance(sig, Signal)
        assert sig is not None
        self.assertEqual(sig.node_id, "s1")
        self.assertEqual(sig.level, "sentence")
        self.assertEqual(sig.kind, "register_fit")
        self.assertEqual(sig.confidence, 1.0)
        self.assertEqual(sig.method_ref, METHOD_REF)
        self.assertEqual(sig.layer, "provisional")
        self.assertEqual(sig.computed_at, "2026-12-15T00:00:00Z")
        self.assertEqual(
            sig.value,
            {
                "genre": "clinical_report",
                "move": "background",
                "distance": 0.25,
                "z_distance": 1.5,
                "document_support": 5,
                "sufficient_support": True,
            },
        )

        confirmed = emit_register_signal(
            self.supported,
            computed_at="2026-12-15T00:00:00Z",
            flags=self.enabled_flags,
            layer="confirmed",
        )
        assert confirmed is not None
        self.assertEqual(confirmed.layer, "confirmed")

    def test_low_support_suppression_and_override(self) -> None:
        self.assertIsNone(
            emit_register_signal(
                self.low_support,
                computed_at="2026-12-15T00:00:00Z",
                flags=self.enabled_flags,
            )
        )
        sig = emit_register_signal(
            self.low_support,
            computed_at="2026-12-15T00:00:00Z",
            flags=self.enabled_flags,
            require_sufficient_support=False,
        )
        self.assertIsNotNone(sig)
        assert sig is not None
        self.assertEqual(sig.confidence, 0.4)
        self.assertFalse(sig.value["sufficient_support"])

    def test_emit_validation_errors(self) -> None:
        with self.assertRaises(TypeError):
            emit_register_signal("not-an-assessment", computed_at="2026-12-15T00:00:00Z")  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            emit_register_signal(self.supported, computed_at="", flags=self.enabled_flags)

        with self.assertRaises(ValueError):
            emit_register_signal(
                self.supported,
                computed_at="2026-12-15T00:00:00Z",
                flags=self.enabled_flags,
                layer="fast",
            )

        with self.assertRaises(ValueError):
            emit_register_signal(
                self.supported,
                computed_at="2026-12-15T00:00:00Z",
                flags=self.enabled_flags,
                method_ref="   ",
            )


if __name__ == "__main__":
    unittest.main()
