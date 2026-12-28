"""Automated build-gate tests for examples/genres/d161-academic.json (D-211 M1b, LG-03, LG-04, LG-05, I3, I8).

Verifies that the shipped D-161 academic genre file:
- conforms to service.genre.load_genre
- defines the exact 8 non-'other' D-161 rhetorical roles in canonical order
- discloses its provisional LLM-consensus ModernBERT-large provenance in _note
- contains zero I8/D-197 directive or quality-judgment wording
- stores both light and dark palettes as #rrggbb hex strings (I3)
- passes WCAG >= 4.5 contrast across CHECK_ALPHAS = (0.15, 0.18, 0.20, 0.25)
  against Stage-1 Workbench light and dark themes
- passes CIEDE2000 pairwise distinguishability across normal, protan, deutan, tritan
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from analysis.signals import lint_non_directive_label
from service import contrast, palette
from service.genre import OTHER, load_genre

REPO_ROOT = Path(__file__).resolve().parent.parent
D161_GENRE = REPO_ROOT / "examples" / "genres" / "d161-academic.json"

EXPECTED_D161_MOVES: tuple[str, ...] = (
    "provide_background_or_context",
    "define_or_classify",
    "describe_method_or_procedure",
    "report_finding_or_observation",
    "explain_mechanism_or_cause",
    "compare_or_contrast",
    "state_limitation_or_caveat",
    "propose_or_recommend",
)

WORKBENCH_THEMES = {
    "light": {"background": "#ffffff", "text": "#1b1b1b"},
    "dark": {"background": "#121418", "text": "#f2f2f2"},
}
CHECK_ALPHAS = (0.15, 0.18, 0.20, 0.25)

# Minimum pairwise CIEDE2000 floors for 9 simultaneous colours (8 D-161 roles + other)
# constrained by WCAG >= 4.5 at alpha=0.25 on both light and dark Workbench themes.
# Achieved minimums:
#   light: normal=24.27, protan=20.94, deutan=20.95, tritan=20.91
#   dark:  normal=26.17, protan=22.48, deutan=22.51, tritan=22.59
NORMAL_MIN_DELTA_E = palette.MIN_DELTA_E  # 20.0
CVD_MIN_DELTA_E = palette.MIN_DELTA_E  # 20.0


def _min_delta_e_by_vision(pal: dict[str, str]) -> dict[str, float]:
    """Compute exact minimum pairwise CIEDE2000 per vision for a palette."""
    import itertools

    moves = sorted(pal)
    lin = {m: tuple(palette._to_linear(c / 255) for c in palette.parse_hex(pal[m])) for m in moves}
    mins: dict[str, float] = {}
    for vision in palette.VISIONS:
        if vision == "normal":
            labs = {m: palette._linear_to_lab(lin[m]) for m in moves}
        else:
            labs = {m: palette._linear_to_lab(palette._simulate_linear(lin[m], vision)) for m in moves}
        mins[vision] = min(
            palette.delta_e_2000(labs[a], labs[b]) for a, b in itertools.combinations(moves, 2)
        )
    return mins


class TestD161AcademicGenrePaletteGate(unittest.TestCase):
    def test_schema_roles_and_provenance(self) -> None:
        self.assertTrue(D161_GENRE.is_file(), f"missing {D161_GENRE}")
        genre = load_genre(D161_GENRE)
        self.assertEqual(genre["genre"], "d161-academic")
        self.assertEqual(genre["version"], 1)

        move_ids = tuple(m["id"] for m in genre["moves"])
        self.assertEqual(move_ids, EXPECTED_D161_MOVES)

        note = genre.get("_note", "")
        self.assertIsInstance(note, str)
        self.assertIn("D-161", note)
        self.assertIn("ModernBERT", note)
        self.assertIn("provisional", note.lower())

        legend = genre["legend"]
        self.assertIn("dark", legend, "d161-academic.json must define legend.dark (I3/LG-05)")
        expected_keys = set(EXPECTED_D161_MOVES) | {OTHER}
        self.assertEqual(set(palette.genre_palette(genre, "light").keys()), expected_keys)
        self.assertEqual(set(palette.genre_palette(genre, "dark").keys()), expected_keys)

    def test_non_directive_text_i8_d197(self) -> None:
        genre = load_genre(D161_GENRE)
        texts: list[tuple[str, str]] = []
        if isinstance(genre.get("_note"), str):
            texts.append(("_note", genre["_note"]))
        if isinstance(genre.get("display_name"), str):
            texts.append(("display_name", genre["display_name"]))
        if isinstance(genre.get("description"), str):
            texts.append(("description", genre["description"]))
        for idx, move in enumerate(genre["moves"]):
            texts.append((f"moves[{idx}].id", move["id"]))
            texts.append((f"moves[{idx}].name", move["name"]))
            texts.append((f"moves[{idx}].definition", move["definition"]))
            texts.append((f"moves[{idx}].near_miss", move["near_miss"]))
            for ex_idx, ex in enumerate(move["positive_examples"]):
                texts.append((f"moves[{idx}].positive_examples[{ex_idx}]", ex))
        for field_name, text in texts:
            with self.subTest(field=field_name):
                lint_non_directive_label(text)

    def test_wcag_contrast_floor_light_and_dark(self) -> None:
        genre = load_genre(D161_GENRE)
        light_pal = palette.genre_palette(genre, "light")
        dark_pal = palette.genre_palette(genre, "dark")

        for alpha in CHECK_ALPHAS:
            light_shortfalls = contrast.check(
                {"light": WORKBENCH_THEMES["light"]},
                light_pal,
                alpha,
                contrast.MIN_CONTRAST,
            )
            self.assertEqual(
                light_shortfalls,
                (),
                f"light palette failed WCAG >= {contrast.MIN_CONTRAST} at alpha={alpha}: {light_shortfalls}",
            )
            dark_shortfalls = contrast.check(
                {"dark": WORKBENCH_THEMES["dark"]},
                dark_pal,
                alpha,
                contrast.MIN_CONTRAST,
            )
            self.assertEqual(
                dark_shortfalls,
                (),
                f"dark palette failed WCAG >= {contrast.MIN_CONTRAST} at alpha={alpha}: {dark_shortfalls}",
            )

        with tempfile.TemporaryDirectory() as tmp:
            spec_path = Path(tmp) / "workbench-contrast.json"
            for alpha in CHECK_ALPHAS:
                spec_path.write_text(
                    json.dumps({"alpha": alpha, "themes": WORKBENCH_THEMES}),
                    encoding="utf-8",
                )
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = contrast.main([str(spec_path), "--genre", str(D161_GENRE)])
                self.assertEqual(rc, 0, f"service.contrast CLI failed at alpha={alpha}:\n{buf.getvalue()}")
                self.assertEqual(buf.getvalue().strip(), "")

    def test_ciede2000_distinguishability_light_and_dark(self) -> None:
        genre = load_genre(D161_GENRE)
        palettes = dict(palette.genre_palettes(genre))
        self.assertIn("light", palettes)
        self.assertIn("dark", palettes)

        for theme_name in ("light", "dark"):
            pal = palettes[theme_name]
            mins = _min_delta_e_by_vision(pal)
            self.assertGreaterEqual(
                mins["normal"],
                NORMAL_MIN_DELTA_E,
                f"{theme_name} normal min delta_e={mins['normal']:.2f} < {NORMAL_MIN_DELTA_E}",
            )
            for cvd in ("protan", "deutan", "tritan"):
                self.assertGreaterEqual(
                    mins[cvd],
                    CVD_MIN_DELTA_E,
                    f"{theme_name} {cvd} min delta_e={mins[cvd]:.2f} < {CVD_MIN_DELTA_E}",
                )
            violations = palette.validate(pal, CVD_MIN_DELTA_E)
            self.assertEqual(
                violations,
                (),
                f"{theme_name} palette has pairs below CVD floor {CVD_MIN_DELTA_E}: {violations}",
            )

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = palette.main(["--genre", str(D161_GENRE)])
        self.assertEqual(rc, 0, f"service.palette CLI failed:\n{buf.getvalue()}")
        self.assertEqual(buf.getvalue().strip(), "")


if __name__ == "__main__":
    unittest.main()
