"""Automated build-gate tests for examples/demo/genre.json palette & contrast (LG-03, LG-04, LG-05).

Verifies that the shipped demo genre file carries validated, CVD-safe light and dark
palettes (I3: stored in the genre file, never computed) synced with examples/demo/legend.json,
passes CIEDE2000 >= MIN_DELTA_E across normal/protan/deutan/tritan, passes WCAG >= MIN_CONTRAST
against the Stage-1 Workbench light and dark themes, and that both CLIs fail closed (exit 1)
when any pair or tinted text is mutated below threshold.
"""

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

from service import contrast, palette
from service.genre import OTHER, load_genre

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_GENRE = REPO_ROOT / 'examples' / 'demo' / 'genre.json'
DEMO_LEGEND = REPO_ROOT / 'examples' / 'demo' / 'legend.json'

# Stage-1 Workbench light/dark surface and text colours (editor/src/palette.js & editor/demo/demo.css).
WORKBENCH_THEMES = {
    'light': {'background': '#ffffff', 'text': '#1b1b1b'},
    'dark': {'background': '#121418', 'text': '#f2f2f2'},
}
# signals.css paragraph/sentence tint is 18%; verify across 0.15, 0.18, 0.20, 0.25.
CHECK_ALPHAS = (0.15, 0.18, 0.20, 0.25)


class TestDemoGenrePaletteGate(unittest.TestCase):
    def test_demo_genre_has_light_and_dark_palettes_synced_with_legend_json(self):
        genre = load_genre(DEMO_GENRE)
        legend = genre['legend']
        self.assertIn('dark', legend, 'examples/demo/genre.json must define legend.dark (LG-05)')
        move_ids = [m['id'] for m in genre['moves']]
        self.assertEqual(move_ids, ['context', 'gap', 'method', 'finding'])

        light_pal = palette.genre_palette(genre, 'light')
        dark_pal = palette.genre_palette(genre, 'dark')
        expected_keys = set(move_ids) | {OTHER}
        self.assertEqual(set(light_pal.keys()), expected_keys)
        self.assertEqual(set(dark_pal.keys()), expected_keys)

        # Stored in genre.json, synced with examples/demo/legend.json (I3).
        legend_json = json.loads(DEMO_LEGEND.read_text(encoding='utf-8'))
        self.assertTrue(legend_json.get('provisional'))
        self.assertEqual(list(legend_json['moves'].keys()), move_ids)
        for mid in move_ids:
            self.assertEqual(
                legend_json['moves'][mid]['colour'].lower(),
                light_pal[mid].lower(),
                f'examples/demo/legend.json colour for {mid} out of sync with genre.json',
            )

        # Synthetic placeholder disclosure preserved.
        note = genre.get('_note', '')
        self.assertIn('Synthetic', note)
        self.assertIn('LLM-built', note)

    def test_demo_genre_passes_palette_validation_light_and_dark(self):
        genre = load_genre(DEMO_GENRE)
        palettes = dict(palette.genre_palettes(genre))
        self.assertIn('light', palettes)
        self.assertIn('dark', palettes)

        for theme_name in ('light', 'dark'):
            violations = palette.validate(palettes[theme_name], palette.MIN_DELTA_E)
            self.assertEqual(
                violations,
                (),
                f'{theme_name} palette failed CIEDE2000 >= {palette.MIN_DELTA_E}: {violations}',
            )

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = palette.main(['--genre', str(DEMO_GENRE)])
        self.assertEqual(rc, 0, f'service.palette CLI failed:\n{buf.getvalue()}')
        self.assertEqual(buf.getvalue().strip(), '')

    def test_demo_genre_passes_contrast_floor_light_and_dark(self):
        genre = load_genre(DEMO_GENRE)
        light_pal = palette.genre_palette(genre, 'light')
        dark_pal = palette.genre_palette(genre, 'dark')

        for alpha in CHECK_ALPHAS:
            light_shortfalls = contrast.check(
                {'light': WORKBENCH_THEMES['light']},
                light_pal,
                alpha,
                contrast.MIN_CONTRAST,
            )
            self.assertEqual(
                light_shortfalls,
                (),
                f'light palette failed contrast >= {contrast.MIN_CONTRAST} at alpha={alpha}: {light_shortfalls}',
            )
            dark_shortfalls = contrast.check(
                {'dark': WORKBENCH_THEMES['dark']},
                dark_pal,
                alpha,
                contrast.MIN_CONTRAST,
            )
            self.assertEqual(
                dark_shortfalls,
                (),
                f'dark palette failed contrast >= {contrast.MIN_CONTRAST} at alpha={alpha}: {dark_shortfalls}',
            )

        with tempfile.TemporaryDirectory() as tmp:
            spec_path = Path(tmp) / 'workbench-contrast.json'
            for alpha in CHECK_ALPHAS:
                spec_path.write_text(
                    json.dumps({'alpha': alpha, 'themes': WORKBENCH_THEMES}),
                    encoding='utf-8',
                )
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = contrast.main([str(spec_path), '--genre', str(DEMO_GENRE)])
                self.assertEqual(
                    rc,
                    0,
                    f'service.contrast CLI failed at alpha={alpha}:\n{buf.getvalue()}',
                )
                self.assertEqual(buf.getvalue().strip(), '')

    def test_palette_cli_fails_closed_when_light_or_dark_pair_below_threshold(self):
        base = json.loads(DEMO_GENRE.read_text(encoding='utf-8'))
        self.assertIn('dark', base['legend'])
        with tempfile.TemporaryDirectory() as tmp:
            # Mutate light palette so gap nearly equals context.
            bad_light = copy.deepcopy(base)
            bad_light['legend']['colors']['gap'] = bad_light['legend']['colors']['context']
            light_path = Path(tmp) / 'bad-light.json'
            light_path.write_text(json.dumps(bad_light), encoding='utf-8')
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = palette.main(['--genre', str(light_path)])
            self.assertEqual(rc, 1)
            self.assertIn('light palette:', buf.getvalue())

            # Mutate dark palette so method nearly equals finding.
            bad_dark = copy.deepcopy(base)
            bad_dark['legend']['dark']['colors']['method'] = bad_dark['legend']['dark']['colors']['finding']
            dark_path = Path(tmp) / 'bad-dark.json'
            dark_path.write_text(json.dumps(bad_dark), encoding='utf-8')
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = palette.main(['--genre', str(dark_path)])
            self.assertEqual(rc, 1)
            self.assertIn('dark palette:', buf.getvalue())

    def test_contrast_cli_fails_closed_when_tinted_text_below_floor(self):
        base = json.loads(DEMO_GENRE.read_text(encoding='utf-8'))
        self.assertIn('dark', base['legend'])
        with tempfile.TemporaryDirectory() as tmp:
            genre_path = Path(tmp) / 'low-contrast-genre.json'
            spec_path = Path(tmp) / 'low-contrast-spec.json'

            # Dark text over a very dark tint at high alpha drops contrast well below 4.5.
            bad_light = copy.deepcopy(base)
            bad_light['legend']['colors']['context'] = '#000000'
            genre_path.write_text(json.dumps(bad_light), encoding='utf-8')
            spec_path.write_text(
                json.dumps({'alpha': 0.85, 'themes': WORKBENCH_THEMES}),
                encoding='utf-8',
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = contrast.main([str(spec_path), '--genre', str(genre_path)])
            self.assertEqual(rc, 1)
            self.assertIn('light palette: light: context', buf.getvalue())

            # Light text over a bright white tint in dark mode at high alpha drops contrast below 4.5.
            bad_dark = copy.deepcopy(base)
            bad_dark['legend']['dark']['colors']['finding'] = '#ffffff'
            genre_path.write_text(json.dumps(bad_dark), encoding='utf-8')
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = contrast.main([str(spec_path), '--genre', str(genre_path)])
            self.assertEqual(rc, 1)
            self.assertIn('dark palette: dark: finding', buf.getvalue())


if __name__ == '__main__':
    unittest.main()
