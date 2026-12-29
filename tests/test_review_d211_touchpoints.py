"""TDD unit tests for service.review_d211_touchpoints (D-213, D-211 M4, D-199, D-080, D-197, I8, I9)."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from service import review_d211_touchpoints as mod

REPO_DIR = Path(__file__).resolve().parents[1]
M3_INPUT = REPO_DIR / 'experiments' / 'results' / 'D211-M3-touchpoint-15pair.json'
M4_INPUT = REPO_DIR / 'experiments' / 'results' / 'D211-M4-touchpoint-20pair.json'
REAL_SECTIONS = Path('/work/embed-write/output/public-ood-eval/sections.jsonl')

SYNTHETIC_DIFF_TEMPLATE = (
    '<!doctype html><html><head><meta charset="utf-8">'
    '<title>diff-review fixture</title></head><body>\n'
    '<script type="application/json" id="review-data">\n{}\n</script>\n'
    '</body></html>\n'
)

DATA_SCRIPT_RE = re.compile(
    r'<script\s+type="application/json"\s+id="review-data">\s*(.*?)\s*</script>',
    re.DOTALL,
)

BANNED_D197_I8_RE = re.compile(
    r'\b(?:score|scores|scored|scoring|quality|weak|strong|bad|good|'
    r'must|should|fix|fixes|fixed|fixing|better|worse|'
    r'improve|improves|improved|improving|'
    r'filler|fluff|cuttable|trim|keep|delete|remove|rewrite|'
    r'correct|correctly|correctness|coherence|coherent|error|errors|wrong)\b',
    re.IGNORECASE,
)


def _extract_review_data(html: str) -> dict:
    m = DATA_SCRIPT_RE.search(html)
    if m is None:
        raise AssertionError('missing <script type="application/json" id="review-data"> block')
    return json.loads(m.group(1).replace('<\\/', '</'))


def _collect_chrome_strings(data: dict) -> list[str]:
    """Collect all user-facing template chrome copy (excluding quoted paper text)."""
    out = [
        str(data.get('id', '')),
        str(data.get('title', '')),
        str(data.get('subtitle', '')),
        *(f'{k}: {v}' for k, v in (data.get('meta') or {}).items()),
        *(f'{k}: {v}' for k, v in (data.get('labels') or {}).items()),
        *(f'{k}: {v}' for k, v in (data.get('option_hints') or {}).items()),
    ]
    for blk in data.get('blocks') or []:
        if blk.get('type') == 'h2':
            out.append(str(blk.get('text', '')))
    for ch in data.get('changes') or []:
        out.append(str(ch.get('title', '')))
        why = re.sub(r'“[^”]*”', '', str(ch.get('why', '')))
        out.append(why)
        for v in (ch.get('hints') or {}).values():
            out.append(str(v))
    return out


def _write_synthetic_sections(tmp_path: Path) -> Path:
    """Create a small self-contained sections.jsonl matching one M4 pair."""
    m4 = json.loads(M4_INPUT.read_text(encoding='utf-8'))
    p4 = m4['pairs'][0]

    rows = [
        {
            'doc': p4['doc_id'],
            'section': p4['section'],
            'heading': p4['heading'],
            'paragraphs': [
                {
                    'paragraph': 0,
                    'text': (
                        'Lead context sentence before original. '
                        + p4['original']
                        + ' Trailing context sentence after original.'
                    ),
                }
            ],
        },
    ]
    path = tmp_path / 'sections.jsonl'
    path.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
    return path


class TestReviewD211Touchpoints(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.synthetic_sections = _write_synthetic_sections(self.tmp_path)
        self.fixture_template = self.tmp_path / 'diff_review_fixture.html'
        self.fixture_template.write_text(SYNTHETIC_DIFF_TEMPLATE, encoding='utf-8')
        self.fixture_template_sha = mod.sha256_bytes(self.fixture_template.read_bytes())

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _patch_fixture_template_sha(self) -> mock._patch:
        return mock.patch.object(mod, 'DIFF_TEMPLATE_SHA', self.fixture_template_sha)

    def test_build_m3_refuses_per_d213(self) -> None:
        with self.assertRaises(mod.Refusal) as ctx:
            mod.build_m3(
                M3_INPUT,
                self.tmp_path / 'm3_out',
                sections_path=self.synthetic_sections,
            )
        msg = str(ctx.exception)
        self.assertIn('D-213', msg)
        self.assertFalse((self.tmp_path / 'm3_out' / 'index.html').exists())

    def test_cli_rejects_m3_and_both_per_d213(self) -> None:
        for argv in (
            ['--m3', '--input', str(M3_INPUT), '--out', str(self.tmp_path / 'cli_m3_flag')],
            ['--both', '--input', str(M4_INPUT), '--out', str(self.tmp_path / 'cli_both_flag')],
            ['build-m3', '--input', str(M3_INPUT), '--out', str(self.tmp_path / 'cli_m3_cmd')],
        ):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                with self.assertRaises(SystemExit) as ctx:
                    mod.main(argv)
            self.assertNotEqual(ctx.exception.code, 0, f'expected non-zero exit for {argv}')
            self.assertIn('D-213', err.getvalue(), f'expected D-213 refusal in stderr for {argv}')

    def test_template_sha_verification_matches_and_refuses_tampered(self) -> None:
        tampered = self.tmp_path / 'tampered.html'
        tampered.write_text(
            SYNTHETIC_DIFF_TEMPLATE + '\n<!-- tampered -->\n',
            encoding='utf-8',
        )
        with self._patch_fixture_template_sha():
            raw, digest = mod._load_pinned_template(self.fixture_template)
            self.assertEqual(raw, self.fixture_template.read_bytes())
            self.assertEqual(digest, self.fixture_template_sha)

            with self.assertRaises(mod.Refusal) as ctx_tampered:
                mod.build_m4(
                    M4_INPUT,
                    self.tmp_path / 'm4_out',
                    sections_path=self.synthetic_sections,
                    template_path=tampered,
                )
            self.assertIn('SHA-256 mismatch', str(ctx_tampered.exception))

            with self.assertRaises(mod.Refusal) as ctx_missing:
                mod.build_m4(
                    M4_INPUT,
                    self.tmp_path / 'm4_missing',
                    template_path=self.tmp_path / 'nope.html',
                )
            self.assertIn('not found', str(ctx_missing.exception))

        # Production default path stays fail-closed when host template is absent.
        with mock.patch.object(mod, 'DIFF_TEMPLATE', self.tmp_path / 'absent_default.html'):
            with self.assertRaises(mod.Refusal) as ctx_default:
                mod.build_m4(
                    M4_INPUT,
                    self.tmp_path / 'm4_default_missing',
                    sections_path=self.synthetic_sections,
                )
            self.assertIn('not found', str(ctx_default.exception))

    @unittest.skipUnless(
        mod.DIFF_TEMPLATE.is_file(),
        'host-local /work/reviewserver diff-review template absent',
    )
    def test_host_pinned_template_sha_matches_when_present(self) -> None:
        self.assertEqual(mod.sha256_bytes(mod.DIFF_TEMPLATE.read_bytes()), mod.DIFF_TEMPLATE_SHA)

    def test_build_m4_word_level_original_to_candidate_diffs_no_x_to_y_strikethrough(self) -> None:
        out_1 = self.tmp_path / 'm4_out_1'
        out_2 = self.tmp_path / 'm4_out_2'
        with self._patch_fixture_template_sha():
            summary_1 = mod.build_m4(
                M4_INPUT,
                out_1,
                sections_path=self.synthetic_sections,
                seed=21104,
                template_path=self.fixture_template,
            )
            summary_2 = mod.build_m4(
                M4_INPUT,
                out_2,
                sections_path=self.synthetic_sections,
                seed=21104,
                template_path=self.fixture_template,
            )

        self.assertEqual(summary_1['pair_count'], 20)
        self.assertEqual(summary_1['page_sha256'], summary_2['page_sha256'])
        self.assertEqual(
            (out_1 / 'm4_key.json').read_text(encoding='utf-8'),
            (out_2 / 'm4_key.json').read_text(encoding='utf-8'),
        )

        html = (out_1 / 'index.html').read_text(encoding='utf-8')
        data = _extract_review_data(html)
        self.assertEqual(data['schema'], 'diff-review/1')
        self.assertEqual(len(data['changes']), 20)

        blocks_by_id = {b['id']: b for b in data['blocks']}
        m4_raw = json.loads(M4_INPUT.read_text(encoding='utf-8'))
        key = json.loads((out_1 / 'm4_key.json').read_text(encoding='utf-8'))

        for idx, pair in enumerate(m4_raw['pairs'], 1):
            cid = f'pair_{idx:02d}'
            self.assertIn(f'h{idx:02d}', blocks_by_id)
            self.assertIn(f'q{idx:02d}', blocks_by_id)
            self.assertIn(f'px{idx:02d}', blocks_by_id)
            self.assertIn(f'py{idx:02d}', blocks_by_id)
            self.assertNotIn(f'p{idx:02d}', blocks_by_id)

            px = blocks_by_id[f'px{idx:02d}']
            py = blocks_by_id[f'py{idx:02d}']
            px_ops = px['ops']
            py_ops = py['ops']

            # Reconstructed old text of BOTH px and py must contain original sentence;
            # reconstructed new text must contain Option X (in px) and Option Y (in py).
            meta = key['items'][cid]
            opt_x_text = pair['condition_a'].strip() if meta['option_x'] == 'A' else pair['condition_c'].strip()
            opt_y_text = pair['condition_a'].strip() if meta['option_y'] == 'A' else pair['condition_c'].strip()
            original = pair['original'].strip()

            px_old = ''.join(op[1] for op in px_ops if op[0] in ('=', '-'))
            px_new = ''.join(op[1] for op in px_ops if op[0] in ('=', '+'))
            py_old = ''.join(op[1] for op in py_ops if op[0] in ('=', '-'))
            py_new = ''.join(op[1] for op in py_ops if op[0] in ('=', '+'))

            self.assertTrue(px_old.startswith('Option X (edit to original): '))
            self.assertTrue(py_old.startswith('Option Y (edit to original): '))
            self.assertIn(original, px_old)
            self.assertIn(opt_x_text, px_new)
            self.assertIn(original, py_old)
            self.assertIn(opt_y_text, py_new)

            # D-213 invariant: NEVER strike through Option X against Option Y.
            self.assertNotIn(['-', opt_x_text, cid], px_ops)
            self.assertNotIn(['+', opt_y_text, cid], px_ops)
            self.assertNotIn(['-', opt_x_text, cid], py_ops)

            # Both px and py carry the shared cid so clicking pair_XX highlights both edits.
            self.assertTrue(any(op[0] in ('-', '+') and op[2] == cid for op in px_ops))
            self.assertTrue(any(op[0] in ('-', '+') and op[2] == cid for op in py_ops))

        # Context paragraph injected around original in both px01 and py01
        px01_ops = blocks_by_id['px01']['ops']
        py01_ops = blocks_by_id['py01']['ops']
        self.assertIn('Lead context sentence before original.', px01_ops[0][1])
        self.assertIn('Trailing context sentence after original.', px01_ops[-1][1])
        self.assertIn('Lead context sentence before original.', py01_ops[0][1])
        self.assertIn('Trailing context sentence after original.', py01_ops[-1][1])

        # Deterministic blind randomization has both A-first and C-first across 20 pairs
        self.assertEqual(key['kind'], 'm4')
        self.assertEqual(key['seed'], 21104)
        self.assertEqual(len(key['items']), 20)
        x_sources = {item['option_x'] for item in key['items'].values()}
        self.assertEqual(x_sources, {'A', 'C'})

        # Zero condition_a / condition_c / verdict leakage into index.html
        for forbidden in (
            'condition_a',
            'condition_c',
            'Condition A',
            'Condition C',
            'blind_cross_family_verdict',
            'blind_option_1_source',
            'blind_rationale',
        ):
            self.assertNotIn(forbidden, html, f'leaked {forbidden!r} into M4 HTML')

        # Zero D-197 / I8 banned words in user-facing chrome
        for line in _collect_chrome_strings(data):
            hits = BANNED_D197_I8_RE.findall(line)
            self.assertEqual(hits, [], f'banned D-197/I8 words {hits} in M4 chrome: {line!r}')

    def test_key_out_separation_keeps_key_outside_public_dir(self) -> None:
        pub_dir = self.tmp_path / 'public_m4'
        key_path = self.tmp_path / 'private_keys' / 'm4_key.json'
        with self._patch_fixture_template_sha():
            mod.build_m4(
                M4_INPUT,
                pub_dir,
                sections_path=self.synthetic_sections,
                seed=21104,
                template_path=self.fixture_template,
                key_out=key_path,
            )
        self.assertTrue((pub_dir / 'index.html').is_file())
        self.assertFalse((pub_dir / 'm4_key.json').exists())
        self.assertTrue(key_path.is_file())

    def test_refuses_test_half_in_sections(self) -> None:
        bad_sections = self.tmp_path / 'bad_sections.jsonl'
        bad_sections.write_text(
            json.dumps({'doc': 'x', 'section': 'sec-1', 'use': 'test_half', 'paragraphs': []}) + '\n',
            encoding='utf-8',
        )
        with self._patch_fixture_template_sha():
            with self.assertRaises(mod.Refusal) as ctx:
                mod.build_m4(
                    M4_INPUT,
                    self.tmp_path / 'out',
                    sections_path=bad_sections,
                    template_path=self.fixture_template,
                )
        self.assertIn('test_half', str(ctx.exception))

    def test_read_answers_m4_unblinding_and_counts_only(self) -> None:
        m4_dir = self.tmp_path / 'm4'
        key_path = self.tmp_path / 'keys' / 'm4_key.json'
        with self._patch_fixture_template_sha():
            mod.build_m4(
                M4_INPUT,
                m4_dir,
                sections_path=self.synthetic_sections,
                seed=21104,
                template_path=self.fixture_template,
                key_out=key_path,
            )

        secret_note = 'PRIVATE_NOTE_MUST_NOT_APPEAR_IN_OUTPUT'
        m4_key = json.loads(key_path.read_text(encoding='utf-8'))
        m4_answers = {}
        expected_c = 0
        expected_a = 0
        expected_tie = 0
        for idx, (cid, meta) in enumerate(sorted(m4_key['items'].items())):
            if idx < 10:
                dec = 'accept' if meta['option_y'] == 'C' else 'reject'
                expected_c += 1
            elif idx < 15:
                dec = 'accept' if meta['option_y'] == 'A' else 'reject'
                expected_a += 1
            else:
                dec = 'revise'
                expected_tie += 1
            m4_answers[cid] = {'decision': dec, 'note': secret_note if idx == 0 else ''}

        # Also test wrapped {page_id: <diff-review-answers/1>} shape
        m4_answers_path = self.tmp_path / 'm4_answers.json'
        m4_answers_path.write_text(
            json.dumps({
                m4_key['page']: {
                    'schema': 'diff-review-answers/1',
                    'doc_id': m4_key['page'],
                    'answers': m4_answers,
                }
            }),
            encoding='utf-8',
        )
        m4_res = mod.read_answers('m4', key_path, m4_answers_path)
        self.assertEqual(m4_res['kind'], 'm4')
        self.assertEqual(m4_res['total'], 20)
        self.assertEqual(m4_res['answered'], 20)
        self.assertTrue(m4_res['complete'])
        self.assertEqual(
            m4_res['counts'],
            {
                'prefer_condition_c': expected_c,
                'prefer_condition_a': expected_a,
                'tie_or_neither': expected_tie,
                'unanswered': 0,
            },
        )
        self.assertEqual(m4_res['notes'], 1)
        self.assertNotIn(secret_note, json.dumps(m4_res))
        self.assertEqual(
            sum(
                v['prefer_condition_c'] + v['prefer_condition_a'] + v['tie_or_neither']
                for v in m4_res['by_move'].values()
            ),
            20,
        )

    def test_cli_m4_flag_and_subcommands_with_key_out(self) -> None:
        m4_dir = self.tmp_path / 'cli_m4'
        key_out = self.tmp_path / 'cli_keys' / 'm4_key.json'

        with self._patch_fixture_template_sha():
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = mod.main([
                    'build-m4',
                    '--input', str(M4_INPUT),
                    '--sections', str(self.synthetic_sections),
                    '--out', str(m4_dir),
                    '--key-out', str(key_out),
                    '--seed', '21104',
                    '--template', str(self.fixture_template),
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(buf.getvalue())['pair_count'], 20)
            self.assertFalse((m4_dir / 'm4_key.json').exists())
            self.assertTrue(key_out.is_file())

            m4_flag_dir = self.tmp_path / 'cli_m4_flag'
            key_out_2 = self.tmp_path / 'cli_keys' / 'm4_key_2.json'
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = mod.main([
                    '--m4',
                    '--input', str(M4_INPUT),
                    '--sections', str(self.synthetic_sections),
                    '--out', str(m4_flag_dir),
                    '--key-out', str(key_out_2),
                    '--seed', '21104',
                    '--template', str(self.fixture_template),
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(buf.getvalue())['pair_count'], 20)
            self.assertFalse((m4_flag_dir / 'm4_key.json').exists())
            self.assertTrue(key_out_2.is_file())

        ans_path = self.tmp_path / 'empty_answers.json'
        ans_path.write_text('{}', encoding='utf-8')
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = mod.main([
                'read-answers',
                '--kind', 'm4',
                '--key', str(key_out),
                '--answers', str(ans_path),
            ])
        self.assertEqual(rc, 0)
        out_ans = json.loads(buf.getvalue())
        self.assertEqual(out_ans['answered'], 0)
        self.assertEqual(out_ans['total'], 20)

    def test_i9_hygiene_no_network_or_ml_imports(self) -> None:
        code = (
            'import sys, service.review_d211_touchpoints; '
            'bad = [m for m in ("torch", "transformers", "onnxruntime", "numpy", "scipy", "sklearn", '
            '"requests", "httpx", "urllib.request", "http.client", "socket") if m in sys.modules]; '
            'assert not bad, f"disallowed imports loaded: {bad}"'
        )
        proc = subprocess.run(
            [sys.executable, '-c', code],
            cwd=str(REPO_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)

    @unittest.skipUnless(
        REAL_SECTIONS.is_file() and mod.DIFF_TEMPLATE.is_file(),
        'gitignored public-ood-eval/sections.jsonl or host diff-review template absent',
    )
    def test_real_sections_full_context_match(self) -> None:
        m4_summary = mod.build_m4(
            M4_INPUT,
            self.tmp_path / 'real_m4',
            sections_path=REAL_SECTIONS,
            key_out=self.tmp_path / 'real_keys' / 'm4_key.json',
        )
        self.assertEqual(m4_summary['context_matched'], 20)


if __name__ == '__main__':
    unittest.main()
