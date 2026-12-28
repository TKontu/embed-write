"""TDD unit tests for service.review_d211_touchpoints (D-211 M3/M4, D-199, D-080, D-197, I8, I9)."""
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

from service import review_d211_touchpoints as mod

REPO_DIR = Path(__file__).resolve().parents[1]
M3_INPUT = REPO_DIR / 'experiments' / 'results' / 'D211-M3-touchpoint-15pair.json'
M4_INPUT = REPO_DIR / 'experiments' / 'results' / 'D211-M4-touchpoint-20pair.json'
REAL_SECTIONS = Path('/work/embed-write/output/public-ood-eval/sections.jsonl')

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
    """Create a small self-contained sections.jsonl matching one M3 and one M4 pair."""
    m3 = json.loads(M3_INPUT.read_text(encoding='utf-8'))
    m4 = json.loads(M4_INPUT.read_text(encoding='utf-8'))
    p3 = m3['pairs'][0]
    p4 = m4['pairs'][0]

    rows = [
        {
            'doc': p3['doc_id'],
            'section': 'sec-1',
            'heading': p3['anchor_a']['section_heading'],
            'paragraphs': [
                {
                    'paragraph': 0,
                    'text': (
                        'Lead context sentence before anchor A. '
                        + p3['anchor_a']['sentence_text']
                        + ' Trailing context sentence after anchor A.'
                    ),
                }
            ],
        },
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

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_template_sha_verification_matches_and_refuses_tampered(self) -> None:
        self.assertTrue(mod.DIFF_TEMPLATE.is_file())
        self.assertEqual(mod.sha256_bytes(mod.DIFF_TEMPLATE.read_bytes()), mod.DIFF_TEMPLATE_SHA)

        tampered = self.tmp_path / 'tampered.html'
        tampered.write_text(
            mod.DIFF_TEMPLATE.read_text(encoding='utf-8') + '\n<!-- tampered -->\n',
            encoding='utf-8',
        )
        with self.assertRaises(mod.Refusal):
            mod.build_m3(
                M3_INPUT,
                self.tmp_path / 'm3_out',
                sections_path=self.synthetic_sections,
                template_path=tampered,
            )
        with self.assertRaises(ValueError):
            mod.build_m4(
                M4_INPUT,
                self.tmp_path / 'm4_out',
                sections_path=self.synthetic_sections,
                template_path=tampered,
            )
        with self.assertRaises(mod.Refusal):
            mod.build_m3(M3_INPUT, self.tmp_path / 'm3_missing', template_path=self.tmp_path / 'nope.html')

    def test_build_m3_structure_context_blinding_and_lints(self) -> None:
        out_dir = self.tmp_path / 'm3_out'
        summary = mod.build_m3(M3_INPUT, out_dir, sections_path=self.synthetic_sections)

        html_path = out_dir / 'index.html'
        key_path = out_dir / 'm3_key.json'
        self.assertTrue(html_path.is_file())
        self.assertTrue(key_path.is_file())
        self.assertEqual(summary['pair_count'], 15)
        self.assertEqual(summary['template_sha256'], mod.DIFF_TEMPLATE_SHA)
        self.assertGreaterEqual(summary['anchor_a_context_matched'], 1)

        html = html_path.read_text(encoding='utf-8')
        data = _extract_review_data(html)
        self.assertEqual(data['schema'], 'diff-review/1')
        self.assertEqual(len(data['changes']), 15)

        # Full surrounding paragraph context injected for pair_01 anchor_a; synthetic anchor_b falls back cleanly.
        p01 = next(b for b in data['blocks'] if b['id'] == 'p01')
        ops = p01['ops']
        old_text = ''.join(op[1] for op in ops if op[0] in ('=', '-'))
        new_text = ''.join(op[1] for op in ops if op[0] in ('=', '+'))
        self.assertIn('Lead context sentence before anchor A.', old_text)
        self.assertIn('Trailing context sentence after anchor A.', old_text)
        self.assertGreater(len(new_text), 10)

        # Zero ground_truth_class / conflict_subtype / pair_id leakage into index.html
        for forbidden in (
            'ground_truth_class',
            'scope_shift',
            'causal_shift',
            'qualifier_conflict',
            'direct_contradiction',
            'entailed_paraphrase',
            'bench_008_scope_shift',
        ):
            self.assertNotIn(forbidden, html, f'leaked {forbidden!r} into M3 HTML')

        # Zero D-197 / I8 banned words in user-facing chrome
        for line in _collect_chrome_strings(data):
            hits = BANNED_D197_I8_RE.findall(line)
            self.assertEqual(hits, [], f'banned D-197/I8 words {hits} in M3 chrome: {line!r}')

        # Key file holds the ground truth outside the HTML
        key = json.loads(key_path.read_text(encoding='utf-8'))
        self.assertEqual(key['kind'], 'm3')
        self.assertEqual(len(key['items']), 15)
        self.assertEqual(key['items']['pair_01']['ground_truth_class'], 'scope_shift')

    def test_build_m4_structure_context_deterministic_blinding_and_lints(self) -> None:
        out_1 = self.tmp_path / 'm4_out_1'
        out_2 = self.tmp_path / 'm4_out_2'
        summary_1 = mod.build_m4(M4_INPUT, out_1, sections_path=self.synthetic_sections, seed=21104)
        summary_2 = mod.build_m4(M4_INPUT, out_2, sections_path=self.synthetic_sections, seed=21104)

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

        # Context paragraph injected around Option X and Option Y via equal/del/ins ops
        p01 = next(b for b in data['blocks'] if b['id'] == 'p01')
        ops = p01['ops']
        self.assertEqual(ops[0][0], '=')
        self.assertIn('Lead context sentence before original.', ops[0][1])
        self.assertEqual(ops[-1][0], '=')
        self.assertIn('Trailing context sentence after original.', ops[-1][1])
        self.assertTrue(any(op[0] == '-' and op[2] == 'pair_01' for op in ops))
        self.assertTrue(any(op[0] == '+' and op[2] == 'pair_01' for op in ops))

        # Deterministic blind randomization has both A-first and C-first across 20 pairs
        key = json.loads((out_1 / 'm4_key.json').read_text(encoding='utf-8'))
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

    def test_refuses_test_half_in_sections(self) -> None:
        bad_sections = self.tmp_path / 'bad_sections.jsonl'
        bad_sections.write_text(
            json.dumps({'doc': 'x', 'section': 'sec-1', 'use': 'test_half', 'paragraphs': []}) + '\n',
            encoding='utf-8',
        )
        with self.assertRaises(mod.Refusal):
            mod.build_m3(M3_INPUT, self.tmp_path / 'out', sections_path=bad_sections)

    def test_read_answers_m3_and_m4_unblinding_and_counts_only(self) -> None:
        m3_dir = self.tmp_path / 'm3'
        m4_dir = self.tmp_path / 'm4'
        mod.build_m3(M3_INPUT, m3_dir, sections_path=self.synthetic_sections)
        mod.build_m4(M4_INPUT, m4_dir, sections_path=self.synthetic_sections, seed=21104)

        m3_key = json.loads((m3_dir / 'm3_key.json').read_text(encoding='utf-8'))
        m3_answers_path = self.tmp_path / 'm3_answers.json'
        secret_note = 'PRIVATE_NOTE_MUST_NOT_APPEAR_IN_OUTPUT'
        m3_answers_path.write_text(
            json.dumps({
                'schema': 'diff-review-answers/1',
                'doc_id': m3_key['page'],
                'answers': {
                    'pair_01': {'decision': 'accept', 'note': secret_note},
                    'pair_02': {'decision': 'reject', 'note': ''},
                    'pair_03': {'decision': 'revise', 'note': None},
                },
            }),
            encoding='utf-8',
        )
        m3_res = mod.read_answers('m3', m3_dir / 'm3_key.json', m3_answers_path)
        self.assertEqual(m3_res['kind'], 'm3')
        self.assertEqual(m3_res['total'], 15)
        self.assertEqual(m3_res['answered'], 3)
        self.assertFalse(m3_res['complete'])
        self.assertEqual(
            m3_res['counts'],
            {
                'real_conflict': 1,
                'no_conflict': 1,
                'uncertain_or_context': 1,
                'unanswered': 12,
            },
        )
        self.assertEqual(m3_res['notes'], 1)
        self.assertNotIn(secret_note, json.dumps(m3_res))

        # Test M4 unblinding math: accept -> option_y, reject -> option_x, revise -> tie_or_neither
        m4_key = json.loads((m4_dir / 'm4_key.json').read_text(encoding='utf-8'))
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
        m4_res = mod.read_answers('m4', m4_dir / 'm4_key.json', m4_answers_path)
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

    def test_cli_subcommands(self) -> None:
        m3_dir = self.tmp_path / 'cli_m3'
        m4_dir = self.tmp_path / 'cli_m4'

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = mod.main([
                'build-m3',
                '--input', str(M3_INPUT),
                '--sections', str(self.synthetic_sections),
                '--out', str(m3_dir),
            ])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(buf.getvalue())['pair_count'], 15)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = mod.main([
                'build-m4',
                '--input', str(M4_INPUT),
                '--sections', str(self.synthetic_sections),
                '--out', str(m4_dir),
                '--seed', '21104',
            ])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(buf.getvalue())['pair_count'], 20)

        ans_path = self.tmp_path / 'empty_answers.json'
        ans_path.write_text('{}', encoding='utf-8')
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = mod.main([
                'read-answers',
                '--kind', 'm4',
                '--key', str(m4_dir / 'm4_key.json'),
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

    @unittest.skipUnless(REAL_SECTIONS.is_file(), 'gitignored public-ood-eval/sections.jsonl absent')
    def test_real_sections_full_context_match(self) -> None:
        m3_summary = mod.build_m3(M3_INPUT, self.tmp_path / 'real_m3', sections_path=REAL_SECTIONS)
        m4_summary = mod.build_m4(M4_INPUT, self.tmp_path / 'real_m4', sections_path=REAL_SECTIONS)
        self.assertEqual(m3_summary['anchor_a_context_matched'], 15)
        self.assertEqual(m4_summary['context_matched'], 20)


if __name__ == '__main__':
    unittest.main()
