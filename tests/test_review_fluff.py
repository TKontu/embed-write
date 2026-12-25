"""Tests for service.review_fluff (D-192 Priority 1 / D-079 / D-080 / LP-27).

Covers deterministic freeze/verify-freeze/build/read-answers on synthetic fixtures,
mocked score-nli pipeline, give_aways() leak & I8 checks, private-path Refusal,
precision >= 0.80 bar checks, and zero torch/transformers import at module import.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from analysis.fluff_pacing import lint_non_directive_label
from service import review_fluff as rf, review_placement as rp
from service.review_calibration import Refusal

CLEAN = {'commit': 'd' * 40, 'dirty': False}
OUTSIDE = (b'<!doctype html><script type="application/json" id="review-data">', b'</script><p>end')
PINNED_TEMPLATE_SHA = 'dae68dc7dc986552f6c8f5cdad56a16198ca6e09e1a2a2549241a475fce1544a'
TEMPLATE_SHA = rf.TEMPLATE_SHA


def _make_fixture(
    base: Path,
    *,
    n_docs: int = 6,
    sections_per_doc: int = 3,
    include_test_half: bool = False,
) -> dict[str, str]:
    """Create synthetic mv136/mv134 public.jsonl & table-public.jsonl under ``base``."""
    mv136 = base / 'moves/mv136-r313'
    mv134 = base / 'moves/mv134-r313'
    mv136.mkdir(parents=True, exist_ok=True)
    mv134.mkdir(parents=True, exist_ok=True)

    pub_rows: list[dict] = []
    tbl_rows: list[dict] = []

    headings = ('Introduction', 'Methods', 'Discussion')
    for d in range(n_docs):
        doc_id = f'synth_doc_{d:02d}'
        for s in range(sections_per_doc):
            sec_id = f'sec-{s + 1}'
            heading = headings[s % len(headings)]
            # Build 4 sentences per section:
            # 0: substantive context sentence (with numeric quantity)
            # 1: structural filler (signposting_or_metadiscourse, no substantive marks, low concrete density)
            # 2: zero-delta entailed sentence (paraphrase of s0, will get high mocked entailment prob)
            # 3: substantive finding sentence (cites_source + quantified)
            s0 = f'The experiment measured thermal drift across {12 + d + s} sensor channels in steady air.'
            s1 = 'In this section, we will discuss the main themes and outline the framing.'
            s2 = f'Thermal drift across the sensor channels was measured during steady air runs in trial {d}_{s}.'
            s3 = f'Observed drift stayed below {2 + s}.5 percent across all tested intervals [1].'
            p0 = f'{s0} {s1}'
            p1 = f'{s2} {s3}'

            pub_rows.append({
                'doc': doc_id,
                'section': sec_id,
                'heading': heading,
                'area': 'physics',
                'source': 'arxiv',
                'stretch': [0, 4],
                'use': 'test_half' if (include_test_half and d == 0 and s == 0) else 'main',
                'paragraphs': [
                    {'text': p0, 'frame': [s0, s1]},
                    {'text': p1, 'frame': [s2, s3]},
                ],
            })

            def _marks(yes_set: set[str]) -> dict[str, dict]:
                all_m = (
                    'hedged', 'cites_source', 'quantified', 'evaluative',
                    'comparative_or_contrastive', 'causal_or_explanatory',
                    'signposting_or_metadiscourse', 'states_own_conclusion',
                )
                return {
                    m: {'A': 'yes' if m in yes_set else 'no', 'B': 'yes' if m in yes_set else 'no',
                        'soft': 1.0 if m in yes_set else 0.0}
                    for m in all_m
                }

            specs = [
                (0, 'describe_method_or_procedure', {'quantified'}),
                (1, 'other', {'signposting_or_metadiscourse'}),
                (2, 'provide_background_or_context', set()),
                (3, 'report_finding_or_observation', {'quantified', 'cites_source'}),
            ]
            for idx, role_name, mset in specs:
                tbl_rows.append({
                    'doc': doc_id,
                    'section': sec_id,
                    'sentence': idx,
                    'area': 'physics',
                    'source': 'arxiv',
                    'counts': False,
                    'fold': None,
                    'top_up': [],
                    'training': 'never',
                    'use': 'main',
                    'role': {'A': role_name, 'B': role_name, 'soft': {role_name: 1.0}},
                    'marks': _marks(mset),
                })

    (mv136 / 'public.jsonl').write_text(
        ''.join(json.dumps(r) + '\n' for r in pub_rows), encoding='utf-8')
    (mv134 / 'table-public.jsonl').write_text(
        ''.join(json.dumps(r) + '\n' for r in tbl_rows), encoding='utf-8')

    return {name: hashlib.sha256((base / name).read_bytes()).hexdigest() for name in rf.INPUTS}


def _fake_batch_scorer(pairs: list[tuple[str, str]], **_kwargs) -> list[float]:
    """Deterministic CPU stub returning high entailment on sentence 2 and low otherwise."""
    out: list[float] = []
    for _ctx, sent in pairs:
        if 'during steady air runs in trial' in sent:
            out.append(0.93)
        elif 'outline the framing' in sent and 'trial' not in sent:
            # Make half of structural fillers also entailed (combined trigger)
            out.append(0.91 if ('12 ' in _ctx or '14 ' in _ctx) else 0.25)
        else:
            out.append(0.12)
    return out


class ReviewFluffTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.output = self.base / 'output'
        self.out = self.base / 'out'
        self.root = self.base / 'root'
        self.template = self.base / 'index.html'
        self.template.write_bytes(OUTSIDE[0] + b'\n{}\n' + OUTSIDE[1])
        self.pins = _make_fixture(self.output)
        tpl_sha = hashlib.sha256(self.template.read_bytes()).hexdigest()
        for target, name, value in (
            (rf, 'OUTPUT', self.output),
            (rf, 'INPUTS', self.pins),
            (rf, 'TEMPLATE', self.template),
            (rf, 'TEMPLATE_SHA', tpl_sha),
            (rp, 'code_commit', lambda: CLEAN),
        ):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def _run_pipeline(self, out: Path | None = None, root: Path | None = None):
        out = out or self.out
        root = root or self.root
        with mock.patch.object(rf, '_score_pairs_deberta', side_effect=_fake_batch_scorer):
            nli_res = rf.score_nli(out)
        frz_res = rf.freeze(out)
        ver_res = rf.verify_freeze(out)
        bld_res = rf.build(out, root)
        html = (root / f'pages/{rf.PAGE}.html').read_text(encoding='utf-8')
        doc = json.loads(html[len(OUTSIDE[0]):-len(OUTSIDE[1])])
        return nli_res, frz_res, ver_res, bld_res, html, doc

    def _save_answers(self, doc: dict, answers: dict) -> Path:
        path = self.root / 'answers.json'
        path.write_text(json.dumps({
            rf.PAGE: {'schema': 'doc-review-answers/1', 'doc_id': doc['id'], 'answers': answers},
        }), encoding='utf-8')
        return path

    def test_pinned_template_sha_and_page_id(self):
        self.assertEqual(TEMPLATE_SHA, PINNED_TEMPLATE_SHA)
        self.assertEqual(rf.PAGE, 'd192-fluff-r313')

    def test_zero_torch_import_on_module_import(self):
        proc = subprocess.run(
            [
                sys.executable, '-c',
                "import sys, service.review_fluff; "
                "assert 'torch' not in sys.modules, 'torch imported'; "
                "assert 'transformers' not in sys.modules, 'transformers imported'; "
                "print('ok')",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertEqual(proc.stdout.strip(), 'ok')

    def test_score_nli_freeze_verify_and_build_deterministic_and_balanced(self):
        nli_res, frz_res, ver_res, bld_res, html, doc = self._run_pipeline()
        self.assertTrue(ver_res['ok'])
        self.assertEqual(nli_res['documents'], 6)
        self.assertEqual(nli_res['sections'], 18)
        self.assertEqual(nli_res['sentences'], 72)
        self.assertGreaterEqual(nli_res['candidates'], rf.SAMPLE_SIZE)
        self.assertEqual(frz_res['flags'], rf.SAMPLE_SIZE)
        self.assertEqual(bld_res['flags'], rf.SAMPLE_SIZE)
        self.assertEqual(doc['schema'], 'doc-review/1')
        self.assertEqual(rf.give_aways(html, forbidden_docs={f'synth_doc_{i:02d}' for i in range(6)}), [])

        # Balanced across structural and entailment triggers and multiple docs
        self.assertGreater(frz_res['documents'], 1)
        by_trig = frz_res['by_trigger']
        self.assertGreater(by_trig.get('structural', 0) + by_trig.get('both', 0), 0)
        self.assertGreater(by_trig.get('entailment', 0) + by_trig.get('both', 0), 0)

        # All annotations anchor in-place on paragraph blocks (0 heading anchors)
        blocks = {b['id']: b for b in doc['blocks']}
        self.assertEqual(len(doc['annotations']), rf.SAMPLE_SIZE)
        for a in doc['annotations']:
            self.assertEqual(a['side'], 'right')
            self.assertEqual(a['kind'], 'question')
            self.assertEqual(blocks[a['block']]['type'], 'p')
            self.assertIn(a['quote'], blocks[a['block']]['text'])
            self.assertGreaterEqual(a['occurrence'], 1)

        # Byte-for-byte determinism across independent runs
        out2, root2 = self.base / 'out2', self.base / 'root2'
        _, _, _, _, html2, _ = self._run_pipeline(out=out2, root=root2)
        self.assertEqual((out2 / 'freeze.json').read_bytes(), (self.out / 'freeze.json').read_bytes())
        self.assertEqual(html2, html)

    def test_give_aways_catches_leaked_ids_and_banned_i8_words(self):
        _, _, _, _, html, doc = self._run_pipeline()
        self.assertEqual(rf.give_aways(html, forbidden_docs={'synth_doc_00'}), [])

        # Leaked doc ID in chrome
        leaked_doc = dict(doc, subtitle=doc['subtitle'] + ' synth_doc_00')
        bad_html = OUTSIDE[0].decode() + json.dumps(leaked_doc) + OUTSIDE[1].decode()
        self.assertTrue(any('document id' in msg for msg in rf.give_aways(bad_html, forbidden_docs={'synth_doc_00'})))

        # Raw section key in heading
        bad_blocks = [dict(b) for b in doc['blocks']]
        bad_blocks[0]['text'] = 'paper.md#sec-1'
        bad_html2 = OUTSIDE[0].decode() + json.dumps(dict(doc, blocks=bad_blocks)) + OUTSIDE[1].decode()
        self.assertTrue(any('raw section key' in msg for msg in rf.give_aways(bad_html2)))

        # Banned I8 words and D-197 judgmental/prescriptive words in chrome
        for banned in (
            'quality', 'score', 'correct', 'coherence',
            'filler', 'fluff', 'cuttable', 'trim', 'keep', 'delete', 'remove', 'rewrite',
        ):
            bad_doc = dict(doc, subtitle=f'Checking {banned} here.')
            bad_html3 = OUTSIDE[0].decode() + json.dumps(bad_doc) + OUTSIDE[1].decode()
            hits = rf.give_aways(bad_html3)
            self.assertTrue(any('banned' in msg.lower() for msg in hits), msg=f'missed banned word {banned}: {hits}')

    def test_d197_all_copy_and_rendered_chrome_are_strictly_descriptive(self):
        # Every static label, category, choice, hint, reason label, title, and subtitle passes D-197 lint.
        for text in (
            rf.TITLE,
            rf.SUBTITLE,
            rf.QUESTION,
            *rf.CHOICES,
            *rf.CHOICE_LABELS.values(),
            *rf.OPTION_HINTS.keys(),
            *rf.OPTION_HINTS.values(),
            *rf.REASON_LABELS.keys(),
            *rf.REASON_LABELS.values(),
        ):
            lint_non_directive_label(text)
        for cat in rf.CATEGORIES:
            lint_non_directive_label(cat['key'])
            lint_non_directive_label(cat['label'])
            lint_non_directive_label(cat['hint'])

        _, _, _, _, _, doc = self._run_pipeline()
        lint_non_directive_label(doc['title'])
        lint_non_directive_label(doc['subtitle'])
        for k, v in doc['meta'].items():
            lint_non_directive_label(k)
            lint_non_directive_label(v)
        for a in doc['annotations']:
            lint_non_directive_label(a['title'])
            lint_non_directive_label(a['body'])
            for opt in a['options']:
                lint_non_directive_label(opt)
            for k, v in (a.get('fields') or {}).items():
                lint_non_directive_label(k)
                lint_non_directive_label(str(v))

    def test_out_inside_root_and_tracked_repo_paths_refused(self):
        with mock.patch.object(rf, '_score_pairs_deberta', side_effect=_fake_batch_scorer):
            rf.score_nli(self.out)
        rf.freeze(self.out)

        # OUT inside ROOT refused
        nested_out = self.root / 'nested_out'
        with self.assertRaises(Refusal):
            rf.build(nested_out, self.root)

        # Tracked repo path refused for score_nli / freeze / build
        repo_path = Path(__file__).resolve().parent.parent / 'service'
        with self.assertRaises(Refusal):
            rf.score_nli(repo_path)
        with self.assertRaises(Refusal):
            rf.freeze(repo_path)

    def test_test_half_refused(self):
        bad_pins = _make_fixture(self.output, include_test_half=True)
        with mock.patch.object(rf, 'INPUTS', bad_pins):
            with self.assertRaises(Refusal):
                with mock.patch.object(rf, '_score_pairs_deberta', side_effect=_fake_batch_scorer):
                    rf.score_nli(self.out)

    def test_read_answers_precision_and_bar(self):
        _, _, _, _, _, doc = self._run_pipeline()
        q_ids = [a['id'] for a in doc['annotations']]
        self.assertEqual(len(q_ids), rf.SAMPLE_SIZE)

        # Case 1: 24/30 low_contextual_value (0.80 exact), 3 partial_restatement (broad 27/30 = 0.90), 3 substantive
        ans1 = {}
        for i, qid in enumerate(q_ids):
            if i < 24:
                choice = rf.CHOICE_LABELS['low_contextual_value']
            elif i < 27:
                choice = rf.CHOICE_LABELS['partial_restatement']
            else:
                choice = rf.CHOICE_LABELS['substantive_content']
            ans1[qid] = {'status': 'decided', 'choice': choice, 'note': 'n' if i == 0 else ''}
        p1 = self._save_answers(doc, ans1)
        r1 = rf.read_answers(self.out, p1)
        self.assertEqual(r1['answered'], 30)
        self.assertTrue(r1['complete'])
        self.assertAlmostEqual(r1['strict_precision'], 0.80, places=6)
        self.assertAlmostEqual(r1['broad_precision'], 0.90, places=6)
        self.assertTrue(r1['strict_meets_bar'])
        self.assertTrue(r1['broad_meets_bar'])
        self.assertEqual(r1['notes'], 1)

        # Case 2: 23/30 low_contextual_value (0.7667 < 0.80 -> strict fails), 1 partial (broad 24/30 = 0.80 -> broad passes)
        ans2 = {}
        for i, qid in enumerate(q_ids):
            if i < 23:
                choice = rf.CHOICE_LABELS['low_contextual_value']
            elif i < 24:
                choice = rf.CHOICE_LABELS['partial_restatement']
            else:
                choice = rf.CHOICE_LABELS['substantive_content']
            ans2[qid] = {'status': 'decided', 'choice': choice, 'note': ''}
        p2 = self._save_answers(doc, ans2)
        r2 = rf.read_answers(self.out, p2)
        self.assertAlmostEqual(r2['strict_precision'], 23 / 30, places=6)
        self.assertAlmostEqual(r2['broad_precision'], 24 / 30, places=6)
        self.assertFalse(r2['strict_meets_bar'])
        self.assertTrue(r2['broad_meets_bar'])

        # Case 3: 0 answered -> None precision, False meets_bar
        p3 = self._save_answers(doc, {})
        r3 = rf.read_answers(self.out, p3)
        self.assertEqual(r3['answered'], 0)
        self.assertFalse(r3['complete'])
        self.assertIsNone(r3['strict_precision'])
        self.assertIsNone(r3['broad_precision'])
        self.assertFalse(r3['strict_meets_bar'])
        self.assertFalse(r3['broad_meets_bar'])


if __name__ == '__main__':
    unittest.main()
