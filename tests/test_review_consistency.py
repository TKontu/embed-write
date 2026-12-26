"""Tests for service.review_consistency (D-192 Priority 2 / D-079 / D-080 / LP-27):
synthetic fixtures (no GPU or real data), deterministic score-nli/freeze/verify-freeze/build,
paired in-place doc-review/1 highlights, give_aways (IDs + I8 banned words), private path
refusals, zero top-level torch import, and read-answers precision tallies."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from analysis.entailment import EntailmentResult, LABEL_CONTRADICTS, LABEL_NEUTRAL
from service import review_consistency as rc, review_placement as rp
from service.review_calibration import Refusal

CLEAN = {'commit': 'c' * 40, 'dirty': False}
OUTSIDE = (b'<!doctype html><script type="application/json" id="review-data">', b'</script><p>end')
PINNED_TEMPLATE_SHA = 'dae68dc7dc986552f6c8f5cdad56a16198ca6e09e1a2a2549241a475fce1544a'
PINNED_DIFF_TEMPLATE_SHA = '0ea821cb0a0bd7060090f0d6db094acf1483c5497b0291ddadb5080fdd4e49c7'
TEMPLATE_SHA = rc.TEMPLATE_SHA  # captured before any test patches rc.TEMPLATE_SHA
DIFF_TEMPLATE_SHA = getattr(rc, 'DIFF_TEMPLATE_SHA', None)


def _make_fixture(
    base: Path,
    *,
    n_docs: int = 6,
    pairs_per_doc: int = 4,
    include_test_half: bool = False,
) -> dict[str, str]:
    """Create synthetic mv136 public.jsonl and mv134 table-public.jsonl under ``base``."""
    mv136 = base / 'moves/mv136-r313'
    mv134 = base / 'moves/mv134-r313'
    mv136.mkdir(parents=True, exist_ok=True)
    mv134.mkdir(parents=True, exist_ok=True)

    sec_rows: list[dict] = []
    tab_rows: list[dict] = []

    for d_idx in range(n_docs):
        doc_id = f'synth_doc_{d_idx:02d}'
        sec_a_paras: list[dict] = []
        sec_b_paras: list[dict] = []
        sec_a_sents: list[str] = []
        sec_b_sents: list[str] = []

        for p_idx in range(pairs_per_doc):
            tag = f'd{d_idx}p{p_idx}'
            if p_idx % 2 == 0:
                # Numerical / date conflict pair
                if p_idx % 4 == 0:
                    s_a = f'The cohort {tag} temperature averaged 42.0 kg across sensors.'
                    s_b = f'The cohort {tag} temperature averaged 89.0 kg across sensors.'
                else:
                    s_a = f'The registry {tag} calibration began in 2019 for the baseline.'
                    s_b = f'The registry {tag} calibration began in 2024 for the baseline.'
                role_a = 'provide_background_or_context'
                role_b = 'provide_background_or_context'
                own_conc = 'no'
            else:
                # Factual contradiction pair (matching report_finding_or_observation + high lexical overlap)
                s_a = f'The catalyst {tag} increased reactor yield significantly under vacuum.'
                s_b = f'The catalyst {tag} decreased reactor yield significantly under vacuum.'
                role_a = 'report_finding_or_observation'
                role_b = 'report_finding_or_observation'
                own_conc = 'yes'

            lead_a = f'Opening context for panel {tag} in the first section.'
            lead_b = f'Follow-up summary for panel {tag} in the closing section.'
            sec_a_paras.append({'text': f'{lead_a} {s_a}', 'frame': [lead_a, s_a]})
            sec_b_paras.append({'text': f'{lead_b} {s_b}', 'frame': [lead_b, s_b]})
            sec_a_sents.extend([(lead_a, 'provide_background_or_context', 'no'), (s_a, role_a, own_conc)])
            sec_b_sents.extend([(lead_b, 'provide_background_or_context', 'no'), (s_b, role_b, own_conc)])

        sec_rows.append({
            'doc': doc_id,
            'section': 'sec-1',
            'area': 'synth',
            'source': 'synth',
            'use': 'test_half' if (include_test_half and d_idx == 0) else 'main',
            'heading': 'Results',
            'stretch': [0, len(sec_a_sents)],
            'paragraphs': sec_a_paras,
        })
        sec_rows.append({
            'doc': doc_id,
            'section': 'sec-2',
            'area': 'synth',
            'source': 'synth',
            'use': 'main',
            'heading': 'Conclusion',
            'stretch': [0, len(sec_b_sents)],
            'paragraphs': sec_b_paras,
        })

        for sec_id, sent_specs in (('sec-1', sec_a_sents), ('sec-2', sec_b_sents)):
            for s_idx, (_stext, role_name, conc_flag) in enumerate(sent_specs):
                tab_rows.append({
                    'doc': doc_id,
                    'section': sec_id,
                    'sentence': s_idx,
                    'area': 'synth',
                    'source': 'synth',
                    'use': 'main',
                    'counts': False,
                    'top_up': [],
                    'fold': None,
                    'training': 'never',
                    'role': {'A': role_name, 'B': role_name, 'soft': {role_name: 1.0}},
                    'marks': {
                        'states_own_conclusion': {
                            'A': conc_flag,
                            'B': conc_flag,
                            'soft': 1.0 if conc_flag == 'yes' else 0.0,
                        },
                    },
                })

    (mv136 / 'public.jsonl').write_text(
        ''.join(json.dumps(r) + '\n' for r in sec_rows), encoding='utf-8'
    )
    (mv134 / 'table-public.jsonl').write_text(
        ''.join(json.dumps(r) + '\n' for r in tab_rows), encoding='utf-8'
    )
    return {name: hashlib.sha256((base / name).read_bytes()).hexdigest() for name in rc.INPUTS}


def _fake_nli(premise: str, hypothesis: str) -> EntailmentResult:
    """Deterministic fake NLI scorer: flags 'increased' vs 'decreased' as contradiction."""
    if ('increased' in premise and 'decreased' in hypothesis) or (
        'decreased' in premise and 'increased' in hypothesis
    ):
        return EntailmentResult(
            label=LABEL_CONTRADICTS,
            entailment_prob=0.02,
            neutral_prob=0.06,
            contradiction_prob=0.92,
            rationale='opposite direction',
        )
    return EntailmentResult(
        label=LABEL_NEUTRAL,
        entailment_prob=0.10,
        neutral_prob=0.80,
        contradiction_prob=0.10,
        rationale='',
    )


class ReviewConsistencyTests(unittest.TestCase):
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
            (rc, 'OUTPUT', self.output),
            (rc, 'INPUTS', self.pins),
            (rc, 'TEMPLATE', self.template),
            (rc, 'TEMPLATE_SHA', tpl_sha),
            (rp, 'code_commit', lambda: CLEAN),
        ):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def built(self, out=None, root=None):
        out = self.out if out is None else out
        root = self.root if root is None else root
        rc.score_nli(out, nli_fn=_fake_nli)
        rc.freeze(out)
        got = rc.build(out, root)
        html = (root / f'pages/{rc.PAGE}.html').read_text(encoding='utf-8')
        doc = json.loads(html[len(OUTSIDE[0]):-len(OUTSIDE[1])])
        return got, html, doc

    def save(self, doc, answers):
        path = self.root / 'answers.json'
        path.write_text(
            json.dumps({
                rc.PAGE: {'schema': 'doc-review-answers/1', 'doc_id': doc['id'], 'answers': answers},
            }),
            encoding='utf-8',
        )
        return path

    def test_import_does_not_load_torch_or_transformers(self):
        proc = subprocess.run(
            [
                sys.executable,
                '-c',
                'import sys, service.review_consistency; '
                'assert "torch" not in sys.modules, "torch imported"; '
                'assert "transformers" not in sys.modules, "transformers imported"',
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_pinned_template_sha_and_page_id(self):
        self.assertEqual(TEMPLATE_SHA, PINNED_TEMPLATE_SHA)
        self.assertEqual(rc.PAGE, 'd192-consistency-r313-v2')
        self.assertEqual(rc.SAMPLE_SIZE, 30)

    def test_score_freeze_verify_and_build_are_deterministic_and_paired_inplace(self):
        got, html, doc = self.built()
        self.assertEqual(rc.verify_freeze(self.out)['ok'], True)
        self.assertEqual(doc['schema'], 'doc-review/1')
        self.assertGreater(got['flags'], 0)
        self.assertLessEqual(got['flags'], rc.SAMPLE_SIZE)
        self.assertEqual(got['annotations'], got['flags'] * 2)
        self.assertEqual(set(doc['option_hints']), set(rc.CHOICE_LABELS.values()))

        # Balanced selection includes both numerical/date conflicts and factual contradictions
        freeze_rec = json.loads((self.out / 'freeze.json').read_text(encoding='utf-8'))
        kinds = {x['kind'] for x in freeze_rec['chosen']}
        self.assertIn('factual_contradiction', kinds)
        self.assertTrue(kinds & {'quantity_conflict', 'date_conflict'})

        # Two distinct top-level categories with hex colors
        cats = {c['key']: c for c in doc['categories']}
        self.assertEqual([c['key'] for c in doc['categories']], ['flagged_conflict', 'paired_earlier'])
        for c in cats.values():
            self.assertRegex(c['color'], r'^#[0-9A-Fa-f]{6}$')
            self.assertTrue(c['label'])
            self.assertTrue(c['hint'])
        self.assertNotEqual(cats['flagged_conflict']['color'].lower(), cats['paired_earlier']['color'].lower())

        # Byte-for-byte determinism across independent runs
        out2, root2 = self.base / 'out2', self.base / 'root2'
        _, html2, _ = self.built(out=out2, root=root2)
        self.assertEqual((out2 / 'freeze.json').read_bytes(), (self.out / 'freeze.json').read_bytes())
        self.assertEqual(html2, html)

        # Paired annotations anchor in-place on p blocks (0 heading anchors) in distinct blocks
        blocks = {b['id']: b for b in doc['blocks']}
        right = [a for a in doc['annotations'] if a['side'] == 'right']
        left = [a for a in doc['annotations'] if a['side'] == 'left']
        self.assertEqual(len(right), got['flags'])
        self.assertEqual(len(left), got['flags'])
        self.assertEqual([a['id'] for a in right], [f'q{i:02d}' for i in range(1, len(right) + 1)])
        self.assertEqual([a['id'] for a in left], [f's{i:02d}' for i in range(1, len(left) + 1)])

        for idx, (ra, la) in enumerate(zip(right, left, strict=True), 1):
            pair_tag = f'#{idx:02d}'
            self.assertEqual(ra['kind'], 'question')
            self.assertEqual(ra['category'], 'flagged_conflict')
            self.assertEqual(ra['options'], [rc.CHOICE_LABELS[c] for c in rc.CHOICES])
            self.assertEqual(ra['fields']['Pair'], pair_tag)
            self.assertEqual(blocks[ra['block']]['type'], 'p')
            self.assertIn(ra['quote'], blocks[ra['block']]['text'])

            self.assertEqual(la['kind'], 'source')
            self.assertEqual(la['category'], 'paired_earlier')
            self.assertEqual(la['fields']['Pair'], pair_tag)
            self.assertEqual(la['fields']['Linked'], f'Flag {pair_tag}')
            self.assertEqual(blocks[la['block']]['type'], 'p')
            self.assertIn(la['quote'], blocks[la['block']]['text'])
            self.assertNotEqual(ra['block'], la['block'])

            # D-198: right-margin bubble displays both paired segments and their section headings together
            self.assertIn(la['quote'], ra['body'])
            self.assertIn(ra['quote'], ra['body'])
            self.assertIn(ra['fields']['Paired section'], ra['body'])
            self.assertIn(la['fields']['Flagged section'], ra['body'])

        # Zero give-aways and zero leaked doc IDs
        forbidden_docs = {f'synth_doc_{i:02d}' for i in range(6)}
        self.assertEqual(rc.give_aways(html, forbidden_docs=forbidden_docs), [])
        self.assertNotIn('synth_doc_', html)

    def test_refuses_test_half(self):
        bad_output = self.base / 'bad_output'
        bad_pins = _make_fixture(bad_output, include_test_half=True)
        with mock.patch.object(rc, 'OUTPUT', bad_output), mock.patch.object(rc, 'INPUTS', bad_pins):
            with self.assertRaisesRegex(Refusal, 'test_half'):
                rc.score_nli(self.base / 'bad_out', nli_fn=_fake_nli)

    def test_refuses_out_inside_root_or_tracked_repo(self):
        rc.score_nli(self.out, nli_fn=_fake_nli)
        rc.freeze(self.out)
        # OUT inside ROOT
        nested_out = self.root / 'nested_out'
        rc.score_nli(nested_out, nli_fn=_fake_nli)
        rc.freeze(nested_out)
        with self.assertRaisesRegex(Refusal, 'inside the review root'):
            rc.build(nested_out, self.root)

        # OUT inside tracked repo directory
        repo_dir = Path(__file__).resolve().parent / '_should_not_create'
        with self.assertRaisesRegex(Refusal, 'git work tree'):
            rc.score_nli(repo_dir, nli_fn=_fake_nli)

    def test_refuses_changed_freeze_code_or_template(self):
        rc.score_nli(self.out, nli_fn=_fake_nli)
        rc.freeze(self.out)
        path = self.out / 'freeze.json'
        good = path.read_bytes()
        path.write_bytes(good.replace(b'"decision": "D-192"', b'"decision": "D-999"', 1))
        with self.assertRaisesRegex(Refusal, 'differs'):
            rc.verify_freeze(self.out)
        path.write_bytes(good)
        with mock.patch.object(rc, '_code_sha', lambda: 'd' * 64):
            with self.assertRaisesRegex(Refusal, 'changed'):
                rc.verify_freeze(self.out)
        (self.out / rc.TEMPLATE_COPY).write_bytes(b'corrupted')
        with self.assertRaisesRegex(Refusal, 'template'):
            rc.verify_freeze(self.out)

    def test_give_aways_catches_leaked_ids_and_banned_i8_words(self):
        _, html, _ = self.built()
        self.assertEqual(rc.give_aways(html, forbidden_docs={'synth_doc_00'}), [])

        def mutate(mutator):
            doc = json.loads(html[len(OUTSIDE[0]):-len(OUTSIDE[1])])
            mutator(doc)
            return OUTSIDE[0].decode('utf-8') + json.dumps(doc) + OUTSIDE[1].decode('utf-8')

        # Leaked doc ID
        bad_doc = mutate(lambda d: d['blocks'][0].__setitem__('text', 'synth_doc_00 Results'))
        self.assertTrue(rc.give_aways(bad_doc, forbidden_docs={'synth_doc_00'}))

        # Raw section key
        bad_sec = mutate(lambda d: d['blocks'][0].__setitem__('text', 'paper.md#abcdef12'))
        self.assertTrue(rc.give_aways(bad_sec))

        # Heading anchor
        bad_anc = mutate(lambda d: d['annotations'][0].__setitem__('block', 'h01'))
        self.assertTrue(rc.give_aways(bad_anc))

        # Banned I8 words in chrome
        for banned in ('quality', 'score', 'correct', 'coherence'):
            bad_i8 = mutate(lambda d, w=banned: d.__setitem__('subtitle', f'Checking {w} here.'))
            hits = rc.give_aways(bad_i8)
            self.assertTrue(any('I8' in h or w in h.lower() for h in hits), msg=f'missed banned word {banned!r}: {hits}')

        # D-197: banned judgmental/prescriptive words in chrome, options, and bubble template text
        for banned in ('filler', 'fluff', 'cuttable', 'trim', 'keep', 'delete', 'remove', 'rewrite'):
            bad_d197 = mutate(lambda d, w=banned: d.__setitem__('subtitle', f'Labeling {w} passages.'))
            hits = rc.give_aways(bad_d197)
            self.assertTrue(any('D-197' in h or w in h.lower() for h in hits), msg=f'missed D-197 word {banned!r}: {hits}')

        bad_opt = mutate(lambda d: d['annotations'][0]['options'].__setitem__(0, 'Trim passage'))
        self.assertTrue(any('D-197' in h or 'trim' in h.lower() for h in rc.give_aways(bad_opt)))

        # D-198: give_aways catches right-margin bubble missing either paired passage or heading
        bad_missing_a = mutate(
            lambda d: d['annotations'][0].__setitem__(
                'body',
                f'Flagged passage (Conclusion): {d["annotations"][0]["quote"]}',
            )
        )
        self.assertTrue(
            any('D-198' in h or 'paired' in h.lower() for h in rc.give_aways(bad_missing_a)),
            msg=f'missed missing earlier passage: {rc.give_aways(bad_missing_a)}',
        )

        bad_missing_b = mutate(
            lambda d: d['annotations'][0].__setitem__(
                'body',
                f'Earlier passage (Results): {d["annotations"][1]["quote"]}',
            )
        )
        self.assertTrue(
            any('D-198' in h or 'paired' in h.lower() for h in rc.give_aways(bad_missing_b)),
            msg=f'missed missing flagged passage: {rc.give_aways(bad_missing_b)}',
        )

        # Paper prose containing I8/D-197 words inside quoted text_a/text_b does not false-positive
        def inject_prose_word(d):
            q_ann = d['annotations'][0]
            s_ann = d['annotations'][1]
            new_q = q_ann['quote'] + ' The quality score should keep rising.'
            for blk in d['blocks']:
                if blk['id'] == q_ann['block']:
                    blk['text'] = blk['text'].replace(q_ann['quote'], new_q, 1)
            q_ann['body'] = q_ann['body'].replace(q_ann['quote'], new_q, 1)
            q_ann['quote'] = new_q
            self.assertIn(s_ann['quote'], q_ann['body'])

        ok_prose = mutate(inject_prose_word)
        self.assertEqual(rc.give_aways(ok_prose), [])

    def test_read_answers_exact_precision_counts_and_fail_closed(self):
        got, _, doc = self.built()
        right_ids = [a['id'] for a in doc['annotations'] if a['side'] == 'right']
        left_ids = [a['id'] for a in doc['annotations'] if a['side'] == 'left']
        self.assertEqual(len(right_ids), got['flags'])

        ans_path = self.save(doc, {
            right_ids[0]: {'choice': rc.CHOICE_LABELS['real_conflict'], 'note': 'genuine mismatch'},
            right_ids[1]: {'choice': rc.CHOICE_LABELS['ambiguous_or_context'], 'note': ''},
            right_ids[2]: {'choice': rc.CHOICE_LABELS['false_alarm'], 'note': 'different subset'},
            right_ids[3]: {'choice': None, 'note': 'defer'},
        })
        res = rc.read_answers(self.out, ans_path)
        self.assertEqual(res['flags'], got['flags'])
        self.assertEqual(res['answered'], 3)
        self.assertEqual(res['counts']['real_conflict'], 1)
        self.assertEqual(res['counts']['ambiguous_or_context'], 1)
        self.assertEqual(res['counts']['false_alarm'], 1)
        self.assertEqual(res['counts']['unanswered'], got['flags'] - 3)
        self.assertEqual(res['notes'], 3)
        self.assertAlmostEqual(res['strict_precision'], 1 / 3)
        self.assertAlmostEqual(res['broad_precision'], 2 / 3)

        # Fail-closed: answering left-side source annotation ID is refused
        bad_path = self.save(doc, {left_ids[0]: {'choice': rc.CHOICE_LABELS['real_conflict'], 'note': ''}})
        with self.assertRaisesRegex(Refusal, 'unknown item'):
            rc.read_answers(self.out, bad_path)

        # CLI prints counts only, never private text or doc IDs
        printed = io.StringIO()
        out_cli, root_cli = self.base / 'out_cli', self.base / 'root_cli'
        rc.score_nli(out_cli, nli_fn=_fake_nli)
        with contextlib.redirect_stdout(printed):
            rc.main(['freeze', '--out', str(out_cli)])
            rc.main(['verify-freeze', '--out', str(out_cli)])
            rc.main(['build', '--out', str(out_cli), '--root', str(root_cli)])
            rc.main(['read-answers', '--out', str(out_cli), '--answers', str(root_cli / 'answers.json')])
        text = printed.getvalue()
        self.assertNotIn('synth_doc_', text)
        self.assertNotIn('reactor yield', text)


class ReviewConsistencyDiffV3Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.output = self.base / 'output'
        self.out = self.base / 'out'
        self.key_out = self.base / 'v3_out'
        self.root = self.base / 'v3_page'
        self.template = self.base / 'doc-index.html'
        self.template.write_bytes(OUTSIDE[0] + b'\n{}\n' + OUTSIDE[1])
        self.diff_template = self.base / 'diff-index.html'
        self.diff_template.write_bytes(OUTSIDE[0] + b'\n{"schema":"diff-review/1"}\n' + OUTSIDE[1])
        self.pins = _make_fixture(self.output)
        tpl_sha = hashlib.sha256(self.template.read_bytes()).hexdigest()
        diff_sha = hashlib.sha256(self.diff_template.read_bytes()).hexdigest()
        for target, name, value in (
            (rc, 'OUTPUT', self.output),
            (rc, 'INPUTS', self.pins),
            (rc, 'TEMPLATE', self.template),
            (rc, 'TEMPLATE_SHA', tpl_sha),
            (rc, 'DIFF_TEMPLATE', self.diff_template),
            (rc, 'DIFF_TEMPLATE_SHA', diff_sha),
            (rp, 'code_commit', lambda: CLEAN),
        ):
            patch = mock.patch.object(target, name, value, create=True)
            patch.start()
            self.addCleanup(patch.stop)
        rc.score_nli(self.out, nli_fn=_fake_nli)
        rc.freeze(self.out)

    def _extract_json(self, html: str) -> dict:
        self.assertTrue(html.startswith(OUTSIDE[0].decode('utf-8')))
        self.assertTrue(html.endswith(OUTSIDE[1].decode('utf-8')))
        return json.loads(html[len(OUTSIDE[0]):-len(OUTSIDE[1])])

    def test_diff_review_template_sha_pin_and_refusal(self):
        self.assertEqual(DIFF_TEMPLATE_SHA, PINNED_DIFF_TEMPLATE_SHA)
        self.assertEqual(rc.DIFF_PAGE, 'd192-consistency-r313-v3')
        bad_tpl = self.base / 'bad-diff-index.html'
        bad_tpl.write_bytes(OUTSIDE[0] + b'\n{"modified":true}\n' + OUTSIDE[1])
        with self.assertRaisesRegex(Refusal, 'template'):
            rc.build_diff_review_page(
                self.out,
                self.root,
                key_out=self.key_out,
                template_path=bad_tpl,
            )

    def test_build_diff_review_page_schema_context_highlights_and_determinism(self):
        got = rc.build_diff_review_page(self.out, self.root, key_out=self.key_out)
        index_path = self.root / 'index.html'
        self.assertTrue(index_path.is_file())
        html = index_path.read_text(encoding='utf-8')
        doc = self._extract_json(html)

        self.assertEqual(doc['schema'], 'diff-review/1')
        self.assertEqual(doc['id'], rc.DIFF_PAGE)
        self.assertEqual(doc['labels'], {'old': 'Earlier section', 'new': 'Later section'})
        self.assertEqual(set(doc['option_hints']), {'Accept', 'Reject', 'Revise'})
        meta_blob = f"{doc['subtitle']} " + ' '.join(f'{k}: {v}' for k, v in doc['meta'].items())
        self.assertIn('OOD-01', meta_blob)
        self.assertIn('no test_half', meta_blob.lower())
        self.assertIn('LLM-built', meta_blob)
        self.assertIn('expert_count = 0', meta_blob)
        self.assertIn('$0.00', meta_blob)

        freeze_rec = json.loads((self.out / 'freeze.json').read_text(encoding='utf-8'))
        chosen = freeze_rec['chosen']
        sections = freeze_rec['sections']
        self.assertEqual(got['flags'], len(chosen))
        self.assertEqual(len(doc['changes']), len(chosen))

        h2_blocks = [b for b in doc['blocks'] if b['type'] == 'h2']
        p_blocks = [b for b in doc['blocks'] if b['type'] == 'p']
        self.assertEqual(len(h2_blocks), len(chosen))
        self.assertEqual(len(p_blocks), len(chosen))

        for idx, (item, hb, pb, ch) in enumerate(zip(chosen, h2_blocks, p_blocks, doc['changes'], strict=True), 1):
            cid = f'pair_{idx:02d}'
            self.assertEqual(hb['id'], f'h{idx:02d}')
            self.assertEqual(pb['id'], f'p{idx:02d}')
            self.assertEqual(ch['id'], cid)
            self.assertIn(f'#{idx:02d}', hb['text'])
            self.assertIn(f'#{idx:02d}', ch['title'])
            self.assertEqual(set(ch['hints']), {'accept', 'reject', 'revise'})

            sec_a = sections[f'{item["doc"]}::{item["section_a"]}']
            sec_b = sections[f'{item["doc"]}::{item["section_b"]}']
            para_a = sec_a['paragraphs'][int(item['para_idx_a'])]
            para_b = sec_b['paragraphs'][int(item['para_idx_b'])]

            ops = pb['ops']
            old_text = ''.join(op[1] for op in ops if op[0] != '+')
            new_text = ''.join(op[1] for op in ops if op[0] != '-')
            self.assertIn(para_a, old_text)
            self.assertIn(para_b, new_text)
            self.assertIn(item['text_a'], old_text)
            self.assertIn(item['text_b'], new_text)
            # Every non-equal op belongs to this pair's change id
            cids = {op[2] for op in ops if op[0] != '='}
            self.assertEqual(cids, {cid})

            # Objective metadata and exact paired sentences in why
            self.assertIn(item['heading_a'], ch['why'])
            self.assertIn(item['heading_b'], ch['why'])
            self.assertIn(item['text_a'], ch['why'])
            self.assertIn(item['text_b'], ch['why'])

        # Determinism across runs
        root2, key_out2 = self.base / 'v3_page2', self.base / 'v3_out2'
        rc.build_diff_review_page(self.out, root2, key_out=key_out2)
        self.assertEqual((root2 / 'index.html').read_text(encoding='utf-8'), html)

        # Zero give-aways and zero leaked doc IDs
        forbidden_docs = {f'synth_doc_{i:02d}' for i in range(6)}
        self.assertEqual(rc.diff_give_aways(html, forbidden_docs=forbidden_docs), [])
        self.assertNotIn('synth_doc_', html)

    def test_diff_give_aways_catches_directive_words_and_private_leaks(self):
        rc.build_diff_review_page(self.out, self.root, key_out=self.key_out)
        html = (self.root / 'index.html').read_text(encoding='utf-8')
        self.assertEqual(rc.diff_give_aways(html, forbidden_docs={'synth_doc_00'}), [])

        def mutate(mutator):
            doc = self._extract_json(html)
            mutator(doc)
            return OUTSIDE[0].decode('utf-8') + json.dumps(doc) + OUTSIDE[1].decode('utf-8')

        for banned in ('error', 'fix', 'wrong', 'quality', 'score', 'trim', 'keep', 'delete', 'remove', 'rewrite'):
            bad = mutate(lambda d, w=banned: d.__setitem__('subtitle', f'Check {w} here.'))
            hits = rc.diff_give_aways(bad)
            self.assertTrue(hits, msg=f'missed banned word {banned!r}')

        bad_doc = mutate(lambda d: d['blocks'][0].__setitem__('text', 'synth_doc_00 Pair #01'))
        self.assertTrue(rc.diff_give_aways(bad_doc, forbidden_docs={'synth_doc_00'}))

        bad_path = mutate(lambda d: d['meta'].__setitem__('Source', '/work/embed-write/output/foo'))
        self.assertTrue(rc.diff_give_aways(bad_path))

        bad_sec = mutate(lambda d: d['blocks'][0].__setitem__('text', 'paper.md#abcdef12'))
        self.assertTrue(rc.diff_give_aways(bad_sec))

    def test_read_diff_answers_counts_only_and_fail_closed(self):
        got = rc.build_diff_review_page(self.out, self.root, key_out=self.key_out)
        n_flags = got['flags']
        self.assertGreaterEqual(n_flags, 4)

        # Direct export shape (diff-review-answers/1)
        direct_path = self.base / 'exported-decisions.json'
        direct_path.write_text(
            json.dumps({
                'schema': 'diff-review-answers/1',
                'page_id': rc.DIFF_PAGE,
                'doc_id': rc.DIFF_PAGE,
                'answers': {
                    'pair_01': {'decision': 'accept', 'note': 'clear mismatch'},
                    'pair_02': {'decision': 'revise', 'note': 'depends on subset'},
                    'pair_03': {'decision': 'reject', 'note': ''},
                    'pair_04': {'decision': None, 'note': 'defer'},
                },
            }),
            encoding='utf-8',
        )
        res = rc.read_diff_answers(self.key_out, direct_path)
        self.assertEqual(res['flags'], n_flags)
        self.assertEqual(res['answered'], 3)
        self.assertEqual(res['counts']['real_conflict'], 1)
        self.assertEqual(res['counts']['ambiguous_or_context'], 1)
        self.assertEqual(res['counts']['false_alarm'], 1)
        self.assertEqual(res['counts']['unanswered'], n_flags - 3)
        self.assertEqual(res['decision_counts'], {'accept': 1, 'reject': 1, 'revise': 1, 'open': n_flags - 3})
        self.assertEqual(res['notes'], 3)
        self.assertAlmostEqual(res['strict_precision'], 1 / 3)
        self.assertAlmostEqual(res['broad_precision'], 2 / 3)

        # Wrapped server answers.json shape
        wrapped_path = self.base / 'wrapped-answers.json'
        wrapped_path.write_text(
            json.dumps({rc.DIFF_PAGE: json.loads(direct_path.read_text(encoding='utf-8'))}),
            encoding='utf-8',
        )
        res_wrapped = rc.read_diff_answers(self.key_out, wrapped_path)
        self.assertEqual(res_wrapped, res)

        # Fail-closed on unknown item or unknown decision
        bad_item = self.base / 'bad-item.json'
        bad_item.write_text(
            json.dumps({
                'schema': 'diff-review-answers/1',
                'doc_id': rc.DIFF_PAGE,
                'answers': {'pair_99': {'decision': 'accept', 'note': ''}},
            }),
            encoding='utf-8',
        )
        with self.assertRaisesRegex(Refusal, 'unknown item'):
            rc.read_diff_answers(self.key_out, bad_item)

        bad_dec = self.base / 'bad-dec.json'
        bad_dec.write_text(
            json.dumps({
                'schema': 'diff-review-answers/1',
                'doc_id': rc.DIFF_PAGE,
                'answers': {'pair_01': {'decision': 'bogus', 'note': ''}},
            }),
            encoding='utf-8',
        )
        with self.assertRaisesRegex(Refusal, 'unknown decision'):
            rc.read_diff_answers(self.key_out, bad_dec)

        # CLI build-diff and read-diff-answers print counts only
        printed = io.StringIO()
        cli_root = self.base / 'cli_v3_page'
        cli_key = self.base / 'cli_v3_out'
        with contextlib.redirect_stdout(printed):
            rc.main(['build-diff', '--out', str(self.out), '--root', str(cli_root), '--key-out', str(cli_key)])
            rc.main(['read-diff-answers', '--out', str(cli_key), '--answers', str(direct_path)])
        text = printed.getvalue()
        self.assertNotIn('synth_doc_', text)
        self.assertNotIn('reactor yield', text)


if __name__ == '__main__':
    unittest.main()
