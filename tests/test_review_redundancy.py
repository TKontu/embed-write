"""Tests for service.review_redundancy (G-04.5 / LP-27): invented corpus pairs, deterministic freeze/verify-freeze,
blind doc-review/1 build, test_half refusal, give_aways check, and read-answers tallies. No real corpus data."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from service import review_placement as rp, review_redundancy as rr
from service.review_calibration import Refusal

CLEAN = {'commit': 'c' * 40, 'dirty': False}
OUTSIDE = (b'<!doctype html><script type="application/json" id="review-data">', b'</script><p>end')
PINNED_TEMPLATE_SHA = 'dae68dc7dc986552f6c8f5cdad56a16198ca6e09e1a2a2549241a475fce1544a'
TEMPLATE_SHA = rr.TEMPLATE_SHA  # captured before any test patches rr.TEMPLATE_SHA


def _make_fixture(base: Path, *, n_items: int = 60, include_test_half: bool = False) -> dict[str, str]:
    """Create a synthetic mv117/mv84/ood06 directory tree under ``base`` and return its SHA-256 pin map."""
    mv117 = base / 'moves/mv117-r313'
    mv84 = base / 'moves/mv84-r313'
    ood06 = base / 'public-ood/ood06-r313'
    for d in (mv117, mv84, ood06):
        d.mkdir(parents=True, exist_ok=True)

    sections_map: dict[tuple[str, str], dict] = {}
    items = []
    gen4_lines = []
    gen38_lines = []
    pair_keys = []
    deb_scores = []
    bge_scores = []
    fcg_scores = []

    n_docs = 6
    for idx in range(n_items):
        doc_num = idx % n_docs
        doc_id = f'invented_doc_{doc_num:02d}'
        sec_idx = idx // n_docs
        sent_a = f'The measurement in sector {idx} remained steady across every calibration pass.'
        sent_b = f'Earlier calibration records in zone {idx} confirmed the same steady baseline.'
        para_0 = f'Context opening for block {idx}. {sent_a} Follow-up observation for block {idx}.'
        para_1 = f'Additional background paragraph for section {sec_idx} of document {doc_num}.'
        sec_key = f'{doc_id}#sec{sec_idx:02d}'
        sec_key_2 = f'{doc_id}#sec{sec_idx + 1:02d}'
        sections_map[(doc_id, sec_key)] = {
            'doc': doc_id,
            'section': sec_key,
            'heading': f'Section {sec_idx} Findings',
            'area': 'analysis',
            'use': 'test_half' if (include_test_half and idx == 0) else 'main',
            'paragraphs': [
                {'text': para_0, 'frame': [f'Context opening for block {idx}.', sent_a,
                                           f'Follow-up observation for block {idx}.']},
                {'text': para_1, 'frame': [para_1]},
            ],
        }
        item_id = f'mv117_T_{idx:04d}'
        if idx < 2:
            true_class = 'intentional_recap'
            second_text = sent_b
            pair_keys.append(f'{item_id}::natural')
            deb_scores.append(6.25 + idx * 0.1)
            bge_scores.append(0.88)
            fcg_scores.append(2.1)
        elif idx < 4:
            true_class = 'topical_overlap'
            second_text = sent_b
            pair_keys.append(f'{item_id}::natural')
            deb_scores.append(5.80 + idx * 0.05)
            bge_scores.append(0.86)
            fcg_scores.append(1.5)
        else:
            true_class = 'planted_repetition'
            second_text = None
            para_q4 = f'Across every calibration pass, the sector {idx} measurement stayed constant.'
            para_q38 = f'Every calibration pass showed a steady measurement in sector {idx}.'
            gen4_lines.append(json.dumps({'item_id': item_id, 'status': 'ok', 'valid': True, 'paraphrase': para_q4}))
            gen38_lines.append(json.dumps({'item_id': item_id, 'status': 'ok', 'valid': True, 'paraphrase': para_q38}))
            # One below cutoff to verify cutoff filtering
            score4 = 4.10 if idx == n_items - 1 else 6.0 + (idx % 10) * 0.15
            score38 = 4.20 if idx == n_items - 1 else 5.9 + (idx % 10) * 0.12
            pair_keys.extend([f'{item_id}::qwen4_35b', f'{item_id}::qwen38_27b'])
            deb_scores.extend([score4, score38])
            bge_scores.extend([0.90, 0.89])
            fcg_scores.extend([2.5, 2.3])

        items.append({
            'item_id': item_id,
            'true_class': true_class,
            'label': 1 if true_class == 'planted_repetition' else 0,
            'doc': doc_id,
            'fold': doc_num % 5,
            'first_eval_idx': idx,
            'second_eval_idx': idx + 1000,
            'first_section': sec_key,
            'first_heading': f'Section {sec_idx} Findings',
            'first_section_type_raw': 'body',
            'first_section_type_norm': 'body',
            'second_section': sec_key_2,
            'second_heading': f'Discussion {sec_idx + 1}',
            'second_section_type_raw': 'discussion',
            'second_section_type_norm': 'discussion',
            'first_text': sent_a,
            'second_text': second_text,
            'bge_cosine': 0.88,
            'mv84_role_cosine': 0.75,
            'section_rule_raw': 0,
            'section_rule_norm': 0,
        })

    # Ensure every second_section exists and natural pairs' second_text appears in its second_section
    for it in items:
        s2_key = (it['doc'], it['second_section'])
        if s2_key not in sections_map:
            sections_map[s2_key] = {
                'doc': it['doc'],
                'section': it['second_section'],
                'heading': it['second_heading'],
                'area': 'analysis',
                'use': 'main',
                'paragraphs': [
                    {'text': f'Closing synthesis for {it["second_heading"]}.', 'frame': [f'Closing synthesis for {it["second_heading"]}.']},
                ],
            }
        if it['second_text']:
            p_text = f'Later discussion note. {it["second_text"]} Concluding remark.'
            sections_map[s2_key]['paragraphs'].append({'text': p_text, 'frame': ['Later discussion note.', it['second_text'], 'Concluding remark.']})

    sections = list(sections_map.values())

    (mv84 / 'sections_compat.jsonl').write_text(
        ''.join(json.dumps(s) + '\n' for s in sections), encoding='utf-8')
    (mv117 / 'pairs_manifest.json').write_text(
        json.dumps({'n_items': len(items), 'items': items}), encoding='utf-8')
    (mv117 / 'generated_qwen4_35b.jsonl').write_text('\n'.join(gen4_lines) + '\n', encoding='utf-8')
    (mv117 / 'generated_qwen38_27b.jsonl').write_text('\n'.join(gen38_lines) + '\n', encoding='utf-8')
    np.savez(
        mv117 / 'fast_scores.npz',
        pair_keys=np.array(pair_keys),
        deberta_nli_bidir_min=np.array(deb_scores, dtype=np.float64),
        bge_cosine=np.array(bge_scores, dtype=np.float64),
        factcg_bidir_min=np.array(fcg_scores, dtype=np.float64),
    )
    (ood06 / 'cutoffs.json').write_text(
        json.dumps({'arms': {'deberta_nli_bidir_min': {'cutoff': 5.5625}}}), encoding='utf-8')

    return {name: hashlib.sha256((base / name).read_bytes()).hexdigest() for name in rr.INPUTS}


class ReviewRedundancyTests(unittest.TestCase):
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
            (rr, 'OUTPUT', self.output),
            (rr, 'INPUTS', self.pins),
            (rr, 'TEMPLATE', self.template),
            (rr, 'TEMPLATE_SHA', tpl_sha),
            (rp, 'code_commit', lambda: CLEAN),
        ):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def built(self):
        rr.freeze(self.out)
        got = rr.build(self.out, self.root)
        html = (self.root / f'pages/{rr.PAGE}.html').read_text(encoding='utf-8')
        doc = json.loads(html[len(OUTSIDE[0]):-len(OUTSIDE[1])])
        return got, html, doc

    def save(self, doc, answers):
        path = self.root / 'answers.json'
        path.write_text(json.dumps({
            rr.PAGE: {'schema': 'doc-review-answers/1', 'doc_id': doc['id'], 'answers': answers},
        }), encoding='utf-8')
        return path

    def test_pinned_template_sha_and_fresh_page_id(self):
        self.assertEqual(TEMPLATE_SHA, PINNED_TEMPLATE_SHA)
        self.assertEqual(rr.PAGE, 'g04-5-redundancy-r313-v2')

    def test_freeze_verify_and_build_are_deterministic_and_blind_with_paired_inplace_highlights(self):
        got, html, doc = self.built()
        self.assertEqual(got['flags'], rr.SAMPLE_SIZE)
        self.assertEqual(got['annotations'], rr.SAMPLE_SIZE * 2)
        self.assertEqual(rr.verify_freeze(self.out)['ok'], True)
        self.assertEqual(doc['schema'], 'doc-review/1')
        self.assertEqual(set(doc['option_hints']), set(rr.CHOICE_LABELS.values()))

        # Two distinct top-level categories with hex colors
        cats = {c['key']: c for c in doc['categories']}
        self.assertEqual([c['key'] for c in doc['categories']], ['flagged_repetition', 'paired_earlier'])
        for c in cats.values():
            self.assertRegex(c['color'], r'^#[0-9A-Fa-f]{6}$')
            self.assertTrue(c['label'])
            self.assertTrue(c['hint'])
        self.assertNotEqual(cats['flagged_repetition']['color'].lower(), cats['paired_earlier']['color'].lower())

        # Byte-for-byte determinism across independent freeze + build
        out2, root2 = self.base / 'out2', self.base / 'root2'
        rr.freeze(out2)
        self.assertEqual((out2 / 'freeze.json').read_bytes(), (self.out / 'freeze.json').read_bytes())
        rr.build(out2, root2)
        self.assertEqual((root2 / f'pages/{rr.PAGE}.html').read_text(encoding='utf-8'), html)

        # All 50 right-side flagged + 50 left-side earlier annotations anchor in-place on 'p' blocks (0 heading anchors)
        blocks = {b['id']: b for b in doc['blocks']}
        self.assertEqual(len(doc['annotations']), rr.SAMPLE_SIZE * 2)
        right = [a for a in doc['annotations'] if a['side'] == 'right']
        left = [a for a in doc['annotations'] if a['side'] == 'left']
        self.assertEqual([a['id'] for a in right], [f'q{i:02d}' for i in range(1, rr.SAMPLE_SIZE + 1)])
        self.assertEqual([a['id'] for a in left], [f's{i:02d}' for i in range(1, rr.SAMPLE_SIZE + 1)])

        for idx, (ra, la) in enumerate(zip(right, left, strict=True), 1):
            pair_tag = f'#{idx:02d}'
            pair_label = f'Pair {pair_tag}'
            # Right-side flagged decision annotation
            self.assertEqual(ra['kind'], 'question')
            self.assertEqual(ra['category'], 'flagged_repetition')
            self.assertEqual(ra['options'], ['Redundant repetition', 'Intentional recap', 'Not redundant'])
            self.assertIn(pair_label, ra['title'])
            self.assertEqual(ra['fields']['Pair'], pair_tag)
            self.assertEqual(blocks[ra['block']]['type'], 'p')
            self.assertIn(ra['quote'], blocks[ra['block']]['text'])
            self.assertGreaterEqual(ra['occurrence'], 1)
            self.assertIn('Fast score', ra['body'])

            # Left-side earlier paired segment annotation
            self.assertEqual(la['kind'], 'source')
            self.assertEqual(la['category'], 'paired_earlier')
            self.assertIn(pair_label, la['title'])
            self.assertEqual(la['fields']['Pair'], pair_tag)
            self.assertEqual(la['fields']['Linked'], f'Flag {pair_tag}')
            self.assertEqual(blocks[la['block']]['type'], 'p')
            self.assertIn(la['quote'], blocks[la['block']]['text'])
            self.assertIn('The measurement in sector', la['quote'])
            self.assertGreaterEqual(la['occurrence'], 1)

            # Paired highlights live in different blocks (distinct sections)
            self.assertNotEqual(ra['block'], la['block'])

        # Zero give-aways: no doc_id, item_id, true_class, or generator model name in HTML
        self.assertEqual(rr.give_aways(html, forbidden_docs={f'invented_doc_{i:02d}' for i in range(6)}), [])
        for forbidden in ('invented_doc_', 'mv117_T_', 'planted_repetition', 'topical_overlap', 'qwen4', 'qwen38'):
            self.assertNotIn(forbidden, html)

    def test_refuses_test_half_section(self):
        bad_output = self.base / 'bad_output'
        bad_pins = _make_fixture(bad_output, include_test_half=True)
        with mock.patch.object(rr, 'OUTPUT', bad_output), mock.patch.object(rr, 'INPUTS', bad_pins):
            with self.assertRaisesRegex(Refusal, 'test_half'):
                rr.freeze(self.base / 'bad_out')

    def test_refuses_changed_freeze_code_or_template(self):
        rr.freeze(self.out)
        path = self.out / 'freeze.json'
        good = path.read_bytes()
        path.write_bytes(good.replace(b'"source": "mv117-r313"', b'"source": "other"', 1))
        with self.assertRaisesRegex(Refusal, 'differs'):
            rr.verify_freeze(self.out)
        path.write_bytes(good)
        with mock.patch.object(rr, '_code_sha', lambda: 'd' * 64):
            with self.assertRaisesRegex(Refusal, 'changed'):
                rr.verify_freeze(self.out)
        (self.out / rr.TEMPLATE_COPY).write_bytes(b'corrupted')
        with self.assertRaisesRegex(Refusal, 'template'):
            rr.verify_freeze(self.out)

    def test_read_answers_tallies_fail_closed_and_g04_compatible(self):
        from experiments.gates import g04

        _, _, doc = self.built()
        right_ids = [a['id'] for a in doc['annotations'] if a['side'] == 'right']
        left_ids = [a['id'] for a in doc['annotations'] if a['side'] == 'left']
        self.assertEqual(len(right_ids), rr.SAMPLE_SIZE)
        self.assertEqual(len(left_ids), rr.SAMPLE_SIZE)

        ans_path = self.save(doc, {
            right_ids[0]: {'choice': 'Redundant repetition', 'note': 'clear duplicate'},
            right_ids[1]: {'choice': 'Intentional recap', 'note': ''},
            right_ids[2]: {'choice': 'Not redundant', 'note': 'different point'},
            right_ids[3]: {'choice': None, 'note': 'skip for now'},
        })
        res = rr.read_answers(self.out, ans_path)
        self.assertEqual(res['flags'], rr.SAMPLE_SIZE)
        self.assertEqual(res['answered'], 3)
        self.assertEqual(res['counts']['repetition'], 1)
        self.assertEqual(res['counts']['intentional_recap'], 1)
        self.assertEqual(res['counts']['not_redundant'], 1)
        self.assertEqual(res['counts']['unanswered'], rr.SAMPLE_SIZE - 3)
        self.assertEqual(res['notes'], 3)
        self.assertAlmostEqual(res['strict_precision'], 1 / 3)
        self.assertAlmostEqual(res['broad_precision'], 2 / 3)

        # g04._extract_g04_5 compatibility using read_answers tallies
        g04_res = g04._extract_g04_5({
            'n_audited': res['answered'],
            'n_true_positive': res['counts']['repetition'],
        })
        self.assertAlmostEqual(g04_res['precision'], res['strict_precision'], places=6)

        # Fail-closed: answering a left-side source annotation ID must be refused
        bad_path = self.save(doc, {left_ids[0]: {'choice': 'Redundant repetition', 'note': ''}})
        with self.assertRaisesRegex(Refusal, 'unknown item'):
            rr.read_answers(self.out, bad_path)

        # CLI prints counts only, never private text or doc IDs
        printed = io.StringIO()
        out_cli, root_cli = self.base / 'out_cli', self.base / 'root_cli'
        with contextlib.redirect_stdout(printed):
            rr.main(['freeze', '--out', str(out_cli)])
            rr.main(['verify-freeze', '--out', str(out_cli)])
            rr.main(['build', '--out', str(out_cli), '--root', str(root_cli)])
            rr.main(['read-answers', '--out', str(out_cli), '--answers', str(root_cli / 'answers.json')])
        text = printed.getvalue()
        self.assertNotIn('invented_doc_', text)
        self.assertNotIn('measurement in sector', text)

    def test_pool_normalizes_raw_section_key_headings(self):
        manifest, scores, gen, sections, _ = rr._load()
        first_item = manifest['items'][0]
        doc = first_item['doc']
        sec_key = first_item['first_section']
        sec_key_2 = first_item['second_section']
        raw_h1 = f'{doc}.md#0123456789abcdef'
        raw_h2 = f'{doc}.md#fedcba9876543210'
        sections[(doc, sec_key)]['heading'] = raw_h1
        sections[(doc, sec_key_2)]['heading'] = raw_h2
        for it in manifest['items']:
            if it['doc'] == doc and it['first_section'] == sec_key:
                it['first_heading'] = raw_h1
            if it['doc'] == doc and it['first_section'] == sec_key_2:
                it['first_heading'] = raw_h2
            if it['doc'] == doc and it['second_section'] == sec_key_2:
                it['second_heading'] = raw_h2
        # Also test exact match to section_key without .md#
        second_item = manifest['items'][1]
        s2_doc = second_item['doc']
        s2_first = second_item['first_section']
        s2_second = second_item['second_section']
        sections[(s2_doc, s2_first)]['heading'] = s2_first
        sections[(s2_doc, s2_second)]['heading'] = s2_second
        for it in manifest['items']:
            if it['doc'] == s2_doc and it['first_section'] == s2_first:
                it['first_heading'] = s2_first
            if it['doc'] == s2_doc and it['first_section'] == s2_second:
                it['first_heading'] = s2_second
            if it['doc'] == s2_doc and it['second_section'] == s2_second:
                it['second_heading'] = s2_second

        items, sec_cache, _ = rr.pool(manifest, scores, gen, sections)
        by_id = {x['item_id']: x for x in items}
        for it in (first_item, second_item):
            got = by_id[it['item_id']]
            self.assertEqual(got['first_heading'], rr.NO_HEADING)
            self.assertEqual(got['second_heading'], rr.NO_HEADING)
            self.assertEqual(sec_cache[(it['doc'], it['first_section'])]['heading'], rr.NO_HEADING)
            self.assertEqual(sec_cache[(it['doc'], it['second_section'])]['heading'], rr.NO_HEADING)

        chosen = [by_id[first_item['item_id']], by_id[second_item['item_id']]]
        used_secs = {}
        for x in chosen:
            for sk in (x['first_section'], x['second_section']):
                used_secs[f'{x["doc"]}::{sk}'] = sec_cache[(x['doc'], sk)]
        view = rr.page_view(chosen, used_secs)
        h2_texts = [b['text'] for b in view['blocks'] if b['type'] == 'h2']
        self.assertTrue(all(t == rr.NO_HEADING for t in h2_texts))
        for ann in view['annotations']:
            self.assertNotIn('.md#', ann['body'])
            self.assertNotIn('invented_doc_', ann['body'])
            for val in ann.get('fields', {}).values():
                self.assertNotIn('.md#', val)
                self.assertNotIn('invented_doc_', val)

    def test_give_aways_catches_leaked_doc_id_raw_section_key_and_heading_anchor(self):
        _, html, _ = self.built()
        self.assertEqual(rr.give_aways(html, forbidden_docs={'invented_doc_00'}), [])

        def mutate_html(mutator):
            doc = json.loads(html[len(OUTSIDE[0]):-len(OUTSIDE[1])])
            mutator(doc)
            return OUTSIDE[0].decode('utf-8') + json.dumps(doc) + OUTSIDE[1].decode('utf-8')

        # 1. Forbidden doc ID in h2 block
        leaked_h2_doc = mutate_html(
            lambda d: next(b for b in d['blocks'] if b['type'] == 'h2').__setitem__('text', 'invented_doc_00')
        )
        self.assertTrue(rr.give_aways(leaked_h2_doc, forbidden_docs={'invented_doc_00'}))

        # 2. Raw .md#<hex> section key in h2 block (caught even without forbidden_docs)
        leaked_h2_key = mutate_html(
            lambda d: next(b for b in d['blocks'] if b['type'] == 'h2').__setitem__(
                'text', 'some/path/paper.md#0123456789abcdef'
            )
        )
        self.assertTrue(rr.give_aways(leaked_h2_key))

        # 3. Forbidden doc ID in annotation fields
        def _leak_field_doc(d):
            d['annotations'][0]['fields']['Paired section'] = 'invented_doc_00#sec01'

        self.assertTrue(rr.give_aways(mutate_html(_leak_field_doc), forbidden_docs={'invented_doc_00'}))

        # 4. Raw .md#<hex> section key in annotation fields
        def _leak_field_key(d):
            d['annotations'][0]['fields']['Paired section'] = 'dir/paper.md#abcdef0123456789'

        self.assertTrue(rr.give_aways(mutate_html(_leak_field_key)))

        # 5. Annotation anchoring a heading block (h2) must be caught
        def _anchor_heading(d):
            h2_id = next(b['id'] for b in d['blocks'] if b['type'] == 'h2')
            d['annotations'][0]['block'] = h2_id

        self.assertTrue(rr.give_aways(mutate_html(_anchor_heading)))

    def test_build_refuses_out_inside_root(self):
        nested_out = self.root / 'nested_out'
        rr.freeze(nested_out)
        with self.assertRaisesRegex(Refusal, 'inside the review root'):
            rr.build(nested_out, self.root)
        with self.assertRaisesRegex(Refusal, 'inside the review root'):
            rr.build(self.root, self.root)


if __name__ == '__main__':
    unittest.main()
