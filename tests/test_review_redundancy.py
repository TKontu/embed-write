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
PINNED_TEMPLATE_SHA = '1bd688d929a41b214d3b5c0931f26949a980097355dd7015802fd9193a89daa0'
TEMPLATE_SHA = rr.TEMPLATE_SHA  # captured before any test patches rr.TEMPLATE_SHA


def _make_fixture(base: Path, *, n_items: int = 60, include_test_half: bool = False) -> dict[str, str]:
    """Create a synthetic mv117/mv84/ood06 directory tree under ``base`` and return its SHA-256 pin map."""
    mv117 = base / 'moves/mv117-r313'
    mv84 = base / 'moves/mv84-r313'
    ood06 = base / 'public-ood/ood06-r313'
    for d in (mv117, mv84, ood06):
        d.mkdir(parents=True, exist_ok=True)

    sections = []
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
        sections.append({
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
        })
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

    def test_pinned_template_sha_is_repaired_doc_review(self):
        self.assertEqual(TEMPLATE_SHA, PINNED_TEMPLATE_SHA)

    def test_freeze_verify_and_build_are_deterministic_and_blind(self):
        got, html, doc = self.built()
        self.assertEqual(got['flags'], rr.SAMPLE_SIZE)
        self.assertEqual(rr.verify_freeze(self.out)['ok'], True)
        self.assertEqual(doc['schema'], 'doc-review/1')
        self.assertEqual(set(doc['option_hints']), set(rr.CHOICES))

        # Byte-for-byte determinism across independent freeze + build
        out2, root2 = self.base / 'out2', self.base / 'root2'
        rr.freeze(out2)
        self.assertEqual((out2 / 'freeze.json').read_bytes(), (self.out / 'freeze.json').read_bytes())
        rr.build(out2, root2)
        self.assertEqual((root2 / f'pages/{rr.PAGE}.html').read_text(encoding='utf-8'), html)

        # Every annotation anchors to the exact flagged sentence in its block and has the 3 choices
        blocks = {b['id']: b['text'] for b in doc['blocks']}
        self.assertEqual(len(doc['annotations']), rr.SAMPLE_SIZE)
        for a in doc['annotations']:
            self.assertEqual(a['side'], 'right')
            self.assertEqual(a['options'], list(rr.CHOICES))
            span = blocks[a['block']].encode('utf-16-le')[2 * a['start']:2 * a['end']].decode('utf-16-le')
            self.assertIn('The measurement in sector', span)
            self.assertIn('Fast score', a['body'])
            self.assertIn('Paired sentence', a['body'])

        # Zero give-aways: no doc_id, item_id, true_class, or generator model name in HTML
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

    def test_read_answers_tallies_and_cli_prints_counts_only(self):
        _, _, doc = self.built()
        ids = [a['id'] for a in doc['annotations']]
        ans_path = self.save(doc, {
            ids[0]: {'choice': 'repetition', 'note': 'clear duplicate'},
            ids[1]: {'choice': 'intentional_recap', 'note': ''},
            ids[2]: {'choice': 'not_redundant', 'note': 'different point'},
            ids[3]: {'choice': None, 'note': 'skip for now'},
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
        raw_h1 = f'{doc}.md#0123456789abcdef'
        raw_h2 = f'{doc}.md#fedcba9876543210'
        sections[(doc, sec_key)]['heading'] = raw_h1
        first_item['first_heading'] = raw_h1
        first_item['second_heading'] = raw_h2
        # Also test exact match to section_key without .md#
        second_item = manifest['items'][1]
        sections[(second_item['doc'], second_item['first_section'])]['heading'] = second_item['first_section']
        second_item['first_heading'] = second_item['first_section']
        second_item['second_heading'] = second_item['second_section']

        items, sec_cache, _ = rr.pool(manifest, scores, gen, sections)
        by_id = {x['item_id']: x for x in items}
        for it in (first_item, second_item):
            got = by_id[it['item_id']]
            self.assertEqual(got['first_heading'], rr.NO_HEADING)
            self.assertEqual(got['second_heading'], rr.NO_HEADING)
            self.assertEqual(sec_cache[(it['doc'], it['first_section'])]['heading'], rr.NO_HEADING)

        chosen = [by_id[first_item['item_id']], by_id[second_item['item_id']]]
        used_secs = {f'{x["doc"]}::{x["first_section"]}': sec_cache[(x['doc'], x['first_section'])] for x in chosen}
        view = rr.page_view(chosen, used_secs)
        h2_texts = [b['text'] for b in view['blocks'] if b['type'] == 'h2']
        self.assertTrue(all(t == rr.NO_HEADING for t in h2_texts))
        for ann in view['annotations']:
            first_line = ann['body'].splitlines()[0]
            self.assertEqual(first_line, f'Paired sentence (section: {rr.NO_HEADING}):')
            self.assertNotIn('.md#', first_line)
            self.assertNotIn('invented_doc_', first_line)

    def test_give_aways_catches_leaked_doc_id_and_raw_section_key(self):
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

        # 3. Forbidden doc ID in Paired sentence (section: ...) line
        def _leak_paired_doc(d):
            lines = d['annotations'][0]['body'].splitlines()
            lines[0] = 'Paired sentence (section: invented_doc_00#sec01):'
            d['annotations'][0]['body'] = '\n'.join(lines)

        self.assertTrue(rr.give_aways(mutate_html(_leak_paired_doc), forbidden_docs={'invented_doc_00'}))

        # 4. Raw .md#<hex> section key in Paired sentence (section: ...) line
        def _leak_paired_key(d):
            lines = d['annotations'][0]['body'].splitlines()
            lines[0] = 'Paired sentence (section: dir/paper.md#abcdef0123456789):'
            d['annotations'][0]['body'] = '\n'.join(lines)

        self.assertTrue(rr.give_aways(mutate_html(_leak_paired_key)))

    def test_build_refuses_out_inside_root(self):
        nested_out = self.root / 'nested_out'
        rr.freeze(nested_out)
        with self.assertRaisesRegex(Refusal, 'inside the review root'):
            rr.build(nested_out, self.root)
        with self.assertRaisesRegex(Refusal, 'inside the review root'):
            rr.build(self.root, self.root)


if __name__ == '__main__':
    unittest.main()
