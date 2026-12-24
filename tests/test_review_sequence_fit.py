"""Tests for service.review_sequence_fit (G-05.3 / D-190 C1 / D-191 C1 / LP-27): invented Public OOD-01
sections, deterministic freeze/verify-freeze, placement fallback, blind doc-review/1 build,
give_aways checks, path refusals, and read-answers tallies. No real corpus or draft data."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from service import review_placement as rp, review_sequence_fit as rsf
from service.review_calibration import Refusal

CLEAN = {'commit': 'c' * 40, 'dirty': False}
OUTSIDE = (b'<!doctype html><script type="application/json" id="review-data">', b'</script><p>end')
PINNED_TEMPLATE_SHA = 'dae68dc7dc986552f6c8f5cdad56a16198ca6e09e1a2a2549241a475fce1544a'
PINNED_PAGE = 'g05-3-sequence-fit-r313-v2'
TEMPLATE_SHA = rsf.TEMPLATE_SHA  # captured before any test patches rsf.TEMPLATE_SHA

_ROLES = (
    'define_or_classify',
    'explain_mechanism_or_cause',
    'provide_background_or_context',
    'report_finding_or_observation',
)


def _make_fixture(
    base: Path,
    *,
    n_qwen_clean: int = 3,
    n_mean_clean: int = 4,
    n_missing_clean: int = 18,
    test_half_overlap: int = 0,
) -> tuple[dict[str, str], list[dict]]:
    """Create a synthetic MV-149 / MV-153 / Public OOD-01 directory tree under ``base``.

    Returns ``(input_sha_pins, synthetic_missing_move_flags)``.
    """
    mv149 = base / 'moves/mv149-r313'
    mv153 = base / 'moves/mv153-r313'
    ood01 = base / 'public-ood-eval'
    for d in (mv149, mv153, ood01):
        d.mkdir(parents=True, exist_ok=True)

    sections = []
    main_items = []
    qwen_lines = [json.dumps({'type': 'header', 'row': 'MV-149', 'reader': 'qwen', 'model': 'mock-qwen'})]
    gemma_lines = [json.dumps({'type': 'header', 'row': 'MV-149', 'reader': 'gemma', 'model': 'mock-gemma'})]

    # 6 clean sections for MV-149 placement candidates
    for idx in range(6):
        doc_id = f'synth_ood_doc_{idx:02d}'
        sec_key = f'sec-{idx + 1}'
        sent_target = f'The baseline calibration in chamber {idx} stayed within two percent across trials.'
        p0 = f'Opening context for report {idx}. Preliminary setup details follow.'
        p1 = f'Method notes for report {idx}. {sent_target} Additional apparatus notes.'
        p2 = f'Summary observation for report {idx}. Expected drift remained negligible.'
        sections.append({
            'doc': doc_id,
            'section': sec_key,
            'heading': f'Calibration Section {idx + 1}',
            'domain': 'synth_domain',
            'super_domain': 'synth_super',
            'source': 'synth',
            'paragraphs': [
                {'paragraph': 0, 'text': p0, 'frame': ['Opening context for report ' + str(idx) + '.', 'Preliminary setup details follow.']},
                {'paragraph': 1, 'text': p1, 'frame': ['Method notes for report ' + str(idx) + '.', sent_target, 'Additional apparatus notes.']},
                {'paragraph': 2, 'text': p2, 'frame': ['Summary observation for report ' + str(idx) + '.', 'Expected drift remained negligible.']},
            ],
        })
        item_id = f'mv149_clean_{idx:03d}'
        main_items.append({
            'item_id': item_id,
            'section_item_id': f'sec-c-{idx:03d}',
            'doc_id': doc_id,
            'section': sec_key,
            'heading': f'Calibration Section {idx + 1}',
            'source': 'synth',
            'is_perturbed': False,
            'fast_rank': 1,
            'display_text': f'[P1]\n{p0}\n\n[P2]\n{p1}\n\n[P3]\n{p2}',
            'valid_pids': ['P1', 'P2', 'P3'],
            'candidate_display_sid': 'S4',
            'candidate_current_pid': 'P2',
            'candidate_sentence_text': sent_target,
            'planted_display_sid': None,
            'true_home_pid': None,
            'slot_bucket': 'middle',
        })
        q_score = 8 if idx < n_qwen_clean else 4
        # Make mean >= 6.0 for first n_mean_clean items so fallback arm triggers when n_qwen_clean < 3
        g_score = 8 if idx < n_mean_clean else 2
        qwen_lines.append(json.dumps({
            'type': 'record', 'stage': 'main', 'item_id': item_id,
            'reader': 'qwen', 'model': 'mock-qwen', 'status': 'ok',
            'parsed': {'misplacement_score': q_score, 'target_paragraph': 'P3', 'reason': 'Synthetic fit note.'},
        }))
        gemma_lines.append(json.dumps({
            'type': 'record', 'stage': 'main', 'item_id': item_id,
            'reader': 'gemma', 'model': 'mock-gemma', 'status': 'ok',
            'parsed': {'misplacement_score': g_score, 'target_paragraph': 'P3', 'reason': 'Synthetic fit note.'},
        }))

    # Sections for MV-153 missing-move flags
    missing_flags = []
    for idx in range(n_missing_clean):
        doc_id = f'synth_ood_doc_{10 + (idx % 12):02d}'
        sec_key = f'sec-mm-{idx:02d}'
        p0 = f'First analytical paragraph for missing-move check {idx}. It outlines the observed pattern.'
        p1 = f'Second analytical paragraph for missing-move check {idx}. Supporting figures confirm stability.'
        sections.append({
            'doc': doc_id,
            'section': sec_key,
            'heading': f'Analysis Section {idx + 1}',
            'domain': 'synth_domain',
            'super_domain': 'synth_super',
            'source': 'synth',
            'paragraphs': [
                {'paragraph': 0, 'text': p0, 'frame': [f'First analytical paragraph for missing-move check {idx}.', 'It outlines the observed pattern.']},
                {'paragraph': 1, 'text': p1, 'frame': [f'Second analytical paragraph for missing-move check {idx}.', 'Supporting figures confirm stability.']},
            ],
        })
        role = _ROLES[idx % len(_ROLES)]
        missing_flags.append({
            'doc': doc_id,
            'section': sec_key,
            'missing_move': role,
            'score': round(0.960 + 0.001 * idx, 6),
            'cutoff': 0.959035,
        })

    (ood01 / 'sections.jsonl').write_text(
        ''.join(json.dumps(s) + '\n' for s in sections), encoding='utf-8',
    )
    (mv149 / 'freeze.json').write_text(json.dumps({
        'row': 'MV-149',
        'top_k': 4,
        'fixed_cutoff': 6,
        'models': {'qwen': 'mock-qwen', 'gemma': 'mock-gemma'},
        'isolation': {'test_half_overlap': test_half_overlap},
        'main_items': main_items,
    }), encoding='utf-8')
    (mv149 / 'qwen_reads.jsonl').write_text('\n'.join(qwen_lines) + '\n', encoding='utf-8')
    (mv149 / 'gemma_reads.jsonl').write_text('\n'.join(gemma_lines) + '\n', encoding='utf-8')
    (mv149 / 'results.json').write_text(json.dumps({
        'row': 'MV-149',
        'isolation': {'test_half_overlap': test_half_overlap},
        'arms': {
            'qwen_top4_argmax_fixed_ge6': {
                'tau': 6.0,
                'p_op': {'figure': 0.8065},
                'ff_clean_per_doc': {'figure': 0.075},
                'counts': {'fp_clean': n_qwen_clean},
            },
            'mean_top4_argmax_tau_oof': {
                'tau_oof_by_fold': {'0': 6.0, '1': 6.0, '2': 6.0, '3': 6.0, '4': 6.0},
                'p_op': {'figure': 0.7966},
                'ff_clean_per_doc': {'figure': 0.10},
                'counts': {'fp_clean': n_mean_clean},
            },
        },
    }), encoding='utf-8')
    (mv153 / 'freeze.json').write_text(json.dumps({
        'row': 'MV-153',
        'isolation': {'public_vs_test_half_overlap': test_half_overlap},
    }), encoding='utf-8')
    (mv153 / 'results.json').write_text(json.dumps({
        'row': 'MV-153',
        'isolation': {'public_vs_test_half_overlap': test_half_overlap},
        'surfaces': {
            'all_student_eligible': {
                'soft': {
                    'public_ood': {
                        'operational': {
                            'arms': {
                                'd161_move_plus_marks': {
                                    'tau_oof': 0.959035,
                                    'ff_clean_per_doc': {'figure': 0.45},
                                    'counts': {'tp_at_tau_oof': 156, 'fp_at_tau_oof': n_missing_clean},
                                },
                            },
                        },
                    },
                },
            },
        },
    }), encoding='utf-8')

    pins = {name: hashlib.sha256((base / name).read_bytes()).hexdigest() for name in rsf.INPUTS}
    return pins, missing_flags


class ReviewSequenceFitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.output = self.base / 'output'
        self.out = self.base / 'out'
        self.root = self.base / 'root'
        self.template = self.base / 'index.html'
        self.template.write_bytes(OUTSIDE[0] + b'\n{}\n' + OUTSIDE[1])
        self.pins, self.missing_flags = _make_fixture(self.output)
        tpl_sha = hashlib.sha256(self.template.read_bytes()).hexdigest()
        for target, name, value in (
            (rsf, 'OUTPUT', self.output),
            (rsf, 'INPUTS', self.pins),
            (rsf, 'TEMPLATE', self.template),
            (rsf, 'TEMPLATE_SHA', tpl_sha),
            (rsf, '_reconstruct_mv153_clean_flags', lambda tau_oof: list(self.missing_flags)),
            (rp, 'code_commit', lambda: CLEAN),
        ):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def built(self):
        rsf.freeze(self.out)
        got = rsf.build(self.out, self.root)
        html = (self.root / f'pages/{rsf.PAGE}.html').read_text(encoding='utf-8')
        doc = json.loads(html[len(OUTSIDE[0]):-len(OUTSIDE[1])])
        return got, html, doc

    def save(self, doc, answers):
        path = self.root / 'answers.json'
        path.write_text(json.dumps({
            rsf.PAGE: {'schema': 'doc-review-answers/1', 'doc_id': doc['id'], 'answers': answers},
        }), encoding='utf-8')
        return path

    def test_pinned_template_sha_is_repaired_doc_review(self):
        self.assertEqual(TEMPLATE_SHA, PINNED_TEMPLATE_SHA)
        self.assertEqual(rsf.PAGE, PINNED_PAGE)

    def test_freeze_verify_and_build_deterministic_and_blind(self):
        got, html, doc = self.built()
        self.assertEqual(got['flags'], rsf.SAMPLE_SIZE)
        self.assertEqual(got['by_flag_type'], {'missing_move': 17, 'placement': 3})
        self.assertEqual(rsf.verify_freeze(self.out)['ok'], True)
        self.assertEqual(doc['schema'], 'doc-review/1')
        self.assertEqual(set(doc['option_hints']), set(rsf.CHOICES))
        self.assertEqual(
            [c['key'] for c in doc['categories']],
            ['placement', 'missing_move', 'suggested_target'],
        )

        # Byte-for-byte determinism across independent freeze + build
        out2, root2 = self.base / 'out2', self.base / 'root2'
        rsf.freeze(out2)
        self.assertEqual((out2 / 'freeze.json').read_bytes(), (self.out / 'freeze.json').read_bytes())
        rsf.build(out2, root2)
        self.assertEqual((root2 / f'pages/{rsf.PAGE}.html').read_text(encoding='utf-8'), html)

        # Verify zero h2 anchors, 20 right-side decision anchors, and 3 left-side paired target callouts
        blocks = {b['id']: b for b in doc['blocks']}
        right_anns = [a for a in doc['annotations'] if a.get('side') == 'right']
        left_anns = [a for a in doc['annotations'] if a.get('side') == 'left']
        self.assertEqual(len(right_anns), rsf.SAMPLE_SIZE)
        self.assertEqual(len(left_anns), 3)
        self.assertEqual(len(doc['annotations']), rsf.SAMPLE_SIZE + 3)

        # Zero heading anchors anywhere
        for a in doc['annotations']:
            blk = blocks[a['block']]
            self.assertEqual(blk['type'], 'p', f'annotation {a["id"]} must anchor on p, not {blk["type"]}')

        placement_labels = []
        n_place = 0
        n_missing = 0
        for a in right_anns:
            self.assertEqual(a['side'], 'right')
            self.assertEqual(a['kind'], 'question')
            self.assertEqual(a['options'], list(rsf.CHOICES))
            blk = blocks[a['block']]
            span = blk['text'].encode('utf-16-le')[2 * a['start']:2 * a['end']].decode('utf-16-le')
            if a['category'] == 'placement':
                n_place += 1
                label = f'Placement #{n_place:02d}'
                placement_labels.append(label)
                self.assertIn(label, a['title'])
                self.assertIn('baseline calibration in chamber', span)
                self.assertIn('Suggested target:', a['body'])
                self.assertIn('Why: Synthetic fit note.', a['body'])
                self.assertIn('Target opening:', a['body'])
                self.assertIn('Score:', a['body'])
            elif a['category'] == 'missing_move':
                n_missing += 1
                self.assertEqual(span, blk['text'])
                self.assertIn('First analytical paragraph for missing-move check', span)
                self.assertIn('Missing move:', a['body'])
                self.assertIn('Score:', a['body'])
                self.assertIn('cutoff >=', a['body'])
            else:
                self.fail(f'unexpected category {a["category"]}')
        self.assertEqual((n_place, n_missing), (3, 17))

        # Verify left-side suggested_target callouts pair with placement flags and anchor on target p block
        for idx, (a, label) in enumerate(zip(left_anns, placement_labels, strict=True), 1):
            self.assertEqual(a['id'], f't{idx:02d}')
            self.assertEqual(a['kind'], 'source')
            self.assertEqual(a['category'], 'suggested_target')
            self.assertNotIn('options', a)
            blk = blocks[a['block']]
            self.assertEqual(blk['type'], 'p')
            self.assertIn('Summary observation for report', blk['text'])
            self.assertIn(label, a['title'])
            self.assertEqual(a.get('fields', {}).get('Flag'), label)
            self.assertIn('Why: Synthetic fit note.', a['body'])

        # Zero give-aways: no doc_id, internal section_item_id, or model names in HTML
        for forbidden in ('synth_ood_doc_', 'sec-c-000', 'mv149_clean_', 'mock-qwen', 'mock-gemma', 'qwen', 'gemma'):
            self.assertNotIn(forbidden, html.lower())

    def test_fallback_to_mean_top4_when_fewer_than_3_qwen_clean_flags(self):
        fb_output = self.base / 'fb_output'
        fb_pins, fb_missing = _make_fixture(fb_output, n_qwen_clean=1, n_mean_clean=4)
        fb_out = self.base / 'fb_out'
        with (
            mock.patch.object(rsf, 'OUTPUT', fb_output),
            mock.patch.object(rsf, 'INPUTS', fb_pins),
            mock.patch.object(rsf, '_reconstruct_mv153_clean_flags', lambda tau_oof: list(fb_missing)),
        ):
            summary = rsf.freeze(fb_out)
            self.assertEqual(summary['placement_arm'], 'mean_top4_argmax_tau_oof')
            self.assertEqual(summary['by_flag_type'], {'missing_move': 16, 'placement': 4})
            frz = json.loads((fb_out / 'freeze.json').read_text(encoding='utf-8'))
            self.assertEqual(frz['placement_arm'], 'mean_top4_argmax_tau_oof')

    def test_refuses_test_half_overlap(self):
        bad_output = self.base / 'bad_output'
        bad_pins, bad_missing = _make_fixture(bad_output, test_half_overlap=1)
        with (
            mock.patch.object(rsf, 'OUTPUT', bad_output),
            mock.patch.object(rsf, 'INPUTS', bad_pins),
            mock.patch.object(rsf, '_reconstruct_mv153_clean_flags', lambda tau_oof: list(bad_missing)),
        ):
            with self.assertRaisesRegex(Refusal, 'test_half'):
                rsf.freeze(self.base / 'bad_out')

    def test_refuses_changed_freeze_code_or_template(self):
        rsf.freeze(self.out)
        path = self.out / 'freeze.json'
        good = path.read_bytes()
        path.write_bytes(good.replace(b'"row": "G-05.3"', b'"row": "OTHER"', 1))
        with self.assertRaisesRegex(Refusal, 'differs'):
            rsf.verify_freeze(self.out)
        path.write_bytes(good)
        with mock.patch.object(rsf, '_code_sha', lambda: 'd' * 64):
            with self.assertRaisesRegex(Refusal, 'changed'):
                rsf.verify_freeze(self.out)
        (self.out / rsf.TEMPLATE_COPY).write_bytes(b'corrupted')
        with self.assertRaisesRegex(Refusal, 'template'):
            rsf.verify_freeze(self.out)

    def test_refuses_out_inside_root_and_tracked_repo_paths(self):
        nested_out = self.root / 'nested_out'
        rsf.freeze(nested_out)
        with self.assertRaisesRegex(Refusal, 'inside the review root'):
            rsf.build(nested_out, self.root)
        with self.assertRaisesRegex(Refusal, 'inside the review root'):
            rsf.build(self.root, self.root)
        repo_tracked = Path(__file__).resolve().parents[1] / 'service' / '_forbidden_out'
        with self.assertRaisesRegex(Refusal, 'git work tree'):
            rsf.freeze(repo_tracked)

    def test_normalize_heading_and_give_aways_catch_raw_keys_and_doc_ids(self):
        self.assertEqual(rsf._normalize_heading('paper.md#0123456789abcdef', doc='d1', section_key='s1'), rsf.NO_HEADING)
        self.assertEqual(rsf._normalize_heading('d1#sec01', doc='d1', section_key='s1'), rsf.NO_HEADING)
        self.assertEqual(rsf._normalize_heading('s1', doc='d1', section_key='s1'), rsf.NO_HEADING)
        self.assertEqual(rsf._normalize_heading('Methods and Setup', doc='d1', section_key='s1'), 'Methods and Setup')

        _, html, _ = self.built()
        self.assertEqual(rsf.give_aways(html, forbidden_docs={'synth_ood_doc_00'}), [])

        def mutate_html(mutator):
            doc = json.loads(html[len(OUTSIDE[0]):-len(OUTSIDE[1])])
            mutator(doc)
            return OUTSIDE[0].decode('utf-8') + json.dumps(doc) + OUTSIDE[1].decode('utf-8')

        leaked_h2_doc = mutate_html(
            lambda d: next(b for b in d['blocks'] if b['type'] == 'h2').__setitem__('text', 'synth_ood_doc_00')
        )
        self.assertTrue(rsf.give_aways(leaked_h2_doc, forbidden_docs={'synth_ood_doc_00'}))

        leaked_h2_key = mutate_html(
            lambda d: next(b for b in d['blocks'] if b['type'] == 'h2').__setitem__(
                'text', 'dir/paper.md#0123456789abcdef'
            )
        )
        self.assertTrue(rsf.give_aways(leaked_h2_key))

        def _leak_ann_key(d):
            d['annotations'][0]['body'] += '\nRef: doc.md#abcdef0123456789'

        self.assertTrue(rsf.give_aways(mutate_html(_leak_ann_key)))

        def _anchor_on_h2(d):
            h2_id = next(b['id'] for b in d['blocks'] if b['type'] == 'h2')
            d['annotations'][0]['block'] = h2_id
            d['annotations'][0]['start'] = 0
            d['annotations'][0]['end'] = 5

        h2_hits = rsf.give_aways(mutate_html(_anchor_on_h2))
        self.assertTrue(any('h2' in msg.lower() or 'heading' in msg.lower() for msg in h2_hits), h2_hits)

    def test_placement_reason_sanitization_and_gemma_fallback(self):
        # Mutate qwen_reads.jsonl: item 0 has telling tokens/doc_id/raw key; item 1 has empty reason -> gemma fallback
        q_path = self.output / 'moves/mv149-r313/qwen_reads.jsonl'
        g_path = self.output / 'moves/mv149-r313/gemma_reads.jsonl'
        q_rows = [json.loads(line) for line in q_path.read_text(encoding='utf-8').splitlines() if line.strip()]
        g_rows = [json.loads(line) for line in g_path.read_text(encoding='utf-8').splitlines() if line.strip()]
        for row in q_rows:
            if row.get('item_id') == 'mv149_clean_000':
                row['parsed']['reason'] = (
                    'Per qwen on mv149 (sec-c-000, synth_ood_doc_00, doc.md#abcdef012345): '
                    'this sentence belongs with the summary observations in P3.'
                )
            elif row.get('item_id') == 'mv149_clean_001':
                row['parsed']['reason'] = ''
        for row in g_rows:
            if row.get('item_id') == 'mv149_clean_001':
                row['parsed']['reason'] = 'Fallback rationale: matches P3 summary flow.'
        q_path.write_text('\n'.join(json.dumps(r) for r in q_rows) + '\n', encoding='utf-8')
        g_path.write_text('\n'.join(json.dumps(r) for r in g_rows) + '\n', encoding='utf-8')
        new_pins = {name: hashlib.sha256((self.output / name).read_bytes()).hexdigest() for name in rsf.INPUTS}

        out_s, root_s = self.base / 'out_san', self.base / 'root_san'
        with mock.patch.object(rsf, 'INPUTS', new_pins):
            rsf.freeze(out_s)
            rsf.build(out_s, root_s)
            html = (root_s / f'pages/{rsf.PAGE}.html').read_text(encoding='utf-8')
            self.assertEqual(rsf.give_aways(html, forbidden_docs={'synth_ood_doc_00', 'synth_ood_doc_01'}), [])
            doc = json.loads(html[len(OUTSIDE[0]):-len(OUTSIDE[1])])
            place_bodies = [a['body'] for a in doc['annotations'] if a['side'] == 'right' and a['category'] == 'placement']
            joined = '\n'.join(place_bodies)
            self.assertIn('this sentence belongs with the summary observations in P3.', joined)
            self.assertIn('Fallback rationale: matches P3 summary flow.', joined)
            for forbidden in ('qwen', 'mv149', 'sec-c-000', 'synth_ood_doc_00', 'abcdef012345'):
                self.assertNotIn(forbidden, joined.lower())

    def test_read_answers_tallies_by_flag_type_and_g05_metrics(self):
        from experiments.gates import g05

        _, _, doc = self.built()
        by_cat = {'placement': [], 'missing_move': []}
        for a in doc['annotations']:
            if a['side'] == 'right':
                by_cat[a['category']].append(a['id'])

        # Key contains only the exact 20 right-side decision IDs, never left-side target IDs
        key_files = list(self.out.glob(f'key-{rsf.PAGE}-*.json'))
        self.assertEqual(len(key_files), 1)
        key = json.loads(key_files[0].read_text(encoding='utf-8'))
        self.assertEqual(list(key['items']), [f'q{i:02d}' for i in range(1, rsf.SAMPLE_SIZE + 1)])
        self.assertEqual(list(key['choices']), [f'q{i:02d}' for i in range(1, rsf.SAMPLE_SIZE + 1)])

        ans_path = self.save(doc, {
            by_cat['placement'][0]: {'choice': 'helpful_flag', 'note': 'clearly belongs in P3'},
            by_cat['placement'][1]: {'choice': 'arguable_or_minor', 'note': ''},
            by_cat['placement'][2]: {'choice': 'false_flag', 'note': 'fine here'},
            by_cat['missing_move'][0]: {'choice': 'helpful_flag', 'note': 'good catch'},
            by_cat['missing_move'][1]: {'choice': None, 'note': 'skip'},
        })
        res = rsf.read_answers(self.out, ans_path)
        self.assertEqual(res['row'], 'G-05.3')
        self.assertEqual(res['flags'], rsf.SAMPLE_SIZE)
        self.assertEqual(res['answered'], 4)
        self.assertFalse(res['complete'])
        self.assertEqual(res['counts']['helpful_flag'], 2)
        self.assertEqual(res['counts']['arguable_or_minor'], 1)
        self.assertEqual(res['counts']['false_flag'], 1)
        self.assertEqual(res['counts']['unanswered'], rsf.SAMPLE_SIZE - 4)
        self.assertEqual(res['by_flag_type']['placement']['helpful_flag'], 1)
        self.assertEqual(res['by_flag_type']['placement']['arguable_or_minor'], 1)
        self.assertEqual(res['by_flag_type']['placement']['false_flag'], 1)
        self.assertEqual(res['by_flag_type']['missing_move']['helpful_flag'], 1)
        self.assertEqual(res['by_flag_type']['missing_move']['unanswered'], 16)
        self.assertAlmostEqual(res['strict_precision'], 2 / 4)
        self.assertAlmostEqual(res['broad_precision'], 3 / 4)
        self.assertEqual(res['notes'], 4)
        metric_names = [m['metric'] for m in res['metrics']]
        self.assertEqual(metric_names, ['strict_precision', 'broad_precision'])
        self.assertEqual(res['metrics'][0]['method'], 'wilson95')
        self.assertEqual(res['metrics'][0]['n'], 4)

        # Compatible with experiments.gates.g05._extract_g05_3
        extracted = g05._extract_g05_3(res, g05._extract_policy(None))
        self.assertEqual(extracted['n_total'], 4)
        self.assertEqual(extracted['n_useful'], 2)
        self.assertEqual(extracted['flags'], rsf.SAMPLE_SIZE)
        self.assertFalse(extracted['complete'])

        # CLI prints counts only, never draft prose or doc IDs
        printed = io.StringIO()
        out_cli, root_cli = self.base / 'out_cli', self.base / 'root_cli'
        with contextlib.redirect_stdout(printed):
            rsf.main(['freeze', '--out', str(out_cli)])
            rsf.main(['verify-freeze', '--out', str(out_cli)])
            rsf.main(['build', '--out', str(out_cli), '--root', str(root_cli)])
            rsf.main(['read-answers', '--out', str(out_cli), '--answers', str(root_cli / 'answers.json')])
        text = printed.getvalue()
        self.assertNotIn('synth_ood_doc_', text)
        self.assertNotIn('baseline calibration in chamber', text)


if __name__ == '__main__':
    unittest.main()
