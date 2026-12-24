import copy
import json
import math
import os
import random
import tempfile
import unittest
from pathlib import Path

from analysis.perturb import KINDS
from analysis.transitions import LabelledSection
from experiments.gates import g05
from experiments.preregistration import PreregistrationError, load as load_prereg
from experiments.runner import run_gate, serialize
from scripts.lint_result import lint as lint_result_md


def sec(moves, doc, stype='intro'):
    return LabelledSection(doc, stype, tuple(moves))


SECTIONS = [sec('abcd', f'd{i}') for i in range(10)] + [sec('abd', 'd10')]
CONFIG = {'sections': SECTIONS, 'foreign_moves': ['z'], 'n_resamples': 200}


def _ci(fig: float, lo: float | None = None, hi: float | None = None) -> dict:
    return {
        'figure': fig,
        'ci_lo': max(0.0, fig - 0.05) if lo is None else lo,
        'ci_hi': min(1.0, fig + 0.05) if hi is None else hi,
        'n_docs': 40,
        'valid_draws': 2000,
    }


def _synthetic_mv149(
    *,
    p_op: float = 0.8065,
    ff_clean_per_doc: float = 0.075,
    r_exact: float = 0.2762,
    pr_auc: float = 0.6149,
    roc_auc: float = 0.7891,
    test_half_overlap: object = 0,
    mv33_overlap: object = 0,
    cloud_spend_usd: object = 0.0,
) -> dict:
    return {
        'row': 'MV-149',
        'freeze_sha256': '1' * 64,
        'cloud_spend_usd': cloud_spend_usd,
        'isolation': {
            'public_docs': 40,
            'test_half_docs_checked': 29,
            'mv33_docs_checked': 7,
            'test_half_overlap': test_half_overlap,
            'mv33_overlap': mv33_overlap,
        },
        'counts': {
            'public_docs_total': 40,
            'eligible_sections': 181,
            'main_perturbed_sections': 181,
            'main_clean_sections': 181,
        },
        'verdicts': {
            'verifier_validity_verdict': 'both_verifiers_valid',
            'two_layer_graded_operational_verdict': 'graded_two_layer_insufficient_for_g05',
        },
        'arms': {
            'qwen_top4_argmax_fixed_ge6': {
                'counts': {
                    'n_docs': 40,
                    'n_perturbed': 181,
                    'n_clean': 181,
                    'tp': 50,
                    'fp_clean': 3,
                    'fp_wrong_sent_in_perturbed': 9,
                    'total_flagged': 62,
                },
                'p_op': _ci(p_op, 0.6956, 0.9104),
                'ff_clean_per_doc': _ci(ff_clean_per_doc, 0.0, 0.15),
                'r_exact': _ci(r_exact, 0.2043, 0.3543),
                'pr_auc': _ci(pr_auc, 0.5079, 0.7195),
                'roc_auc': _ci(roc_auc, 0.7336, 0.8420),
                'tau': 6.0,
            },
        },
    }


def _synthetic_mv153(
    *,
    plus_marks_p: float = 0.8966,
    plus_marks_ff: float = 0.45,
    plus_marks_r: float = 0.1393,
    cooc_p: float = 0.90,
    cooc_ff: float = 0.425,
    cooc_r: float = 0.1366,
    hybrid_p: float = 0.8929,
    hybrid_ff: float = 0.45,
    hybrid_r: float = 0.1339,
    delta_auc: float = 0.1240,
    public_vs_test_half_overlap: object = 0,
    discovery_vs_test_half_overlap: object = 0,
    public_vs_mv33_overlap: object = 0,
    discovery_vs_mv33_overlap: object = 0,
    cloud_spend_usd: object = 0.0,
) -> dict:
    def _arm(p: float, ff: float, r: float, tp: int, fp: int) -> dict:
        return {
            'precision': _ci(p, max(0.0, p - 0.06), min(1.0, p + 0.05)),
            'recall': _ci(r, max(0.0, r - 0.02), min(1.0, r + 0.02)),
            'ff_clean_per_doc': _ci(ff, max(0.0, ff - 0.20), ff + 0.30),
            'pr_auc': _ci(0.7615, 0.7304, 0.7928),
            'roc_auc': _ci(0.7198, 0.6976, 0.7423),
            'tau_oof': 0.9590,
            'counts': {
                'n_positives': 1120,
                'n_negatives': 872,
                'n_docs': 40,
                'tp_at_tau_oof': tp,
                'fp_at_tau_oof': fp,
            },
        }

    return {
        'row': 'MV-153',
        'freeze_sha256': '2' * 64,
        'cloud_spend_usd': cloud_spend_usd,
        'isolation': {
            'discovery_docs': 24,
            'public_ood_docs': 40,
            'test_half_docs_checked': 29,
            'mv33_docs_checked': 7,
            'discovery_vs_public_overlap': 0,
            'discovery_vs_test_half_overlap': discovery_vs_test_half_overlap,
            'discovery_vs_mv33_overlap': discovery_vs_mv33_overlap,
            'public_vs_test_half_overlap': public_vs_test_half_overlap,
            'public_vs_mv33_overlap': public_vs_mv33_overlap,
        },
        'verdicts': {
            'missing_move_g05_operational_verdict': 'missing_move_insufficient_for_g05',
            'missing_move_beyond_topic_verdict': 'd161_moves_add_beyond_topic',
        },
        'surfaces': {
            'all_student_eligible': {
                'soft': {
                    'public_ood': {
                        'counts': {
                            'docs': 40,
                            'sections_ge1_substantive': 259,
                            'eligible_sections_2_to_7': 249,
                            'operational_positives': 1120,
                            'operational_negatives': 872,
                        },
                        'operational': {
                            'arms': {
                                'd161_move_plus_marks': _arm(plus_marks_p, plus_marks_ff, plus_marks_r, 156, 18),
                                'd161_move_cooc': _arm(cooc_p, cooc_ff, cooc_r, 153, 17),
                                'hybrid_oof': _arm(hybrid_p, hybrid_ff, hybrid_r, 150, 18),
                            },
                        },
                        'task_b': {
                            'n_sections': 259,
                            'bge_topic': {'presence_macro_auc': _ci(0.5044, 0.4584, 0.5490)},
                            'd161_move_cooc': {'presence_macro_auc': _ci(0.6027, 0.5665, 0.6351)},
                            'd161_move_plus_marks': {'presence_macro_auc': _ci(0.6284, 0.5977, 0.6589)},
                            'hybrid_oof': {'presence_macro_auc': _ci(0.6192, 0.5857, 0.6522)},
                            'paired_diffs': {
                                'd161_move_plus_marks_minus_bge_topic': {
                                    'figure': delta_auc,
                                    'ci_lo': 0.0806,
                                    'ci_hi': 0.1682,
                                    'n_docs': 40,
                                    'valid_draws': 2000,
                                },
                                'hybrid_oof_minus_bge_topic': {
                                    'figure': 0.1147,
                                    'ci_lo': 0.0758,
                                    'ci_hi': 0.1542,
                                    'n_docs': 40,
                                    'valid_draws': 2000,
                                },
                            },
                        },
                    },
                },
            },
        },
    }


def _synthetic_g05_3_answers(n_useful: int = 17, n_false_alarm: int = 2, n_unsure: int = 1) -> list[dict]:
    items = []
    idx = 0
    for _ in range(n_useful):
        idx += 1
        items.append({'flag_id': f'f{idx:02d}', 'verdict': 'useful'})
    for _ in range(n_false_alarm):
        idx += 1
        items.append({'flag_id': f'f{idx:02d}', 'verdict': 'false_alarm'})
    for _ in range(n_unsure):
        idx += 1
        items.append({'flag_id': f'f{idx:02d}', 'verdict': 'unsure'})
    return items


def _synthetic_read_answers_tally(
    *,
    helpful_flag: int = 17,
    arguable_or_minor: int = 2,
    false_flag: int = 1,
    unanswered: int = 0,
    placement_counts: dict | None = None,
    missing_move_counts: dict | None = None,
    reviewer: str | None = None,
) -> dict:
    answered = helpful_flag + arguable_or_minor + false_flag
    flags = answered + unanswered
    strict_p = (helpful_flag / answered) if answered else None
    broad_p = ((helpful_flag + arguable_or_minor) / answered) if answered else None
    if placement_counts is None:
        p_help = min(3, helpful_flag)
        placement_counts = {
            'helpful_flag': p_help,
            'arguable_or_minor': 0,
            'false_flag': 0,
            'unanswered': 0,
        }
    if missing_move_counts is None:
        missing_move_counts = {
            'helpful_flag': helpful_flag - placement_counts['helpful_flag'],
            'arguable_or_minor': arguable_or_minor - placement_counts['arguable_or_minor'],
            'false_flag': false_flag - placement_counts['false_flag'],
            'unanswered': unanswered - placement_counts['unanswered'],
        }
    out = {
        'row': 'G-05.3',
        'placement_arm': 'qwen_top4_argmax_fixed_ge6',
        'missing_move_arm': 'd161_move_plus_marks',
        'flags': flags,
        'answered': answered,
        'complete': unanswered == 0,
        'counts': {
            'helpful_flag': helpful_flag,
            'arguable_or_minor': arguable_or_minor,
            'false_flag': false_flag,
            'unanswered': unanswered,
        },
        'by_flag_type': {
            'placement': placement_counts,
            'missing_move': missing_move_counts,
        },
        'strict_precision': strict_p,
        'broad_precision': broad_p,
        'metrics': [
            {
                'metric': 'strict_precision',
                'value': round(strict_p, 6) if strict_p is not None else None,
                'n': answered,
                'interval': g05._wilson(helpful_flag, answered),
                'method': 'wilson95',
            },
            {
                'metric': 'broad_precision',
                'value': round(broad_p, 6) if broad_p is not None else None,
                'n': answered,
                'interval': g05._wilson(helpful_flag + arguable_or_minor, answered),
                'method': 'wilson95',
            },
        ],
        'notes': 0,
    }
    if reviewer is not None:
        out['reviewer'] = reviewer
    return out


class G05Tests(unittest.TestCase):
    def test_deterministic(self):
        a = g05.run(random.Random(3), CONFIG)
        b = g05.run(random.Random(3), CONFIG)
        self.assertEqual(serialize(a), serialize(b))
        self.assertNotEqual(a['perturb_seed'], g05.run(random.Random(4), CONFIG)['perturb_seed'])

    def test_log_has_ground_truth(self):
        out = g05.run(random.Random(1), CONFIG)
        log = out['perturbation_log']
        self.assertEqual(len(log), out['score']['perturbations'])
        self.assertEqual(len(log), len(SECTIONS) * len(KINDS))
        for rec in log:
            self.assertIn(rec['kind'], KINDS)
            self.assertNotEqual(rec['original'], rec['perturbed'])
            self.assertTrue(rec['positions'])
            self.assertTrue(rec['document_id'])

    def test_metric_rows_and_false_flags(self):
        out = g05.run(random.Random(1), CONFIG)
        rows = {r['metric']: r for r in out['metrics']}
        self.assertEqual(set(rows), {'precision', 'recall', 'false_flags_per_unperturbed_report'})
        for r in rows.values():
            self.assertIn('n', r)
            lo, hi = r['interval']
            self.assertLessEqual(lo, hi)
        ff = rows['false_flags_per_unperturbed_report']
        self.assertEqual(ff['n'], len(SECTIONS))
        self.assertEqual(ff['count'], out['score']['false_flags_unperturbed'])
        self.assertGreater(ff['count'], 0)  # 'abd' misses expected move 'c'
        self.assertEqual(rows['recall']['n'], len(out['perturbation_log']))

    def test_loader_hook(self):
        out = g05.run(random.Random(1), {'loader': lambda: iter(SECTIONS), 'foreign_moves': ['z'],
                                         'n_resamples': 50})
        self.assertEqual(out['metrics'][2]['n'], len(SECTIONS))

    def test_empty_sections(self):
        with self.assertRaisesRegex(ValueError, 'non-empty sections'):
            g05.run(random.Random(0), {'sections': []})
        with self.assertRaisesRegex(ValueError, 'loader'):
            g05.run(random.Random(0), {})

    def test_run_gate_refuses_without_preregistration(self):
        with tempfile.TemporaryDirectory() as root, self.assertRaises(PreregistrationError):
            run_gate(g05.run, seed=0, config=CONFIG, preregistration_root=root)
        # Confirmed experiments/preregistration/g05.json allows run_gate to succeed
        res = run_gate(g05.run, seed=0, config=CONFIG)
        self.assertEqual(res['manifest']['gate'], 'g05')
        self.assertEqual(res['manifest']['preregistration']['gate'], 'g05')


class G05Stage1Tests(unittest.TestCase):
    def test_preregistration_loads_and_matches_d190_d191(self):
        rec = load_prereg('g05')
        self.assertEqual(rec['gate'], 'g05')
        self.assertIn('D-190', rec['confirmed_by'])
        self.assertIn('D-191', rec['confirmed_by'])
        policy = rec['policy']
        self.assertEqual(policy['min_precision'], 0.80)
        self.assertEqual(policy['max_false_flags_per_doc'], 0.50)
        self.assertEqual(policy['min_advisory_recall'], 0.10)
        self.assertTrue(policy['g05_3_requirement']['required_for_passed_verdict'])
        self.assertTrue(policy['fail_closed']['refuse_cli_write_to_experiments_results'])

    def test_stage1_passing_both_arms_pending_g05_3(self):
        rep = g05.evaluate_stage1_evidence(_synthetic_mv149(), _synthetic_mv153())
        self.assertEqual(rep['gate'], 'g05')
        self.assertEqual(rep['verdict_hint'], 'pending_g05_3_operator_review')
        self.assertFalse(rep['g05_3_supplied'])
        self.assertTrue(rep['placement']['clears_d190_c1'])
        self.assertTrue(rep['missing_move']['clears_d190_c1'])
        self.assertTrue(rep['stage1_clears_d190_c1'])
        self.assertEqual(
            rep['provenance']['mv149'],
            'LLM-built / self-supervised, provisional, no expert judgment',
        )
        self.assertEqual(
            rep['provenance']['mv153'],
            'LLM-built / self-supervised, provisional, no expert judgment',
        )

    def test_d190_c1_threshold_failures(self):
        # Precision below 0.80
        rep_p = g05.evaluate_stage1_evidence(
            _synthetic_mv149(p_op=0.79), _synthetic_mv153(), g05_3_answers=_synthetic_g05_3_answers()
        )
        self.assertFalse(rep_p['placement']['clears_d190_c1'])
        self.assertEqual(rep_p['verdict_hint'], 'failed')

        # FF/doc above 0.50
        rep_ff = g05.evaluate_stage1_evidence(
            _synthetic_mv149(), _synthetic_mv153(plus_marks_ff=0.55), g05_3_answers=_synthetic_g05_3_answers()
        )
        self.assertFalse(rep_ff['missing_move']['clears_d190_c1'])
        self.assertEqual(rep_ff['verdict_hint'], 'failed')

        # Degenerate zero-recall cannot pass
        rep_r0 = g05.evaluate_stage1_evidence(
            _synthetic_mv149(r_exact=0.0), _synthetic_mv153(), g05_3_answers=_synthetic_g05_3_answers()
        )
        self.assertFalse(rep_r0['placement']['clears_d190_c1'])
        self.assertEqual(rep_r0['verdict_hint'], 'failed')

    def test_g05_3_operator_review_ingestion_list_and_dict(self):
        # 17/20 = 0.85 >= 0.80 -> ready_for_operator_verdict
        answers_list = _synthetic_g05_3_answers(17, 2, 1)
        rep = g05.evaluate_stage1_evidence(
            _synthetic_mv149(), _synthetic_mv153(), g05_3_answers=answers_list
        )
        self.assertTrue(rep['g05_3_supplied'])
        self.assertEqual(rep['verdict_hint'], 'ready_for_operator_verdict')
        self.assertEqual(rep['g05_3']['provenance'], 'operator_review')
        self.assertEqual(rep['g05_3']['n_total'], 20)
        self.assertEqual(rep['g05_3']['n_useful'], 17)
        self.assertAlmostEqual(rep['g05_3']['precision'], 0.85, places=6)
        self.assertEqual(len(rep['g05_3']['precision_ci']), 2)
        self.assertTrue(rep['g05_3']['clears_bar'])

        # Dict form with failing precision (10/20 = 0.50 < 0.80) -> failed
        answers_dict = {'reviewer': 'operator', 'answers': _synthetic_g05_3_answers(10, 8, 2)}
        rep_fail = g05.evaluate_stage1_evidence(
            _synthetic_mv149(), _synthetic_mv153(), g05_3_answers=answers_dict
        )
        self.assertEqual(rep_fail['verdict_hint'], 'failed')
        self.assertFalse(rep_fail['g05_3']['clears_bar'])

    def test_fail_closed_guards(self):
        # Non-zero test_half_overlap
        with self.assertRaises(ValueError):
            g05.evaluate_stage1_evidence(_synthetic_mv149(test_half_overlap=1), _synthetic_mv153())
        with self.assertRaises(ValueError):
            g05.evaluate_stage1_evidence(_synthetic_mv149(), _synthetic_mv153(public_vs_test_half_overlap=1))
        # Non-zero mv33_overlap
        with self.assertRaises(ValueError):
            g05.evaluate_stage1_evidence(_synthetic_mv149(mv33_overlap=1), _synthetic_mv153())
        with self.assertRaises(ValueError):
            g05.evaluate_stage1_evidence(_synthetic_mv149(), _synthetic_mv153(discovery_vs_mv33_overlap=1))
        # Non-zero cloud_spend_usd
        with self.assertRaises(ValueError):
            g05.evaluate_stage1_evidence(_synthetic_mv149(cloud_spend_usd=0.01), _synthetic_mv153())
        with self.assertRaises(ValueError):
            g05.evaluate_stage1_evidence(_synthetic_mv149(), _synthetic_mv153(cloud_spend_usd=1.0))
        # Bool, NaN, Inf
        with self.assertRaises(ValueError):
            g05.evaluate_stage1_evidence(_synthetic_mv149(p_op=True), _synthetic_mv153())
        with self.assertRaises(ValueError):
            g05.evaluate_stage1_evidence(_synthetic_mv149(p_op=math.nan), _synthetic_mv153())
        with self.assertRaises(ValueError):
            g05.evaluate_stage1_evidence(_synthetic_mv149(r_exact=math.inf), _synthetic_mv153())
        with self.assertRaises(ValueError):
            g05.evaluate_stage1_evidence(_synthetic_mv149(test_half_overlap=False), _synthetic_mv153())

    def test_render_markdown_lint_and_never_passed_without_g05_3(self):
        rep = g05.evaluate_stage1_evidence(_synthetic_mv149(), _synthetic_mv153())
        md = g05.render_markdown(rep)
        self.assertEqual(lint_result_md(md), [])
        verdict_section = md.split('## Verdict', 1)[1].split('## ', 1)[0].strip()
        self.assertTrue(verdict_section.startswith('draft — pending_g05_3_operator_review'))
        self.assertNotIn('passed', verdict_section.lower())

        # Also verify with G-05.3 supplied
        rep_with = g05.evaluate_stage1_evidence(
            _synthetic_mv149(), _synthetic_mv153(), g05_3_answers=_synthetic_g05_3_answers()
        )
        md_with = g05.render_markdown(rep_with)
        self.assertEqual(lint_result_md(md_with), [])
        verdict_with = md_with.split('## Verdict', 1)[1].split('## ', 1)[0].strip()
        self.assertTrue(verdict_with.startswith('draft — ready_for_operator_verdict'))
        self.assertNotIn('passed', verdict_with.lower())

    def test_run_gate_stage1_config(self):
        cfg = {'mv149_results': _synthetic_mv149(), 'mv153_results': _synthetic_mv153()}
        res = run_gate(g05.run, seed=0, config=cfg)
        self.assertEqual(res['manifest']['gate'], 'g05')
        self.assertEqual(res['result']['verdict_hint'], 'pending_g05_3_operator_review')

    def test_cli_writes_draft_and_refuses_experiments_results_direct_and_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            p149 = tmp_path / 'mv149.json'
            p153 = tmp_path / 'mv153.json'
            out_dir = tmp_path / 'out'
            p149.write_text(json.dumps(_synthetic_mv149()), encoding='utf-8')
            p153.write_text(json.dumps(_synthetic_mv153()), encoding='utf-8')

            rc = g05.main(['--mv149', str(p149), '--mv153', str(p153), '--out', str(out_dir)])
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / 'g05_draft.json').is_file())
            self.assertTrue((out_dir / 'g05_draft.md').is_file())
            self.assertEqual(lint_result_md((out_dir / 'g05_draft.md').read_text(encoding='utf-8')), [])

            # Refuse direct write into experiments/results
            results_dir = Path(g05.__file__).resolve().parent.parent / 'results'
            rc_direct = g05.main(['--mv149', str(p149), '--mv153', str(p153), '--out', str(results_dir)])
            self.assertNotEqual(rc_direct, 0)

            # Refuse symlink pointing into experiments/results
            link_path = tmp_path / 'results_link'
            os.symlink(results_dir, link_path)
            rc_sym = g05.main(['--mv149', str(p149), '--mv153', str(p153), '--out', str(link_path)])
            self.assertNotEqual(rc_sym, 0)

    def test_g05_3_read_answers_counts_only_complete_and_partial(self):
        # Complete 20/20 tally matching service.review_sequence_fit read-answers output
        tally_complete = _synthetic_read_answers_tally(
            helpful_flag=17, arguable_or_minor=2, false_flag=1, unanswered=0
        )
        rep = g05.evaluate_stage1_evidence(
            _synthetic_mv149(), _synthetic_mv153(), g05_3_answers=tally_complete
        )
        self.assertTrue(rep['g05_3_supplied'])
        self.assertEqual(rep['verdict_hint'], 'ready_for_operator_verdict')
        g3 = rep['g05_3']
        self.assertEqual(g3['n_useful'], 17)
        self.assertEqual(g3['n_not_useful'], 2)
        self.assertEqual(g3['n_false_alarm'], 1)
        self.assertEqual(g3['n_unsure'], 0)
        self.assertEqual(g3['n_total'], 20)
        self.assertEqual(g3['unanswered'], 0)
        self.assertEqual(g3['flags'], 20)
        self.assertTrue(g3['complete'])
        self.assertAlmostEqual(g3['precision'], 0.85, places=6)
        self.assertAlmostEqual(g3['strict_precision'], 0.85, places=6)
        self.assertAlmostEqual(g3['broad_precision'], 0.95, places=6)
        self.assertEqual(g3['by_flag_type'], tally_complete['by_flag_type'])
        self.assertEqual(g3['reviewer'], 'operator')
        self.assertEqual(g3['provenance'], 'operator_review')
        self.assertTrue(g3['clears_bar'])

        # Partial answered tally (12/20 answered, 8 unanswered) with custom reviewer
        tally_partial = _synthetic_read_answers_tally(
            helpful_flag=10,
            arguable_or_minor=1,
            false_flag=1,
            unanswered=8,
            placement_counts={'helpful_flag': 2, 'arguable_or_minor': 0, 'false_flag': 0, 'unanswered': 1},
            missing_move_counts={'helpful_flag': 8, 'arguable_or_minor': 1, 'false_flag': 1, 'unanswered': 7},
            reviewer='operator-partial',
        )
        rep_p = g05.evaluate_stage1_evidence(
            _synthetic_mv149(), _synthetic_mv153(), g05_3_answers=tally_partial
        )
        g3p = rep_p['g05_3']
        self.assertEqual(g3p['n_total'], 12)
        self.assertEqual(g3p['unanswered'], 8)
        self.assertEqual(g3p['flags'], 20)
        self.assertFalse(g3p['complete'])
        self.assertAlmostEqual(g3p['strict_precision'], round(10 / 12, 6), places=6)
        self.assertAlmostEqual(g3p['broad_precision'], round(11 / 12, 6), places=6)
        self.assertEqual(g3p['by_flag_type'], tally_partial['by_flag_type'])
        self.assertEqual(g3p['reviewer'], 'operator-partial')
        self.assertTrue(g3p['clears_bar'])

        # Failing precision in counts-only format (10/20 = 0.50 < 0.80)
        tally_fail = _synthetic_read_answers_tally(
            helpful_flag=10, arguable_or_minor=5, false_flag=5, unanswered=0
        )
        rep_f = g05.evaluate_stage1_evidence(
            _synthetic_mv149(), _synthetic_mv153(), g05_3_answers=tally_fail
        )
        self.assertEqual(rep_f['verdict_hint'], 'failed')
        self.assertFalse(rep_f['g05_3']['clears_bar'])
        self.assertAlmostEqual(rep_f['g05_3']['broad_precision'], 0.75, places=6)

        # Minimal counts dict without optional keys
        minimal = {'counts': {'helpful_flag': 8, 'arguable_or_minor': 1, 'false_flag': 1}}
        rep_m = g05.evaluate_stage1_evidence(
            _synthetic_mv149(), _synthetic_mv153(), g05_3_answers=minimal
        )
        self.assertEqual(rep_m['g05_3']['n_total'], 10)
        self.assertEqual(rep_m['g05_3']['unanswered'], 0)
        self.assertEqual(rep_m['g05_3']['flags'], 10)
        self.assertTrue(rep_m['g05_3']['complete'])
        self.assertEqual(rep_m['g05_3']['reviewer'], 'operator')

    def test_g05_3_per_flag_list_accepts_read_answers_verdict_tokens(self):
        items = (
            [{'flag_id': f'q{i:02d}', 'verdict': 'helpful_flag'} for i in range(1, 17)]
            + [{'flag_id': f'q{i:02d}', 'verdict': 'arguable_or_minor'} for i in range(17, 19)]
            + [{'flag_id': f'q{i:02d}', 'verdict': 'false_flag'} for i in range(19, 21)]
        )
        rep = g05.evaluate_stage1_evidence(
            _synthetic_mv149(), _synthetic_mv153(), g05_3_answers=items
        )
        g3 = rep['g05_3']
        self.assertEqual(g3['n_useful'], 16)
        self.assertEqual(g3['n_not_useful'], 2)
        self.assertEqual(g3['n_false_alarm'], 2)
        self.assertEqual(g3['n_unsure'], 0)
        self.assertEqual(g3['n_total'], 20)
        self.assertAlmostEqual(g3['precision'], 0.80, places=6)
        self.assertTrue(g3['clears_bar'])
        self.assertEqual(rep['verdict_hint'], 'ready_for_operator_verdict')

        # Also via {"reviewer": ..., "answers": [...]}
        rep_wrapped = g05.evaluate_stage1_evidence(
            _synthetic_mv149(),
            _synthetic_mv153(),
            g05_3_answers={'reviewer': 'expert', 'answers': items},
        )
        self.assertEqual(rep_wrapped['g05_3']['reviewer'], 'expert')
        self.assertEqual(rep_wrapped['g05_3']['n_useful'], 16)

    def test_g05_3_counts_only_fail_closed_rejections(self):
        bad_cases = [
            # bool counts
            {'counts': {'helpful_flag': True, 'arguable_or_minor': 0, 'false_flag': 0}},
            {'counts': {'helpful_flag': 5, 'arguable_or_minor': False, 'false_flag': 0}},
            {'counts': {'helpful_flag': 5, 'arguable_or_minor': 0, 'false_flag': 0, 'unanswered': False}},
            {'counts': {'helpful_flag': 1, 'arguable_or_minor': 0, 'false_flag': 0}, 'answered': True},
            {'counts': {'helpful_flag': 1, 'arguable_or_minor': 0, 'false_flag': 0}, 'flags': True},
            # negative counts
            {'counts': {'helpful_flag': -1, 'arguable_or_minor': 2, 'false_flag': 0}},
            {'counts': {'helpful_flag': 5, 'arguable_or_minor': -1, 'false_flag': 0}},
            {'counts': {'helpful_flag': 5, 'arguable_or_minor': 0, 'false_flag': -1}},
            {'counts': {'helpful_flag': 5, 'arguable_or_minor': 0, 'false_flag': 0, 'unanswered': -1}},
            # float / string counts
            {'counts': {'helpful_flag': 5.0, 'arguable_or_minor': 0, 'false_flag': 0}},
            {'counts': {'helpful_flag': '5', 'arguable_or_minor': 0, 'false_flag': 0}},
            # answered == 0
            {'counts': {'helpful_flag': 0, 'arguable_or_minor': 0, 'false_flag': 0, 'unanswered': 20}},
            # mismatched answered
            {'counts': {'helpful_flag': 5, 'arguable_or_minor': 1, 'false_flag': 1}, 'answered': 8},
            # mismatched flags (with unanswered present)
            {'counts': {'helpful_flag': 5, 'arguable_or_minor': 1, 'false_flag': 1, 'unanswered': 3}, 'flags': 9},
            # mismatched flags (without unanswered: flags < answered)
            {'counts': {'helpful_flag': 5, 'arguable_or_minor': 1, 'false_flag': 1}, 'flags': 6},
            # invalid complete
            {'counts': {'helpful_flag': 5, 'arguable_or_minor': 0, 'false_flag': 0, 'unanswered': 1}, 'complete': True},
            {'counts': {'helpful_flag': 5, 'arguable_or_minor': 0, 'false_flag': 0}, 'complete': 'yes'},
            # invalid by_flag_type
            {
                'counts': {'helpful_flag': 5, 'arguable_or_minor': 0, 'false_flag': 0},
                'by_flag_type': {'placement': {'helpful_flag': True}},
            },
            {
                'counts': {'helpful_flag': 5, 'arguable_or_minor': 0, 'false_flag': 0},
                'by_flag_type': {'placement': {'helpful_flag': -1}},
            },
            {
                'counts': {'helpful_flag': 5, 'arguable_or_minor': 0, 'false_flag': 0},
                'by_flag_type': ['not', 'a', 'mapping'],
            },
            # missing both answers and counts
            {'reviewer': 'operator'},
            # non-mapping counts
            {'counts': [1, 2, 3]},
        ]
        for idx, bad in enumerate(bad_cases):
            with self.subTest(case=idx, bad=bad):
                with self.assertRaises(ValueError):
                    g05.evaluate_stage1_evidence(
                        _synthetic_mv149(), _synthetic_mv153(), g05_3_answers=bad
                    )

    def test_g05_3_cli_and_markdown_roundtrip_with_read_answers_schema(self):
        tally = _synthetic_read_answers_tally(
            helpful_flag=17, arguable_or_minor=2, false_flag=1, unanswered=0
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            p149 = tmp_path / 'mv149.json'
            p153 = tmp_path / 'mv153.json'
            pans = tmp_path / 'g05_3_read_answers.json'
            out_dir = tmp_path / 'out'
            p149.write_text(json.dumps(_synthetic_mv149()), encoding='utf-8')
            p153.write_text(json.dumps(_synthetic_mv153()), encoding='utf-8')
            pans.write_text(json.dumps(tally), encoding='utf-8')

            rc = g05.main([
                '--mv149', str(p149),
                '--mv153', str(p153),
                '--g05-3-answers', str(pans),
                '--out', str(out_dir),
            ])
            self.assertEqual(rc, 0)
            draft_json = json.loads((out_dir / 'g05_draft.json').read_text(encoding='utf-8'))
            draft_md = (out_dir / 'g05_draft.md').read_text(encoding='utf-8')
            self.assertEqual(draft_json['verdict_hint'], 'ready_for_operator_verdict')
            self.assertTrue(draft_json['g05_3_supplied'])
            self.assertAlmostEqual(draft_json['g05_3']['broad_precision'], 0.95, places=6)
            self.assertEqual(draft_json['g05_3']['by_flag_type'], tally['by_flag_type'])
            self.assertEqual(lint_result_md(draft_md), [])
            verdict_sec = draft_md.split('## Verdict', 1)[1].split('## ', 1)[0].strip()
            self.assertTrue(verdict_sec.startswith('draft — ready_for_operator_verdict'))
            self.assertNotIn('passed', verdict_sec.lower())


if __name__ == '__main__':
    unittest.main()
