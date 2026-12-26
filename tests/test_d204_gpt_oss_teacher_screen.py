"""Offline unit tests for D-204 dual-GPU Apache-2.0 teacher screen (experiments.d204_gpt_oss_teacher_screen)."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest

from experiments import d132_definition_round as d132
from experiments import d204_gpt_oss_teacher_screen as d204

STRATA = (
    'arxiv_cs',
    'arxiv_econ_soc',
    'arxiv_eess',
    'arxiv_physics',
    'arxiv_qbio',
    'arxiv_stat',
    'gutenberg_essays_humanities',
    'gutenberg_social_treatises',
)


def _make_synthetic_d201_dir(root: Path, *, bad_license: bool = False, private_doc: bool = False) -> Path:
    d201 = root / 'public-labels'
    (d201 / 'run').mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    jobs: list[dict] = []
    repeat_chunks: list[dict] = []

    row_idx = 0
    for s_idx, strat in enumerate(STRATA):
        is_gut = strat.startswith('gutenberg_')
        lic = 'Public Domain (Project Gutenberg)' if is_gut else 'CC BY 4.0'
        for d_idx in range(3):  # 3 docs per stratum = 24 docs
            doc = f'{strat}__doc{d_idx:02d}'
            if private_doc and s_idx == 0 and d_idx == 0:
                doc = 'discovery__leak_doc'
            doc_lic = 'All Rights Reserved' if (bad_license and s_idx == 0 and d_idx == 0) else lic
            # 20 sentences in one section -> 2 chunks of 10
            sents = [f'Synthetic sentence {k} in {doc}.' for k in range(20)]
            rows.append({
                'area': strat,
                'doc': doc,
                'domain': strat,
                'heading': 'Section 1',
                'license': doc_lic,
                'paragraphs': [
                    {'paragraph': 0, 'text': ' '.join(sents[:10]), 'frame': sents[:10]},
                    {'paragraph': 1, 'text': ' '.join(sents[10:]), 'frame': sents[10:]},
                ],
                'section': 'sec-1',
                'source': 'gutenberg' if is_gut else 'arxiv',
                'split': 'train',
                'stretch': [0, 20],
                'super_domain': 'gutenberg' if is_gut else 'arxiv',
            })
            for c0, c1 in ((0, 10), (10, 20)):
                jobs.append({
                    'job_key': f'main:{row_idx}:{c0}:{c1}:role',
                    'stage': 'main',
                    'row_idx': row_idx,
                    'doc': doc,
                    'section': 'sec-1',
                    'chunk': [c0, c1],
                    'task': 'role',
                    'group': 'role',
                })
                for mark in d204.ALL_MARKS:
                    jobs.append({
                        'job_key': f'main:{row_idx}:{c0}:{c1}:mark:{mark}',
                        'stage': 'main',
                        'row_idx': row_idx,
                        'doc': doc,
                        'section': 'sec-1',
                        'chunk': [c0, c1],
                        'task': f'mark:{mark}',
                        'group': 'mark',
                    })
            if d_idx == 0:
                repeat_chunks.append({
                    'stratum': strat,
                    'row_idx': row_idx,
                    'doc': doc,
                    'section': 'sec-1',
                    'chunk': [0, 10],
                })
                jobs.append({
                    'job_key': f'repeat:{row_idx}:0:10:role',
                    'stage': 'repeat',
                    'row_idx': row_idx,
                    'doc': doc,
                    'section': 'sec-1',
                    'chunk': [0, 10],
                    'task': 'role',
                    'group': 'role',
                })
            row_idx += 1

    sample = {
        'schema_version': 'd201-public-labels-v1',
        'seed': 20261226,
        'basis': 'LLM-built / public-only provisional',
        'expert_count': 0,
        'cloud_spend_usd': 0.0,
        'ood_eval_doc_overlap': 0,
        'roles': list(d132.ROLES),
        'passing_marks': list(d132.SEVEN_MARKS),
        'own_conclusion_mark': 'states_own_conclusion',
        'all_marks': list(d204.ALL_MARKS),
        'repeat_chunks': repeat_chunks,
        'rows': rows,
        'jobs': jobs,
    }
    (d201 / 'sample.json').write_text(json.dumps(sample), encoding='utf-8')
    (d201 / 'freeze_meta.json').write_text(json.dumps({
        'private_data_used': False,
        'ood_eval_doc_overlap': 0,
        'sample_sha256': '0' * 64,
    }), encoding='utf-8')
    return d201


class _MockClient:
    def __init__(self, *, role_offset: int = 0, sec_per_role: float = 2.0, sec_per_mark: float = 0.5):
        self.role_offset = role_offset
        self.sec_per_role = sec_per_role
        self.sec_per_mark = sec_per_mark
        self.calls = 0

    def chat(self, model: str, prompt: str, *, max_tokens: int, timeout: float) -> dict:
        self.calls += 1
        # Detect role vs mark prompt
        is_mark = 'Answer yes, no, or unsure' in prompt or 'Reply with one line per sentence' in prompt and 'yes' in prompt.lower() and 'role' not in prompt.lower()
        # More reliable: role prompt contains wording M role list (1..9), mark prompt contains "yes / no"
        is_role = 'provide_background_or_context' in prompt or 'propose_or_recommend' in prompt
        # Count numbered sentences in prompt
        n = sum(1 for ln in prompt.splitlines() if ln.strip().startswith(tuple(f'{i}. ' for i in range(1, 11))) and 'Synthetic sentence' in ln)
        if n == 0:
            n = 10
        if is_role:
            lines = [f'{i + 1}. {d132.NAMES[(i + self.role_offset) % 8]}' for i in range(n)]
            secs = self.sec_per_role
        else:
            lines = [f'{i + 1}. {"yes" if i % 3 == 0 else "no"}' for i in range(n)]
            secs = self.sec_per_mark
        return {
            'text': '\n'.join(lines),
            'finish_reason': 'stop',
            'cut': False,
            'model': model,
            'seconds': secs,
            'prompt_tokens': 250,
            'completion_tokens': 40,
        }


def _write_a814_journal(path: Path, screen: dict, reader: str, model: str, *, role_offset: int = 0, shift_every: int = 0) -> None:
    lines = [json.dumps({'event': 'header', 'reader': reader, 'model': model, 'lease_id': 'test-lease'})]
    for job in screen['jobs']:
        n = job['chunk'][1] - job['chunk'][0]
        if job['task'] == 'role':
            labels = []
            for i in range(n):
                idx = (i + role_offset) % 8
                if shift_every and (i % shift_every == 0):
                    idx = (idx + 1) % 8
                labels.append(d132.NAMES[idx])
            secs = 1.5
        else:
            labels = ['yes' if i % 3 == 0 else 'no' for i in range(n)]
            secs = 0.4
        lines.append(json.dumps({
            **job,
            'event': 'job',
            'reader': reader,
            'model': model,
            'lease_id': 'test-lease',
            'status': 'ok',
            'attempts': 1,
            'labels': labels,
            'seconds': secs,
            'finish_reason': 'stop',
            'error': None,
        }))
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


class TestD204GptOssTeacherScreen(unittest.TestCase):
    def test_freeze_selects_exact_56_jobs_and_0600_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d201 = _make_synthetic_d201_dir(root)
            out = root / 'screen-out'
            res1 = d204.freeze_screen_sample(d201, out, seed=20261226)
            res2 = d204.freeze_screen_sample(d201, out, seed=20261226)

            self.assertEqual(res1['screen_sample_sha256'], res2['screen_sample_sha256'])
            self.assertEqual(res1['n_documents'], 16)
            self.assertEqual(res1['n_strata'], 8)
            self.assertEqual(res1['n_main_role_jobs'], 32)
            self.assertEqual(res1['n_repeat_role_jobs'], 8)
            self.assertEqual(res1['n_mark_jobs'], 16)
            self.assertEqual(res1['n_total_jobs'], 56)
            self.assertEqual(res1['n_unique_role_sentences'], 320)
            self.assertEqual(res1['n_repeat_role_sentences'], 80)
            self.assertEqual(res1['n_mark_sentence_decisions'], 160)
            strata_marks = {c['stratum'].split('_')[0] for c in res1['mark_probe_chunks']}
            self.assertEqual(strata_marks, {'arxiv', 'gutenberg'})

            mode = stat.S_IMODE(os.stat(out / 'screen_sample.json').st_mode)
            self.assertEqual(mode, 0o600)

    def test_refuses_private_tokens_and_bad_licenses(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d201_bad_lic = _make_synthetic_d201_dir(root / 'a', bad_license=True)
            with self.assertRaises(SystemExit) as ctx:
                d204.freeze_screen_sample(d201_bad_lic, root / 'out_a')
            self.assertIn('disallowed license', str(ctx.exception))

            d201_priv = _make_synthetic_d201_dir(root / 'b', private_doc=True)
            with self.assertRaises(SystemExit) as ctx2:
                d204.freeze_screen_sample(d201_priv, root / 'out_b')
            self.assertIn('private token', str(ctx2.exception))

            d201_ok = _make_synthetic_d201_dir(root / 'c')
            with self.assertRaises(SystemExit) as ctx3:
                d204.freeze_screen_sample(d201_ok, root / 'mv33_out')
            self.assertIn('private token', str(ctx3.exception))

    def test_read_resumable_and_score_promote_vs_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d201 = _make_synthetic_d201_dir(root)
            out = root / 'screen-out'
            screen = d204.freeze_screen_sample(d201, out, seed=20261226)

            client = _MockClient(role_offset=0, sec_per_role=4.0, sec_per_mark=1.0)
            run1 = d204.read_gpt_oss(out, model='gpt-oss-120b', client=client, lease_id='lease-123', pause=0.0)
            self.assertEqual(run1['jobs_completed'], 56)
            self.assertEqual(run1['ok'], 56)
            self.assertEqual(client.calls, 56)

            # Resuming does zero extra calls
            run2 = d204.read_gpt_oss(out, model='gpt-oss-120b', client=client, lease_id='lease-123', pause=0.0)
            self.assertEqual(run2['jobs_completed'], 56)
            self.assertEqual(client.calls, 56)

            _write_a814_journal(d201 / 'run' / 'qwen27b.jsonl', screen, 'qwen27b', 'qwen3.8-27b-hq', role_offset=0)
            _write_a814_journal(d201 / 'run' / 'gemma26b.jsonl', screen, 'gemma26b', 'gemma-26b', role_offset=0, shift_every=4)

            # 1. Fast enough & high agreement -> promote_gpt_oss_apache2
            now_early = datetime(2026, 12, 26, 12, 0, 0, tzinfo=timezone.utc)
            summary = d204.score_screen(d201, out, bootstrap_draws=100, now_utc=now_early)
            self.assertEqual(summary['recommendation']['status'], 'promote_gpt_oss_apache2')
            self.assertTrue(summary['schedule_projection']['fits_2026_12_28_with_6h_margin'])
            self.assertEqual(summary['role_pairs']['gpt-oss-120b__vs__qwen3.8-27b-hq']['role_kappa'], 1.0)
            self.assertLess(summary['role_pairs']['gemma-26b__vs__qwen3.8-27b-hq']['role_kappa'], 1.0)
            self.assertEqual(summary['mark_pairs']['gpt-oss-120b__vs__qwen3.8-27b-hq']['raw_agreement'], 1.0)

            mode = stat.S_IMODE(os.stat(out / 'summary.json').st_mode)
            self.assertEqual(mode, 0o600)
            # Zero raw prose in summary.json
            self.assertNotIn('Synthetic sentence', (out / 'summary.json').read_text(encoding='utf-8'))

            # 2. Too close to deadline -> gemma_fallback
            now_late = datetime(2026, 12, 28, 17, 55, 0, tzinfo=timezone.utc)
            summary_late = d204.score_screen(d201, out, bootstrap_draws=100, now_utc=now_late)
            self.assertEqual(summary_late['recommendation']['status'], 'gemma_fallback')
            self.assertFalse(summary_late['schedule_projection']['fits_2026_12_28_with_6h_margin'])

    def test_score_refuses_incomplete_journal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d201 = _make_synthetic_d201_dir(root)
            out = root / 'screen-out'
            screen = d204.freeze_screen_sample(d201, out, seed=20261226)
            client = _MockClient()
            d204.read_gpt_oss(out, model='gpt-oss-120b', client=client, lease_id='lease-123', pause=0.0)
            _write_a814_journal(d201 / 'run' / 'gemma26b.jsonl', screen, 'gemma26b', 'gemma-26b')
            # Write only header for qwen27b.jsonl
            (d201 / 'run' / 'qwen27b.jsonl').write_text(json.dumps({'event': 'header'}) + '\n', encoding='utf-8')
            with self.assertRaises(SystemExit) as ctx:
                d204.score_screen(d201, out, bootstrap_draws=50)
            self.assertIn('incomplete journal', str(ctx.exception))

    def test_score_records_gemma_fallback_when_gpt_oss_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d201 = _make_synthetic_d201_dir(root)
            out = root / 'screen-out'
            screen = d204.freeze_screen_sample(d201, out, seed=20261226)
            _write_a814_journal(d201 / 'run' / 'qwen27b.jsonl', screen, 'qwen27b', 'qwen3.8-27b-hq', role_offset=0)
            _write_a814_journal(d201 / 'run' / 'gemma26b.jsonl', screen, 'gemma26b', 'gemma-26b', role_offset=0, shift_every=4)
            summary = d204.score_screen(
                d201,
                out,
                bootstrap_draws=100,
                gpt_oss_unavailable_reason='timed out after 750s warmup + HTTP 500 across 4 leases',
            )
            self.assertEqual(summary['recommendation']['status'], 'gemma_fallback')
            self.assertEqual(summary['readers']['gpt-oss-120b']['status'], 'unavailable')
            self.assertEqual(summary['readers']['gpt-oss-120b']['answered'], 0)
            self.assertIsNotNone(summary['role_pairs']['gemma-26b__vs__qwen3.8-27b-hq']['role_kappa'])
            self.assertFalse(summary['schedule_projection']['fits_2026_12_28_with_6h_margin'])


if __name__ == '__main__':
    unittest.main()
