"""Offline TDD unit tests for experiments/d202_apache2_teacher_screen.py (D-202, R313/A813)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import tempfile
import unittest

from experiments import d132_definition_round as d132
from experiments import d202_apache2_teacher_screen as d202


def _make_fake_public_corpus(root: Path, *, bad_license: str | None = None, bad_doc_id: str | None = None) -> Path:
    """Create a minimal synthetic 8-stratum public corpus with 2 docs per stratum."""
    root.mkdir(parents=True, exist_ok=True)
    strata = [
        'arxiv_cs', 'arxiv_physics', 'arxiv_eess', 'arxiv_qbio',
        'arxiv_stat', 'arxiv_econ_soc', 'gutenberg_essays_humanities', 'gutenberg_social_treatises',
    ]
    documents = []
    sections = []
    for s_idx, domain in enumerate(strata):
        is_guten = domain.startswith('gutenberg_')
        source = 'gutenberg' if is_guten else 'arxiv'
        lic = 'Public Domain (Project Gutenberg)' if is_guten else ('CC BY-SA 4.0' if s_idx == 1 else 'CC BY 4.0')
        for d_idx in range(2):
            doc_id = f'{domain}__doc_{d_idx:02d}'
            doc_lic = lic
            if s_idx == 0 and d_idx == 0 and bad_license is not None:
                doc_lic = bad_license
            if s_idx == 0 and d_idx == 0 and bad_doc_id is not None:
                doc_id = bad_doc_id
            documents.append({
                'doc_id': doc_id,
                'domain': domain,
                'super_domain': 'humanities_gutenberg' if is_guten else 'stem_arxiv',
                'source': source,
                'license': doc_lic,
                'raw_path': f'raw/{doc_id}.html',
                'n_sections': 1,
                'n_sentences': 15,
            })
            sents = [f'Synthetic sentence {k} of {doc_id} for testing.' for k in range(15)]
            sections.append({
                'doc': doc_id,
                'section': 'sec-1',
                'heading': f'Section {s_idx}-{d_idx}',
                'paragraphs': [
                    {'paragraph': 0, 'text': ' '.join(sents[:8]), 'frame': sents[:8]},
                    {'paragraph': 1, 'text': ' '.join(sents[8:]), 'frame': sents[8:]},
                ],
                'domain': domain,
                'super_domain': 'humanities_gutenberg' if is_guten else 'stem_arxiv',
                'source': source,
            })
    manifest = {
        'row': 'D-202-test',
        'n_documents': len(documents),
        'documents': documents,
    }
    (root / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    (root / 'sections.jsonl').write_text(
        '\n'.join(json.dumps(sec) for sec in sections) + '\n',
        encoding='utf-8',
    )
    return root


class _StubClient:
    """Offline stub transport returning deterministic valid numbered role labels."""

    def __init__(self, label_fn):
        self.label_fn = label_fn
        self.calls: list[dict] = []

    def chat(self, alias: str, prompt: str, *, max_tokens: int, timeout: float) -> dict:
        self.calls.append({'alias': alias, 'prompt': prompt, 'max_tokens': max_tokens, 'timeout': timeout})
        targets: list[str] = []
        in_targets = False
        for line in prompt.splitlines():
            if line.startswith('Sentences to label'):
                in_targets = True
                continue
            if in_targets and line.strip() and line.lstrip()[0].isdigit() and '.' in line.split()[0]:
                # Strip the leading "1. " so repeats of the same sentence get the same key
                targets.append(line.split('.', 1)[1].strip())
        if not targets:
            targets = ['fallback']
        labels = self.label_fn(alias, targets)
        reply = '\n'.join(f'{i + 1}. {lbl}' for i, lbl in enumerate(labels))
        return {
            'text': reply,
            'finish_reason': 'stop',
            'cut': False,
            'model': alias,
            'seconds': 0.05,
            'prompt_tokens': 100,
            'completion_tokens': 20,
        }


class TestD202Apache2TeacherScreen(unittest.TestCase):
    def test_refuses_non_open_license_and_private_identifiers(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_lic_dir = _make_fake_public_corpus(Path(tmp) / 'bad_lic', bad_license='All Rights Reserved')
            with self.assertRaises(SystemExit) as ctx:
                d202.load_public_corpus(bad_lic_dir)
            self.assertIn('license', str(ctx.exception).lower())

            bad_id_dir = _make_fake_public_corpus(Path(tmp) / 'bad_id', bad_doc_id='private_test_half_01')
            with self.assertRaises(SystemExit) as ctx2:
                d202.load_public_corpus(bad_id_dir)
            self.assertIn('private', str(ctx2.exception).lower())

    def test_deterministic_stratified_sample_and_repeat_slice(self):
        with tempfile.TemporaryDirectory() as tmp:
            pub = _make_fake_public_corpus(Path(tmp) / 'pub')
            out1 = Path(tmp) / 'out1'
            out2 = Path(tmp) / 'out2'
            s1 = d202.freeze_sample(pub, out1)
            s2 = d202.freeze_sample(pub, out2)

            self.assertEqual(s1['sample_sha256'], s2['sample_sha256'])
            self.assertEqual(s1['n_sections'], 16)
            self.assertEqual(s1['n_strata'], 8)
            self.assertEqual(s1['n_unique_sentences'], 240)
            self.assertEqual(s1['n_repeat_sentences'], 48)
            self.assertEqual(len(s1['main_jobs']), 32)
            self.assertEqual(len(s1['repeat_jobs']), 16)
            # Every stratum has exactly 2 sections
            self.assertTrue(all(v == 2 for v in s1['sections_per_stratum'].values()))
            # Check 0o600 permissions on frozen sample file
            mode = stat.S_IMODE(os.stat(out1 / 'sample.json').st_mode)
            self.assertEqual(mode, 0o600)

    def test_exact_d132_wording_m_prompt_and_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            pub = _make_fake_public_corpus(Path(tmp) / 'pub')
            out = Path(tmp) / 'out'
            sample = d202.freeze_sample(pub, out)
            row = sample['rows'][0]
            chunk = tuple(sample['main_jobs'][0]['chunk'])
            expected = d132.role_prompt('M', row, chunk, d132.build_arms())
            got = d202.build_wording_m_prompt(row, chunk)
            self.assertEqual(got, expected)

            # Parse valid numbered response using d132 / v3 parser
            reply = '\n'.join([
                '1. provide_background_or_context',
                '2. describe_method_or_procedure',
                '3. report_finding_or_observation',
                '4. state_limitation_or_caveat',
                '5. other',
            ])
            parsed = d202.parse_role_reply(reply, 5)
            self.assertEqual(parsed, [
                'provide_background_or_context',
                'describe_method_or_procedure',
                'report_finding_or_observation',
                'state_limitation_or_caveat',
                'other',
            ])

    def test_read_and_score_apache2_pass_and_counts_only_summary(self):
        roles = list(d132.ROLES)

        def label_fn(alias: str, targets: list[str]) -> list[str]:
            # Deterministic varied labels keyed by sentence text so repeats agree 100%,
            # ministral matches qwen closely (kappa > 0.80), granite disagrees more.
            out = []
            for text in targets:
                h = sum(ord(ch) * (i + 1) for i, ch in enumerate(text))
                base_idx = h % len(roles)
                if 'granite' in alias and (h % 3 == 0):
                    base_idx = (base_idx + 1) % len(roles)
                out.append(roles[base_idx])
            return out

        with tempfile.TemporaryDirectory() as tmp:
            pub = _make_fake_public_corpus(Path(tmp) / 'pub')
            out = Path(tmp) / 'out'
            d202.freeze_sample(pub, out)

            for reader, alias in (
                ('qwen3.8-27b-hq', 'c0.qwen3.8-27b-hq'),
                ('ministral-3-14b', 'c2.ministral-3-14b'),
                ('granite-4.1-30b', 'c0.granite-4.1-30b'),
            ):
                client = _StubClient(label_fn)
                res = d202.read_reader(
                    out,
                    reader=reader,
                    model=alias,
                    client=client,
                    lease_id='test-lease-01',
                    pause=0.0,
                )
                self.assertEqual(res['jobs_completed'], 48)

            summary = d202.score_screen(out, bootstrap_draws=200)
            self.assertEqual(summary['recommendation']['status'], 'apache2_pass')
            self.assertEqual(summary['recommendation']['license'], 'apache-2.0')
            self.assertEqual(
                summary['recommendation']['pair'],
                ['qwen3.8-27b-hq', 'ministral-3-14b'],
            )
            pair_min = summary['pairs']['qwen3.8-27b-hq__vs__ministral-3-14b']
            self.assertTrue(pair_min['clears_d202_bar'])
            self.assertGreaterEqual(pair_min['role_kappa'], 0.55)
            self.assertEqual(len(pair_min['ci95']), 2)

            summary_path = out / 'summary.json'
            self.assertTrue(summary_path.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(summary_path).st_mode), 0o600)
            raw_summary = summary_path.read_text(encoding='utf-8')
            # Zero raw sentence text in summary.json
            self.assertNotIn('Synthetic sentence', raw_summary)

    def test_score_gemma_fallback_when_neither_apache2_pair_clears(self):
        roles = list(d132.ROLES)

        def disagree_fn(alias: str, targets: list[str]) -> list[str]:
            # qwen uses base_idx; both partners shift by +1/+2 so pairwise kappa is negative/low
            shift = 0 if 'qwen' in alias else (1 if 'ministral' in alias else 2)
            out = []
            for text in targets:
                h = sum(ord(ch) * (i + 1) for i, ch in enumerate(text))
                out.append(roles[(h + shift) % len(roles)])
            return out

        with tempfile.TemporaryDirectory() as tmp:
            pub = _make_fake_public_corpus(Path(tmp) / 'pub')
            out = Path(tmp) / 'out'
            d202.freeze_sample(pub, out)
            for reader, alias in (
                ('qwen3.8-27b-hq', 'c0.qwen3.8-27b-hq'),
                ('ministral-3-14b', 'c2.ministral-3-14b'),
                ('granite-4.1-30b', 'c0.granite-4.1-30b'),
            ):
                d202.read_reader(
                    out,
                    reader=reader,
                    model=alias,
                    client=_StubClient(disagree_fn),
                    lease_id='test-lease-02',
                    pause=0.0,
                )
            summary = d202.score_screen(out, bootstrap_draws=200)
            self.assertEqual(summary['recommendation']['status'], 'gemma_fallback')
            self.assertEqual(summary['recommendation']['license'], 'other / gemma')
            self.assertEqual(
                summary['recommendation']['pair'],
                ['gemma-26b', 'qwen3.8-27b-hq'],
            )
            for pair in summary['pairs'].values():
                self.assertFalse(pair['clears_d202_bar'])

    def test_local_model_regex_accepts_plain_d196_names_and_rejects_invalid(self):
        for valid in ('qwen3.8-27b-hq', 'ministral-3-14b', 'granite-4.1-30b', 'c0.qwen3.8-27b-hq', 'c2.granite-4.1-30b'):
            self.assertIsNotNone(d202.LOCAL_MODEL_RE.match(valid))
        for invalid in ('', '../evil', 'model with spaces', 'http://cloud.example/v1'):
            self.assertIsNone(d202.LOCAL_MODEL_RE.match(invalid))


if __name__ == '__main__':
    unittest.main()
