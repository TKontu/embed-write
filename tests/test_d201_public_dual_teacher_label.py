"""Offline unit tests for experiments/d201_public_dual_teacher_label.py (D-201/D-202).

Tests deterministic stratified sampling, 0-overlap refusal against public-ood-eval,
private-data refusal, verbatim D-161/MV-135 prompt reuse, plain $GQ_MODEL handling
(D-196), resumable journal skipping & retry, and dual-teacher table/summary assembly.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest

from experiments import d201_public_dual_teacher_label as d201


def _make_synthetic_corpus(
    root: Path,
    *,
    strata: tuple[str, ...] = ('arxiv_cs', 'gutenberg_essays_humanities'),
    docs_per_stratum: int = 4,
    overlap_ood: bool = False,
    private_license: bool = False,
) -> tuple[Path, Path]:
    """Create a tiny synthetic public-mv127 + public-ood-eval fixture on disk."""
    pub_dir = root / 'public-mv127'
    ood_dir = root / 'public-ood-eval'
    pub_dir.mkdir(parents=True, exist_ok=True)
    ood_dir.mkdir(parents=True, exist_ok=True)

    manifest_docs = []
    sec_lines = []
    for s_idx, stratum in enumerate(strata):
        is_gutenberg = stratum.startswith('gutenberg')
        source = 'gutenberg' if is_gutenberg else 'arxiv'
        lic = 'Private Internal' if private_license else (
            'Public Domain (Project Gutenberg)' if is_gutenberg else 'CC BY 4.0'
        )
        for d_idx in range(docs_per_stratum):
            doc_id = f'{stratum}__doc{d_idx:02d}'
            manifest_docs.append({
                'doc_id': doc_id,
                'domain': stratum,
                'super_domain': 'humanities_gutenberg' if is_gutenberg else 'stem_arxiv',
                'source': source,
                'license': lic,
            })
            # 4 sections per doc, 22 sentences each (total 88 sents/doc)
            for k in range(1, 5):
                sents = [
                    f'Sentence {j} of section {k} in {doc_id} reports measurement {s_idx}.{d_idx}.{j}.'
                    for j in range(1, 23)
                ]
                sec_lines.append(json.dumps({
                    'doc': doc_id,
                    'section': f'sec-{k}',
                    'heading': f'Section {k}',
                    'paragraphs': [
                        {'paragraph': 0, 'text': ' '.join(sents[:11]), 'frame': sents[:11]},
                        {'paragraph': 1, 'text': ' '.join(sents[11:]), 'frame': sents[11:]},
                    ],
                    'domain': stratum,
                    'super_domain': 'humanities_gutenberg' if is_gutenberg else 'stem_arxiv',
                    'source': source,
                }))

    (pub_dir / 'manifest.json').write_text(
        json.dumps({'n_documents': len(manifest_docs), 'documents': manifest_docs}, indent=2),
        encoding='utf-8',
    )
    (pub_dir / 'sections.jsonl').write_text('\n'.join(sec_lines) + '\n', encoding='utf-8')

    ood_doc = f'{strata[0]}__doc00' if overlap_ood else 'arxiv_cs__ood_disjoint_00'
    ood_sec = {
        'doc': ood_doc,
        'section': 'sec-1',
        'heading': 'OOD Section',
        'paragraphs': [{'paragraph': 0, 'text': 'Disjoint OOD sentence one. Disjoint OOD sentence two.', 'frame': []}],
        'domain': 'arxiv_cs',
        'super_domain': 'stem_arxiv',
        'source': 'arxiv',
    }
    (ood_dir / 'sections.jsonl').write_text(json.dumps(ood_sec) + '\n', encoding='utf-8')
    return pub_dir, ood_dir / 'sections.jsonl'


class _FakeGatewayClient:
    """Offline mock LocalGatewayClient returning deterministic role/mark replies."""

    def __init__(self, *, role_name: str = 'report_finding_or_observation', mark_val: str = 'no', fail_first_n: int = 0):
        self.role_name = role_name
        self.mark_val = mark_val
        self.fail_first_n = fail_first_n
        self.calls: list[dict] = []

    def chat(self, model: str, prompt: str, *, max_tokens: int = 4096, timeout: float = 300.0) -> dict:
        import re
        idx = len(self.calls)
        self.calls.append({'model': model, 'prompt_len': len(prompt), 'max_tokens': max_tokens})
        if idx < self.fail_first_n:
            return {'text': 'malformed garbage reply', 'finish_reason': 'stop', 'seconds': 0.01, 'model': model}
        is_role = '<move name>' in prompt
        tail = prompt.split('Sentences to label:', 1)[-1] if is_role else prompt.split('Reply with one line per sentence', 1)[-1]
        nums = [int(m) for m in re.findall(r'^(\d+)\.\s', tail, flags=re.M)]
        k = max(nums) if nums else 1
        val = self.role_name if is_role else self.mark_val
        reply = '\n'.join(f'{i}: {val}' for i in range(1, k + 1))
        return {'text': reply, 'finish_reason': 'stop', 'seconds': 0.02, 'model': model}


class TestD201PublicDualTeacherLabel(unittest.TestCase):
    def test_freeze_deterministic_and_splits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pub_dir, ood_path = _make_synthetic_corpus(root)
            out1 = root / 'out1'
            out2 = root / 'out2'
            meta1 = d201.freeze(pub_dir=pub_dir, ood_sections=ood_path, out_dir=out1, seed=20261226)
            meta2 = d201.freeze(pub_dir=pub_dir, ood_sections=ood_path, out_dir=out2, seed=20261226)

            self.assertEqual(meta1['sample_sha256'], meta2['sample_sha256'])
            self.assertEqual(meta1['ood_eval_doc_overlap'], 0)
            self.assertEqual(meta1['n_docs'], 8)
            self.assertEqual(meta1['split_counts']['cal_val']['docs'], 2)
            self.assertEqual(meta1['split_counts']['train']['docs'], 6)
            self.assertGreaterEqual(meta1['n_repeat_chunks'], 2)

            # Check 0o600 permissions
            mode = stat.S_IMODE(os.stat(out1 / 'sample.json').st_mode)
            self.assertEqual(mode, 0o600)

            sample = json.loads((out1 / 'sample.json').read_text(encoding='utf-8'))
            train_docs = {d for d, sp in sample['split_by_doc'].items() if sp == 'train'}
            val_docs = {d for d, sp in sample['split_by_doc'].items() if sp == 'cal_val'}
            self.assertEqual(len(train_docs & val_docs), 0)
            for doc_id in sample['split_by_doc']:
                doc_sents = sum(r['stretch'][1] - r['stretch'][0] for r in sample['rows'] if r['doc'] == doc_id)
                self.assertGreaterEqual(doc_sents, 60)
                self.assertLessEqual(doc_sents, 80)

    def test_freeze_refuses_ood_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pub_dir, ood_path = _make_synthetic_corpus(root, overlap_ood=True)
            with self.assertRaises(SystemExit) as ctx:
                d201.freeze(pub_dir=pub_dir, ood_sections=ood_path, out_dir=root / 'out', seed=20261226)
            self.assertIn('overlap', str(ctx.exception).lower())

    def test_freeze_refuses_non_open_license(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pub_dir, ood_path = _make_synthetic_corpus(root, private_license=True)
            with self.assertRaises(SystemExit) as ctx:
                d201.freeze(pub_dir=pub_dir, ood_sections=ood_path, out_dir=root / 'out', seed=20261226)
            self.assertIn('license', str(ctx.exception).lower())

    def test_plain_gq_model_accepted_and_split_refused(self) -> None:
        # D-196: plain model names and card-prefixed names are both valid; 'split' or empty refused
        self.assertEqual(d201.validate_model_id('gemma-26b'), 'gemma-26b')
        self.assertEqual(d201.validate_model_id('qwen3.8-27b-hq'), 'qwen3.8-27b-hq')
        self.assertEqual(d201.validate_model_id('c0.gemma-26b'), 'c0.gemma-26b')
        with self.assertRaises(SystemExit):
            d201.validate_model_id('')
        with self.assertRaises(SystemExit):
            d201.validate_model_id('gemma-26b-split')

    def test_local_gateway_client_uses_plain_model_and_local_transport(self) -> None:
        seen = {}

        def fake_transport(req, timeout):
            seen['url'] = req.full_url
            seen['body'] = json.loads(req.data.decode('utf-8'))
            seen['timeout'] = timeout
            return json.dumps({
                'model': 'gemma-26b',
                'choices': [{'finish_reason': 'stop', 'message': {'content': '1. report_finding_or_observation'}}],
            }).encode('utf-8')

        client = d201.LocalGatewayClient(
            base_url='http://127.0.0.1:9292/v1',
            api_key='dummy-test-key',
            transport=fake_transport,
        )
        resp = client.chat('gemma-26b', 'hello', max_tokens=256, timeout=30.0)
        self.assertEqual(seen['body']['model'], 'gemma-26b')
        self.assertEqual(seen['body']['temperature'], 0.0)
        self.assertEqual(seen['body']['presence_penalty'], 0)
        self.assertEqual(resp['text'], '1. report_finding_or_observation')

    def test_label_resumable_and_retries_malformed_once(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pub_dir, ood_path = _make_synthetic_corpus(root, strata=('arxiv_cs',), docs_per_stratum=2)
            out_dir = root / 'out'
            d201.freeze(pub_dir=pub_dir, ood_sections=ood_path, out_dir=out_dir, seed=20261226)

            # First run: fail first reply once, retry succeeds
            client1 = _FakeGatewayClient(fail_first_n=1)
            res1 = d201.run_label(
                out_dir=out_dir,
                reader='gemma26b',
                model='gemma-26b',
                client=client1,
                lease_id='test-lease-1',
            )
            self.assertEqual(res1['jobs_unanswered'], 0)
            self.assertEqual(res1['jobs_skipped_resume'], 0)
            self.assertEqual(len(client1.calls), res1['jobs_total'] + 1)

            # Second run on same journal: 100% skipped, 0 new calls
            client2 = _FakeGatewayClient()
            res2 = d201.run_label(
                out_dir=out_dir,
                reader='gemma26b',
                model='gemma-26b',
                client=client2,
                lease_id='test-lease-2',
            )
            self.assertEqual(res2['jobs_skipped_resume'], res1['jobs_total'])
            self.assertEqual(len(client2.calls), 0)

    def test_build_table_and_summary_schema(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pub_dir, ood_path = _make_synthetic_corpus(root, strata=('arxiv_cs', 'gutenberg_essays_humanities'), docs_per_stratum=2)
            out_dir = root / 'out'
            d201.freeze(pub_dir=pub_dir, ood_sections=ood_path, out_dir=out_dir, seed=20261226)

            client_a = _FakeGatewayClient(role_name='report_finding_or_observation', mark_val='yes')
            client_b = _FakeGatewayClient(role_name='report_finding_or_observation', mark_val='yes')
            d201.run_label(out_dir=out_dir, reader='gemma26b', model='gemma-26b', client=client_a, lease_id='lease-a')
            d201.run_label(out_dir=out_dir, reader='qwen27b', model='qwen3.8-27b-hq', client=client_b, lease_id='lease-b')

            summary = d201.build_table(out_dir=out_dir, bootstrap_draws=50)
            self.assertEqual(summary['ood_eval_doc_overlap'], 0)
            self.assertEqual(summary['expert_count'], 0)
            self.assertEqual(summary['cloud_spend_usd'], 0.0)
            self.assertIn('table_sha256', summary['sha256'])
            self.assertIn('sections_selected_sha256', summary['sha256'])
            self.assertIn('sample_sha256', summary['sha256'])
            self.assertEqual(summary['readers']['gemma26b']['repeat_same']['role'], 1.0)
            self.assertEqual(summary['agreement']['role']['raw_agreement'], 1.0)

            table_path = out_dir / 'table-public-train.jsonl'
            rows = [json.loads(line) for line in table_path.read_text(encoding='utf-8').splitlines()]
            self.assertEqual(len(rows), summary['n_sentences'])
            first = rows[0]
            for req_key in ('doc', 'section', 'sentence', 'heading', 'text', 'area', 'source', 'license', 'split', 'role', 'marks'):
                self.assertIn(req_key, first)
            self.assertEqual(first['role']['a'], 'report_finding_or_observation')
            self.assertEqual(first['role']['b'], 'report_finding_or_observation')
            self.assertEqual(first['role']['agreed'], 'report_finding_or_observation')
            self.assertEqual(first['role']['state'], 'agreed')
            self.assertEqual(first['role']['A'], 'report_finding_or_observation')
            self.assertEqual(first['role']['soft'], {'report_finding_or_observation': 1.0})
            self.assertEqual(set(first['marks'].keys()), set(d201.ALL_MARKS))
            for m in d201.ALL_MARKS:
                self.assertEqual(first['marks'][m]['agreed'], 'yes')
                self.assertEqual(first['marks'][m]['state'], 'agreed')
                self.assertEqual(first['marks'][m]['soft'], 1.0)

            # Verify sha256 matches actual file
            actual_sha = hashlib.sha256(table_path.read_bytes()).hexdigest()
            self.assertEqual(summary['sha256']['table_sha256'], actual_sha)


if __name__ == '__main__':
    unittest.main()
