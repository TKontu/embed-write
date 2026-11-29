"""CO-15: genre candidates by structure. LLM-built synthetic fixtures; offline, no corpus text.

Sentinel strings stand in for document ids, headings, candidate labels and group names so the
text-free summary can be checked for leaks.
"""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from experiments import genre_candidates as gc

SENT = ' '.join(f'Sentence number {i} says a plain thing.' for i in range(6))


def section_types():
    return {'section_types': [
        {'id': 'TODO-section-1', 'name': 'SENTINELLABEL-1', 'headings': ['sentinelhead method'],
         '_evidence': {'documents': 8}, '_variants': [
             {'heading': 'sentinelhead method and scope', 'documents': 1}]},
        {'id': 'TODO-section-2', 'name': 'SENTINELLABEL-2', 'headings': ['sentinelhead results'],
         '_evidence': {'documents': 8}, '_variants': []},
        {'id': 'TODO-section-3', 'name': 'SENTINELLABEL-3', 'headings': ['sentinelhead background'],
         '_evidence': {'documents': 8}, '_variants': []},
        {'id': 'TODO-section-4', 'name': 'SENTINELLABEL-4',
         'headings': ['sentinelhead recommendation'], '_evidence': {'documents': 8},
         '_variants': []},
    ]}


def doc_text(kind, n_sent=1):
    heads = (['Sentinelhead Method', 'Sentinelhead Results'] if kind == 'A'
             else ['Sentinelhead Background', 'Sentinelhead Recommendation'])
    return '\n\n'.join(f'## {h}\n\n{SENT * n_sent}' for h in heads) + '\n'


def discovery(by_cluster):
    """Schema-4 report shape: clusters[type][i]['by_document'] = {doc_id: n}."""
    clusters = []
    for cid, by_doc in enumerate(by_cluster):
        clusters.append({'cluster_id': cid, 'size': sum(by_doc.values()),
                         'documents': len(by_doc), 'groups': {}, 'by_document': by_doc,
                         'positions': [0] * 10, 'positions_by_group': {}, 'examples': [],
                         'name': None, 'definition': None, 'proposed_by': None, 'error': None})
    return {'schema_version': 4, 'k': len(by_cluster), 'seed': 0,
            'embedder': {'model_id': 'fake', 'development_only': True},
            'sections': {'unknown': {}}, 'clusters': {'unknown': clusters}}


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.conv = self.root / 'conv'

    def corpus(self, structure, disco, thin=()):
        """structure/disco: {doc_id: 'A'|'B'} / {doc_id: 0|1}; thin docs get 5 sentences."""
        for doc_id, kind in structure.items():
            p = self.conv / doc_id
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(doc_text(kind, 1 + (kind == 'B')), encoding='utf-8')
        by_cluster = [{}, {}]
        for doc_id, c in sorted(disco.items()):
            n = 5 if doc_id in thin else 30
            by_cluster[c][doc_id] = n
            by_cluster[1 - c][doc_id] = 2
        st = self.root / 'st.json'
        st.write_text(json.dumps(section_types()))
        dr = self.root / 'disc.json'
        dr.write_text(json.dumps(discovery(by_cluster)))
        return st, dr

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = gc.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def report(self, st, dr, out='out', *extra):
        return self.run_cli('report', str(self.conv), '--section-types', str(st),
                            '--discovery', str(dr), str(self.root / out), *extra)


def two_kinds(n=8):
    structure, disco = {}, {}
    for i in range(2 * n):
        kind = 'A' if i < n else 'B'
        doc_id = f'SENTINELAREA{i % 2}/SENTINELDOC{i:02d}.md'
        structure[doc_id] = kind
        disco[doc_id] = 0 if kind == 'A' else 1
    return structure, disco


class AliasTests(unittest.TestCase):
    def test_variant_counts_for_its_candidate(self):
        index = gc._alias_index(section_types()['section_types'])
        self.assertEqual(index['sentinelhead method and scope'], 0)
        self.assertEqual(index['sentinelhead method'], 0)
        feats = gc._structure_row({'sentinelhead method and scope', 'other'}, index, 4)
        self.assertEqual(feats, [1.0, 0.0, 0.0, 0.0])


class SeparationTests(Base):
    def test_two_kinds_separated_and_agreement_exceeds_p95(self):
        st, dr = self.corpus(*two_kinds())
        code, _, err = self.report(st, dr, 'out', '--k-max', '3')
        self.assertEqual(code, 0, err)
        summary = json.loads((self.root / 'out' / 'summary.json').read_text())
        k2 = summary['per_k']['2']
        for g in ('structure', 'discovery', 'combined'):
            self.assertEqual(k2['groupings'][g]['sizes'], [8, 8], g)
        agree = k2['agreement_structure_discovery']
        self.assertAlmostEqual(agree['nmi'], 1.0)
        self.assertTrue(agree['exceeds_p95'])
        self.assertEqual(agree['permutation']['n'], 200)
        self.assertEqual(summary['groups'], 2)
        self.assertEqual(k2['stability_combined']['seeds'], 20)
        cands = json.loads((self.root / 'out' / 'candidates.json').read_text())
        self.assertIn('not genres', cands['note'])
        members = [sorted(c['documents']) for c in cands['per_k']['2']['candidates']]
        a_docs = sorted(d for d, k in two_kinds()[0].items() if k == 'A')
        self.assertIn(a_docs, members)

    def test_crossed_features_do_not_exceed(self):
        structure, disco = {}, {}
        for i in range(16):
            doc_id = f'g{i % 2}/d{i:02d}.md'
            structure[doc_id] = 'A' if i % 4 < 2 else 'B'
            disco[doc_id] = i % 2
        st, dr = self.corpus(structure, disco)
        code, _, err = self.report(st, dr, 'out', '--k-max', '2')
        self.assertEqual(code, 0, err)
        agree = json.loads((self.root / 'out' / 'summary.json').read_text())[
            'per_k']['2']['agreement_structure_discovery']
        self.assertFalse(agree['exceeds_p95'])

    def test_thin_documents_flagged_and_excluded(self):
        structure, disco = two_kinds()
        thin = {'SENTINELAREA0/SENTINELDOC00.md', 'SENTINELAREA1/SENTINELDOC09.md'}
        st, dr = self.corpus(structure, disco, thin=thin)
        code, _, err = self.report(st, dr, 'out', '--k-max', '2')
        self.assertEqual(code, 0, err)
        summary = json.loads((self.root / 'out' / 'summary.json').read_text())
        self.assertEqual(summary['thin_documents'], 2)
        self.assertEqual(sum(summary['per_k']['2']['groupings']['discovery']['sizes']), 14)
        self.assertEqual(sum(summary['per_k']['2']['groupings']['combined']['sizes']), 16)
        cands = json.loads((self.root / 'out' / 'candidates.json').read_text())
        self.assertEqual(sorted(cands['thin']), sorted(thin))


class OutputTests(Base):
    def test_rerun_byte_identical_and_summary_text_free(self):
        st, dr = self.corpus(*two_kinds())
        self.assertEqual(self.report(st, dr, 'a')[0], 0)
        self.assertEqual(self.report(st, dr, 'b')[0], 0)
        for name in ('summary.json', 'candidates.json'):
            self.assertEqual((self.root / 'a' / name).read_bytes(),
                             (self.root / 'b' / name).read_bytes(), name)
        text = (self.root / 'a' / 'summary.json').read_text().lower()
        for sentinel in ('sentineldoc', 'sentinelhead', 'sentinellabel', 'sentinelarea',
                         'todo-section'):
            self.assertNotIn(sentinel, text)

    def test_existing_out_without_force_exits_2(self):
        st, dr = self.corpus(*two_kinds())
        (self.root / 'out').mkdir()
        code, _, err = self.report(st, dr)
        self.assertEqual(code, 2)
        self.assertEqual(len(err.strip().splitlines()), 1)
        self.assertEqual(self.report(st, dr, 'out', '--force')[0], 0)

    def test_fewer_documents_than_k_exits_2(self):
        st, dr = self.corpus(*two_kinds(n=2))
        code, _, err = self.report(st, dr, 'out', '--k-max', '6')
        self.assertEqual(code, 2)
        self.assertEqual(len(err.strip().splitlines()), 1)
        self.assertFalse((self.root / 'out').exists())

    def test_old_discovery_schema_exits_2(self):
        st, dr = self.corpus(*two_kinds())
        d = json.loads(dr.read_text())
        d['schema_version'] = 3
        dr.write_text(json.dumps(d))
        code, _, err = self.report(st, dr)
        self.assertEqual(code, 2)
        self.assertIn('rerun', err)


if __name__ == '__main__':
    unittest.main()
