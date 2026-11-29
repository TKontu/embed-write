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


BASE_HASHES = {  # report outputs at base 9b97d4c on two_kinds(), --k-max 3, inputs_sha256 dropped
    'summary.json': 'a5ee5ec945a7b6b97646d09c2404bcb3d81217ac467378011e0dad3dc447682b',
    'candidates.json': '19f12b74bb64ce04ad90b89e22ddbd41778a0f1b8ffc9f8e03049f53f34fa7eb'}
GENRES = ('SENTINELGENRE-alpha', 'SENTINELGENRE-beta')


class SheetBase(Base):
    def make(self):
        st, dr = self.corpus(*two_kinds())
        self.assertEqual(self.report(st, dr, 'rep', '--k-max', '3')[0], 0)
        self.cands = self.root / 'rep' / 'candidates.json'
        self.ids = sorted(two_kinds()[0])
        return self.cands

    def sheet(self, out='sheet', *extra):
        return self.run_cli('sheet', str(self.cands), str(self.conv), str(self.root / out), *extra)

    def split(self, out='sheet'):
        return json.loads((self.root / out / 'genre-split.json').read_text())

    def complete(self):
        """Synthetic expert decision: first two docs left out, others by kind."""
        kinds = two_kinds()[0]
        docs = {d: (None if i < 2 else GENRES[kinds[d] == 'B']) for i, d in enumerate(self.ids)}
        return {'schema_version': 1, 'kind': 'genre-split', 'confirmed_by': 'SENTINELEXPERT',
                'source': {'candidates_sha256': None, 'prefill_k': None}, 'documents': docs}

    def check(self, split, *extra):
        path = self.root / 'split.json'
        path.write_text(json.dumps(split))
        return self.run_cli('check-split', str(path), str(self.conv), *extra)


class ReportUnchangedTests(SheetBase):
    def test_report_outputs_match_base(self):
        import hashlib
        self.make()
        for name, want in BASE_HASHES.items():
            d = json.loads((self.root / 'rep' / name).read_text())
            d.pop('inputs_sha256', None)
            got = hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()
            self.assertEqual(got, want, name)


class SheetTests(SheetBase):
    def test_every_document_once_per_k_with_first_heading_no_name(self):
        self.make()
        code, out, err = self.sheet()
        self.assertEqual(code, 0, err)
        md = (self.root / 'sheet' / 'candidates.md').read_text()
        self.assertIn('not genres', md)
        self.assertIn('genre-split.json', md)
        self.assertIn('check-split', md)
        for k in ('2', '3'):
            part = md.split(f'## k={k}\n', 1)[1].split('\n## k=', 1)[0]
            for d in self.ids:
                self.assertEqual(part.count(f'`{d}`'), 1, (k, d))
                kind = two_kinds()[0][d]
                head = 'Sentinelhead Method' if kind == 'A' else 'Sentinelhead Background'
                self.assertIn(f'`{d}`: {head}', part)
            n = len(json.loads(self.cands.read_text())['per_k'][k]['candidates'])
            self.assertIn(f'k={k}, candidate {n} of {n}', part)
        self.assertNotIn('SENTINELGENRE', md)
        split = self.split()
        self.assertEqual(list(split['documents']), self.ids)
        self.assertEqual(set(split['documents'].values()), {''})
        self.assertEqual(split['confirmed_by'], '')
        self.assertIsNone(split['source']['prefill_k'])
        self.assertEqual(len(split['source']['candidates_sha256']), 64)

    def test_k_limits_sheet_and_one_k_prefills_combined_grouping(self):
        self.make()
        self.assertEqual(self.sheet('s', '--k', '2')[0], 0)
        md = (self.root / 's' / 'candidates.md').read_text()
        self.assertIn('## k=2', md)
        self.assertNotIn('## k=3', md)
        split = self.split('s')
        self.assertEqual(split['source']['prefill_k'], 2)
        cands = json.loads(self.cands.read_text())['per_k']['2']['candidates']
        for i, c in enumerate(cands, 1):
            for d in c['documents']:
                self.assertEqual(split['documents'][d], f'candidate-{i}')
        self.assertEqual(self.sheet('s2', '--k', '2', '--k', '3')[0], 0)
        self.assertEqual(set(self.split('s2')['documents'].values()), {''})
        self.assertIsNone(self.split('s2')['source']['prefill_k'])

    def test_unknown_k_exits_2(self):
        self.make()
        code, _, err = self.sheet('s', '--k', '9')
        self.assertEqual(code, 2)
        self.assertEqual(len(err.strip().splitlines()), 1)

    def test_rerun_byte_identical(self):
        self.make()
        self.assertEqual(self.sheet('a', '--k', '3')[0], 0)
        self.assertEqual(self.sheet('b', '--k', '3')[0], 0)
        for name in ('candidates.md', 'genre-split.json'):
            self.assertEqual((self.root / 'a' / name).read_bytes(),
                             (self.root / 'b' / name).read_bytes(), name)

    def test_existing_out_without_force_exits_2(self):
        self.make()
        (self.root / 'sheet').mkdir()
        code, _, err = self.sheet()
        self.assertEqual(code, 2)
        self.assertEqual(len(err.strip().splitlines()), 1)
        self.assertEqual(self.sheet('sheet', '--force')[0], 0)

    def test_wrong_kind_or_schema_exits_2(self):
        self.make()
        good = json.loads(self.cands.read_text())
        for key, val in (('kind', 'genre_candidates_summary'), ('schema_version', 2)):
            with self.subTest(key=key):
                bad = dict(good, **{key: val})
                self.cands.write_text(json.dumps(bad))
                code, _, err = self.sheet(f'o-{key}')
                self.assertEqual(code, 2)
                self.assertEqual(len(err.strip().splitlines()), 1)
                self.assertFalse((self.root / f'o-{key}').exists())


class CheckSplitTests(SheetBase):
    def assert_fails(self, split, want):
        code, out, err = self.check(split)
        self.assertEqual(code, 2)
        self.assertEqual(out, '')
        self.assertIn(want, err)
        for s in ('SENTINELDOC', 'SENTINELGENRE', 'SENTINELAREA', 'Sentinelhead'):
            self.assertNotIn(s, err)
        return err

    def test_untouched_prefilled_split_fails(self):
        self.make()
        self.sheet('s', '--k', '2')
        err = self.assert_fails(self.split('s'), 'confirmed_by is empty')
        self.assertIn('16 documents still on a placeholder', err)

    def test_each_problem_on_its_own(self):
        self.make()
        ok = self.complete()
        cases = []
        s = self.complete(); s['confirmed_by'] = '  '
        cases.append((s, 'confirmed_by is empty'))
        s = self.complete(); s['documents'][self.ids[3]] = ' '; s['documents'][self.ids[4]] = ''
        cases.append((s, '2 documents undecided'))
        s = self.complete(); s['documents'][self.ids[3]] = 'Candidate-2 '
        cases.append((s, '1 documents still on a placeholder'))
        s = self.complete(); del s['documents'][self.ids[5]]
        cases.append((s, '1 documents missing'))
        s = self.complete(); s['documents']['SENTINELDOCX.md'] = GENRES[0]
        cases.append((s, '1 unknown doc_ids'))
        s = self.complete(); s['documents'][self.ids[3]] = ' sentinelgenre-ALPHA'
        cases.append((s, '1 genre names spelled more than one way'))
        s = self.complete(); s['kind'] = 'other'
        cases.append((s, 'not a genre-split file'))
        for split, want in cases:
            with self.subTest(want=want):
                err = self.assert_fails(split, want)
                self.assertEqual(len(err.strip().splitlines()), 1, err)
        self.assertEqual(self.check(ok)[0], 0)

    def test_show_ids_lists_ids_on_stderr_only(self):
        self.make()
        s = self.complete(); s['documents'][self.ids[3]] = ''
        code, out, err = self.check(s, '--show-ids')
        self.assertEqual(code, 2)
        self.assertEqual(out, '')
        self.assertIn(self.ids[3], err)

    def test_complete_split_prints_counts_only(self):
        self.make()
        code, out, err = self.check(self.complete())
        self.assertEqual(code, 0, err)
        self.assertEqual(len(out.strip().splitlines()), 1)
        got = json.loads(out)
        self.assertEqual(got, {'genres': 2, 'sizes': [8, 6], 'reach_20': 0, 'reach_10': 0,
                               'left_out': 2, 'confirmed': True})
        for s in ('SENTINEL', 'Sentinel', 'sentinel'):
            self.assertNotIn(s, out)

    def test_load_split_returns_stripped_names(self):
        self.make()
        s = self.complete(); s['documents'][self.ids[3]] = f'  {GENRES[0]} '
        path = self.root / 'split.json'
        path.write_text(json.dumps(s))
        got = gc.load_split(path, self.ids)
        self.assertEqual(got[self.ids[3]], GENRES[0])
        self.assertIsNone(got[self.ids[0]])
        s['confirmed_by'] = ''
        path.write_text(json.dumps(s))
        with self.assertRaisesRegex(gc.CandidateError, 'confirmed_by is empty'):
            gc.load_split(path, self.ids)


if __name__ == '__main__':
    unittest.main()
