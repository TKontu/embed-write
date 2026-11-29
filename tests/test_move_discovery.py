"""MV-02: move-discovery cluster report. LLM-built synthetic fixtures; offline.

Fake embedders and fake model callables only; no corpus text, no network.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import socket
import tempfile
import unittest
import urllib.request
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from experiments import move_discovery as md
from service.embedder import HashEmbedder
from service.genre import load_genre
from service.vectors import LevelVector

GENRE_PATH = os.path.join(os.path.dirname(__file__), 'fixtures', 'genre_synthetic_sections.json')
GENRE = load_genre(GENRE_PATH)


def sentence_doc(*, preamble='', findings=(), odd=(), conclusions=()):
    """A Markdown document whose headings map to the fixture genre's section types."""
    parts = []
    if preamble:
        parts.append(preamble)
    if findings:
        parts.extend(('## Findings', ' '.join(findings)))
    if odd:
        parts.extend(('## Odd heading', ' '.join(odd)))
    if conclusions:
        parts.extend(('## Conclusions', ' '.join(conclusions)))
    return '\n\n'.join(parts) + '\n'


class MarkerEmbedder:
    """Two clearly separable directions plus a deterministic tiny per-text offset."""

    model_id = 'marker-fake'
    model_version = '2'
    dims = 2

    def __init__(self):
        self.calls = []

    def embed(self, texts, level):
        self.calls.append(list(texts))
        out = []
        for text in texts:
            digest = int.from_bytes(hashlib.sha256(text.encode('utf-8')).digest()[:4], 'big')
            noise = 0.02 * (2 * digest / 2**32 - 1)
            low = text.lower()
            if 'alpha' in low:
                values = (1.0, noise)
            elif 'beta' in low:
                values = (noise, 1.0)
            else:
                values = (noise, -1.0)
            out.append(LevelVector(level, values))
        return out


class HashVectorEmbedder:
    """Deterministic pseudo-random unit-ish vectors, for seed-behaviour checks."""

    model_id = 'hash-vectors-fake'
    model_version = '1'
    dims = 8

    def embed(self, texts, level):
        out = []
        for text in texts:
            digest = hashlib.sha256(text.encode('utf-8')).digest()
            values = tuple(
                int.from_bytes(digest[i * 4:(i + 1) * 4], 'big') / 2**31 - 1
                for i in range(8)
            )
            out.append(LevelVector(level, values))
        return out


class AngleEmbedder:
    """Maps each known sentence to a fixed angle on the unit circle."""

    model_id = 'angle-fake'
    model_version = '1'
    dims = 2

    def __init__(self, angles):
        self.angles = angles

    def embed(self, texts, level):
        return [LevelVector(level, (math.cos(self.angles[t]), math.sin(self.angles[t])))
                for t in texts]


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.corpus = self.root / 'corpus'
        self.corpus.mkdir()

    def write(self, rel, text):
        path = self.corpus / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8')
        return path

    def report(self, **kw):
        kw.setdefault('embedder', MarkerEmbedder())
        return md.build_report(self.corpus, GENRE, **kw)


SEPARABLE = ('Alpha finding one.', 'Alpha finding two.', 'Alpha finding three.',
             'Beta finding one.', 'Beta finding two.', 'Beta finding three.')


class ClusterTests(Base):
    def test_separable_groups_land_in_two_clusters(self):
        self.write('r.md', sentence_doc(findings=SEPARABLE))
        report = self.report(k=2)
        clusters = report['clusters']['findings']
        self.assertEqual(len(clusters), 2)
        self.assertEqual(sorted(c['size'] for c in clusters), [3, 3])
        groups = sorted(sorted('alpha' if 'alpha' in e.lower() else 'beta'
                               for e in c['examples'])
                        for c in clusters)
        self.assertEqual(groups, [['alpha', 'alpha', 'alpha'],
                                  ['beta', 'beta', 'beta']])

    def test_same_seed_gives_identical_report(self):
        self.write('r.md', sentence_doc(findings=SEPARABLE,
                                        conclusions=('Beta conclusion one.',
                                                     'Alpha conclusion one.')))
        self.assertEqual(self.report(k=2, seed=7), self.report(k=2, seed=7))

    def test_different_seed_can_change_clustering(self):
        self.write('r.md', sentence_doc(
            findings=[f'Vector sentence {i}.' for i in range(12)]))
        blobs = {json.dumps(md.build_report(self.corpus, GENRE, embedder=HashVectorEmbedder(),
                                            k=3, seed=seed)['clusters'], sort_keys=True)
                 for seed in range(6)}
        self.assertGreater(len(blobs), 1)

    def test_examples_are_nearest_centroid_in_order(self):
        names = ['Zero angle.', 'Twenty angle.', 'Forty-five angle.', 'Ninety angle.',
                 'One-fifty angle.']
        angles = {name: math.radians(deg)
                  for name, deg in zip(names, (0, 20, 45, 90, 150))}
        self.write('r.md', sentence_doc(findings=names))
        report = md.build_report(self.corpus, GENRE, embedder=AngleEmbedder(angles),
                                 k=1, examples=2)
        cluster = report['clusters']['findings'][0]
        self.assertEqual(cluster['size'], 5)
        vectors = {name: (math.cos(angle), math.sin(angle)) for name, angle in angles.items()}
        mean = [sum(v[i] for v in vectors.values()) / len(vectors) for i in (0, 1)]
        norm = math.hypot(*mean)
        unit = (mean[0] / norm, mean[1] / norm)
        similarity = {name: vectors[name][0] * unit[0] + vectors[name][1] * unit[1]
                      for name in names}
        expected = sorted(names, key=lambda name: -similarity[name])[:2]
        self.assertEqual(cluster['examples'], expected)

    def test_k_larger_than_sample_is_clipped(self):
        self.write('r.md', sentence_doc(findings=SEPARABLE[:3]))
        report = self.report(k=10)
        self.assertEqual(report['sections']['findings']['k'], 3)
        clusters = report['clusters']['findings']
        self.assertEqual(len(clusters), 3)
        self.assertEqual(sum(c['size'] for c in clusters), 3)

    def test_unknown_section_type_kept_apart(self):
        self.write('r.md', '# Report\n\nPreamble alpha sentence.\n\n## Odd heading\n\n'
                           'Alpha aside sentence.\n\n## Findings\n\nAlpha finding.\n')
        report = self.report(k=1)
        self.assertEqual(set(report['sections']), {'unknown', 'findings'})
        self.assertEqual(report['sections']['unknown']['seen'], 2)
        self.assertEqual(report['sections']['findings']['seen'], 1)

    def test_invalid_arguments_rejected(self):
        self.write('r.md', sentence_doc(findings=SEPARABLE))
        for kw in ({'k': 0}, {'max_per_type': 0}, {'examples': -1}):
            with self.subTest(**kw), self.assertRaises(ValueError):
                self.report(**kw)


class SamplingTests(Base):
    def test_cap_holds_sample_and_header_reports_seen(self):
        self.write('r.md', sentence_doc(
            findings=[f'Alpha finding number {i}.' for i in range(10)]))
        backend = MarkerEmbedder()
        report = md.build_report(self.corpus, GENRE, embedder=backend,
                                 k=2, max_per_type=4)
        self.assertEqual(report['sections']['findings'],
                         {'seen': 10, 'sampled': 4, 'k': 2, 'groups': {'.': 4}})
        self.assertEqual(report['sentences'], {'seen': 10, 'sampled': 4})
        self.assertEqual(sum(c['size'] for c in report['clusters']['findings']), 4)
        # Sampling happens before embedding, so only the retained texts are embedded.
        self.assertEqual(sum(len(call) for call in backend.calls), 4)

    def test_sample_is_seeded(self):
        self.write('r.md', sentence_doc(
            findings=[f'Alpha finding number {i}.' for i in range(10)]))
        blobs = {json.dumps(md.build_report(self.corpus, GENRE, embedder=MarkerEmbedder(),
                                            k=1, max_per_type=4, seed=seed)['clusters'],
                            sort_keys=True)
                 for seed in range(6)}
        self.assertGreater(len(blobs), 1)


class NamingTests(Base):
    def model_with_replies(self, replies):
        calls = []

        def model(prompt):
            calls.append(prompt)
            return replies[len(calls) - 1]

        model.calls = calls
        model.model_id = 'fake-llm'
        return model

    def test_model_fills_name_definition_and_proposed_by(self):
        self.write('r.md', sentence_doc(findings=SEPARABLE))
        model = self.model_with_replies([json.dumps({'name': f'Move {i}',
                                                     'definition': 'Invented definition.'})
                                         for i in range(1, 3)])
        report = self.report(k=2, model=model)
        clusters = report['clusters']['findings']
        self.assertEqual(len(model.calls), 2)
        for cluster in clusters:
            self.assertEqual(cluster['proposed_by'], 'LLM')
            self.assertIsNone(cluster['error'])
            self.assertTrue(cluster['name'])
            self.assertTrue(cluster['definition'])
        self.assertEqual(report['naming'], {'model': 'fake-llm', 'proposed_by': 'LLM'})
        self.assertTrue(all('findings' in prompt for prompt in model.calls))
        self.assertTrue(all('JSON' in prompt for prompt in model.calls))
        self.assertTrue(any('Alpha' in prompt for prompt in model.calls))

    def test_invalid_reply_is_reported_not_raised(self):
        self.write('r.md', sentence_doc(findings=SEPARABLE))
        model = self.model_with_replies([json.dumps({'name': 'Move',
                                                     'definition': 'Definition.'}),
                                         'Sorry, I cannot help with that.'])
        report = self.report(k=2, model=model)
        clusters = report['clusters']['findings']
        self.assertEqual(sum(c['proposed_by'] == 'LLM' for c in clusters), 1)
        bad = [c for c in clusters if c['proposed_by'] is None]
        self.assertEqual(len(bad), 1)
        self.assertIsNone(bad[0]['name'])
        self.assertIsNone(bad[0]['definition'])
        self.assertTrue(bad[0]['error'])

    def test_reply_rejected_when_name_missing(self):
        self.write('r.md', sentence_doc(findings=SEPARABLE))
        model = self.model_with_replies(['{"definition": "No name here."}'])
        report = self.report(k=2, model=model)
        for cluster in report['clusters']['findings']:
            self.assertIsNone(cluster['name'])
            self.assertTrue(cluster['error'])

    def test_without_model_names_are_null(self):
        self.write('r.md', sentence_doc(findings=SEPARABLE))
        report = self.report(k=2)
        for cluster in report['clusters']['findings']:
            self.assertIsNone(cluster['name'])
            self.assertIsNone(cluster['definition'])
            self.assertIsNone(cluster['proposed_by'])
            self.assertIsNone(cluster['error'])
        self.assertEqual(report['naming'], {'model': None, 'proposed_by': None})

    def test_model_without_id_still_marked_llm(self):
        self.write('r.md', sentence_doc(findings=SEPARABLE))

        def model(prompt):
            return json.dumps({'name': 'Move', 'definition': 'Definition.'})

        report = self.report(k=2, model=model)
        self.assertEqual(report['naming'], {'model': None, 'proposed_by': 'LLM'})
        for cluster in report['clusters']['findings']:
            self.assertEqual(cluster['proposed_by'], 'LLM')


class ParseNamingTests(unittest.TestCase):
    def test_accepts_exact_object(self):
        self.assertEqual(md.parse_naming('{"name": "N", "definition": "D"}'), ('N', 'D'))

    def test_rejects_anything_but_a_strict_object(self):
        replies = (
            '```json\n{"name": "N", "definition": "D"}\n```',
            'Here you go: {"name": "N", "definition": "D"}',
            '["N", "D"]',
            '{"name": "N"}',
            '{"name": "N", "definition": "D", "extra": 1}',
            '{"name": 3, "definition": "D"}',
            '{"name": "  ", "definition": "D"}',
            '{"name": "N", "definition": "D"} trailing',
            '',
            42,
        )
        for reply in replies:
            with self.subTest(reply=reply), self.assertRaises(ValueError):
                md.parse_naming(reply)


class HeaderTests(Base):
    def test_header_records_embedder_parameters_and_counts(self):
        self.write('r.md', sentence_doc(findings=SEPARABLE[:2],
                                        conclusions=('Beta conclusion.',)))
        report = self.report(k=3, seed=5, examples=2)
        self.assertEqual(report['schema_version'], md.SCHEMA_VERSION)
        self.assertEqual(report['k'], 3)
        self.assertEqual(report['seed'], 5)
        self.assertEqual(report['examples'], 2)
        self.assertEqual(report['embedder']['model_id'], 'marker-fake')
        self.assertEqual(report['embedder']['model_version'], '2')
        self.assertFalse(report['embedder']['development_only'])
        self.assertEqual(report['warnings'], [])
        self.assertEqual(report['sections']['conclusions']['seen'], 1)
        self.assertEqual(report['sentences'], {'seen': 3, 'sampled': 3})

    def test_hash_embedder_marked_development_only(self):
        self.write('r.md', sentence_doc(findings=SEPARABLE))
        report = md.build_report(self.corpus, GENRE, embedder=HashEmbedder(), k=2)
        self.assertTrue(report['embedder']['development_only'])
        self.assertTrue(any('development-only' in warning for warning in report['warnings']))

    def test_write_report_is_canonical_and_refuses_overwrite(self):
        self.write('r.md', sentence_doc(findings=SEPARABLE))
        report = self.report(k=1)
        out = self.root / 'out.json'
        md.write_report(report, out)
        self.assertEqual(out.read_text(encoding='utf-8'),
                         json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + '\n')
        with self.assertRaises(OSError):
            md.write_report(report, out)
        md.write_report(report, out, force=True)


@contextmanager
def no_network():
    def fail(*_args, **_kwargs):
        raise AssertionError('network touched')

    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(urllib.request, 'urlopen', fail))
        stack.enter_context(mock.patch.object(socket.socket, 'connect', fail))
        stack.enter_context(mock.patch.object(socket.socket, 'connect_ex', fail))
        stack.enter_context(mock.patch.object(socket, 'create_connection', fail))
        stack.enter_context(mock.patch.object(socket, 'getaddrinfo', fail))
        yield


class CliTests(Base):
    def run_cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = md.main(list(args))
        return code, stdout.getvalue(), stderr.getvalue()

    def cli(self, out, *extra):
        return self.run_cli('report', str(self.corpus), GENRE_PATH, str(out), *extra)

    def test_cli_writes_hash_report(self):
        self.write('r.md', sentence_doc(findings=SEPARABLE))
        out = self.root / 'out.json'
        code, stdout, stderr = self.cli(out, '--k', '2')
        self.assertEqual(code, 0, stderr)
        report = json.loads(out.read_text(encoding='utf-8'))
        self.assertEqual(report['embedder']['model_id'], 'hash-stub')
        self.assertTrue(report['embedder']['development_only'])
        self.assertEqual(report['k'], 2)
        self.assertIn('wrote', stdout)

    def test_existing_out_refused_without_force(self):
        self.write('r.md', sentence_doc(findings=SEPARABLE))
        out = self.root / 'out.json'
        out.write_text('{}', encoding='utf-8')
        code, _, stderr = self.cli(out)
        self.assertEqual(code, 1)
        self.assertIn('--force', stderr)
        self.assertEqual(out.read_text(encoding='utf-8'), '{}')
        code, _, stderr = self.cli(out, '--force')
        self.assertEqual(code, 0, stderr)
        self.assertIn('clusters', json.loads(out.read_text(encoding='utf-8')))

    def test_remote_model_url_fails_closed(self):
        self.write('r.md', sentence_doc(findings=SEPARABLE))
        out = self.root / 'out.json'
        with no_network():
            code, _, stderr = self.cli(out, '--model-url', 'http://example.com/v1')
        self.assertNotEqual(code, 0)
        self.assertFalse(out.exists())
        self.assertTrue(stderr.strip())

    def test_missing_corpus_fails_without_traceback(self):
        out = self.root / 'out.json'
        code, _, stderr = self.run_cli('report', str(self.root / 'nope'), GENRE_PATH, str(out))
        self.assertEqual(code, 2)
        self.assertIn('corpus', stderr)


class SpreadFieldTests(Base):
    """LLM-built synthetic corpus: two sub-folders and a root-level file."""

    def build(self, **kw):
        self.write('area-a/one.md', sentence_doc(findings=('Alpha a one.', 'Alpha a two.')))
        self.write('area-a/deep/two.md', sentence_doc(findings=('Alpha a deep.',)))
        self.write('area-b/three.md', sentence_doc(findings=('Beta b one.', 'Beta b two.'),
                                                   conclusions=('Beta b end.',)))
        self.write('root.md', sentence_doc(findings=('Beta root one.',)))
        return self.report(k=2, **kw)

    def test_clusters_carry_documents_and_groups(self):
        report = self.build()
        self.assertEqual(report['schema_version'], md.SCHEMA_VERSION)
        alpha = [c for c in report['clusters']['findings'] if 'area-a' in c['groups']][0]
        self.assertEqual(alpha['documents'], 2)
        self.assertEqual(alpha['groups'], {'area-a': 3})
        beta = [c for c in report['clusters']['findings'] if 'area-b' in c['groups']][0]
        self.assertEqual(beta['documents'], 2)
        self.assertEqual(beta['groups'], {'area-b': 2, '.': 1})
        self.assertEqual(report['sections']['findings']['groups'],
                         {'area-a': 3, 'area-b': 2, '.': 1})
        self.assertEqual(report['sections']['conclusions']['groups'], {'area-b': 1})

    def test_group_of(self):
        self.assertEqual(md.group_of('a/b/c.md'), 'a')
        self.assertEqual(md.group_of('c.md'), '.')


class MaxPerDocTests(Base):
    def corpus_docs(self):
        for d in range(3):
            self.write(f'g{d}/doc.md', sentence_doc(
                findings=tuple(f'Alpha s{d} n{i}.' for i in range(6))
                + tuple(f'Beta s{d} n{i}.' for i in range(4))))

    def test_caps_per_document_and_is_reproducible(self):
        self.corpus_docs()
        one = self.report(k=2, max_per_doc=3, seed=4)
        two = self.report(k=2, max_per_doc=3, seed=4)
        self.assertEqual(one, two)
        self.assertEqual(one['max_per_doc'], 3)
        self.assertEqual(one['sections']['findings']['seen'], 30)
        self.assertEqual(one['sections']['findings']['sampled'], 9)
        self.assertEqual(one['sections']['findings']['groups'], {'g0': 3, 'g1': 3, 'g2': 3})

    def test_seed_changes_the_per_document_pick(self):
        self.corpus_docs()
        picks = set()
        for seed in range(6):
            samples, _ = md.sample_section_type(
                ((str(p.relative_to(self.corpus)), p.read_text()) for p in
                 sorted(self.corpus.rglob('*.md'))), GENRE, max_per_type=100,
                seed=seed, max_per_doc=2)
            picks.add(tuple(i['sentence_id'] for i in samples['findings']))
        self.assertGreater(len(picks), 1)

    def test_default_report_unchanged_apart_from_new_fields(self):
        self.corpus_docs()
        report = self.report(k=2, seed=1)
        self.assertIsNone(report['max_per_doc'])
        self.assertEqual(report['sections']['findings']['sampled'], 30)
        self.assertEqual(report, self.report(k=2, seed=1, max_per_doc=None))

    def test_invalid_max_per_doc(self):
        self.corpus_docs()
        for bad in (0, -1, 1.5, True):
            with self.subTest(bad=bad), self.assertRaises(md.DiscoveryError):
                self.report(k=2, max_per_doc=bad)


def spread_report(assignments, groups_of_members, schema=md.SCHEMA_VERSION):
    """Hand-built schema-2 report: clusters given as lists of (doc_id) members."""
    clusters = []
    for cid, members in enumerate(assignments):
        g = {}
        for doc in members:
            g[md.group_of(doc)] = g.get(md.group_of(doc), 0) + 1
        clusters.append({'cluster_id': cid, 'size': len(members),
                         'documents': len(set(members)), 'groups': g,
                         'positions': [len(members)] + [0] * 9,
                         'positions_by_group': {k: [n] + [0] * 9 for k, n in g.items()},
                         'definition': 'SENTINEL-DEF', 'proposed_by': 'LLM', 'error': None})
    base = {}
    for members in assignments:
        for doc in members:
            base[md.group_of(doc)] = base.get(md.group_of(doc), 0) + 1
    return {'schema_version': schema, 'embedder': {'model_id': 'x', 'development_only': False},
            'sections': {'findings': {'seen': 99, 'sampled': sum(map(len, assignments)),
                                      'k': len(assignments), 'groups': base}},
            'clusters': {'findings': clusters}}


class SpreadTests(Base):
    def test_nmi_one_when_clusters_equal_groups(self):
        r = spread_report([['a/1.md', 'a/2.md'], ['b/1.md', 'b/2.md', 'b/3.md']], None)
        s = md.spread_summary(r)['sections']['findings']
        self.assertAlmostEqual(s['nmi'], 1.0)
        self.assertEqual(s['single_document_clusters'], 0)
        self.assertEqual(s['clusters'][0]['top_group'], 'a')
        self.assertEqual(s['clusters'][0]['top_share'], 1.0)
        self.assertAlmostEqual(s['clusters'][0]['top_group_base_share'], 0.4)
        self.assertEqual(s['groups'], {'a': 2, 'b': 3})
        self.assertEqual(s['sampled'], 5)

    def test_nmi_near_zero_when_independent(self):
        r = spread_report([['a/1.md', 'b/1.md'] * 5, ['a/2.md', 'b/2.md'] * 5], None)
        s = md.spread_summary(r)['sections']['findings']
        self.assertLess(s['nmi'], 1e-9)

    def test_degenerate_cases_null(self):
        one_group = spread_report([['a/1.md'], ['a/2.md', 'a/3.md']], None)
        one_cluster = spread_report([['a/1.md', 'b/1.md'], []], None)
        for r in (one_group, one_cluster):
            self.assertIsNone(md.spread_summary(r)['sections']['findings']['nmi'])
        single = md.spread_summary(one_cluster)['sections']['findings']
        self.assertIsNone(single['clusters'][1]['top_group'])
        self.assertEqual(md.spread_summary(one_group)['sections']['findings']
                         ['single_document_clusters'], 1)

    def test_summary_carries_no_text_and_a_note(self):
        r = spread_report([['a/1.md'], ['b/1.md']], None)
        text = json.dumps(md.spread_summary(r))
        self.assertNotIn('SENTINEL', text)
        self.assertIn('not evidence for any gate', text)

    def run_cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = md.main(list(args))
        return code, stdout.getvalue(), stderr.getvalue()

    def test_cli_end_to_end_without_fixture_sentences(self):
        self.write('area-a/x.md', sentence_doc(findings=('Alpha SENTINELQ one.', 'Beta SENTINELQ two.')))
        out, summary = self.root / 'r.json', self.root / 's.json'
        code, _, err = self.run_cli('report', str(self.corpus), GENRE_PATH, str(out),
                                    '--k', '2', '--max-per-doc', '5')
        self.assertEqual(code, 0, err)
        code, stdout, err = self.run_cli('spread', str(out), '--out', str(summary))
        self.assertEqual(code, 0, err)
        self.assertNotIn('SENTINELQ', stdout)
        self.assertNotIn('SENTINELQ', summary.read_text(encoding='utf-8'))
        self.assertEqual(json.loads(summary.read_text())['sections']['findings']['groups'],
                         {'area-a': 2})

    def test_cli_invalid_max_per_doc_exits_2(self):
        out = self.root / 'r.json'
        for bad in ('0', '-3', 'x'):
            with self.subTest(bad=bad), redirect_stderr(io.StringIO()):
                try:
                    code, _, _ = self.run_cli('report', str(self.corpus), GENRE_PATH, str(out),
                                              '--max-per-doc', bad)
                except SystemExit as exc:
                    code = exc.code
                self.assertEqual(code, 2)
            self.assertFalse(out.exists())

    def test_spread_on_schema_1_exits_2(self):
        path = self.root / 'old.json'
        path.write_text(json.dumps(spread_report([['a/1.md']], None, schema=1)))
        code, _, err = self.run_cli('spread', str(path))
        self.assertEqual(code, 2)
        self.assertEqual(len(err.strip().splitlines()), 1)
        self.assertIn('schema', err)


def position_report(table, schema=md.SCHEMA_VERSION):
    """Hand-built report from ``table[cluster][group] = 10 bin counts`` (no text)."""
    clusters, base = [], {}
    for cid, by_group in enumerate(table):
        positions = [sum(b[i] for b in by_group.values()) for i in range(10)]
        groups = {g: sum(b) for g, b in by_group.items() if sum(b)}
        for g, n in groups.items():
            base[g] = base.get(g, 0) + n
        clusters.append({'cluster_id': cid, 'size': sum(positions), 'documents': 5,
                         'groups': groups, 'positions': positions,
                         'positions_by_group': {g: list(b) for g, b in by_group.items()},
                         'examples': ['SENTINEL example'], 'name': None,
                         'definition': None, 'proposed_by': None, 'error': None})
    return {'schema_version': schema, 'seed': 3,
            'embedder': {'model_id': 'x', 'development_only': False},
            'sections': {'findings': {'seen': 999, 'sampled': sum(base.values()),
                                      'k': len(table), 'groups': base}},
            'clusters': {'findings': clusters}}


def follows_position(per_group=60):
    """Cluster c holds bins 2c..2c+4 (c = 0..2) heavily: position predicts cluster."""
    table = []
    for c in range(3):
        bins = [0] * 10
        for b in range(10):
            bins[b] = per_group if b // 4 == c or (c == 2 and b >= 8) else 1
        table.append({'ga': list(bins), 'gb': list(bins)})
    return table


def flat_positions(per_bin=12):
    return [{'ga': [per_bin] * 10, 'gb': [per_bin] * 10} for _ in range(3)]


class PositionReportTests(Base):
    """LLM-built synthetic documents; positions are ordinals, no text recorded."""

    def items(self, max_per_doc=None):
        docs = [('a/one.md', sentence_doc(preamble='Gamma lead one. Gamma lead two.',
                                          findings=tuple(f'Alpha n{i}.' for i in range(6)))),
                ('b/two.md', sentence_doc(findings=('Beta only.',)))]
        samples, _ = md.sample_section_type(iter(docs), GENRE, max_per_type=100, seed=0,
                                            max_per_doc=max_per_doc)
        return samples

    def test_items_carry_ordinal_and_full_sentence_count(self):
        for cap in (None, 2):
            with self.subTest(cap=cap):
                samples = self.items(cap)
                one = [i for i in samples['findings'] if i['doc_id'] == 'a/one.md']
                self.assertEqual(len(one), 6 if cap is None else 2)
                for item in one:
                    self.assertEqual(item['sentence_count'], 8)
                    self.assertGreaterEqual(item['ordinal'], 2)
                    self.assertLess(item['ordinal'], 8)
                if cap is None:
                    self.assertEqual(sorted(i['ordinal'] for i in one), list(range(2, 8)))
                two = [i for i in samples['findings'] if i['doc_id'] == 'b/two.md']
                self.assertEqual((two[0]['ordinal'], two[0]['sentence_count']), (0, 1))

    def test_bin_rule_edges(self):
        self.assertEqual(md._position_bin(0, 1), 0)
        self.assertEqual(md._position_bin(0, 37), 0)
        self.assertEqual(md._position_bin(36, 37), 9)
        self.assertEqual(md._position_bin(9, 10), 9)
        self.assertEqual(md._position_bin(5, 10), 5)
        self.assertEqual(md._position_bin(4, 10), 4)

    def test_cluster_positions_sum_to_size_and_by_group(self):
        for d in range(3):
            self.write(f'g{d % 2}/doc{d}.md', sentence_doc(
                findings=tuple(f'Alpha s{d} n{i}.' for i in range(7))
                + tuple(f'Beta s{d} n{i}.' for i in range(5))))
        for cap in (None, 4):
            report = self.report(k=2, max_per_doc=cap)
            self.assertEqual(report['schema_version'], md.SCHEMA_VERSION)
            for cluster in report['clusters']['findings']:
                self.assertEqual(len(cluster['positions']), 10)
                self.assertEqual(sum(cluster['positions']), cluster['size'])
                by_group = cluster['positions_by_group']
                self.assertEqual(set(by_group), set(cluster['groups']))
                for g, bins in by_group.items():
                    self.assertEqual(len(bins), 10)
                    self.assertEqual(sum(bins), cluster['groups'][g])
                self.assertEqual([sum(b[i] for b in by_group.values()) for i in range(10)],
                                 cluster['positions'])
            self.assertNotIn('ordinal', json.dumps(report))


class PositionSpreadTests(unittest.TestCase):
    def position(self, table):
        return md.spread_summary(position_report(table))['sections']['findings']['position']

    def test_clusters_following_position_exceed_permutation(self):
        p = self.position(follows_position())
        self.assertEqual(p['bins'], 10)
        self.assertEqual(p['permutation']['n'], 200)
        self.assertEqual(p['permutation']['seed'], 3)
        self.assertGreater(p['nmi_cluster_position'], p['permutation']['p95'])
        self.assertTrue(p['permutation']['exceeds_p95'])
        for c in p['clusters']:
            self.assertLess(c['position_entropy'], 1.0)
            self.assertEqual(len(c['position_bins']), 10)
        for g in ('ga', 'gb'):
            self.assertFalse(p['per_group'][g]['too_few'])
            self.assertTrue(p['per_group'][g]['exceeds_p95'])

    def test_flat_positions_do_not_exceed(self):
        p = self.position(flat_positions())
        self.assertLess(p['nmi_cluster_position'], 1e-9)
        self.assertFalse(p['permutation']['exceeds_p95'])
        for c in p['clusters']:
            self.assertAlmostEqual(c['position_entropy'], 1.0)

    def test_shuffled_positions_do_not_exceed(self):
        import random
        rng = random.Random(11)
        table = [{'ga': [0] * 10, 'gb': [0] * 10} for _ in range(3)]
        for _ in range(900):
            table[rng.randrange(3)][rng.choice('ab').join(['g', ''])][rng.randrange(10)] += 1
        p = self.position(table)
        self.assertLessEqual(p['nmi_cluster_position'], p['permutation']['p95'])
        self.assertFalse(p['permutation']['exceeds_p95'])

    def test_permutation_deterministic_for_seed(self):
        report = position_report(follows_position())
        one = md.spread_summary(report)['sections']['findings']['position']
        self.assertEqual(one, md.spread_summary(report)['sections']['findings']['position'])
        report['seed'] = 4
        other = md.spread_summary(report)['sections']['findings']['position']
        self.assertNotEqual(one['permutation']['mean'], other['permutation']['mean'])

    def test_small_group_too_few(self):
        table = follows_position()
        for c in table:
            c['gs'] = [1] * 3 + [0] * 7  # 9 items in total
        per = self.position(table)['per_group']
        self.assertEqual(per['gs']['sampled'], 9)
        self.assertTrue(per['gs']['too_few'])
        self.assertNotIn('nmi_cluster_position', per['gs'])
        self.assertFalse(per['ga']['too_few'])

    def test_spread_refuses_schema_2(self):
        with self.assertRaises(md.DiscoveryError) as ctx:
            md.spread_summary(position_report(follows_position(), schema=2))
        self.assertIn('rerun report', str(ctx.exception))

    def test_spread_output_has_no_text(self):
        text = json.dumps(md.spread_summary(position_report(follows_position())))
        self.assertNotIn('SENTINEL', text)
        self.assertNotIn('examples', text)


class ByDocumentTests(Base):
    """CO-15: each cluster records its sampled-sentence count per document."""

    def test_by_document_sums_to_size(self):
        for d in range(3):
            self.write(f'g{d % 2}/doc{d}.md', sentence_doc(
                findings=tuple(f'Alpha s{d} n{i}.' for i in range(4 + d))
                + tuple(f'Beta s{d} n{i}.' for i in range(3))))
        for cap in (None, 2):
            report = self.report(k=2, max_per_doc=cap)
            self.assertEqual(report['schema_version'], 4)
            for clusters in report['clusters'].values():
                for cluster in clusters:
                    by_doc = cluster['by_document']
                    self.assertEqual(sum(by_doc.values()), cluster['size'])
                    self.assertEqual(len(by_doc), cluster['documents'])
                    self.assertEqual(list(by_doc), sorted(by_doc))

    def test_spread_refuses_schema_3(self):
        with self.assertRaises(md.DiscoveryError) as ctx:
            md.spread_summary(position_report(follows_position(), schema=3))
        self.assertIn('rerun report', str(ctx.exception))

    def test_spread_cli_refuses_schema_3(self):
        path = self.root / 'old3.json'
        path.write_text(json.dumps(position_report(follows_position(), schema=3)))
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = md.main(['spread', str(path)])
        self.assertEqual(code, 2)
        self.assertEqual(len(err.getvalue().strip().splitlines()), 1)
        self.assertIn('rerun report', err.getvalue())

    def test_spread_ignores_by_document(self):
        report = position_report(follows_position())
        plain = md.spread_summary(report)
        for c in report['clusters'].values():
            for cluster in c:
                cluster['by_document'] = {'SENTINEL-doc.md': cluster['size']}
        text = json.dumps(md.spread_summary(report))
        self.assertNotIn('SENTINEL', text)
        self.assertEqual(json.loads(text), plain)


if __name__ == '__main__':
    unittest.main()
