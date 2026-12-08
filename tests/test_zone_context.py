"""ZP-02 part 1: the context-encoder harness. Synthetic data only, fixed seeds, a fake tokenizer and a fake encoder;
no corpus text, no network, no provider call."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments import moves_zones as mz
from experiments import zone_context as zc
from experiments import zone_probe as zp

ZONES = ['z1', 'z2', 'z3', 'z4', 'z5', 'z6', 'other']
WORDS = [f'w{i}' for i in range(60)] + [f'zone{k}' for k in range(7)]
VOCAB = {w: i + 3 for i, w in enumerate(WORDS)}


class FakeTok:
    """Whitespace words, ids from a fixed vocabulary, <s> and </s> around; like the real tokenizer's pre-tokenizer,
    a word's offset starts on the space before it (the first word of the text has none)."""

    def encode(self, text):
        ids, offs, sp = [0], [(0, 0)], [1]
        pos = 0
        for w in text.split(' '):
            if w:
                start = pos - 1 if pos > 0 else pos
                ids.append(VOCAB[w])
                offs.append((start, pos + len(w)))
                sp.append(0)
            pos += len(w) + 1
        ids.append(2)
        offs.append((0, 0))
        sp.append(1)
        return SimpleNamespace(ids=ids, offsets=offs, special_tokens_mask=sp)


def _emb(i, dim=8):
    return np.random.default_rng(1000 + int(i)).normal(size=dim)


def fake_encoder(alpha=0.0, dim=8):
    """Token state = a fixed vector of its id, plus ``alpha`` times the mean zone marker of the whole pass (the
    neighbours' label); alpha 0 ignores the context."""
    def mark(i):
        v = np.zeros(dim)
        w = WORDS[i - 3] if i >= 3 else ''
        if w.startswith('zone'):
            v[int(w[4:])] = 1.0
        return v

    def run(ids):
        E = np.array([_emb(i, dim) for i in ids])
        M = np.array([mark(i) for i in ids]).mean(0)
        return E + alpha * M
    return run


class SpanTest(unittest.TestCase):
    def test_tokens_map_to_their_sentence_and_a_shifted_span_fails(self):
        tok = FakeTok()
        texts = ['w1 w2 w3', 'w4 w5', 'w6 w7 w8 w9']
        joined, spans = zc.join_spans(texts)
        self.assertEqual(joined, 'w1 w2 w3 w4 w5 w6 w7 w8 w9')
        enc = tok.encode(joined)
        got = zc.assign_tokens(enc, spans, joined)
        for s, t in zip(got, texts):
            alone = tok.encode(t)
            self.assertEqual([enc.ids[p] for p in s], [alone.ids[p] for p in zc.alone_positions(alone)])
        shifted = [(a + 1, b + 1) for a, b in spans]
        bad = zc.assign_tokens(enc, shifted, joined)
        self.assertNotEqual([[enc.ids[p] for p in s] for s in bad], [[VOCAB[w] for w in t.split()] for t in texts])

    def test_special_and_zero_width_tokens_left_out(self):
        tok = FakeTok()
        joined, spans = zc.join_spans(['w1 w2', 'w3'])
        enc = tok.encode(joined)
        enc.ids.insert(2, 99)
        enc.offsets.insert(2, (3, 3))  # zero width inside sentence 0
        enc.special_tokens_mask.insert(2, 0)
        got = zc.assign_tokens(enc, spans, joined)
        flat = [p for s in got for p in s]
        self.assertNotIn(0, flat)
        self.assertNotIn(len(enc.ids) - 1, flat)
        self.assertNotIn(2, flat)
        self.assertEqual(zc.alone_positions(tok.encode('w1 w2')), [1, 2])

    def test_a_token_starting_on_the_joining_space_goes_to_the_next_sentence(self):
        joined, spans = zc.join_spans(['w1', 'w2'])
        enc = FakeTok().encode(joined)
        self.assertEqual(enc.offsets[2], (2, 5))  # starts on the space
        self.assertEqual(zc.assign_tokens(enc, spans, joined), [[1], [2]])


class WindowTest(unittest.TestCase):
    def test_window_keeps_whole_sentences_holds_the_paragraph_and_stays_under_the_limit(self):
        tok = FakeTok()
        rng = np.random.default_rng(5)
        texts = [' '.join(f'w{int(x)}' for x in rng.integers(0, 60, int(rng.integers(2, 9)))) for _ in range(30)]
        n_tokens = zc.token_counter(tok, texts)
        for limit in (30, 45, 80):
            for (i, j) in ((0, 3), (12, 16), (27, 30)):
                a, b = zc.window(n_tokens, i, j, len(texts), limit)
                self.assertLessEqual(a, i)
                self.assertGreaterEqual(b, j)
                self.assertLessEqual(n_tokens(a, b), limit)
                self.assertEqual(n_tokens(a, b), len(tok.encode(' '.join(texts[a:b])).ids))
                self.assertTrue(a == 0 or n_tokens(a - 1, b) > limit)  # no further whole sentence fits
                self.assertTrue(b == len(texts) or n_tokens(a, b + 1) > limit)

    def test_paragraph_over_the_limit_stops(self):
        n_tokens = zc.token_counter(FakeTok(), ['w1 w2 w3'] * 4)
        with self.assertRaises(SystemExit):
            zc.window(n_tokens, 0, 4, 4, 10)

    def test_whole_section_where_it_fits_else_one_window_per_paragraph(self):
        tok = FakeTok()
        texts = ['w1 w2 w3'] * 9
        pars = {0: (0, 3), 1: (3, 6), 2: (6, 9)}
        whole = zc.passes_of(texts, pars, [0, 2], tok, 100)
        self.assertEqual([(p['a'], p['b'], p['pars'], p['windowed']) for p in whole], [(0, 9, [0, 2], False)])
        cut = zc.passes_of(texts, pars, [0, 2], tok, 20)
        self.assertEqual([p['pars'] for p in cut], [[0], [2]])
        self.assertTrue(all(p['windowed'] and p['tokens'] <= 20 for p in cut))


class DiffTest(unittest.TestCase):
    def test_count_of_differing_sentences_and_its_stop_at_one_percent(self):
        tok = FakeTok()
        texts = ['w1 w2', 'w3 w4 w5', 'w6']
        sec = {'texts': texts, 'pars': {0: (0, 3)}, 'need': [0]}
        got = zc.section_counts(sec, tok, 100)
        self.assertEqual((got['sentences'], got['differing']), (3, 0))
        zc.check_differing(1, 100)  # exactly 1 % passes
        with self.assertRaises(SystemExit):
            zc.check_differing(2, 199)  # 1.005 %
        with self.assertRaises(SystemExit):
            zc.check_differing(1, 0)


class FeatureTest(unittest.TestCase):
    def test_s0_equals_s1_for_an_encoder_that_ignores_its_context(self):
        tok = FakeTok()
        doc = {'doc': 'd', 'sections': [{'key': 'k', 'texts': ['w1 w2', 'zone3 zone3', 'w4 w5 w6', 'w7'],
                                         'pars': {0: (0, 2), 1: (2, 4)}, 'need': [0, 1]}]}
        got = zc.encode_document(doc, tok, fake_encoder(0.0), 100)
        for p in (0, 1):
            np.testing.assert_allclose(got[('k', p)]['s0'], got[('k', p)]['s1'], atol=1e-12)
        mixed = zc.encode_document(doc, tok, fake_encoder(3.0), 100)
        self.assertGreater(np.abs(np.array(mixed[('k', 1)]['s0']) - np.array(mixed[('k', 1)]['s1'])).max(), 0.1)

    def test_document_mean_uses_every_drawn_paragraph(self):
        sent = {('k', 0): {'s0': [np.array([1.0, 0]), np.array([3.0, 0])], 's1': [np.array([0, 2.0])] * 2},
                ('k', 1): {'s0': [np.array([5.0, 0])], 's1': [np.array([0, 8.0])]}}
        got = zc.paragraph_features(sent)
        mean0 = np.mean([1.0, 3.0, 5.0])  # over all three sentences, both paragraphs
        np.testing.assert_allclose(got[('k', 0)]['s0'], [2.0 - mean0, 0])
        np.testing.assert_allclose(got[('k', 1)]['s1'], [0, 8.0 - 4.0])
        self.assertIsInstance(got[('k', 0)]['s0'][0], np.float64)


def _h(s1, s0=0.2, a=0.1, diff=None, lo=0.01):
    return {'s1': s1, 's0': s0, 'a': a, 'diff': s1 - s0 if diff is None else diff, 'diff_lo': lo}


class ReadingRuleTest(unittest.TestCase):
    def test_each_bar_at_its_boundary_in_both_halves(self):
        r = zc.reading_rule([_h(0.40, a=0.30, diff=0.05, lo=1e-9)] * 2)
        self.assertEqual(r['reading'], 'context recovers the zones')
        r = zc.reading_rule([_h(0.3999999999, a=0.2999999999, diff=0.0499999999, lo=1e-9)] * 2)
        self.assertEqual(r['reading'], 'context recovers the zones')  # rounded to 9 decimals
        self.assertEqual(zc.reading_rule([_h(0.30, diff=0.0499999990)] * 2)['reading'],
                         'context adds nothing to the probe')
        self.assertEqual(zc.reading_rule([_h(0.30, diff=0.2, lo=0.0)] * 2)['reading'],
                         'context adds nothing to the probe')
        self.assertEqual(zc.reading_rule([_h(0.30, diff=0.05, lo=1e-9)] * 2)['reading'],
                         'context adds, not to the bar')
        self.assertEqual(zc.reading_rule([_h(0.399999998, a=0.1, diff=0.2)] * 2)['reading'],
                         'context adds, not to the bar')
        self.assertEqual(zc.reading_rule([_h(0.5, a=0.400000002, diff=0.2)] * 2)['reading'],
                         'context adds, not to the bar')

    def test_one_half_killed_cannot_tell(self):
        for pair in ([_h(0.3, diff=0.2), _h(0.3, diff=0.01)], [_h(0.3, diff=0.2, lo=-0.01), _h(0.3, diff=0.2)]):
            self.assertEqual(zc.reading_rule(pair)['reading'], 'cannot tell at this size')

    def test_pass_bars_with_the_gain_killed_gives_the_kills_reading_labelled(self):
        one = zc.reading_rule([_h(0.45, a=0.1, diff=0.01), _h(0.45, a=0.1, diff=0.2)])
        self.assertEqual(one['reading'], 'cannot tell at this size')
        self.assertIn(zc.PASS_WITHOUT_GAIN, one['labels'])
        both = zc.reading_rule([_h(0.45, a=0.1, diff=0.01)] * 2)
        self.assertEqual(both['reading'], 'context adds nothing to the probe')
        self.assertIn(zc.PASS_WITHOUT_GAIN, both['labels'])
        self.assertNotIn(zc.PASS_WITHOUT_GAIN, zc.reading_rule([_h(0.3, diff=0.01)] * 2)['labels'])

    def test_always_labelled(self):
        self.assertEqual(zc.reading_rule([_h(0.3)] * 2)['labels'][0], zc.ALWAYS)


def _reply_world(t):
    """first.jsonl and rest.jsonl with accepted replies: one exact and one with a line over in each reader."""
    k = ('d', 'd#s')
    wins = [(k, 0, {'pars': [0, 1, 2, 3], 'drawn': [0, 1, 2, 3]})]
    lines = []
    for p, (reply_a, reply_b) in {'minimax': ('1: z1\n2: z2\n', '1: z1\n2: z2\n3: z3\n'),
                                  'deepseek': ('1: z1\n\n2: z2\n', '1: z1\n2: z2\n')}.items():
        for c, reply in (((0, 2), reply_a), ((2, 4), reply_b)):
            key = f'zp:{p}:d#d#s:0:{c[0]}'
            lines += [{'key': key, 'provider': p, 'event': 'sent', 'attempt': 1},
                      {'key': key, 'provider': p, 'event': 'failed', 'attempt': 1, 'reply': 'x\ny\nz\nw',
                       'labels': [None, None]},
                      {'key': key, 'provider': p, 'event': 'reply', 'attempt': 2, 'reply': reply,
                       'labels': ['z1', 'z2']},
                      {'event': 'outcome', 'key': key, 'provider': p, 'task': 'zones', 'section': ['d', 'd#s', 0],
                       'chunk': list(c), 'labels': ['z1', 'z2'], 'attempts': 2}]
    (t / 'first.jsonl').write_text('\n'.join(json.dumps(x) for x in lines[:8]) + '\n')
    (t / 'rest.jsonl').write_text('\n'.join(json.dumps(x) for x in lines[8:]) + '\n')
    return k, wins


class ExactLinesTest(unittest.TestCase):
    def test_exact_lines_split_on_synthetic_replies(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            k, wins = _reply_world(t)
            got = zc.exact_lines(t, wins)
            # chunk (0, 2): both accepted replies have 2 non-empty lines; chunk (2, 4): MiniMax's has 3
            self.assertEqual(got, {(k, 0): True, (k, 1): True, (k, 2): False, (k, 3): False})


def _world(alpha, n_docs=32, per_doc=16, seed=7):
    """Synthetic documents: each drawn paragraph (3 sentences of plain words) sits in a section after a marker
    sentence that names its zone; the paragraph's own sentences carry no zone."""
    rng = np.random.default_rng(seed)
    docs, items, keys = [], [], []
    for d in range(n_docs):
        secs = []
        for i in range(per_doc):
            z = int(rng.integers(0, 7))
            body = [' '.join(f'w{int(x)}' for x in rng.integers(0, 60, 5)) for _ in range(3)]
            secs.append({'key': f's{i}', 'texts': [f'zone{z} zone{z} zone{z}'] + body,
                         'pars': {0: (0, 1), 1: (1, 4)}, 'need': [1]})
            keys.append((f'd{d:02d}', (f's{i}', 1)))
            items.append({'doc': f'd{d:02d}', 'half': d % 2, 'area': ['engineering', 'biology'][d % 4 // 2],
                          'label': ZONES[z], 'par_third': int(rng.integers(0, 3)), 'doc_bin': int(rng.integers(0, 10)),
                          'heading': 'introduction' if rng.random() < 0.5 else 'method', 'frame_n': 3,
                          'words': int(rng.integers(40, 200)), 'order': d * per_doc + i})
        docs.append({'doc': f'd{d:02d}', 'sections': secs})
    base = {'B': rng.normal(size=(len(items), 6)), 'P': rng.normal(size=(len(items), 4))}
    base['D'] = np.hstack([base['B'], base['P']])
    return docs, items, keys, base


def _arms(alpha, **kw):
    docs, items, keys, base = _world(alpha, **kw)
    feats, info = zc.context_features(docs, FakeTok(), fake_encoder(alpha), 1000)
    S0 = np.array([feats[k]['s0'] for k in keys])
    S1 = np.array([feats[k]['s1'] for k in keys])
    return items, {**base, 'S0': S0, 'S1': S1}, {k: feats[k]['windowed'] for k in keys}


def _zp01(items, arms, draws):
    """ZP-01's figures as its own probe gives them on these items (the re-derivation's reference)."""
    dirs = [zp.probe_direction(items, {a: arms[a] for a in ('B', 'D')}, ZONES, h, draws) for h in (0, 1)]
    return {'probe': {'directions': [{'arms': {a: {'kappa': d['arms'][a]['kappa']} for a in ('A', 'B', 'D')}}
                                     for d in dirs]}}


class AnalyseTest(unittest.TestCase):
    def test_ignoring_encoder_reads_context_adds_nothing(self):
        items, arms, win = _arms(0.0)
        np.testing.assert_allclose(arms['S0'], arms['S1'], atol=1e-12)
        got = zc.analyse(items, arms, ZONES, _zp01(items, arms, 30), groups={}, draws=30)
        self.assertEqual(got['reading']['reading'], 'context adds nothing to the probe')

    def test_neighbours_label_gives_the_pass_or_adds_by_its_size(self):
        items, arms, _ = _arms(4.0)
        strong = zc.analyse(items, arms, ZONES, _zp01(items, arms, 30), groups={}, draws=30)
        self.assertEqual(strong['reading']['reading'], 'context recovers the zones')
        items, arms, _ = _arms(1.5)
        weak = zc.analyse(items, arms, ZONES, _zp01(items, arms, 30), groups={}, draws=30)
        self.assertEqual(weak['reading']['reading'], 'context adds, not to the bar')
        for h in weak['halves']:
            self.assertLess(round(h['s1'], 9), 0.40)

    def test_rederivation_stop_fires_on_a_changed_figure_and_same_seed_same_figures(self):
        items, arms, _ = _arms(1.0, n_docs=16)
        ref = _zp01(items, arms, 20)
        one = zc.analyse(items, arms, ZONES, ref, groups={'exact': [i % 2 == 0 for i in range(len(items))]},
                         draws=20)
        two = zc.analyse(items, arms, ZONES, ref, groups={'exact': [i % 2 == 0 for i in range(len(items))]},
                         draws=20)
        self.assertEqual(json.dumps(mz.strip(one), default=float), json.dumps(mz.strip(two), default=float))
        self.assertIn('exact', one['directions'][0]['groups'])
        near = json.loads(json.dumps(ref))
        near['probe']['directions'][1]['arms']['B']['kappa'] += 0.00009
        zc.analyse(items, arms, ZONES, near, groups={}, draws=20)
        for a in ('A', 'B', 'D'):
            bad = json.loads(json.dumps(ref))
            bad['probe']['directions'][0]['arms'][a]['kappa'] += 0.0002
            with self.assertRaises(SystemExit) as cm:
                zc.analyse(items, arms, ZONES, bad, groups={}, draws=20)
            self.assertIn('re-derivation', str(cm.exception))


def _record_root(t):
    rr = t / 'records'
    rr.mkdir()
    (rr / 'zone_context.json').write_text(json.dumps({
        'gate': 'zone_context', 'threshold': 't', 'metric': 'm', 'confirmed_by': 'synthetic test record',
        'confirmed_at': '2026-12-08T00:00:00Z'}))
    return rr


class ReadTest(unittest.TestCase):
    def _loader(self, alpha=1.0):
        docs, items, keys, base = _world(alpha, n_docs=12, per_doc=10)
        return lambda: {'docs': docs, 'items': items, 'keys': keys, 'arms': base, 'zones': ZONES,
                        'results': _zp01(items, base, 10), 'groups': {}, 'counts': {}}

    def test_read_refuses_without_a_record_or_freeze_and_refuses_a_second_run(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            out = t / 'out'
            kw = dict(tokenizer=FakeTok(), encoder=fake_encoder(1.0), zp01=self._loader(), draws=10,
                      checks=lambda *a: None)
            with self.assertRaises(SystemExit) as cm:
                zc.read_stage(t, out, record_root=t / 'none', **kw)
            self.assertIn('refused', str(cm.exception))
            rr = _record_root(t)
            with self.assertRaises(SystemExit) as cm:
                zc.read_stage(t, out, record_root=rr, **kw)
            self.assertIn('freeze', str(cm.exception))
            out.mkdir()
            (out / 'freeze.json').write_text('{}')
            msgs = []
            res = zc.read_stage(t, out, record_root=rr, progress=msgs.append, **kw)
            self.assertIn(res['reading']['reading'], zc.READINGS)
            self.assertTrue(msgs and msgs[0].startswith("zone_context: document 1/12"))
            self.assertTrue((out / 'results.json').exists())
            feats = np.load(out / 'features.npz')
            self.assertEqual(feats['S0'].shape, feats['S1'].shape)
            stored = json.loads((out / 'results.json').read_text())
            self.assertIn('peak_memory_kb', stored)
            self.assertIn('seconds', stored)
            with self.assertRaises(SystemExit) as cm:
                zc.read_stage(t, out, record_root=rr, **kw)
            self.assertIn('one run only', str(cm.exception))


class DraftRecordTest(unittest.TestCase):
    def test_draft_carries_the_bars_and_the_harness_reads_them(self):
        path = zc.HERE / 'preregistration' / 'zone_context.draft.json'
        if not path.exists():
            self.skipTest('draft record not yet written')
        rec = json.loads(path.read_text())
        self.assertEqual(rec['gate'], zc.GATE)
        self.assertNotIn('confirmed_by', rec)
        bars = rec['rules']['bars']
        self.assertEqual((bars['pass_kappa'], bars['pass_margin'], bars['min_gain'], bars['rederivation_tolerance'],
                          bars['differing_max_share']),
                         (zc.PASS_KAPPA, zc.PASS_MARGIN, zc.MIN_GAIN, zc.TOL, zc.DIFFER_MAX))
        self.assertEqual(rec['rules']['context']['token_limit'], zc.LIMIT)
        self.assertEqual(rec['rules']['arms']['model_files'],
                         json.loads((zc.HERE / 'preregistration' / 'zone_probe.json').read_text())
                         ['rules']['arms']['C']['model_files'])
        self.assertIsInstance(rec['rules']['counts']['context_passes'], int)


if __name__ == '__main__':
    unittest.main()
