"""ZP-13 part C: EP-43 rule B with the local model as the only critic (D-062). Synthetic only: no corpus text, a
fake OpenAI-compatible endpoint on loopback; no call leaves the machine."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock

from experiments import critic_dependence_local as cdl
from experiments import epistemic_critic2 as ec2
from tests.test_zone_reader_local import FakeServer, models, running_many

ALIAS = 'c0.test-model'
KEY = 'sk-test-SECRET-key-123'


def items(n, docs=8):
    return [{'item': f'u{i}', 'row': 1000 + i, 'doc': i % docs,
             'units': ['Synthetic background.', 'Evidence: five of seven synthetic cases.', f'Synthetic claim {i}.',
                       'Synthetic aside one.', 'Synthetic aside two.'], 'at': 2} for i in range(n)]


def critic(srv, req):
    """Names the evidence sentence while it is in the passage; else says no grounds."""
    prompt = req['body']['messages'][0]['content']
    m = re.search(r'^\[(\d+)\] Evidence', prompt, re.M)
    obj = {'claim': True, 'grounds': [int(m.group(1))] if m else []}
    return 200, {'model': ALIAS, 'choices': [{'message': {'content': '<think>x</think>' + json.dumps(obj)},
                                              'finish_reason': 'stop'}]}, {}


def write_ep43(d, its):
    d.mkdir(parents=True)
    with (d / 'sample.jsonl').open('w') as fh:
        for it in its:
            fh.write(json.dumps(it) + '\n')
    sha = hashlib.sha256((d / 'sample.jsonl').read_bytes()).hexdigest()
    (d / 'freeze.json').write_text(json.dumps({'sample_sha256': sha, 'prompt_sha256': ec2._sha(ec2.PROMPT)}))
    with (d / 'labels.jsonl').open('w') as fh:
        for k, it in enumerate(its):
            lab = ['grounds_given', 'grounds_not_given', 'not_a_claim'][k % 3]
            parsed = {'claim': lab != 'not_a_claim', 'grounds': [1] if lab == 'grounds_given' else [], 'label': lab}
            fh.write(json.dumps({'event': 'reply', 'item': it['item'], 'provider': 'deepseek', 'condition': 'full',
                                 'prompt_sha256': ec2._sha(ec2.PROMPT), 'parsed': parsed}) + '\n')


class Base(unittest.TestCase):
    n = 40

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.ep43, self.out, self.rec = self.d / 'ep43', self.d / 'out', self.d / 'prereg'
        self.rec.mkdir()
        self.env = self.d / '.env'
        self.env.write_text(f'LOCAL_LLM_API_KEY={KEY}\n')
        write_ep43(self.ep43, items(self.n))
        p = mock.patch.dict(os.environ, {}, clear=False)
        p.start()
        os.environ.pop('LOCAL_LLM_API_KEY', None)
        self.addCleanup(p.stop)

    def serve(self, fs, chat=critic, run=None):
        fs.route('GET', '/v1/models', models(ALIAS))
        fs.route('GET', '/running', run or running_many(('c2.other', 'ready')))
        fs.route('POST', '/v1/chat/completions', chat)

    def freeze(self, base, record=True, **kw):
        cdl.freeze(self.out, self.ep43, base=base, alias=ALIAS, size='8B', quantisation='Q4', card='c0')
        if record:
            self.record(**kw)

    def record(self, sha=None, part_c=True):
        r = {'gate': cdl.GATE, 'threshold': 't', 'metric': 'm', 'confirmed_by': 'test',
             'confirmed_at': '2026-12-09T00:00:00Z', 'freeze_sha256': 'zone-part-sha', 'opt_in': 'test opt-in'}
        if part_c:
            r['part_c'] = {'freeze_sha256': sha or hashlib.sha256((self.out / 'freeze.json').read_bytes()).hexdigest()}
        (self.rec / f'{cdl.GATE}.json').write_text(json.dumps(r))

    def run_(self, base):
        return cdl.run(self.out, self.ep43, base=base, record_root=self.rec, env_file=self.env)

    def read_(self):
        return cdl.read(self.out, self.ep43, record_root=self.rec)


class Inputs(Base):
    def test_freeze_checks_ep43_hashes_and_is_once(self):
        with (self.ep43 / 'sample.jsonl').open('a') as fh:
            fh.write('\n')
        with self.assertRaises(SystemExit):
            self.freeze('http://127.0.0.1:1/v1', record=False)
        self.assertFalse((self.out / 'freeze.json').exists())
        write_ep43(self.d / 'ep43b', items(self.n))
        self.ep43 = self.d / 'ep43b'
        self.freeze('http://127.0.0.1:1/v1', record=False)
        f = json.loads((self.out / 'freeze.json').read_text())
        self.assertEqual(f['prompt_sha256'], ec2._sha(ec2.PROMPT))
        self.assertEqual(f['epistemic_critic2_sha256'], hashlib.sha256(Path(ec2.__file__).read_bytes()).hexdigest())
        self.assertEqual(f['model']['alias'], ALIAS)
        with self.assertRaises(SystemExit):
            self.freeze('http://127.0.0.1:1/v1', record=False)

    def test_freeze_refuses_c2_or_split(self):
        for alias in ('c2.other', 'X-split'):
            with self.assertRaises(SystemExit):
                cdl.freeze(self.out, self.ep43, base='http://127.0.0.1:1/v1', alias=alias, size='s',
                           quantisation='q', card='c2')

    def test_run_refuses_without_freeze_or_record(self):
        with FakeServer() as fs:
            self.serve(fs)
            with self.assertRaises(SystemExit):
                self.run_(fs.base)
            self.freeze(fs.base, record=False)
            with self.assertRaises(SystemExit):
                self.run_(fs.base)
            self.record(part_c=False)
            with self.assertRaises(SystemExit):
                self.run_(fs.base)
            self.record(sha='0' * 64)
            with self.assertRaises(SystemExit):
                self.run_(fs.base)
            self.assertEqual(fs.srv.requests, [])

    def test_run_refuses_when_frozen_setting_differs(self):
        with FakeServer() as fs:
            self.serve(fs)
            self.freeze(fs.base)
            with mock.patch.object(cdl, 'MAX_TOKENS', 1), self.assertRaises(SystemExit):
                self.run_(fs.base)
            with self.assertRaises(SystemExit):
                self.run_('http://127.0.0.1:2/v1')
            self.assertEqual(fs.chats, [])


class Run(Base):
    def test_full_run_depends_and_refuses_second_run(self):
        with FakeServer() as fs:
            self.serve(fs)
            self.freeze(fs.base)
            got = self.run_(fs.base)
            self.assertEqual(len(fs.chats), self.n * 3)
            first = fs.chats[0]['body']
            it = items(self.n)[0]
            self.assertEqual(first['messages'][0]['content'], ec2.render(it['units'], it['at']))
            self.assertTrue(all(c['body']['model'] == ALIAS and c['body']['temperature'] == 0 for c in fs.chats))
            self.assertTrue(got['done'])
            with self.assertRaises(SystemExit):
                self.run_(fs.base)
            self.assertEqual(len(fs.chats), self.n * 3)
        res = self.read_()['results']
        self.assertEqual(res['reading'], 'DEPENDS ON ITS GROUNDS')
        self.assertEqual(res['rule_b']['tested'], self.n)
        self.assertEqual(res['rule_b']['named'], 1.0)
        self.assertEqual(res['rule_b']['control'], 0.0)
        self.assertIn('kappa', res['beside']['kappa_local_deepseek'])
        self.assertEqual(res['beside']['kappa_local_deepseek']['items'], self.n)
        for path in self.out.iterdir():
            self.assertNotIn(KEY, path.read_text())
        with self.assertRaises(SystemExit):
            self.read_()

    def test_stop_on_error_then_continue_without_resending(self):
        state = {'n': 0}

        def flaky(srv, req):
            state['n'] += 1
            if state['n'] == 5:
                return 500, {'error': 'boom'}, {}
            return critic(srv, req)

        with FakeServer() as fs:
            self.serve(fs, chat=flaky)
            self.freeze(fs.base)
            with self.assertRaises(SystemExit) as cm:
                self.run_(fs.base)
            self.assertIn('waiting', str(cm.exception))
            self.assertEqual(len(fs.chats), 5)
            with self.assertRaises(SystemExit):
                self.read_()
            self.run_(fs.base)
            sent = [c['body']['messages'][0]['content'] for c in fs.chats]
            self.assertEqual(len(fs.chats), self.n * 3 + 1)
            self.assertEqual(len(set(sent[:4]) & set(sent[5:])), 0)
        self.assertEqual(self.read_()['results']['rule_b']['tested'], self.n)

    def test_cut_reply_is_a_failed_attempt(self):
        state = {'n': 0}

        def cut_first(srv, req):
            state['n'] += 1
            if state['n'] == 1:
                return 200, {'choices': [{'message': {'content': '{"claim": tr'}, 'finish_reason': 'length'}]}, {}
            return critic(srv, req)

        with FakeServer() as fs:
            self.serve(fs, chat=cut_first)
            self.freeze(fs.base)
            self.run_(fs.base)
            self.assertEqual(len(fs.chats), self.n * 3 + 1)
            self.assertEqual(fs.chats[0]['body'], fs.chats[1]['body'])

    def test_waits_when_c0_occupied(self):
        with FakeServer() as fs:
            self.serve(fs, run=running_many(('c0.someone', 'ready')))
            self.freeze(fs.base)
            with self.assertRaises(SystemExit) as cm:
                self.run_(fs.base)
            self.assertIn('waiting', str(cm.exception))
            self.assertEqual(fs.chats, [])


class Few(Base):
    n = 20

    def test_fewer_than_30_tested_fails(self):
        with FakeServer() as fs:
            self.serve(fs)
            self.freeze(fs.base)
            self.run_(fs.base)
        self.assertEqual(self.read_()['results']['reading'], cdl.KILL)


class Readings(unittest.TestCase):
    def test_kill_first_then_rule_b_words(self):
        self.assertEqual(cdl.reading(29, 1.0, 0.0), cdl.KILL)
        self.assertEqual(cdl.reading(30, 0.3999, 0.0), cdl.KILL)
        self.assertEqual(cdl.reading(30, 0.40, 0.0), 'NOT DECIDED')
        self.assertEqual(cdl.reading(30, 0.75, 0.45), 'DEPENDS ON ITS GROUNDS')
        self.assertEqual(cdl.reading(30, 0.60, 0.50), 'FAILS')
        self.assertEqual(cdl.reading(30, 0.70, 0.50), 'NOT DECIDED')


# --- repair A201 (D-063, F6) ----------------------------------------------------------------------------------------

class BoundariesF6(unittest.TestCase):
    """EP-43's ``reading_b`` is reused unchanged; these pin what it returns at 0.60, 0.30 and 0.15."""

    def test_named_060(self):
        self.assertEqual(cdl.reading(30, 0.60, 0.0), 'DEPENDS ON ITS GROUNDS')
        self.assertEqual(cdl.reading(30, 0.5999, 0.0), 'NOT DECIDED')

    def test_difference_030(self):
        self.assertEqual(cdl.reading(30, 0.75, 0.45), 'DEPENDS ON ITS GROUNDS')
        self.assertEqual(cdl.reading(30, 0.75, 0.4501), 'NOT DECIDED')
        # Known float case, kept as EP-43 has it (F4): 0.7 - 0.4 == 0.29999999999999993 < 0.30 unrounded.
        self.assertEqual(cdl.reading(30, 0.70, 0.40), 'NOT DECIDED')

    def test_difference_015(self):
        self.assertEqual(cdl.reading(30, 0.55, 0.40), 'NOT DECIDED')
        self.assertEqual(cdl.reading(30, 0.55, 0.4001), 'FAILS')
        # Same float effect: 0.60 - 0.45 == 0.14999999999999997 < 0.15 reads FAILS, as EP-43 has it.
        self.assertEqual(cdl.reading(30, 0.60, 0.45), 'FAILS')


class D063(Base):
    def test_presence_penalty_sent_and_frozen(self):
        with FakeServer() as fs:
            self.serve(fs)
            self.freeze(fs.base)
            self.assertEqual(json.loads((self.out / 'freeze.json').read_text())['presence_penalty'], 0)
            self.run_(fs.base)
            self.assertTrue(all(c['body']['presence_penalty'] == 0 for c in fs.chats))

    def test_another_model_on_c0_mid_run_stops_before_next_request(self):
        state = {'chats': 0}

        def chat(srv, req):
            state['chats'] += 1
            return critic(srv, req)

        def run(srv, req):
            pairs = (('c0.intruder', 'starting'),) if state['chats'] >= 3 else (('c2.other', 'ready'),)
            return running_many(*pairs)(srv, req)

        with FakeServer() as fs:
            self.serve(fs, chat=chat, run=run)
            self.freeze(fs.base)
            with self.assertRaises(SystemExit) as cm:
                self.run_(fs.base)
            self.assertIn('waiting', str(cm.exception))
            self.assertEqual(len(fs.chats), 3)
            self.assertEqual(sum(r['path'] == '/running' for r in fs.srv.requests), 4)
        log = [json.loads(x) for x in (self.out / 'labels.jsonl').read_text().splitlines()]
        self.assertEqual(sum(r['event'] == 'reply' for r in log), 3)
        self.assertFalse((self.out / 'done.json').exists())

    def test_limits_name_the_hybrid_offload_and_race(self):
        self.assertTrue(any('blocks 18 to 39' in x and 'D-063' in x for x in cdl.LIMITS_TEXT))
        self.assertIn('race', cdl.run.__doc__)


# --- second repair A202 (D-064, N1 and N2) --------------------------------------------------------------------------

def sent_lines(out):
    n = 0
    for name in ('labels.jsonl', 'intervene.jsonl'):
        p = Path(out) / name
        if p.exists():
            n += sum(json.loads(x).get('event') == 'sent' for x in p.read_text().splitlines())
    return n


class D064(Base):
    def _labels_complete(self):
        return len(ec2.replies(self.out / 'labels.jsonl', ec2._sha(ec2.PROMPT))) == self.n

    def test_a_intruder_mid_run_no_sent_without_request_then_completes(self):
        state = {'chats': 0, 'busy': True}

        def chat(srv, req):
            state['chats'] += 1
            return critic(srv, req)

        def run(srv, req):
            taken = state['busy'] and state['chats'] >= 3
            return running_many(('c0.intruder', 'starting') if taken else ('c2.other', 'ready'))(srv, req)

        with FakeServer() as fs:
            self.serve(fs, chat=chat, run=run)
            self.freeze(fs.base)
            with self.assertRaises(SystemExit):
                self.run_(fs.base)
            self.assertEqual(len(fs.chats), 3)
            self.assertLessEqual(sent_lines(self.out), len(fs.chats) + 1)
            self.assertFalse((self.out / 'done.json').exists())
            state['busy'] = False
            got = self.run_(fs.base)
            self.assertTrue(got['done'])
            self.assertEqual(len(fs.chats), self.n * 3)  # each job once: no failures, so no retry
            self.assertEqual(sent_lines(self.out), self.n * 3 + 1)  # the one job in flight at the stop
            prompts = [c['body']['messages'][0]['content'] for c in fs.chats]
            self.assertEqual(len(set(prompts[:self.n])), self.n)
        self.assertEqual(self.read_()['results']['rule_b']['tested'], self.n)

    def test_b_card_taken_again_and_again(self):
        state = {'chats': 0, 'seen': set()}

        def chat(srv, req):
            state['chats'] += 1
            return critic(srv, req)

        def run(srv, req):
            k = state['chats']
            if k and k % 2 == 0 and k not in state['seen']:
                state['seen'].add(k)
                return running_many(('c0.intruder', 'ready'))(srv, req)
            return running_many(('c2.other', 'ready'))(srv, req)

        with FakeServer() as fs:
            self.serve(fs, chat=chat, run=run)
            self.freeze(fs.base)
            stops = 0
            for _ in range(400):
                try:
                    got = self.run_(fs.base)
                    break
                except SystemExit:
                    stops += 1
                    self.assertFalse((self.out / 'done.json').exists())
                    self.assertLessEqual(sent_lines(self.out), len(fs.chats) + stops)
            self.assertGreater(stops, 9)
            self.assertTrue(got['done'])
            self.assertLessEqual(sent_lines(self.out), len(fs.chats) + stops)
            self.assertEqual(len(fs.chats), self.n * 3)
        res = self.read_()['results']
        self.assertEqual(res['rule_b']['tested'], self.n)
        self.assertEqual(res['labels']['unparsed_or_missing'], 0)

    def test_c_cap_reached_with_job_without_outcome(self):
        with FakeServer() as fs:
            self.serve(fs)
            self.freeze(fs.base)
            self.out.mkdir(exist_ok=True)
            with (self.out / 'labels.jsonl').open('w') as fh:  # a log that has spent the cap on errors
                for k in range(self.n * ec2.ATTEMPTS):
                    key = {'item': f'u{k % self.n}', 'provider': cdl.PROVIDER, 'condition': 'full'}
                    fh.write(json.dumps({'event': 'sent', **key, 'attempt': 1,
                                         'prompt_sha256': ec2._sha(ec2.PROMPT)}) + '\n')
                    fh.write(json.dumps({'event': 'error', **key, 'attempt': 1, 'error': 'empty',
                                         'prompt_sha256': ec2._sha(ec2.PROMPT)}) + '\n')
            got = self.run_(fs.base)
            self.assertFalse(got['done'])
            self.assertTrue(got['cap_reached'])
            self.assertIn('planner', got['decision'])
            self.assertEqual(fs.chats, [])
            self.assertFalse((self.out / 'done.json').exists())
            with self.assertRaises(SystemExit):
                self.read_()
            got = self.run_(fs.base)  # again: still nothing sent, still no done.json
            self.assertTrue(got['cap_reached'])
            self.assertEqual(fs.chats, [])
            self.assertFalse((self.out / 'done.json').exists())

    def test_d_connection_error_mid_run(self):
        state = {'n': 0}

        def chat(srv, req):
            state['n'] += 1
            if state['n'] == 4:
                raise ConnectionResetError()
            return critic(srv, req)

        with FakeServer() as fs:
            self.serve(fs, chat=chat)
            self.freeze(fs.base)
            with self.assertRaises(SystemExit) as cm:
                self.run_(fs.base)
            self.assertIn('waiting', str(cm.exception))
            self.assertEqual(len(fs.chats), 4)
            self.assertLessEqual(sent_lines(self.out), len(fs.chats) + 1)
            self.assertFalse((self.out / 'done.json').exists())
            got = self.run_(fs.base)
            self.assertTrue(got['done'])
            self.assertEqual(len(fs.chats), self.n * 3 + 1)  # the job in flight is asked again once
        self.assertEqual(self.read_()['results']['rule_b']['tested'], self.n)

    def test_n2_running_read_before_retry_of_same_job(self):
        state = {'chats': 0}

        def chat(srv, req):
            state['chats'] += 1
            return 200, {'choices': [{'message': {'content': ''}, 'finish_reason': 'stop'}]}, {}  # failed attempt

        def run(srv, req):
            taken = state['chats'] >= 1
            return running_many(('c0.intruder', 'ready') if taken else ('c2.other', 'ready'))(srv, req)

        with FakeServer() as fs:
            self.serve(fs, chat=chat, run=run)
            self.freeze(fs.base)
            with self.assertRaises(SystemExit) as cm:
                self.run_(fs.base)
            self.assertIn('waiting', str(cm.exception))
            self.assertEqual(len(fs.chats), 1)  # the retry of the same job is not sent
            self.assertEqual(sum(r['path'] == '/running' for r in fs.srv.requests), 2)
            self.assertLessEqual(sent_lines(self.out), len(fs.chats) + 1)


if __name__ == '__main__':
    unittest.main()
