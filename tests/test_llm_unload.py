"""scripts/llm_unload.py: unload without a lease of its own, only when no other lease names the model.

Offline: `gq status` and llama-swap are fakes, so no test can reach the broker or the gateway.
"""
import importlib.util
import json
import unittest
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / 'scripts' / 'llm_unload.py'
_spec = importlib.util.spec_from_file_location('llm_unload', _PATH)
lu = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lu)

# AGENTS.md's D-089 unload block before D-196, word for word. Closed experiments (MV-130, MV-134, MV-136,
# OOD-08) froze it into their hash-pinned code; their tests compare against this copy, not the live contract.
D089_UNLOAD_BEFORE_D196 = r"""/work/gpuqueue/bin/gq run -c llm=<model id> -e 1m -n "<row/lane> unload" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ <model id>"""

ENV = {'LLAMASWAP_URL': 'http://gateway.invalid:9292/', 'LLAMASWAP_API_KEY': 'k'}


def status(*claims: str) -> str:
    head = f'GPUs:\n  0  RTX 3090\nllama-swap models: none loaded\nLeases ({len(claims)} active):\n'
    rows = [f'  {i:010x}  granted  embed-write/dev        {c}       until 10:00 (1h left)\n'
            f'              note: embed-write mentions llm=gemma-26b in a note\n'
            for i, c in enumerate(claims)]
    return head + ''.join(rows)


class Gateway:
    def __init__(self, running, fail_get=False, fail_post=False):
        self.running, self.fail_get, self.fail_post, self.calls = running, fail_get, fail_post, []

    def __call__(self, method, url, key):
        self.calls.append((method, url))
        if method == 'GET':
            if self.fail_get:
                raise OSError('down')
            return json.dumps(self.running).encode()
        if self.fail_post:
            raise OSError('refused')
        return b'{}'

    def posted(self):
        return [u.rsplit('/', 1)[1] for m, u in self.calls if m == 'POST']


class TestNames(unittest.TestCase):
    def test_base_name_strips_card(self):
        self.assertEqual(lu.base_name('c2.gemma-26b'), 'gemma-26b')
        self.assertEqual(lu.base_name('gemma-26b'), 'gemma-26b')
        self.assertEqual(lu.base_name('qwen3.8-27b-hq'), 'qwen3.8-27b-hq')

    def test_count_matches_plain_prefixed_and_mapped_claims_only(self):
        text = status('llm=gemma-26b', 'llm=gemma-26b->c2.gemma-26b', 'llm=c0.gemma-26b cpu:2',
                      'llm=gemma-26b-long', 'llm=qwen3.8-27b-hq', 'gpu.3090:1')
        self.assertEqual(lu.count_leases(text, 'gemma-26b'), 3)

    def test_count_ignores_notes(self):
        self.assertEqual(lu.count_leases(status('cpu:8'), 'gemma-26b'), 0)

    def test_loaded_ids_any_card(self):
        running = {'running': [{'model': 'c0.gemma-26b'}, {'model': 'c2.gemma-26b'},
                               {'model': 'c2.gemma-26b-x'}, {'id': 'gemma-26b'}]}
        self.assertEqual(lu.loaded_ids(running, 'gemma-26b'), ['c0.gemma-26b', 'c2.gemma-26b', 'gemma-26b'])


class TestUnload(unittest.TestCase):
    def run_unload(self, model, own, text, gw):
        return lu.unload(model, own, status=lambda: text, call=gw, env=ENV)

    def test_own_lease_only_unloads_every_copy(self):
        gw = Gateway({'running': [{'model': 'c2.gemma-26b'}]})
        out = self.run_unload('c2.gemma-26b', 1, status('llm=gemma-26b->c2.gemma-26b'), gw)
        self.assertEqual(out, 'unloaded: c2.gemma-26b')
        self.assertEqual(gw.posted(), ['c2.gemma-26b'])
        self.assertTrue(all(u.startswith('http://gateway.invalid:9292/') for _, u in gw.calls))

    def test_another_lease_keeps_it_loaded(self):
        gw = Gateway({'running': [{'model': 'c2.gemma-26b'}]})
        out = self.run_unload('gemma-26b', 1, status('llm=gemma-26b', 'llm=gemma-26b'), gw)
        self.assertEqual(out, 'left loaded: 2 leases name gemma-26b (own 1)')
        self.assertEqual(gw.calls, [])

    def test_bare_after_run_refuses_while_any_lease_names_it(self):
        gw = Gateway({'running': [{'model': 'c2.gemma-26b'}]})
        self.assertTrue(self.run_unload('gemma-26b', 0, status('llm=gemma-26b'), gw).startswith('left loaded'))
        self.assertEqual(gw.calls, [])

    def test_unreadable_status_never_unloads(self):
        gw = Gateway({'running': [{'model': 'c2.gemma-26b'}]})

        def broken():
            raise RuntimeError('broker down')
        out = lu.unload('gemma-26b', 1, status=broken, call=gw, env=ENV)
        self.assertTrue(out.startswith('left loaded: gq status unreadable'))
        self.assertEqual(gw.calls, [])

    def test_not_loaded(self):
        gw = Gateway({'running': []})
        self.assertEqual(self.run_unload('gemma-26b', 0, status(), gw), 'already unloaded: gemma-26b')
        self.assertEqual(gw.posted(), [])

    def test_running_unreadable_falls_back_to_given_card_id(self):
        gw = Gateway(None, fail_get=True)
        self.assertEqual(self.run_unload('c2.gemma-26b', 0, status(), gw), 'unloaded: c2.gemma-26b')
        gw = Gateway(None, fail_get=True)
        self.assertEqual(self.run_unload('gemma-26b', 0, status(), gw), 'already unloaded: gemma-26b')

    def test_failed_post_is_reported_not_raised(self):
        gw = Gateway({'running': [{'model': 'c0.gemma-26b'}]}, fail_post=True)
        self.assertEqual(self.run_unload('gemma-26b', 0, status(), gw), 'unload failed: c0.gemma-26b (OSError)')

    def test_no_gateway_url(self):
        out = lu.unload('gemma-26b', 0, status=lambda: status(), call=Gateway({}), env={})
        self.assertEqual(out, 'unload failed: LLAMASWAP_URL not set')


class TestContract(unittest.TestCase):
    def test_agents_md_no_longer_leases_to_unload(self):
        agents = (_PATH.parents[1] / 'AGENTS.md').read_text(encoding='utf-8')
        self.assertNotIn(D089_UNLOAD_BEFORE_D196, agents)
        block = agents.split('```sh\n')[1].split('\n```')[0]
        self.assertEqual(block.count('gq run'), 1)
        self.assertIn('scripts/llm_unload.py "$GQ_MODEL" --own-leases 1', block)
        self.assertNotRegex(block, r'llm=c\d+\.')


class TestNoLease(unittest.TestCase):
    def test_script_never_calls_gq_run_or_lease(self):
        src = _PATH.read_text()
        code = src.split('"""', 2)[2]  # the docstring shows how to call it from inside a run
        self.assertNotIn("'run'", code)
        self.assertNotIn("'lease'", code)
        self.assertIn("[GQ, 'status']", code)


if __name__ == '__main__':
    unittest.main()
