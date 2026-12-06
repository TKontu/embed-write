"""EP-47 premise work: why MiniMax-M3 fails, on synthetic text only (at most 40 calls).

One-shot diagnosis (D-035 item 5, no hardening). Raw requests to the D-019 endpoint so the failure class
(timeout, HTTP status, rate-limit headers, truncation by the reply budget) is visible; the log keeps counts,
classes, finish reasons, token counts and seconds, never a credential. Called by its own command line::

    python -m experiments.g02_spike_probe --out OUT

Unwired by design; row EP-47.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
import time
import urllib.error
import urllib.request

from experiments import trial_provider as tp

FACTS = ['The pump in hall {i} used {e} kWh in week {w}.', 'Staff in hall {i} logged {n} faults in week {w}.',
         'The meter in hall {i} was read on day {d}.', 'Hall {i} switched to the new valve in week {w}.']


def synthetic_prompt() -> str:
    """A reader-shaped prompt (notes and two drafts) of about the corpus size, all synthetic."""
    notes = '\n'.join('- ' + FACTS[(i + w) % 4].format(i=i, e=100 + 7 * i + w, w=w, n=w + i % 3, d=3 * w + i)
                      for i in range(1, 7) for w in range(1, 6))
    a = ' '.join(f'Hall {i} used less energy after the new valve, as the meter readings for weeks 1 to 5 show.'
                 for i in range(1, 7)) * 3
    b = ' '.join(f'Hall {i} is clearly more efficient now and the change was a success.' for i in range(1, 7)) * 3
    return ('You compare two texts written from the same NOTES. Which text better gives the grounds for its claims '
            '(observations, figures, sources or reasoning that support what it states)? Reply with 1 or 2 only.\n\n'
            f'NOTES:\n{notes}\n\nTEXT 1:\n{a}\n\nTEXT 2:\n{b}\n')


def one(prompt, max_tokens, timeout, key, provider='minimax'):
    host, base, model_id, env = tp.PROVIDERS[provider]
    body = json.dumps({'model': model_id, 'temperature': 0, 'max_tokens': max_tokens,
                       **tp._REASONING_OFF[provider], 'messages': [{'role': 'user', 'content': prompt}]}).encode()
    req = urllib.request.Request(base + '/chat/completions', data=body, headers={
        'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t = time.time()
    rec = {'max_tokens': max_tokens, 'timeout': timeout}
    try:
        with opener.open(req, timeout=timeout) as resp:
            headers = {k.lower(): v for k, v in resp.headers.items() if 'ratelimit' in k.lower() or k.lower() == 'retry-after'}
            data = json.load(resp)
        choice = data['choices'][0]
        content = choice['message'].get('content') or ''
        details = choice['message'].get('reasoning_details') or choice['message'].get('reasoning_content') or ''
        text = tp._THINK.sub('', content).strip()
        usage = data.get('usage') or {}
        rec |= {'outcome': 'reply', 'finish_reason': choice.get('finish_reason'), 'empty': not text,
                'answer_chars': len(text), 'reasoning_chars': len(json.dumps(details)) if details else 0,
                'completion_tokens': usage.get('completion_tokens'), 'prompt_tokens': usage.get('prompt_tokens'),
                'reasoning_tokens': (usage.get('completion_tokens_details') or {}).get('reasoning_tokens'),
                'ratelimit_headers': sorted(headers)}
    except urllib.error.HTTPError as exc:
        rec |= {'outcome': 'http', 'code': exc.code, 'retry_after': exc.headers.get('Retry-After')}
    except (socket.timeout, TimeoutError):
        rec |= {'outcome': 'timeout'}
    except urllib.error.URLError as exc:
        rec |= {'outcome': 'urlerror', 'reason': type(exc.reason).__name__}
    except Exception as exc:  # classes only, never a body
        rec |= {'outcome': 'other', 'class': type(exc).__name__}
    rec['seconds'] = round(time.time() - t, 1)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='python -m experiments.g02_spike_probe')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    key = tp._key('MINIMAX_API_KEY')
    prompt = synthetic_prompt()
    # 10 as EP-43 called (budget 1024, 120 s, 4 workers), 10 with a long timeout, 10 with a large budget, 10 both.
    plan = [(1024, 120)] * 10 + [(1024, 300)] * 10 + [(4096, 120)] * 10 + [(4096, 300)] * 10
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(lambda p: one(prompt, *p, key), plan))
    with (out / 'probe.jsonl').open('w', encoding='utf-8') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')
    summary = {}
    for r in rows:
        k = f"{r['max_tokens']}/{r['timeout']}"
        cls = r['outcome'] if r['outcome'] != 'reply' else (
            'truncated' if r['finish_reason'] == 'length' else 'empty' if r['empty'] else 'ok')
        summary.setdefault(k, {}).setdefault(cls, 0)
        summary[k][cls] += 1
    print(json.dumps({'calls': len(rows), 'by_setting': summary}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
