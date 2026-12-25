#!/usr/bin/env python3
"""Unload a llama-swap model once no other lease names it (D-089, amended by D-196). Takes no lease.

Run it as the last step inside the run's own lease, so the card is free the moment the run ends:

    gq run -c llm=gemma-26b -e 40m -n "embed-write <row>" -- bash -c '
      python3 -m experiments.<module> read --model "$GQ_MODEL"; rc=$?
      python3 scripts/llm_unload.py "$GQ_MODEL" --own-leases 1
      exit $rc'

After a run that ended without it (killed, stopped), run it bare: `python3 scripts/llm_unload.py <model>`.
Never wrap it in a `gq run -c llm=...` of its own: a lease taken only to unload holds a card for nothing.

MODEL is a plain name (`gemma-26b`) or the id a lease gave in `$GQ_MODEL` (`c2.gemma-26b`). Every loaded
copy of the model is unloaded, whichever card it is on, but only when `gq status` shows no more leases
(granted or queued) naming it than `--own-leases`. Exit status is 0 unless the arguments are wrong: an
unload that fails is reported on stdout and does not fail the run (D-089).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import urllib.request
from pathlib import Path
from typing import Callable

GQ = '/work/gpuqueue/bin/gq'
ENV_FILE = Path('/work/gpuqueue/.env')
CARD = r'c\d+\.'
LEASE_LINE = re.compile(r'^  \S+  (?:granted|queued)\s+(?P<rest>.*)$', re.M)


def base_name(model: str) -> str:
    """`c2.gemma-26b` -> `gemma-26b`; a plain name is returned unchanged."""
    return re.sub(rf'^{CARD}', '', model.strip())


def count_leases(status: str, base: str) -> int:
    """Granted or queued leases in a `gq status` text whose claims name the model on any card."""
    name = re.escape(base)
    claim = re.compile(rf'(?<!\S)llm=(?:{CARD})?{name}(?:->(?:{CARD})?{name})?(?!\S)')
    return sum(1 for m in LEASE_LINE.finditer(status) if claim.search(m['rest']))


def loaded_ids(running: object, base: str) -> list[str]:
    """llama-swap ids from a `/running` reply that are the model on some card (or unprefixed)."""
    items = running.get('running', []) if isinstance(running, dict) else running
    pat = re.compile(rf'^(?:{CARD})?{re.escape(base)}\Z')
    ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict)
           for m in (it.get('model') or it.get('id'),) if isinstance(m, str) and pat.match(m)]
    return list(dict.fromkeys(ids))


def read_env(path: Path = ENV_FILE) -> dict[str, str]:
    env = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            key, sep, value = line.strip().partition('=')
            if sep and not key.startswith('#'):
                env[key.strip()] = value.strip().strip('"\'')
    for key in ('LLAMASWAP_URL', 'LLAMASWAP_API_KEY'):
        if os.environ.get(key):
            env[key] = os.environ[key]
    return env


def gq_status() -> str:
    done = subprocess.run([GQ, 'status'], capture_output=True, text=True, timeout=60)
    if done.returncode:
        raise RuntimeError(done.stderr.strip() or f'gq status exited with {done.returncode}')
    return done.stdout


def http(method: str, url: str, key: str) -> bytes:
    req = urllib.request.Request(url, method=method, headers={'Authorization': f'Bearer {key}'})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def unload(model: str, own_leases: int = 0, *, status: Callable[[], str] = gq_status,
           call: Callable[[str, str, str], bytes] = http, env: dict[str, str] | None = None) -> str:
    """Do the unload and return the one-line outcome for the run's result record."""
    base = base_name(model)
    try:
        n = count_leases(status(), base)
    except Exception as exc:  # without the lease list we cannot know who still uses the model
        return f'left loaded: gq status unreadable ({type(exc).__name__}: {exc})'
    if n > own_leases:
        return f'left loaded: {n} leases name {base} (own {own_leases})'
    env = read_env() if env is None else env
    url, key = env.get('LLAMASWAP_URL', '').rstrip('/'), env.get('LLAMASWAP_API_KEY', '')
    if not url:
        return 'unload failed: LLAMASWAP_URL not set'
    try:
        ids = loaded_ids(json.loads(call('GET', f'{url}/running', key)), base)
    except Exception:
        ids = [model] if re.match(CARD, model) else []
    if not ids:
        return f'already unloaded: {base}'
    failed = []
    for mid in ids:
        try:
            call('POST', f'{url}/api/models/unload/{mid}', key)
        except Exception as exc:
            failed.append(f'{mid} ({type(exc).__name__})')
    if failed:
        return f'unload failed: {", ".join(failed)}'
    return f'unloaded: {", ".join(ids)}'


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('model', help='plain model name or the $GQ_MODEL id')
    ap.add_argument('--own-leases', type=int, default=0,
                    help='leases of this run that name the model (1 inside its own gq run)')
    args = ap.parse_args(argv)
    if not base_name(args.model) or args.own_leases < 0:
        ap.error('model must be non-empty and --own-leases >= 0')
    print(unload(args.model, args.own_leases))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
