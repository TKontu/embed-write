"""MV-19 analysis CLI. Freeze offline, then label and read once after review (D-074)."""
import argparse
from importlib.util import module_from_spec
import json
from pathlib import Path

from experiments import moves_reader_local as mv18

GATE = 'moves_reader_budget'
OUT = mv18.OUT.with_name('mv19-r313')
ALIAS = 'c0.qwen4-35b-a3b-iq4'


def _private_module(original):
    """Run the pinned source with its own globals, leaving all MV-18 callers untouched."""
    spec = original.__spec__
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Both frozen modules read their settings from module globals. Private instances keep
# the original label loop, card checks, HTTP body builder and read algorithm together.
_reader = _private_module(mv18)
_reader.zrl = _private_module(mv18.zrl)
_reader.GATE = GATE
_reader.zrl.MAX_TOKENS = 16384
_reader.zrl.TIMEOUT = 900


def _check_alias(alias):
    if mv18.zrl.check_alias(alias) != ALIAS:
        raise SystemExit(f'refused: D-074 names only alias {ALIAS}')
    return alias


def _module_sha256():
    return mv18.mz.ec.sha256(__file__)


def _rebuild(root):
    snapshot, jobs, names = mv18._rebuild(root)
    snapshot.update(row='MV-19', reader_sha256=snapshot['module_sha256'],
                    module_sha256=_module_sha256(), alias=ALIAS, base=_reader.BASE,
                    max_tokens=_reader.zrl.MAX_TOKENS, timeout=_reader.zrl.TIMEOUT)
    return snapshot, jobs, names


def _write_once(path, record):
    # MV-18 embeds its row in read's result. Set its identity before the exclusive
    # write, so the file and the value returned by read carry the same row.
    if path.name == 'results.json':
        record['row'] = 'MV-19'
    mv18._write_once(path, record)


_reader.zrl.check_alias = _check_alias
_reader.module_sha256 = _module_sha256
_reader._rebuild = _rebuild
_reader._write_once = _write_once


def freeze(root=mv18.ROOT, out=OUT):
    return _reader.freeze(root, out)


def label(root=mv18.ROOT, out=OUT, record_root=mv18.preregistration.DEFAULT_ROOT, env_file=None):
    return _reader.label(root, out, record_root, env_file)


def read(root=mv18.ROOT, out=OUT, record_root=mv18.preregistration.DEFAULT_ROOT):
    return _reader.read(root, out, record_root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    stages.add_parser('freeze')
    stages.add_parser('label').add_argument('--env-file', type=Path)
    stages.add_parser('read')
    args = parser.parse_args()
    if args.stage == 'label':
        result = label(env_file=args.env_file)
    elif args.stage == 'read':
        result = read()
    else:
        result = freeze()
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
