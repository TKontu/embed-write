"""Bounded private dimensions pages; production callers are the operator build/summary CLIs."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

from service.review_calibration import Refusal, _page_name, _root
from service.review_pages import ASSETS, _register

LIMIT = 2 * 1024 * 1024
UNITS = ('clause', 'sentence', 'window2', 'window3')
GROUPS = ('both_high', 'both_low', 'disagree', 'free_high', 'free_low')
CHOICES = ('fits', 'does not fit', 'unsure')
OUTCOMES = ('detector', 'score', 'marker score only (word list)', 'parked')


def _fail(field):
    raise Refusal(f'{field}: missing or invalid')


def _read(path, field, limit=LIMIT):
    try:
        with Path(path).open('rb') as stream:
            raw = stream.read(limit + 1)
        if len(raw) > limit:
            raise Refusal(f'{field}: exceeds {limit // (1024 * 1024)} MiB')
        return json.loads(raw)
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        if isinstance(exc, Refusal):
            raise
        _fail(field)


def _object(value, field, allowed, required=()):
    if not isinstance(value, dict):
        _fail(field)
    if value.keys() - set(allowed):
        _fail(field + '.unknown_field')
    for key in required:
        if key not in value:
            _fail(field + '.' + key)


def _text(value, field, nonempty=True):
    if not isinstance(value, str) or (nonempty and not value.strip()):
        _fail(field)


def _number(value, field, count=False, nullable=False):
    if nullable and value is None:
        return
    if type(value) not in (int, float):
        _fail(field)
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite or (count and (type(value) is not int or value < 0)):
        _fail(field)


def _numbers(obj, field, keys, counts=(), nullable=False):
    _object(obj, field, keys)
    for key, value in obj.items():
        _number(value, field + '.' + key, key in counts, nullable=nullable)


def _strings(obj, field, keys):
    for key in keys:
        if key in obj:
            _text(obj[key], field + '.' + key, False)


def _list(value, field):
    if not isinstance(value, list):
        _fail(field)


def _results(path):
    data = _read(path, 'results')
    if isinstance(data, dict) and type(data.get('version')) is int and data['version'] == 2:
        from experiments.epistemic_results import check
        # Optional per-dimension outcome (D-029). Validated here, not in the frozen v2 checker,
        # so the code identity of earlier freezes is unchanged.
        plain = copy.deepcopy(data)
        for d in plain.get('dimensions', []) if isinstance(plain.get('dimensions'), list) else []:
            if isinstance(d, dict) and 'outcome' in d:
                if d.pop('outcome') not in OUTCOMES:
                    raise Refusal('results: dimension outcome must be one of ' + ', '.join(OUTCOMES))
        try:
            check(plain)
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
            raise Refusal('results: invalid version 2 file') from None
        # Reuse the page's bounded text/number checks on the shared display fields.
        # The complete v2 file is still embedded and fingerprinted unchanged.
        legacy = copy.deepcopy(data)
        def keep(node, fields):
            return {k: v for k, v in node.items() if k in fields}
        legacy = keep(legacy, ('run', 'basis', 'dimensions', 'unit_comparison', 'dimension_overlap', 'position', 'caveats'))
        legacy['version'] = 1
        legacy['basis'] = keep(legacy['basis'], ('documents', 'built_by', 'embedder', 'units', 'pairs'))
        legacy['basis']['pairs'] = keep(legacy['basis']['pairs'], ('writers', 'per_dimension'))
        for d in legacy['dimensions']:
            for k in ('shape', 'shape_reason', 'example_groups', 'outcome', 'not_defined'):
                d.pop(k, None)
            for unit, stats in d['units'].items():
                d['units'][unit] = keep(stats, ('n', 'marker_coverage', 'agreement', 'stability'))
                d['units'][unit]['agreement'] = keep(stats['agreement'], ('spearman', 'ci', 'null', 'docs_positive_share'))
                d['units'][unit]['stability'] = keep(stats['stability'], ('split_half_min', 'between_writers_min'))
            d['examples'] = [keep(e, ('kind', 'unit', 'text', 'context_before', 'context_after', 'marker_score', 'direction_score', 'marker_hits', 'area')) for e in d['examples']]
        legacy['unit_comparison'] = keep(legacy['unit_comparison'], ('favoured', 'rows', 'note'))
        legacy['unit_comparison']['rows'] = [keep(r, ('unit', 'agreement', 'stability', 'coherence')) for r in legacy['unit_comparison']['rows']]
        legacy['dimension_overlap'] = keep(legacy['dimension_overlap'], ('ids', 'cosine'))
        if any(v is None for v in legacy['position'].values()):
            legacy.pop('position')
        _validate(legacy)
        return data
    return _validate(data)


def _validate(data):
    _object(data, 'results', ('version','run','basis','dimensions','unit_comparison','dimension_overlap','position','caveats'), ('version','run','basis','dimensions'))
    if type(data['version']) is not int or data['version'] != 1:
        _fail('version')
    _text(data['run'], 'run')
    basis = data['basis']
    _object(basis, 'basis', ('documents','built_by','embedder','units','pairs'), ('documents','built_by'))
    _number(basis['documents'], 'basis.documents', True)
    _text(basis['built_by'], 'basis.built_by')
    _strings(basis, 'basis', ('embedder',))
    if 'units' in basis:
        _numbers(basis['units'], 'basis.units', UNITS, UNITS)
    if 'pairs' in basis:
        _numbers(basis['pairs'], 'basis.pairs', ('writers','per_dimension'), ('writers','per_dimension'))
    dims = data['dimensions']
    _list(dims, 'dimensions')
    if not 1 <= len(dims) <= 12:
        _fail('dimensions')
    ids = set()
    for i, d in enumerate(dims):
        f = f'dimensions[{i}]'
        required = ('id','name','pole_high','pole_low','definition','units','examples')
        _object(d, f, (*required,'markers','heldout_pairs'), required)
        for key in required[:5]:
            _text(d[key], f + '.' + key)
        if d['id'] in ids:
            _fail(f + '.id')
        ids.add(d['id'])
        _strings(d, f, ('markers',))
        _object(d['units'], f + '.units', UNITS)
        if not d['units']:
            _fail(f + '.units')
        for unit, stats in d['units'].items():
            p = f + '.units.' + unit
            _object(stats, p, ('n','agreement','stability','marker_coverage'))
            for k in ('n','marker_coverage'):
                if k in stats:
                    _number(stats[k], p + '.' + k, k == 'n')
            if 'agreement' in stats:
                a = stats['agreement']
                _object(a, p + '.agreement', ('spearman','ci','null','docs_positive_share'))
                for k, v in a.items():
                    if k == 'ci':
                        if v is None:
                            continue
                        _list(v, p + '.agreement.ci')
                        if len(v) != 2:
                            _fail(p + '.agreement.ci')
                        for n in v:
                            _number(n, p + '.agreement.ci', nullable=True)
                        if all(n is not None for n in v) and v[0] > v[1]:
                            _fail(p + '.agreement.ci')
                    else:
                        _number(v, p + '.agreement.' + k, nullable=True)
            if 'stability' in stats:
                _numbers(stats['stability'], p + '.stability', ('split_half_min','between_writers_min'), nullable=True)
        if 'heldout_pairs' in d:
            _numbers(d['heldout_pairs'], f + '.heldout_pairs', ('direction','markers','marker_ties'))
        _list(d['examples'], f + '.examples')
        if len(d['examples']) > 60:
            _fail(f + '.examples')
        for j, e in enumerate(d['examples']):
            p = f + f'.examples[{j}]'
            _object(e, p, ('kind','unit','text','context_before','context_after','marker_score','direction_score','marker_hits','area'), ('kind','text'))
            if e['kind'] not in GROUPS:
                _fail(p + '.kind')
            _strings(e, p, ('text','context_before','context_after','area'))
            if len(e['text']) > 2000:
                _fail(p + '.text')
            if 'unit' in e and e['unit'] not in UNITS:
                _fail(p + '.unit')
            for k in ('marker_score','direction_score'):
                if k in e:
                    _number(e[k], p + '.' + k)
            if 'marker_hits' in e:
                _list(e['marker_hits'], p + '.marker_hits')
                for hit in e['marker_hits']:
                    _text(hit, p + '.marker_hits', False)
    if 'unit_comparison' in data:
        c = data['unit_comparison']
        _object(c, 'unit_comparison', ('favoured','rows','note'))
        if c.get('favoured') is not None and c['favoured'] not in UNITS:
            _fail('unit_comparison.favoured')
        _strings(c, 'unit_comparison', ('note',))
        if 'rows' in c:
            _list(c['rows'], 'unit_comparison.rows')
            for row in c['rows']:
                _object(row, 'unit_comparison.rows', ('unit','agreement','stability','coherence'), ('unit',))
                if row['unit'] not in UNITS:
                    _fail('unit_comparison.rows.unit')
                for key in ('agreement','stability','coherence'):
                    if key in row:
                        _number(row[key], 'unit_comparison.rows.' + key, nullable=True)
    if 'dimension_overlap' in data:
        o = data['dimension_overlap']
        _object(o, 'dimension_overlap', ('ids','cosine'))
        if 'ids' in o:
            _list(o['ids'], 'dimension_overlap.ids')
            if any(not isinstance(x, str) or x not in ids for x in o['ids']) or len(set(o['ids'])) != len(o['ids']):
                _fail('dimension_overlap.ids')
        if 'cosine' in o:
            _list(o['cosine'], 'dimension_overlap.cosine')
            if 'ids' not in o or len(o['cosine']) != len(o['ids']):
                _fail('dimension_overlap.cosine')
            for row in o['cosine']:
                _list(row, 'dimension_overlap.cosine')
                if len(row) != len(o['ids']):
                    _fail('dimension_overlap.cosine')
                for n in row:
                    _number(n, 'dimension_overlap.cosine')
    if 'position' in data:
        _numbers(data['position'], 'position', ('r2','r2_shuffled'))
    if 'caveats' in data:
        _list(data['caveats'], 'caveats')
        for line in data['caveats']:
            _text(line, 'caveats', False)
    return data


def _fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def build(root, page, results):
    """Operator CLI: validate, embed, atomically register; never manage the server."""
    root = Path(root).resolve()
    _root(root, 'review root')
    _page_name(page)
    if (root / 'answers.json').exists():
        saved = _read(root / 'answers.json', 'answers', 4 * LIMIT)
        if not isinstance(saved, dict):
            _fail('answers')
        if page in saved:
            raise Refusal('answers: saved answers already exist; use a new page name')
    data = _results(results)
    blob = json.dumps(dict(results=data, results_sha256=_fingerprint(data), page=page), ensure_ascii=False)
    blob = blob.replace('&', '\\u0026').replace('<', '\\u003c').replace('>', '\\u003e')
    shell = (ASSETS / 'dimensions.html').read_text()
    script = (ASSETS / 'dimensions.js').read_text()
    html = shell.replace('/*SCRIPT*/', script).replace('/*DATA*/', 'const initial=' + blob + ';')
    try:
        _register(root, {page: ('Measured epistemic dimensions', html)})
    except ValueError:
        raise Refusal('review root: invalid registry or page exceeds 4 MiB') from None
    return len(data['dimensions'])


def summary(answers, page, results):
    """Operator CLI: counts only; ordinal dimensions avoid printing input prose."""
    _page_name(page)
    data = _results(results)
    saved = _read(answers, 'answers', 4 * LIMIT)
    if not isinstance(saved, dict):
        _fail('answers')
    answer = saved.get(page, {})
    if not isinstance(answer, dict):
        _fail('answers.page')
    if answer and (answer.get('version') != 1 or answer.get('results_sha256') != _fingerprint(data)):
        _fail('answers.results_sha256')
    ticks, comments = answer.get('ticks', {}), answer.get('comments', {})
    valid = {f'{i}:{j}' for i, d in enumerate(data['dimensions']) for j, _ in enumerate(d['examples'])}
    if not isinstance(ticks, dict) or any(k not in valid or v not in CHOICES for k, v in ticks.items()):
        _fail('answers.ticks')
    if not isinstance(comments, dict) or any(k not in {str(i) for i in range(len(data['dimensions']))} or not isinstance(v, str) for k, v in comments.items()):
        _fail('answers.comments')
    report = []
    for i, d in enumerate(data['dimensions']):
        groups = {g: dict.fromkeys((*CHOICES, 'unanswered'), 0) for g in GROUPS}
        for j, e in enumerate(d['examples']):
            groups[e['kind']][ticks.get(f'{i}:{j}', 'unanswered')] += 1
        report.append(dict(dimension=i + 1, groups=groups, comment_exists=bool(comments.get(str(i), '').strip())))
    return dict(dimensions=report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('build','summary'):
        p = commands.add_parser(name)
        p.add_argument('--page', required=True)
        p.add_argument('--results', required=True)
        p.add_argument('--root' if name == 'build' else '--answers', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'build':
            print(f'dimensions: {build(args.root, args.page, args.results)}')
        else:
            print(json.dumps(summary(args.answers, args.page, args.results)))
    except Refusal as exc:
        parser.exit(2, f'dimensions refused: {exc}\n')
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        parser.exit(2, 'dimensions refused: input or review root invalid\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
