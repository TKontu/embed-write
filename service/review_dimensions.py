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
V3_GROUPS = ('agrees', 'disagrees')
V3_TESTS = ('passed', 'failed', 'open')
V4_TESTS = (*V3_TESTS, 'not decided')  # EP-35: version 4 is version 3 with T4 "not decided" (EP-31's reading)
SHA = frozenset('0123456789abcdef')


def groups_of(data):
    return V3_GROUPS if data.get('version') in (3, 4) else GROUPS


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
    if isinstance(data, dict) and type(data.get('version')) is int and data['version'] in (3, 4):
        return validate_v3(data)
    return _validate(data)


def _sha(value, field):
    if not isinstance(value, str) or len(value) != 64 or not set(value) <= SHA:
        _fail(field)


def _share(value, field, nullable=False):
    _number(value, field, nullable=nullable)
    if value is not None and not 0 <= value <= 1:
        _fail(field)


def _count(value, field):
    _number(value, field, True)


def _figure(value, field, keys, required):
    _object(value, field, keys, required)


def validate_v3(data):
    """Results versions 3 (EP-33) and 4 (EP-35; the same fields, T3 and T4 may also read "not decided"): two detectors
    from the frozen version-3 runs. Caller: ``_results``; also ``experiments.epistemic_page_results.check``. Refuses
    anything else; no window figure, no "pole measured", no file without kept sentences."""
    _object(data, 'results', ('version', 'run', 'basis', 'level', 'sample', 'dimensions', 'word_lists', 'parked', 'caveats'),
            ('version', 'run', 'basis', 'level', 'sample', 'dimensions', 'word_lists', 'parked', 'caveats'))
    if type(data['version']) is not int or data['version'] not in (3, 4):
        _fail('version')
    states = V4_TESTS if data['version'] == 4 else V3_TESTS
    _text(data['run'], 'run')
    b = data['basis']
    keys = ('built_by', 'documents', 'sentences', 'sentences_kept', 'reference', 'frame_version', 'lexicon', 'runs', 'page_freeze_sha256')
    _object(b, 'basis', keys, keys)
    _text(b['built_by'], 'basis.built_by')
    if 'LLM-built' not in b['built_by']:
        _fail('basis.built_by')
    for k in ('documents', 'sentences', 'sentences_kept', 'reference', 'frame_version', 'lexicon'):
        _count(b[k], 'basis.' + k)
    if b['frame_version'] != 3:
        _fail('basis.frame_version')
    if not 0 < b['sentences_kept'] <= b['sentences']:
        _fail('basis.sentences_kept')
    _sha(b['page_freeze_sha256'], 'basis.page_freeze_sha256')
    _list(b['runs'], 'basis.runs')
    if len(b['runs']) != 2:
        _fail('basis.runs')
    for r in b['runs']:
        _object(r, 'basis.runs', ('run', 'freeze_sha256'), ('run', 'freeze_sha256'))
        _text(r['run'], 'basis.runs.run')
        _sha(r['freeze_sha256'], 'basis.runs.freeze_sha256')
    if len({r['run'] for r in b['runs']}) != 2 or len({r['freeze_sha256'] for r in b['runs']}) != 2:
        _fail('basis.runs')
    lv = data['level']
    _object(lv, 'level', ('rule', 'provisional', 'confirmed_in', 'note'), ('rule', 'provisional', 'confirmed_in', 'note'))
    for k in ('rule', 'confirmed_in', 'note'):
        _text(lv[k], 'level.' + k)
    if lv['provisional'] is not True:
        _fail('level.provisional')
    sm = data['sample']
    _object(sm, 'sample', ('seed', 'agrees', 'disagrees', 'per_document', 'rule'), ('seed', 'agrees', 'disagrees', 'per_document', 'rule'))
    for k in ('seed', 'agrees', 'disagrees', 'per_document'):
        _count(sm[k], 'sample.' + k)
    _text(sm['rule'], 'sample.rule')
    dims = data['dimensions']
    _list(dims, 'dimensions')
    if not 1 <= len(dims) <= 2:
        _fail('dimensions')
    ids, seen = set(), set()
    for i, d in enumerate(dims):
        f = f'dimensions[{i}]'
        req = ('id', 'name', 'pole_high', 'pole_low', 'definition', 'outcome', 'outcome_provisional', 'outcome_reason', 't1', 't2',
               't3', 't4', 'fires_on', 'level_removal', 'candidates', 'examples')
        _object(d, f, req, req)
        for k in ('id', 'name', 'pole_high', 'pole_low', 'definition', 'outcome_reason'):
            _text(d[k], f + '.' + k)
        if d['id'] in ids:
            _fail(f + '.id')
        ids.add(d['id'])
        if d['outcome'] not in OUTCOMES[:2]:
            _fail(f + '.outcome')
        if type(d['outcome_provisional']) is not bool:
            _fail(f + '.outcome_provisional')
        t1 = d['t1']
        _object(t1, f + '.t1', ('raw', 'lowest_rival', 'pass'), ('raw', 'lowest_rival', 'pass'))
        _object(t1['raw'], f + '.t1.raw', ('auc', 'ci', 'n', 'n_reference'), ('auc', 'ci', 'n', 'n_reference'))
        _share(t1['raw']['auc'], f + '.t1.raw.auc')
        _list(t1['raw']['ci'], f + '.t1.raw.ci')
        if len(t1['raw']['ci']) != 2:
            _fail(f + '.t1.raw.ci')
        for n in t1['raw']['ci']:
            _share(n, f + '.t1.raw.ci')
        if t1['raw']['ci'][0] > t1['raw']['ci'][1]:
            _fail(f + '.t1.raw.ci')
        if not t1['raw']['ci'][0] <= t1['raw']['auc'] <= t1['raw']['ci'][1]:
            _fail(f + '.t1.raw.auc')
        _count(t1['raw']['n'], f + '.t1.raw.n')
        _count(t1['raw']['n_reference'], f + '.t1.raw.n_reference')
        low = t1['lowest_rival']
        _object(low, f + '.t1.lowest_rival', ('auc', 'rival', 'form'), ('auc', 'rival', 'form'))
        _share(low['auc'], f + '.t1.lowest_rival.auc')
        _text(low['rival'], f + '.t1.lowest_rival.rival')
        if low['form'] not in ('matched', 'removed'):
            _fail(f + '.t1.lowest_rival.form')
        if type(t1['pass']) is not bool:
            _fail(f + '.t1.pass')
        t2 = d['t2']
        _object(t2, f + '.t2', ('pass', 'answer', 'not_distinct_in', 'undecided_in'), ('pass', 'answer', 'not_distinct_in', 'undecided_in'))
        if type(t2['pass']) is not bool:
            _fail(f + '.t2.pass')
        _text(t2['answer'], f + '.t2.answer')
        for k in ('not_distinct_in', 'undecided_in'):
            _list(t2[k], f + '.t2.' + k)
            if len(t2[k]) > 12:
                _fail(f + '.t2.' + k)
            for x in t2[k]:
                _text(x, f + '.t2.' + k)
        for t in ('t3', 't4'):
            _object(d[t], f + '.' + t, ('state', 'basis'), ('state', 'basis'))
            if d[t]['state'] not in states:
                _fail(f + '.' + t + '.state')
            _text(d[t]['basis'], f + '.' + t + '.basis')
        if (d['outcome'] == 'score') != (t1['pass'] and t2['pass'] and d['t3']['state'] == 'passed') or not (t1['pass'] and t2['pass']):
            _fail(f + '.outcome')
        fo = d['fires_on']
        keys = ('families', 'marked', 'kept', 'coverage_dimension', 'coverage_any')
        _object(fo, f + '.fires_on', keys, keys)
        _count(fo['marked'], f + '.fires_on.marked')
        _count(fo['kept'], f + '.fires_on.kept')
        _share(fo['coverage_dimension'], f + '.fires_on.coverage_dimension')
        _share(fo['coverage_any'], f + '.fires_on.coverage_any')
        if fo['kept'] != b['sentences_kept']:
            _fail(f + '.fires_on.kept')
        if fo['marked'] > fo['kept']:
            _fail(f + '.fires_on.marked')
        if t1['raw']['n'] != fo['marked']:
            _fail(f + '.t1.raw.n')
        _list(fo['families'], f + '.fires_on.families')
        if not 1 <= len(fo['families']) <= 12:
            _fail(f + '.fires_on.families')
        names = []
        for x in fo['families']:
            _object(x, f + '.fires_on.families', ('family', 'marked'), ('family', 'marked'))
            _text(x['family'], f + '.fires_on.families.family')
            _count(x['marked'], f + '.fires_on.families.marked')
            names.append(x['family'])
        lr = d['level_removal']
        _object(lr, f + '.level_removal', ('families', 'all', 'no_level'), ('families', 'all', 'no_level'))
        _count(lr['no_level'], f + '.level_removal.no_level')
        _list(lr['families'], f + '.level_removal.families')
        if [x.get('family') if isinstance(x, dict) else None for x in lr['families']] != names:
            _fail(f + '.level_removal.families')
        for x in [*lr['families'], lr['all']]:
            keys = ('family', 'marked', 'removed', 'removed_share') if x is not lr['all'] else ('marked', 'removed', 'removed_share')
            _object(x, f + '.level_removal', keys, keys)
            _count(x['marked'], f + '.level_removal.marked')
            _count(x['removed'], f + '.level_removal.removed')
            _share(x['removed_share'], f + '.level_removal.removed_share', nullable=True)
            if x['removed'] > x['marked']:
                _fail(f + '.level_removal.removed')
            if x['removed_share'] != (round(x['removed'] / x['marked'], 4) if x['marked'] else None):
                _fail(f + '.level_removal.removed_share')
        if lr['all']['marked'] != fo['marked']:
            _fail(f + '.level_removal.all.marked')
        if [x['marked'] for x in lr['families']] != [x['marked'] for x in fo['families']]:
            _fail(f + '.level_removal.families.marked')
        _numbers(d['candidates'], f + '.candidates', V3_GROUPS, V3_GROUPS)
        _list(d['examples'], f + '.examples')
        if len(d['examples']) > 40:
            _fail(f + '.examples')
        for j, e in enumerate(d['examples']):
            p = f + f'.examples[{j}]'
            keys = ('kind', 'text', 'context_before', 'context_after', 'families', 'marker_hits', 'direction_score', 'document_level')
            _object(e, p, keys, keys)
            if e['kind'] not in V3_GROUPS:
                _fail(p + '.kind')
            _text(e['text'], p + '.text')
            if len(e['text']) > 2000:
                _fail(p + '.text')
            for k in ('context_before', 'context_after'):
                _text(e[k], p + '.' + k, False)
                if len(e[k]) > 4000:
                    _fail(p + '.' + k)
            for k in ('families', 'marker_hits'):
                _list(e[k], p + '.' + k)
                if not e[k] or len(e[k]) > 20:
                    _fail(p + '.' + k)
                for x in e[k]:
                    _text(x, p + '.' + k)
            if any(x not in names for x in e['families']):
                _fail(p + '.families')
            _number(e['direction_score'], p + '.direction_score')
            _number(e['document_level'], p + '.document_level')
            if (e['direction_score'] >= e['document_level']) != (e['kind'] == 'agrees'):
                _fail(p + '.kind')
            key = ' '.join(e['text'].split())
            if key in seen:
                _fail(p + '.text repeated on the page')
            seen.add(key)
    for k, status in (('word_lists', ('t1_raw', 't2_pass', 't2_answer')), ('parked', ())):
        _list(data[k], k)
        if len(data[k]) > 6:
            _fail(k)
        for x in data[k]:
            keys = ('id', 'name', 'status', *status)
            _object(x, k, keys, keys)
            for t in ('id', 'name', 'status', *(('t2_answer',) if status else ())):
                _text(x[t], k + '.' + t)
            if status:
                _object(x['t1_raw'], k + '.t1_raw', ('auc', 'ci', 'n'), ('auc', 'ci', 'n'))
                _share(x['t1_raw']['auc'], k + '.t1_raw.auc')
                _list(x['t1_raw']['ci'], k + '.t1_raw.ci')
                if len(x['t1_raw']['ci']) != 2:
                    _fail(k + '.t1_raw.ci')
                for n in x['t1_raw']['ci']:
                    _share(n, k + '.t1_raw.ci')
                if not x['t1_raw']['ci'][0] <= x['t1_raw']['auc'] <= x['t1_raw']['ci'][1]:
                    _fail(k + '.t1_raw.auc')
                _count(x['t1_raw']['n'], k + '.t1_raw.n')
                if type(x['t2_pass']) is not bool:
                    _fail(k + '.t2_pass')
    _list(data['caveats'], 'caveats')
    if len(data['caveats']) > 20:
        _fail('caveats')
    for line in data['caveats']:
        _text(line, 'caveats')
    return data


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


def build(root, page, results, *, lean=False):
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
    if lean and (root / 'pages' / (page + '.html')).exists():
        raise Refusal('lean: use a new page name; existing pages are preserved')
    data = _results(results)
    if lean and data['version'] not in (3, 4):
        raise Refusal('lean: requires results version 3 or 4')
    blob = json.dumps(dict(results=data, results_sha256=_fingerprint(data), page=page), ensure_ascii=False)
    blob = blob.replace('&', '\\u0026').replace('<', '\\u003c').replace('>', '\\u003e')
    shell = (ASSETS / 'dimensions.html').read_text()
    script = (ASSETS / 'dimensions.js').read_text()
    # Keep the original page bytes stable: the opt-in extension is never embedded
    # in the existing layout. Both variants use the same validated results/ticks.
    script, _, extension = script.partition('// EP-36 lean extension\n')
    if lean:
        script = script.removesuffix('start();\n') + extension + '\nstart();\n'
    html = shell.replace('/*SCRIPT*/', script).replace('/*DATA*/', 'const initial=' + blob + ';')
    try:
        _register(root, {page: ('Measured epistemic dimensions' + (' (lean)' if lean else ''), html)})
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
    kinds = groups_of(data)
    valid = {f'{i}:{j}' for i, d in enumerate(data['dimensions']) for j, _ in enumerate(d['examples'])}
    if not isinstance(ticks, dict) or any(k not in valid or v not in CHOICES for k, v in ticks.items()):
        _fail('answers.ticks')
    if not isinstance(comments, dict) or any(k not in {str(i) for i in range(len(data['dimensions']))} or not isinstance(v, str) for k, v in comments.items()):
        _fail('answers.comments')
    report = []
    for i, d in enumerate(data['dimensions']):
        groups = {g: dict.fromkeys((*CHOICES, 'unanswered'), 0) for g in kinds}
        for j, e in enumerate(d['examples']):
            groups[e['kind']][ticks.get(f'{i}:{j}', 'unanswered')] += 1
        report.append(dict(dimension=i + 1, groups=groups, comment_exists=bool(comments.get(str(i), '').strip())))
    return dict(dimensions=report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('build','summary'):
        p = commands.add_parser(name)
        if name == 'build':
            p.add_argument('--lean', action='store_true', help='fold details on a new detector page')
        p.add_argument('--page', required=True)
        p.add_argument('--results', required=True)
        p.add_argument('--root' if name == 'build' else '--answers', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'build':
            print(f'dimensions: {build(args.root, args.page, args.results, lean=args.lean)}')
        else:
            print(json.dumps(summary(args.answers, args.page, args.results)))
    except Refusal as exc:
        parser.exit(2, f'dimensions refused: {exc}\n')
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        parser.exit(2, 'dimensions refused: input or review root invalid\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
