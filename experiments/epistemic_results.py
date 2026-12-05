"""Results file of the epistemic dimensions, version 2 (EP-09): shape and checker.

Callers: ``experiments.epistemic_dims.run`` checks what it writes; the operator page reads the file.
The real file is private (it holds corpus sentences). ``experiments/data/epistemic_results_v2_example.json``
has the same shape with synthetic text and stub scores and passes the same ``check``.

EP-15 and EP-18 changed nothing about the fields: ``dimensions`` may hold six entries instead of
five (``attribution_frame`` and ``stance_other_own`` in place of ``attributed_own``), and a run may cover
only some of the unit types. ``basis.units`` names the ones it covers; every ``units`` object then has
exactly these, and ``unit_comparison.rows`` at least these (EP-18). ``position`` is null where a run did not compute it, and
``provisional_splits`` is empty where a run made none.

Version 2 is version 1 plus the fields marked +. Every AUC is turned so that higher is better and
0.5 is no separation: "the share of (first, second) unit pairs in which the first scores higher".
A figure that is not defined is ``null`` and the same object then has a ``not_defined`` string that
says why. Intervals ``ci`` are ``[low, high]`` (95 %, whole documents resampled) or ``null``.

    version      2
    run          run id
    basis        documents, embedder, built_by, units {unit: count after deduplication},
                 + duplicates_removed {unit: count}, pairs {writers, + seeds, per_dimension (fewest)}
    dimensions[] id, name, pole_high, pole_low, definition, markers (plain words)
      + shape    two_sided | one_sided_high | one_sided_low | not_distinct  (sentence units)
      + outcome   optional: detector | score | marker score only (word list) | parked
      + shape_reason   the figures behind it, in words
      units {the types in basis.units, of clause, sentence, window2, window3}:
        n, marker_coverage, + marked_high, marked_low, marker_free (counts)
        agreement  spearman, ci, null (mean absolute value over shuffled-pole directions: a floor, not
                   chance), docs_positive_share, + marked_only, marked_only_ci (units with a marker),
                   within_document (median), lowest_area,
                   + null_signed {mean, ci, draws} (shuffled poles: the signed distribution),
                   + random_floor {mean, ci, draws} (random unit vectors)
        stability  split_half_min, between_writers_min, + between_writers_median,
                   between_seeds_min, between_seeds_median
        + poles    {high_vs_free, free_vs_low, high_vs_low}: auc, ci, n, n_reference, lowest_area,
                   lowest_document (both groups with 30 units or more), documents_counted,
                   within_document
        + margin   own, largest_other, other (dimension id), value (own - |largest_other|), ci
      heldout_pairs    direction, markers, marker_ties
      + example_groups {both_high, both_low, disagree, free_high, free_low}:
                   pole (high | low | null for disagree), pole_measured (false: the run could not
                   measure this pole, so do not present the group as examples of it; null for
                   disagree), shown, candidates
      examples[]   kind (a key of example_groups), unit, text, context_before, context_after,
                   marker_score, + high_score, low_score (evidence for each pole alone, 0 to 1),
                   direction_score (z), marker_hits, area
    + provisional_splits[]   empty unless inferred_observed is not_distinct; then the two candidate
                   directions reasoned_conclusion and recorded_observation, if the run made them: id, name, definition,
                   pairs, shape, shape_reason, units (as above; the low pole is not defined)
    unit_comparison  favoured (unit or null), note, rows[] {unit, + marked_agreement, pole_auc, agreement,
                   stability, coherence}; ``note`` says which measures decide and on what sentences. Since
                   EP-18 the rows may name unit types that ``basis.units`` does not: the comparison has its
                   own sentences, the other figures are over all units of the types in ``basis.units``
    dimension_overlap  ids, cosine (between directions), + score_correlation (Spearman between the
                   direction scores of the sentence units)
    + cross_agreement  ids, spearman: row = marker scores of a dimension, column = direction scores of a
                   dimension, sentence units; the diagonal is each dimension's own agreement
    position     r2, r2_shuffled
    caveats[]    sentences
"""
from __future__ import annotations

from pathlib import Path

from experiments.epistemic_examples import KINDS, PER_GROUP
from experiments.epistemic_markers import AXES, DIMENSIONS
from experiments.epistemic_units import TYPES

EXAMPLE = Path(__file__).resolve().parent / 'data' / 'epistemic_results_v2_example.json'
SHAPES = ('two_sided', 'one_sided_high', 'one_sided_low', 'not_distinct')
POLES = ('high_vs_free', 'free_vs_low', 'high_vs_low')
SPLITS = ('reasoned_conclusion', 'recorded_observation')

_UNIT = {'n', 'marker_coverage', 'marked_high', 'marked_low', 'marker_free', 'agreement', 'stability',
         'poles', 'margin'}
_AGREEMENT = {'spearman', 'ci', 'null', 'docs_positive_share', 'marked_only', 'marked_only_ci',
              'within_document', 'lowest_area', 'null_signed', 'random_floor'}
_STABILITY = {'split_half_min', 'between_writers_min', 'between_writers_median', 'between_seeds_min',
              'between_seeds_median'}
_POLE = {'auc', 'ci', 'n', 'n_reference', 'lowest_area', 'lowest_document', 'documents_counted',
         'within_document'}
_EXAMPLE = {'kind', 'unit', 'text', 'context_before', 'context_after', 'marker_score', 'high_score',
            'low_score', 'direction_score', 'marker_hits', 'area'}
_TOP = {'version', 'run', 'basis', 'dimensions', 'provisional_splits', 'unit_comparison',
        'dimension_overlap', 'cross_agreement', 'position', 'caveats'}

REASONS = {
    'lowest_document': 'no document has 30 units in both groups',
    'lowest_area': 'no area has enough units in both groups',
    'coherence': 'a clause has no smaller member',
    'favoured': 'the rule fixed before the run does not separate the unit types',
    'pole': 'the group shows disagreement, not a pole',
    'pole_measured': 'the group shows disagreement, not a pole',
}
DEFAULT_REASON = 'one of the two groups is empty or all its scores are equal'


def explain(node, reasons=REASONS) -> None:
    """Put a ``not_defined`` reason beside every null, in place; ``reasons`` by field name."""
    if isinstance(node, dict):
        empty = [k for k, v in node.items() if v is None]
        if empty:
            node['not_defined'] = '; '.join(dict.fromkeys(reasons.get(k, DEFAULT_REASON) for k in empty))
    for child in node.values() if isinstance(node, dict) else node if isinstance(node, list) else ():
        explain(child, reasons)


def check(results: dict) -> None:
    """Raise ValueError at the first place where ``results`` is not a version 2 file."""
    def fail(path, why):
        raise ValueError(f'{path}: {why}')

    def keys(node, want, path):
        if not isinstance(node, dict):
            fail(path, 'not an object')
        if set(node) - {'not_defined'} != set(want):
            fail(path, f'keys differ: {sorted((set(node) - {"not_defined"}) ^ set(want))}')

    def walk(node, path):
        if isinstance(node, dict):
            empty = any(v is None for v in node.values())
            reason = node.get('not_defined')
            if empty != bool(isinstance(reason, str) and reason.strip()):
                fail(path, 'a null needs a not_defined reason, and only a null has one')
            for k, v in node.items():
                walk(v, f'{path}.{k}')
        elif isinstance(node, list):
            for i, v in enumerate(node):
                if v is None:
                    fail(f'{path}[{i}]', 'null inside a list')
                walk(v, f'{path}[{i}]')

    def number(v, path, low=-1.0, high=1.0):
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not low <= v <= high):
            fail(path, f'not a number between {low} and {high}')

    def ci(v, path):
        if v is not None and not (isinstance(v, list) and len(v) == 2 and v[0] <= v[1]):
            fail(path, 'not an interval')

    def units(node, path):
        keys(node, types, path)
        for t in types:
            u, at = node[t], f'{path}.{t}'
            keys(u, _UNIT, at)
            keys(u['agreement'], _AGREEMENT, f'{at}.agreement')
            keys(u['stability'], _STABILITY, f'{at}.stability')
            keys(u['margin'], {'own', 'largest_other', 'other', 'value', 'ci'}, f'{at}.margin')
            keys(u['poles'], POLES, f'{at}.poles')
            for name, p in u['poles'].items():
                keys(p, _POLE, f'{at}.poles.{name}')
                ci(p['ci'], f'{at}.poles.{name}.ci')
                for k in ('auc', 'lowest_area', 'lowest_document', 'within_document'):
                    number(p[k], f'{at}.poles.{name}.{k}', 0.0)
            for k in ('null_signed', 'random_floor'):
                keys(u['agreement'][k], {'mean', 'ci', 'draws'}, f'{at}.agreement.{k}')
            for k in ('ci', 'marked_only_ci'):
                ci(u['agreement'][k], f'{at}.agreement.{k}')
            for k in ('spearman', 'null', 'marked_only', 'within_document', 'lowest_area'):
                number(u['agreement'][k], f'{at}.agreement.{k}')
            for k in _STABILITY:
                number(u['stability'][k], f'{at}.stability.{k}')
            number(u['margin']['value'], f'{at}.margin.value', -2.0)

    def square(node, path, n):
        if len(node) != n or any(len(row) != n for row in node):
            fail(path, f'not {n} x {n}')
        for i, row in enumerate(node):
            for v in row:
                number(v, f'{path}[{i}]')

    keys(results, _TOP, 'results')
    if results['version'] != 2:
        fail('version', 'not 2')
    walk(results, 'results')
    keys(results['basis'], {'documents', 'embedder', 'built_by', 'units', 'duplicates_removed', 'pairs'},
         'basis')
    types = [t for t in TYPES if t in results['basis']['units']]
    if not types or set(results['basis']['units']) != set(types):
        fail('basis.units', 'no unit type, or an unknown one')
    keys(results['basis']['pairs'], {'writers', 'seeds', 'per_dimension'}, 'basis.pairs')
    ids = [d.get('id') for d in results['dimensions']]
    if ids not in (list(DIMENSIONS), list(AXES)):
        fail('dimensions', 'ids or order differ')
    for d in results['dimensions']:
        at = d['id']
        keys(d, {'id', 'name', 'pole_high', 'pole_low', 'definition', 'markers', 'shape', 'shape_reason',
                 'units', 'heldout_pairs', 'example_groups', 'examples'} | ({'outcome'} if 'outcome' in d else set()), at)
        if 'outcome' in d and d['outcome'] not in ('detector', 'score', 'marker score only (word list)', 'parked'):
            fail(f'{at}.outcome', 'unknown value')
        if d['shape'] not in SHAPES:
            fail(f'{at}.shape', 'unknown value')
        units(d['units'], f'{at}.units')
        keys(d['heldout_pairs'], {'direction', 'markers', 'marker_ties'}, f'{at}.heldout_pairs')
        keys(d['example_groups'], KINDS, f'{at}.example_groups')
        for kind, g in d['example_groups'].items():
            here = f'{at}.example_groups.{kind}'
            keys(g, {'pole', 'pole_measured', 'shown', 'candidates'}, here)
            if g['pole'] != KINDS[kind] or (g['pole'] is None) != (g['pole_measured'] is None):
                fail(here, 'pole or pole_measured does not fit the kind')
            if g['shown'] != sum(e.get('kind') == kind for e in d['examples']) or g['shown'] > PER_GROUP:
                fail(here, 'shown differs from the examples')
        for i, e in enumerate(d['examples']):
            keys(e, _EXAMPLE, f'{at}.examples[{i}]')
            if e['kind'] not in KINDS or e['unit'] not in types or not e['text'].strip():
                fail(f'{at}.examples[{i}]', 'unknown kind or unit, or no text')
    inferred = next(d for d in results['dimensions'] if d['id'] == 'inferred_observed')
    made = [s.get('id') for s in results['provisional_splits']]
    if made and (made != list(SPLITS) or inferred['shape'] != 'not_distinct'):
        fail('provisional_splits', f'expected none, or {SPLITS} when inferred_observed is not distinct')
    for s in results['provisional_splits']:
        keys(s, {'id', 'name', 'definition', 'pairs', 'shape', 'shape_reason', 'units'}, s['id'])
        if s['shape'] not in SHAPES:
            fail(f'{s["id"]}.shape', 'unknown value')
        units(s['units'], f'{s["id"]}.units')
    cmp = results['unit_comparison']
    keys(cmp, {'favoured', 'note', 'rows'}, 'unit_comparison')
    compared = [r.get('unit') for r in cmp['rows']]
    if (cmp['favoured'] not in (None, *compared) or compared != [t for t in TYPES if t in compared]
            or not set(types) <= set(compared)):
        fail('unit_comparison', 'unknown unit')
    for r in cmp['rows']:
        keys(r, {'unit', 'marked_agreement', 'pole_auc', 'agreement', 'stability', 'coherence'},
             'unit_comparison.rows')
    n = len(ids)
    for name, fields in (('dimension_overlap', ('cosine', 'score_correlation')),
                         ('cross_agreement', ('spearman',))):
        keys(results[name], {'ids', *fields}, name)
        if results[name]['ids'] != ids:
            fail(f'{name}.ids', 'differ from the dimensions')
        for f in fields:
            square(results[name][f], f'{name}.{f}', n)
    keys(results['position'], {'r2', 'r2_shuffled'}, 'position')
