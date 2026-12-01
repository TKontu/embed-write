"""Versioned genre file: move inventory, definitions and legend (todo-09 MV-05).

Invariant I3: the legend is fixed per genre and stored with the pattern model;
it is never computed. This module loads and validates that stored file. Pure
stdlib.

Schema (JSON object; provisional until MV-03/MV-04 [H] fix the content):

    {
      "genre":   non-empty string,
      "display_name": OPTIONAL non-empty string naming the genre for readers,
      "description": OPTIONAL non-empty string describing this kind of writing,
      "version": integer >= 1 (bool rejected); bump on any content change,
      "moves":   list of 1..10 objects, each:
          "id":                non-empty string, unique, not "other"
          "name":              non-empty string
          "definition":        non-empty string (one sentence)
          "positive_examples": list of >= 2 non-empty strings
          "near_miss":         non-empty string
          "when_to_use":       OPTIONAL non-empty string
          "near_miss_why":     OPTIONAL non-empty string
          "differs_from":      OPTIONAL non-empty list of objects with
                               "move": another move id or "other",
                               "how": non-empty string
          "_evidence":         OPTIONAL unvalidated comment (counts/position bins)
      "legend": {
          "colors": object mapping every move id (and only those) -> "#rrggbb"
          "other":  "#rrggbb", the neutral colour for the `other` class
      },
      "section_types": OPTIONAL list of objects (HI-04), each:
          "id":       non-empty string, unique
          "name":     non-empty string
          "headings": list of >= 1 non-empty strings (heading aliases);
                      ``normalize_heading`` forms must be non-empty and unique
                      across all section types
    }

``normalize_heading`` is the twin of docmodel/src/sectiontypes.js
``normalizeHeading`` (shared fixture docmodel/test/fixtures/heading-normalize.json):
NFKC, trim, strip a leading section number ("3", "3.2", "IV.", "A." + space),
strip trailing ":"/".", collapse whitespace, lowercase. An absent
"section_types" leaves the file and its content hash unchanged.

Keys starting with "_" (e.g. "_note") are comments: ignored by validation and
excluded from the content hash, like "version".

Content hash: SHA-256 of sorted-key, compact JSON of the file minus "version"
and comment keys. Move order is content (it is the display order).

Dependent labels carry ``version_key(genre)`` = {"genre_version", "genre_hash"};
``labels_valid_for`` rejects them once either differs.

Unwired by design: production callers are LG-02 (legend rendering from the
genre file) and AN-01 / G-01.4 label exports (carry the version key);
section types are wired by BH-06 / EX-01 / ED-01.
"""

import hashlib
import json
import re
import unicodedata

MAX_MOVES = 10
OTHER = 'other'
_HEX = re.compile(r'#[0-9a-fA-F]{6}\Z')
_MOVE_FIELDS = ('id', 'name', 'definition', 'positive_examples', 'near_miss')
_SECTION_FIELDS = ('id', 'name', 'headings')
_SECTION_NUMBER = re.compile(r'(?:\d+(?:\.\d+)*\.?|[IVXLCDM]+\.|[A-Z]\.)\s+', re.ASCII)
_TRAILING = re.compile(r'[:.]+\Z')
_SPACE = re.compile(r'\s+')


class GenreFileError(ValueError):
    """Raised for an invalid genre file; the message names the field.

    ``field`` is the field location (``'<file>'`` for a read/parse failure, else e.g.
    ``section_types[3].headings[2]``); ``None`` if unset. For legend colour errors it ends
    with the move id from the file (``legend.colors.<move id>``), so callers that must not
    print file values must cut it or allowlist it.
    """

    field = None


def _fail(field, why):
    exc = GenreFileError(f'{field}: {why}')
    exc.field = field
    raise exc


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        _fail(field, 'must be a non-empty string')


def _hex(value, field):
    if not isinstance(value, str) or not _HEX.match(value):
        _fail(field, 'must be a colour hex "#rrggbb"')


def validate_genre(obj):
    """Validate a parsed genre file; return it unchanged or raise GenreFileError."""
    if not isinstance(obj, dict):
        _fail('<root>', 'must be a JSON object')
    for key in ('genre', 'version', 'moves', 'legend'):
        if key not in obj:
            _fail(key, 'required field missing')
    _text(obj['genre'], 'genre')
    for key in ('description', 'display_name'):
        if key in obj:
            _text(obj[key], key)
    v = obj['version']
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        _fail('version', 'must be an integer >= 1')

    moves = obj['moves']
    if not isinstance(moves, list) or not moves:
        _fail('moves', 'must be a non-empty list')
    if len(moves) > MAX_MOVES:
        _fail('moves', f'{len(moves)} moves exceeds the maximum of {MAX_MOVES}')
    ids = []
    for i, m in enumerate(moves):
        where = f'moves[{i}]'
        if not isinstance(m, dict):
            _fail(where, 'must be an object')
        for key in _MOVE_FIELDS:
            if key not in m:
                _fail(f'{where}.{key}', 'required field missing')
        for key in ('id', 'name', 'definition', 'near_miss'):
            _text(m[key], f'{where}.{key}')
        if m['id'] == OTHER:
            _fail(f'{where}.id', f'"{OTHER}" is reserved for the neutral class')
        if m['id'] in ids:
            _fail(f'{where}.id', f'duplicate move id "{m["id"]}"')
        ids.append(m['id'])
        ex = m['positive_examples']
        if not isinstance(ex, list) or len(ex) < 2:
            _fail(f'{where}.positive_examples', 'must list at least two examples')
        for j, e in enumerate(ex):
            _text(e, f'{where}.positive_examples[{j}]')

    for i, move in enumerate(moves):
        where = f'moves[{i}]'
        for key in ('when_to_use', 'near_miss_why'):
            if key in move:
                _text(move[key], f'{where}.{key}')
        if 'differs_from' in move:
            differences = move['differs_from']
            if not isinstance(differences, list) or not differences:
                _fail(f'{where}.differs_from', 'must be a non-empty list')
            for j, difference in enumerate(differences):
                field = f'{where}.differs_from[{j}]'
                if not isinstance(difference, dict):
                    _fail(field, 'must be an object')
                other = difference.get('move')
                _text(other, f'{field}.move')
                if other == move['id'] or other not in [*ids, OTHER]:
                    _fail(f'{field}.move', 'must be another move id or other')
                _text(difference.get('how'), f'{field}.how')

    legend = obj['legend']
    _validate_legend(legend, ids, 'legend')
    if 'dark' in legend:
        # LG-05: optional dark-theme palette, validated exactly like the light one.
        _validate_legend(legend['dark'], ids, 'legend.dark')
    if 'section_types' in obj:
        _validate_section_types(obj['section_types'])
    return obj


def _validate_legend(legend, ids, where):
    if not isinstance(legend, dict):
        _fail(where, 'must be an object')
    for key in ('colors', 'other'):
        if key not in legend:
            _fail(f'{where}.{key}', 'required field missing')
    colors = legend['colors']
    if not isinstance(colors, dict):
        _fail(f'{where}.colors', 'must be an object')
    for mid in colors:
        if not mid.startswith('_') and mid not in ids:
            _fail(f'{where}.colors.{mid}', 'legend entry for unknown move')
    for mid in ids:
        if mid not in colors:
            _fail(f'{where}.colors.{mid}', 'move missing from legend')
        _hex(colors[mid], f'{where}.colors.{mid}')
    _hex(legend['other'], f'{where}.other')


def normalize_heading(text):
    """Normalize a heading for exact alias matching (twin of normalizeHeading)."""
    s = unicodedata.normalize('NFKC', str(text)).strip()
    s = _SECTION_NUMBER.sub('', s, count=1)
    s = _TRAILING.sub('', s)
    return _SPACE.sub(' ', s).strip().lower()


def _validate_section_types(types):
    if not isinstance(types, list):
        _fail('section_types', 'must be a list')
    ids, aliases = set(), {}
    for i, t in enumerate(types):
        where = f'section_types[{i}]'
        if not isinstance(t, dict):
            _fail(where, 'must be an object')
        for key in _SECTION_FIELDS:
            if key not in t:
                _fail(f'{where}.{key}', 'required field missing')
        _text(t['id'], f'{where}.id')
        _text(t['name'], f'{where}.name')
        if t['id'] in ids:
            _fail(f'{where}.id', f'duplicate section type id "{t["id"]}"')
        ids.add(t['id'])
        heads = t['headings']
        if not isinstance(heads, list) or not heads:
            _fail(f'{where}.headings', 'must list at least one heading')
        for j, h in enumerate(heads):
            field = f'{where}.headings[{j}]'
            _text(h, field)
            norm = normalize_heading(h)
            if not norm:
                _fail(field, 'heading is empty after normalization')
            if norm in aliases:
                _fail(field, f'normalized heading "{norm}" already used by {aliases[norm]}')
            aliases[norm] = f'{where}.headings[{j}]'


def load_genre(path):
    """Read, parse and validate a genre file."""
    try:
        with open(path, encoding='utf-8') as fh:
            obj = json.load(fh)
    except (OSError, ValueError) as exc:
        err = GenreFileError(f'<file> {path}: {exc}')
        err.field = '<file>'
        raise err from exc
    return validate_genre(obj)


def _strip(value):
    if isinstance(value, dict):
        return {k: _strip(v) for k, v in value.items() if not k.startswith('_')}
    if isinstance(value, list):
        return [_strip(v) for v in value]
    return value


def content_hash(obj):
    """SHA-256 hex of the canonical content (excludes version and _comments)."""
    content = {k: v for k, v in _strip(obj).items() if k != 'version'}
    blob = json.dumps(content, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()


def check_version_bump(old, new):
    """Raise GenreFileError unless a content change came with a higher version."""
    if new['version'] < old['version']:
        _fail('version', f'decreased from {old["version"]} to {new["version"]}')
    if content_hash(old) != content_hash(new) and new['version'] == old['version']:
        _fail('version', f'content changed but version stayed {new["version"]}')


def version_key(obj):
    """Key that dependent label records carry."""
    return {'genre_version': obj['version'], 'genre_hash': content_hash(obj)}


def labels_valid_for(obj, label_record):
    """True only if the record was produced under this exact genre content+version."""
    key = version_key(obj)
    return all(label_record.get(k) == v for k, v in key.items())
