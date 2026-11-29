"""Heading inventory over converted Markdown (todo-03 HI-04 residual).

    python3 -m experiments.heading_inventory CONVERTED_DIR OUT_DIR [--genre PATH]

Walks every ``*.md`` under CONVERTED_DIR (sorted, one document in memory at a
time), extracts ATX and setext headings outside code fences, normalizes them
with ``service.genre.normalize_heading`` and, with ``--genre``, maps them to
the genre's section_types. Writes to OUT_DIR (private, never committed):

- ``headings.json``: normalized heading -> {documents, areas, levels,
  section_type}; ``documents``/``areas`` count each document once.
- ``summary.json``: counts only, incl. coverage (documents with a shared heading,
  occurrences of shared headings, per area, per level).

Area = first path component under CONVERTED_DIR. Every figure is an automatic
count, not expert judgment. Stdout prints counts only, never heading text.
"""
import argparse
import json
import os
import re
import sys

from service.genre import load_genre, normalize_heading

THRESHOLDS = (2, 5, 10)
_ATX = re.compile(r'^ {0,3}(#{1,6})(?:[ \t]+(.*?))?(?:[ \t]+#+)?[ \t]*$')
_SETEXT = re.compile(r'^ {0,3}(=+|-+)[ \t]*$')
_FENCE = re.compile(r'^ {0,3}(`{3,}|~{3,})(.*)$')
_QUOTE = re.compile(r'^ {0,3}> ?')
_LIST = re.compile(r'^ {0,3}(?:[-+*]|\d{1,9}[.)])(?: {1,4}|\t|$)')
_ORDERED = re.compile(r'^ {0,3}\d{1,9}[.)] ')
_BREAK = re.compile(r'^ {0,3}(?:(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,})$')
_TABLE = re.compile(r'^ {0,3}\|')


def _indent(line):
    return len(line) - len(line.lstrip(' '))


def _container(line, list_indent):
    """Strip block-quote markers and list-item indentation: (quotes, list col, rest)."""
    quotes = 0
    while True:
        q = _QUOTE.match(line)
        if not q:
            break
        quotes += 1
        line = line[q.end():]
    lm = _LIST.match(line)
    if lm and not _BREAK.match(line):
        return quotes, lm.end(), line[lm.end():]
    if list_indent and line.strip() and _indent(line) >= list_indent:
        return quotes, list_indent, line[list_indent:]
    return quotes, 0, line


def _fence_open(text):
    m = _FENCE.match(text)
    if not m or (m.group(1)[0] == '`' and '`' in m.group(2)):
        return None
    return m.group(1)


def extract_headings(lines):
    """Yield (level, raw text) for ATX/setext headings outside code fences.

    One line of lookbehind (setext candidate) plus small container state: an
    open fence with its quote depth / list column, and the current list-item
    content column. Not a full CommonMark parser.
    """
    fence = None  # (marker, quotes, column)
    prev = None  # candidate setext paragraph line
    list_indent = 0
    for line in lines:
        line = line.rstrip('\n').replace('\t', '    ')
        blank = not line.strip()
        if fence:
            marker, fq, fcol = fence
            quotes, _, rest = _container(line, 0)
            ends = quotes < fq or (not blank and fcol and _indent(rest) < fcol)
            if not ends:
                body = rest[fcol:] if fcol else rest
                m = _FENCE.match(body)
                if m and m.group(1)[0] == marker[0] and len(m.group(1)) >= len(marker) \
                        and not m.group(2).strip():
                    fence = None
                continue
            fence = None  # container ended, so did the fence
        quotes, col, rest = _container(line, list_indent)
        is_item = bool(_LIST.match(line.lstrip(' >') if quotes else line)) \
            and not _BREAK.match(line)
        if is_item:
            list_indent = col
        elif not blank and not quotes and _indent(line) < list_indent:
            list_indent = 0
        marker = _fence_open(rest)
        if marker:
            fence, prev = (marker, quotes, col), None
            continue
        if is_item and not quotes and _ORDERED.match(line):
            prev = line  # numbered title over === stays a heading (see setext)
            continue
        if quotes or is_item or _TABLE.match(line):
            prev = None  # not paragraph text for a top-level setext heading
            continue
        a = _ATX.match(line)
        if a:
            text = (a.group(2) or '').strip()
            if text:
                yield len(a.group(1)), text
            prev = None
            continue
        s = _SETEXT.match(line)
        if s and prev is not None and (s.group(1)[0] == '=' or not _ORDERED.match(prev)):
            yield (1 if s.group(1)[0] == '=' else 2), prev.strip()
            prev = None
            continue
        if _BREAK.match(line):
            prev = None
            continue
        prev = line if not blank and not line.startswith('    ') and not list_indent else None


def _documents(root):
    paths = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        paths.extend(os.path.join(dirpath, f) for f in filenames if f.endswith('.md'))
    return sorted(paths, key=lambda p: os.path.relpath(p, root))


def _aliases(genre):
    out = {}
    for t in genre.get('section_types', []):
        for h in t['headings']:
            out[normalize_heading(h)] = t['id']
    return out


def build(converted, genre_path=None):
    aliases = None
    n_types = None
    if genre_path:
        genre = load_genre(genre_path)
        aliases = _aliases(genre)
        n_types = len(genre.get('section_types', []))
    table, docs, total = {}, 0, 0
    # Memory bound: body text is streamed and never kept. Besides the heading table, each
    # document keeps only (area, set of its normalized headings) -- headings, never body text --
    # so the coverage counts below can be computed after document frequencies are known.
    doc_heads = []
    for path in _documents(converted):
        rel = os.path.relpath(path, converted)
        area = rel.split(os.sep)[0] if os.sep in rel else '.'
        seen = set()
        with open(path, encoding='utf-8', errors='replace') as fh:
            for level, raw in extract_headings(fh):
                norm = normalize_heading(raw)
                if not norm:
                    continue
                total += 1
                e = table.setdefault(norm, {'documents': 0, 'areas': {}, 'levels': {},
                                            'occurrences': 0, 'section_type': None})
                e['occurrences'] += 1
                e['levels'][str(level)] = e['levels'].get(str(level), 0) + 1
                if norm not in seen:
                    seen.add(norm)
                    e['documents'] += 1
                    e['areas'][area] = e['areas'].get(area, 0) + 1
        doc_heads.append((area, frozenset(seen)))
        docs += 1
    if aliases:
        for norm, e in table.items():
            e['section_type'] = aliases.get(norm)
    mapped = [e for e in table.values() if e['section_type'] is not None]
    summary = {
        'documents': docs,
        'headings': total,
        'distinct_headings': len(table),
        'in_at_least': {str(n): sum(1 for e in table.values() if e['documents'] >= n)
                        for n in THRESHOLDS},
        'genre_section_types': n_types,
        'mapped_distinct': len(mapped),
        'unmapped_distinct': len(table) - len(mapped),
        'mapped_occurrences': sum(e['occurrences'] for e in mapped),
        'unmapped_occurrences': total - sum(e['occurrences'] for e in mapped),
        'automatic_counts_not_expert_judgment': True,
    }
    summary.update(_coverage(table, doc_heads))
    ordered = dict(sorted(table.items(), key=lambda kv: (-kv[1]['documents'], kv[0])))
    return ordered, summary


def _coverage(table, doc_heads):
    """Additive coverage counts (HI-04): how much of the corpus shared headings cover."""
    def docs_with(n, heads):
        return any(table[h]['documents'] >= n for h in heads)
    per_area = {}
    for area, heads in doc_heads:
        a = per_area.setdefault(area, {'documents': 0, 'documents_with_heading_in_at_least_2': 0})
        a['documents'] += 1
        a['documents_with_heading_in_at_least_2'] += docs_with(2, heads)
    levels = {}
    for e in table.values():
        for lv, c in e['levels'].items():
            levels[lv] = levels.get(lv, 0) + c
    return {
        'documents_with_heading_in_at_least': {
            str(n): sum(1 for _, heads in doc_heads if docs_with(n, heads)) for n in THRESHOLDS},
        'documents_without_headings': sum(1 for _, heads in doc_heads if not heads),
        'occurrences_in_at_least': {
            str(n): sum(e['occurrences'] for e in table.values() if e['documents'] >= n)
            for n in THRESHOLDS},
        'per_area': dict(sorted(per_area.items())),
        'levels': dict(sorted(levels.items(), key=lambda kv: int(kv[0]))),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python3 -m experiments.heading_inventory')
    ap.add_argument('converted_dir')
    ap.add_argument('out_dir')
    ap.add_argument('--genre')
    args = ap.parse_args(argv)
    if not os.path.isdir(args.converted_dir):
        print(f'not a directory: {args.converted_dir}', file=sys.stderr)
        return 2
    headings, summary = build(args.converted_dir, args.genre)
    os.makedirs(args.out_dir, exist_ok=True)
    for name, obj in (('headings.json', headings), ('summary.json', summary)):
        with open(os.path.join(args.out_dir, name), 'w', encoding='utf-8') as fh:
            json.dump(obj, fh, ensure_ascii=False, indent=2)
            fh.write('\n')
    print(json.dumps(summary))
    return 0


if __name__ == '__main__':
    sys.exit(main())
