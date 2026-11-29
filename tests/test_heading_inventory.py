"""Tests for experiments.heading_inventory (synthetic LLM-built fixtures only)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

from experiments import heading_inventory as hi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _write(base, rel, text):
    path = os.path.join(base, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write(text)


def _genre(path, section_types=None):
    obj = {
        'genre': 'synthetic', 'version': 1,
        'moves': [{'id': 'm1', 'name': 'Move one', 'definition': 'Synthetic move.',
                   'near_miss': 'Not this.', 'positive_examples': ['Ex a.', 'Ex b.']}],
        'legend': {'colors': {'m1': '#112233'}, 'other': '#999999'},
    }
    if section_types is not None:
        obj['section_types'] = section_types
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(obj, fh)


class ExtractTest(unittest.TestCase):
    def test_atx_and_setext(self):
        text = ('# Intro\n\npara\n\n## 2.1 Methods ##\n\nSetext One\n==========\n\n'
                'Setext Two\n----------\n\n#nohash\n')
        got = list(hi.extract_headings(text.splitlines()))
        self.assertEqual(got, [(1, 'Intro'), (2, '2.1 Methods'),
                               (1, 'Setext One'), (2, 'Setext Two')])

    def test_code_fence_ignored(self):
        text = '```\n# not a heading\nfoo\n---\n```\n~~~\n## also not\n~~~\n# Real\n'
        self.assertEqual(list(hi.extract_headings(text.splitlines())), [(1, 'Real')])

    def test_hr_after_blank_not_setext(self):
        text = 'para\n\n---\n'
        self.assertEqual(list(hi.extract_headings(text.splitlines())), [])


class InventoryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.conv = os.path.join(self.tmp.name, 'conv')
        self.out = os.path.join(self.tmp.name, 'out')
        os.makedirs(self.conv)
        _write(self.conv, 'alpha/a.md', '# Introduction\n## Results\n# introduction:\n')
        _write(self.conv, 'alpha/b.md', '1. Introduction\n===\n## Discussion\n')
        _write(self.conv, 'beta/c.md', '# INTRODUCTION\n### Results\n')
        _write(self.conv, 'beta/skip.txt', '# Ignored\n')

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, *extra):
        rc = hi.main([self.conv, self.out, *extra])
        with open(os.path.join(self.out, 'headings.json'), encoding='utf-8') as fh:
            heads = json.load(fh)
        with open(os.path.join(self.out, 'summary.json'), encoding='utf-8') as fh:
            summary = json.load(fh)
        return rc, heads, summary

    def test_dedupe_areas_levels_no_genre(self):
        rc, heads, summary = self._run()
        self.assertEqual(rc, 0)
        intro = heads['introduction']
        self.assertEqual(intro['documents'], 3)
        self.assertEqual(intro['areas'], {'alpha': 2, 'beta': 1})
        self.assertEqual(intro['levels'], {'1': 4})
        self.assertIsNone(intro['section_type'])
        self.assertEqual(heads['results']['levels'], {'2': 1, '3': 1})
        self.assertEqual(summary['documents'], 3)
        self.assertEqual(summary['headings'], 7)
        self.assertEqual(summary['distinct_headings'], 3)
        self.assertEqual(summary['in_at_least'], {'2': 2, '5': 0, '10': 0})
        self.assertEqual(summary['mapped_distinct'], 0)
        self.assertEqual(summary['unmapped_distinct'], 3)
        self.assertIsNone(summary['genre_section_types'])

    def test_mapping_with_genre(self):
        g = os.path.join(self.tmp.name, 'g.json')
        _genre(g, [{'id': 'intro', 'name': 'Intro', 'headings': ['Introduction']}])
        rc, heads, summary = self._run('--genre', g)
        self.assertEqual(rc, 0)
        self.assertEqual(heads['introduction']['section_type'], 'intro')
        self.assertIsNone(heads['results']['section_type'])
        self.assertEqual(summary['mapped_distinct'], 1)
        self.assertEqual(summary['unmapped_distinct'], 2)
        self.assertEqual(summary['mapped_occurrences'], 4)
        self.assertEqual(summary['unmapped_occurrences'], 3)
        self.assertEqual(summary['genre_section_types'], 1)

    def test_genre_without_section_types(self):
        g = os.path.join(self.tmp.name, 'g.json')
        _genre(g)
        _, heads, summary = self._run('--genre', g)
        self.assertEqual(summary['genre_section_types'], 0)
        self.assertEqual(summary['mapped_distinct'], 0)

    def test_empty_dir(self):
        empty = os.path.join(self.tmp.name, 'empty')
        os.makedirs(empty)
        rc = hi.main([empty, self.out])
        self.assertEqual(rc, 0)
        with open(os.path.join(self.out, 'summary.json'), encoding='utf-8') as fh:
            s = json.load(fh)
        self.assertEqual((s['documents'], s['headings'], s['distinct_headings']), (0, 0, 0))

    def test_cli_module(self):
        proc = subprocess.run([sys.executable, '-m', 'experiments.heading_inventory',
                               self.conv, self.out], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn('Introduction', proc.stdout)


def _ex(text):
    return list(hi.extract_headings(text.splitlines()))


class CommonMarkResidualTest(unittest.TestCase):
    """R272 review cases (synthetic LLM-built fixtures)."""

    def test_setext_after_list_item_is_break(self):
        self.assertEqual(_ex('- item one\n---\n'), [])
        self.assertEqual(_ex('1. item one\n---\n'), [])
        self.assertEqual(_ex('- item one\n===\n'), [])
        # kept: numbered title over === (existing fixture); see residuals
        self.assertEqual(_ex('2. Scope\n===\n'), [(1, '2. Scope')])

    def test_setext_after_quote_is_break(self):
        self.assertEqual(_ex('> quoted line\n---\n'), [])

    def test_setext_after_table_row(self):
        self.assertEqual(_ex('| a | b |\n---\n'), [])

    def test_setext_after_atx_and_break(self):
        self.assertEqual(_ex('# Top\n---\n'), [(1, 'Top')])
        self.assertEqual(_ex('***\n---\n'), [])
        self.assertEqual(_ex('Plain para\n---\n'), [(2, 'Plain para')])

    def test_fence_inside_list_hides_hashes(self):
        text = '1. step\n    ```\n    # not a heading\n    ```\n# Real\n'
        self.assertEqual(_ex(text), [(1, 'Real')])
        self.assertEqual(_ex('- ```\n  # hidden\n  ```\n# Real\n'), [(1, 'Real')])

    def test_fence_inside_quote_hides_hashes(self):
        text = '> ```\n> # not a heading\n> ```\n# Real\n'
        self.assertEqual(_ex(text), [(1, 'Real')])

    def test_backtick_info_with_backtick_not_fence(self):
        self.assertEqual(_ex('```foo`bar\n# Real\n'), [(1, 'Real')])
        self.assertEqual(_ex('~~~foo`bar\n# hidden\n'), [])

    def test_fence_close_length(self):
        self.assertEqual(_ex('```\n# a\n````\n# Real\n'), [(1, 'Real')])
        self.assertEqual(_ex('````\n# a\n```\n# b\n'), [])


class InventoryEdgeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.conv = os.path.join(self.tmp.name, 'conv')
        os.makedirs(self.conv)

    def tearDown(self):
        self.tmp.cleanup()

    def test_root_file_area_dot(self):
        _write(self.conv, 'top.md', '# Overview\n')
        heads, _ = hi.build(self.conv)
        self.assertEqual(heads['overview']['areas'], {'.': 1})

    def test_non_utf8_no_crash(self):
        with open(os.path.join(self.conv, 'bad.md'), 'wb') as fh:
            fh.write(b'# Caf\xe9 \xff\n## Next\n')
        _, summary = hi.build(self.conv)
        self.assertEqual((summary['documents'], summary['headings']), (1, 2))

    def test_missing_dir_exits_2(self):
        out = os.path.join(self.tmp.name, 'out')
        self.assertEqual(hi.main([os.path.join(self.tmp.name, 'nope'), out]), 2)
        self.assertFalse(os.path.exists(out))


if __name__ == '__main__':
    unittest.main()


_COVERAGE_TREE = {
    'alpha/a.md': '# Intro\n# Intro\n## Uniq A\n',  # Intro repeated inside one document
    'alpha/b.md': '# Intro\n',
    'beta/c.md': 'body only\n',                     # no heading
    'beta/d.md': '## Only Here\n',                  # only unique headings
    'beta/e.md': '## Methods\n',
    'root.md': '# Intro\n## Methods\n',             # root-level file, area '.'
}

# headings.json for _COVERAGE_TREE, produced by the base code (2ace62a) before HI-04 coverage.
_COVERAGE_HEADINGS = (
    '{\n  "intro": {\n    "documents": 3,\n    "areas": {\n      "alpha": 2,\n      ".": 1\n    },'
    '\n    "levels": {\n      "1": 4\n    },\n    "occurrences": 4,\n    "section_type": null\n  },'
    '\n  "methods": {\n    "documents": 2,\n    "areas": {\n      "beta": 1,\n      ".": 1\n    },'
    '\n    "levels": {\n      "2": 2\n    },\n    "occurrences": 2,\n    "section_type": null\n  },'
    '\n  "only here": {\n    "documents": 1,\n    "areas": {\n      "beta": 1\n    },\n    "levels": '
    '{\n      "2": 1\n    },\n    "occurrences": 1,\n    "section_type": null\n  },\n  "uniq a": {'
    '\n    "documents": 1,\n    "areas": {\n      "alpha": 1\n    },\n    "levels": {\n      "2": 1'
    '\n    },\n    "occurrences": 1,\n    "section_type": null\n  }\n}\n')


class CoverageTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.conv = os.path.join(self.tmp.name, 'conv')
        self.out = os.path.join(self.tmp.name, 'out')
        for rel, text in _COVERAGE_TREE.items():
            _write(self.conv, rel, text)
        self.assertEqual(hi.main([self.conv, self.out]), 0)
        with open(os.path.join(self.out, 'summary.json'), encoding='utf-8') as fh:
            self.s = json.load(fh)

    def tearDown(self):
        self.tmp.cleanup()

    def test_headings_json_unchanged(self):
        with open(os.path.join(self.out, 'headings.json'), encoding='utf-8') as fh:
            self.assertEqual(fh.read(), _COVERAGE_HEADINGS)

    def test_existing_keys_unchanged(self):
        expect = {'documents': 6, 'headings': 8, 'distinct_headings': 4,
                  'in_at_least': {'2': 2, '5': 0, '10': 0}, 'genre_section_types': None,
                  'mapped_distinct': 0, 'unmapped_distinct': 4, 'mapped_occurrences': 0,
                  'unmapped_occurrences': 8, 'automatic_counts_not_expert_judgment': True}
        for k, v in expect.items():
            self.assertEqual(self.s[k], v, k)

    def test_documents_with_shared_heading(self):
        self.assertEqual(self.s['documents_with_heading_in_at_least'],
                         {'2': 4, '5': 0, '10': 0})
        self.assertEqual(self.s['documents_without_headings'], 1)

    def test_occurrences_in_at_least(self):
        # Intro counts all 4 occurrences (twice in a.md), Methods 2.
        self.assertEqual(self.s['occurrences_in_at_least'], {'2': 6, '5': 0, '10': 0})

    def test_per_area(self):
        self.assertEqual(self.s['per_area'], {
            '.': {'documents': 1, 'documents_with_heading_in_at_least_2': 1},
            'alpha': {'documents': 2, 'documents_with_heading_in_at_least_2': 2},
            'beta': {'documents': 3, 'documents_with_heading_in_at_least_2': 1},
        })

    def test_levels(self):
        self.assertEqual(self.s['levels'], {'1': 4, '2': 4})

    def test_empty_dir_new_keys(self):
        empty = os.path.join(self.tmp.name, 'empty')
        os.makedirs(empty)
        hi.main([empty, self.out])
        with open(os.path.join(self.out, 'summary.json'), encoding='utf-8') as fh:
            s = json.load(fh)
        self.assertEqual(s['documents_with_heading_in_at_least'], {'2': 0, '5': 0, '10': 0})
        self.assertEqual((s['documents_without_headings'], s['per_area'], s['levels']), (0, {}, {}))
