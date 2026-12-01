"""AN-02 annotation sampling. LLM-built synthetic fixtures; no corpus text."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from experiments import annotation_sample as a
from experiments.splits import DocumentSplit, SplitLeakError
from service.genre import load_genre

GENRE_PATH = os.path.join(os.path.dirname(__file__), 'fixtures', 'genre_synthetic_sections.json')
GENRE = load_genre(GENRE_PATH)


def doc(i, findings=4, conclusions=2, other=1):
    parts = [f'Preamble sentence {i} zero.']
    parts.append('## 1. Findings')
    parts.append(' '.join(f'Invented finding {i} number {k}.' for k in range(findings)))
    parts.append('## Odd heading')
    parts.append(' '.join(f'Invented aside {i} number {k}.' for k in range(other)))
    parts.append('## Conclusions:')
    parts.append(' '.join(f'Invented conclusion {i} number {k}.' for k in range(conclusions)))
    return '\n\n'.join(parts) + '\n'


DOCS = [(f'r{i}.md', doc(i, findings=3 + i, conclusions=1 + (i % 2))) for i in range(5)]
SPLIT = DocumentSplit(['train.md'], [d for d, _ in DOCS])


class ManifestTests(unittest.TestCase):
    def build(self, **kw):
        kw.setdefault('n', 10)
        return a.build_manifest(iter(DOCS), SPLIT, GENRE, **kw)

    def test_body_frame_keeps_only_listed_sentences(self):
        ids = [r['sentence_id'] for d, t in DOCS for r in a.document_sentences(d, t, a.heading_map(GENRE))]
        keep = set(ids[::3])
        m = self.build(n=1000, keep=keep)
        self.assertEqual({e['sentence_id'] for e in m['entries']} - keep, set())
        self.assertEqual(m['excluded_frame'], len(ids) - len(keep))
        self.assertNotIn('excluded_frame', self.build())

    def test_deterministic_per_seed(self):
        self.assertEqual(self.build(seed=3), self.build(seed=3))
        self.assertNotEqual(self.build(seed=3)['entries'], self.build(seed=4)['entries'])

    def test_refuses_non_test_doc(self):
        with self.assertRaises(SplitLeakError):
            a.build_manifest(iter(DOCS + [('train.md', doc(9))]), SPLIT, GENRE, n=5)
        with self.assertRaises(SplitLeakError):
            a.build_manifest(iter([('stray.md', doc(9))]), SPLIT, GENRE, n=5)

    def test_every_section_type_represented(self):
        for seed in range(10):
            m = self.build(n=3, seed=seed)
            self.assertEqual({e['section_type'] for e in m['entries']},
                             {'findings', 'conclusions', 'unknown'})

    def test_total_is_min_n_candidates(self):
        total = sum(c for c in self.build()['candidates_per_stratum'].values())
        self.assertEqual(self.build(n=17)['n_drawn'], 17)
        m = self.build(n=10_000)
        self.assertEqual(m['n_drawn'], total)
        self.assertEqual(m['n_requested'], 10_000)
        self.assertEqual(len(m['entries']), total)
        ids = [e['sentence_id'] for e in m['entries']]
        self.assertEqual(len(set(ids)), len(ids))

    def test_unknown_counted_and_strata(self):
        m = self.build(n=10_000)
        # preamble + one aside per doc are unknown
        self.assertEqual(m['unknown_sentences'], 10)
        self.assertEqual(m['candidates_per_stratum']['r0.md|findings'], 3)
        self.assertEqual(sum(m['drawn_per_stratum'].values()), m['n_drawn'])

    def test_proportional(self):
        m = self.build(n=20, seed=1)
        drawn = m['drawn_per_stratum']
        self.assertGreaterEqual(drawn['r4.md|findings'], drawn['r0.md|findings'])

    def test_repeat_subset(self):
        for n in (3, 10, 17):
            m = self.build(n=n, repeat_fraction=0.1, seed=2)
            self.assertEqual(len(m['repeat']), round(0.1 * m['n_drawn']))
            self.assertLessEqual(set(m['repeat']), {e['sentence_id'] for e in m['entries']})

    def test_no_sentence_text(self):
        blob = json.dumps(self.build(n=10_000))
        self.assertNotIn('Invented', blob)
        self.assertNotIn('Preamble', blob)

    def test_manifest_header(self):
        m = self.build()
        self.assertEqual(m['schema_version'], a.SCHEMA_VERSION)
        self.assertEqual(m['seed'], 0)
        self.assertEqual(m['genre'], {'genre_version': 1, 'genre_hash': m['genre']['genre_hash']})
        self.assertEqual(len(m['split_test_ids_sha256']), 64)
        self.assertIn('memory_bound', m)

    def test_write_manifest_canonical(self):
        m = self.build()
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, 'm.json')
            a.write_manifest(p, m)
            with open(p, encoding='utf-8') as fh:
                text = fh.read()
        self.assertEqual(json.loads(text), m)
        self.assertEqual(text, json.dumps(m, sort_keys=True, indent=2) + '\n')

    def test_write_manifest_atomic_on_failure(self):
        m = self.build()
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, 'm.json')
            with open(p, 'w', encoding='utf-8') as fh:
                fh.write('old\n')
            with mock.patch('os.fsync', side_effect=OSError('disk')):
                with self.assertRaises(OSError):
                    a.write_manifest(p, m)
            with open(p, encoding='utf-8') as fh:
                self.assertEqual(fh.read(), 'old\n')
            self.assertEqual(os.listdir(tmp), ['m.json'])
            a.write_manifest(p, m)
            self.assertEqual(os.listdir(tmp), ['m.json'])


class CliTests(unittest.TestCase):
    def test_cli_writes_manifest(self):
        root = os.path.join(os.path.dirname(__file__), '..')
        with tempfile.TemporaryDirectory() as tmp:
            corpus = os.path.join(tmp, 'corpus')
            os.makedirs(os.path.join(corpus, 'sub'))
            for i in range(6):
                with open(os.path.join(corpus, 'sub' if i % 2 else '', f'd{i}.md'), 'w',
                          encoding='utf-8') as fh:
                    fh.write(doc(i))
            out = os.path.join(tmp, 'out.json')
            subprocess.run([sys.executable, '-m', 'experiments.annotation_sample',
                            '--corpus', corpus, '--genre', GENRE_PATH, '--split-seed', '1',
                            '--test-fraction', '0.5', '--n', '5', '--out', out],
                           cwd=root, check=True, capture_output=True)
            with open(out, encoding='utf-8') as fh:
                m = json.load(fh)
        self.assertEqual(m['n_drawn'], 5)
        self.assertEqual(len({e['doc_id'] for e in m['entries']} - {
            'd0.md', 'sub/d1.md', 'd2.md', 'sub/d3.md', 'd4.md', 'sub/d5.md'}), 0)


H = {'methods': 'methods', 'results': 'results'}


def types(md):
    return [(r['section_type'], r['section_index'], r['text'])
            for r in a.document_sentences('d.md', md, H)]


class SectionTypingTests(unittest.TestCase):
    def test_fenced_hash_lines_are_not_headings(self):
        for fence, close in (('```', '```'), ('~~~', '~~~~~'), ('   ```', '````')):
            md = f'# Methods\n\nAlpha one.\n\n{fence}\n# Results\n{close}\n\nBeta two.\n'
            rows = types(md)
            self.assertTrue(all(t == 'methods' and ix == 1 for t, ix, _ in rows), (fence, rows))
            self.assertIn('Beta two.', [s for *_, s in rows])

    def test_setext_headings(self):
        rows = types('Methods\n=======\n\nAlpha one.\n\nResults\n-------\n\nBeta two.\n')
        self.assertEqual([(t, ix) for t, ix, _ in rows], [('methods', 1), ('results', 2)])
        self.assertEqual([s for *_, s in rows], ['Alpha one.', 'Beta two.'])

    def test_thematic_break_after_blank_is_not_heading(self):
        rows = types('# Methods\n\nAlpha one.\n\n---\n\nBeta two.\n')
        self.assertTrue(rows and all((t, ix) == ('methods', 1) for t, ix, _ in rows), rows)

    def test_unmapped_subheading_inherits(self):
        md = ('# Methods\n\nA one.\n\n## Sample details\n\nB two.\n\n# Results\n\nC three.\n\n'
              '# Odd thing\n\nD four.\n')
        self.assertEqual([t for t, *_ in types(md)], ['methods', 'methods', 'results', 'unknown'])

    def test_same_level_mapped_replaces_and_setext_levels(self):
        md = ('## Methods\n\nA one.\n\n### Detail\n\nB two.\n\n## Results\n\nC three.\n\n'
              'Other\n-----\n\nD four.\n')
        self.assertEqual([t for t, *_ in types(md)], ['methods', 'methods', 'results', 'unknown'])

    def test_front_matter_skipped(self):
        for end in ('---', '...'):
            rows = types(f'---\ntitle: x\n{end}\n\n# Methods\n\nAlpha.')
            self.assertEqual(rows, [('methods', 1, 'Alpha.')], end)

    def test_list_item_then_rule_is_not_heading(self):
        for first in ('- item', '* item', '+ item', '1. item', '2) item', '  - item'):
            rows = types(f'# Methods\n\n{first}\n---\n\nAlpha.')
            self.assertTrue(rows and all((t, ix) == ('methods', 1) for t, ix, _ in rows), (first, rows))

    def test_fence_then_rule_is_not_heading(self):
        rows = types('# Methods\n\n```\ncode\n```\n---\n\nAlpha.')
        self.assertTrue(rows and all((t, ix) == ('methods', 1) for t, ix, _ in rows), rows)

    def test_blockquote_then_rule_is_not_heading(self):
        rows = types('# Methods\n\n> quote\n---\n\nAlpha.')
        self.assertTrue(rows and all((t, ix) == ('methods', 1) for t, ix, _ in rows), rows)

    def test_container_fenced_hash_lines_are_not_headings(self):
        cases = (('> ```', '> # Results', '> ```'),
                 ('> > ~~~', '> > # Results', '> > ~~~~'),
                 ('- ```', '  # Results', '  ```'),
                 ('* ```', '  # Results', '  ```'),
                 ('+ ```', '  # Results', '  ```'),
                 ('1. ```', '   # Results', '   ```'),
                 ('2) ```', '   # Results', '   ```'))
        for open_, inner, close in cases:
            md = f'# Methods\n\nAlpha one.\n\n{open_}\n{inner}\n{close}\n\nBeta two.\n'
            rows = types(md)
            self.assertTrue(all(t == 'methods' and ix == 1 for t, ix, _ in rows), (open_, rows))
            self.assertIn('Beta two.', [s for *_, s in rows])

    def test_list_continuation_fence(self):
        md = '# Methods\n\n- item\n\n  ```\n  # Results\n  ```\n\nBeta two.\n'
        rows = types(md)
        self.assertTrue(all(t == 'methods' and ix == 1 for t, ix, _ in rows), rows)

    def test_container_fence_closes_then_real_heading(self):
        # blockquote fence closing at its own prefix, then a real heading
        md = '# Methods\n\nA one.\n\n> ```\n> # Odd\n> ```\n\n# Results\n\nC three.\n'
        rows = types(md)
        self.assertEqual([(t, ix) for t, ix, _ in rows][-1], ('results', 2), rows)
        self.assertTrue(all(ix == 1 for _, ix, _ in rows[:-1]), rows)
        # an unquoted fence line ends the quote fence and opens a new top-level fence
        md = ('# Methods\n\nA one.\n\n> ```\n> # Odd\n```\n# Odd\n```\n\n'
              '# Results\n\nC three.\n')
        rows = types(md)
        self.assertEqual([(t, ix) for t, ix, _ in rows][-1], ('results', 2), rows)
        self.assertTrue(all(ix == 1 for _, ix, _ in rows[:-1]), rows)
        # list variant: unindented ``` ends the item fence and opens a top-level one
        md = ('# Methods\n\nA one.\n\n- ```\n  # Odd\n```\n# Odd\n  ```\n\n'
              '# Results\n\nC three.\n')
        rows = types(md)
        self.assertEqual([(t, ix) for t, ix, _ in rows][-1], ('results', 2), rows)
        self.assertTrue(all(ix == 1 for _, ix, _ in rows[:-1]), rows)

    def test_blank_or_unquoted_line_ends_quote_fence(self):
        for after in ('\n', '', 'Plain line.\n\n'):
            rows = types(f'# Methods\n\nA one.\n\n> ```\n> code\n{after}# Results\n\nC three.\n')
            self.assertEqual([(t, ix) for t, ix, _ in rows][-1], ('results', 2), (after, rows))

    def test_unclosed_list_fence_runs_to_end(self):
        rows = types('# Methods\n\nA one.\n\n- ```\n\n  # Results\n\n  C three.\n')
        self.assertTrue(all((t, ix) == ('methods', 1) for t, ix, _ in rows), rows)

    def test_quote_fence_ends_at_unquoted_heading(self):
        rows = types('# Methods\n\nA one.\n\n> ```\n> code\n## Results\n\nC three.\n')
        self.assertEqual([(t, ix) for t, ix, _ in rows][-1], ('results', 2), rows)
        self.assertTrue(all((t, ix) == ('methods', 1) for t, ix, _ in rows[:-1]), rows)
        self.assertEqual(rows[-1][2], 'C three.')

    def test_list_fence_ends_at_unindented_paragraph(self):
        paras = [p for *_, p in a._sections('# Methods\n\n- ```\n  code\n\nOwn para.\n', H)]
        self.assertEqual(paras, ['Own para.'])

    def test_blank_line_inside_list_fence_keeps_it_open(self):
        rows = types('# Methods\n\n- ```\n  a\n\n  # Results\n  ```\n\nTail.\n')
        self.assertTrue(all((t, ix) == ('methods', 1) for t, ix, _ in rows), rows)
        self.assertEqual(rows[-1][2], 'Tail.')

    def test_nested_item_fence_at_column_four(self):
        # LLM-built synthetic: nested item fence at column 4, closes at its own column
        md = ('# Methods\n\n- outer\n  - inner\n    ```\n    # Results\n    ```\n\n'
              'Beta two.\n')
        rows = types(md)
        self.assertTrue(all((t, ix) == ('methods', 1) for t, ix, _ in rows), rows)
        self.assertFalse(any('# Results' in s or '```' in s for *_, s in rows), rows)
        self.assertEqual(rows[-1][2], 'Beta two.')
        # a ``` at the outer column does not close the inner fence, it leaves the item
        paras = [p for *_, p in a._sections(
            '- outer\n  - inner\n    ```\n    code\n  ```\n  # Results\n  ```\n', H)]
        self.assertEqual(paras, ['- outer\n  - inner'], paras)

    def test_outer_continuation_fence_after_nested_item(self):
        md = ('# Methods\n\n- outer\n  - inner\n\n  ```\n  # Results\n  ```\n\n'
              'Beta two.\n')
        rows = types(md)
        self.assertTrue(all((t, ix) == ('methods', 1) for t, ix, _ in rows), rows)
        self.assertEqual(rows[-1][2], 'Beta two.')
        # that fence leaves at the outer column: an unindented heading is real
        rows = types('# Methods\n\n- outer\n  - inner\n\n  ```\n  code\n'
                     '## Results\n\nC three.\n')
        self.assertEqual([(t, ix) for t, ix, _ in rows][-1], ('results', 2), rows)

    def test_unindented_line_ends_all_items(self):
        # after the unindented line, "  ```" is a top-level fence (col 0) that an
        # unindented "# Results" does not leave
        rows = types('# Methods\n\n- outer\n  - inner\n\nPlain.\n\n  ```\n# Results\n')
        self.assertTrue(all((t, ix) == ('methods', 1) for t, ix, _ in rows), rows)

    def test_fenced_text_is_not_sentences(self):
        # LLM-built synthetic fixtures: top-level, blockquote and list-item fences
        cases = (('```', 'code line one. code two.', '```'),
                 ('~~~', 'tilde code. more.', '~~~~'),
                 ('> ```', '> quoted code. more.', '> ```'),
                 ('- ```', '  item code. more.', '  ```'))
        for open_, inner, close in cases:
            md = f'# Methods\n\nAlpha one.\n\n{open_}\n{inner}\n{close}\n\nBeta two.\n'
            self.assertEqual(types(md), [('methods', 1, 'Alpha one.'),
                                         ('methods', 1, 'Beta two.')], open_)

    def test_fence_only_paragraph_yields_nothing(self):
        self.assertEqual(list(a._sections('# Methods\n\n```\nx = 1.\n```\n', H)), [])

    def test_prose_around_fence_in_one_paragraph(self):
        rows = types('# Methods\n\nBefore it.\n```\ncode here.\n```\nAfter it.\n')
        self.assertEqual([(t, ix) for t, ix, _ in rows], [('methods', 1)] * len(rows), rows)
        text = ' '.join(s for *_, s in rows)
        self.assertIn('Before it.', text)
        self.assertIn('After it.', text)
        self.assertNotIn('code', text)
        self.assertNotIn('```', text)

    def test_unclosed_fence_excluded_to_end(self):
        rows = types('# Methods\n\nAlpha one.\n\n```\ncode.\n\n# Results\n\nTail.\n')
        self.assertEqual(rows, [('methods', 1, 'Alpha one.')])

    def test_fenced_heading_still_not_heading_when_excluded(self):
        rows = types('# Methods\n\n~~~\n# Results\n~~~\n\nBeta two.\n')
        self.assertEqual(rows, [('methods', 1, 'Beta two.')])

    # LLM-built synthetic fixtures: CommonMark indented code blocks (top level)
    def test_indented_code_after_blank_yields_nothing(self):
        rows = types('# Methods\n\nAlpha one.\n\n    code line one. code two.\n\nBeta two.\n')
        self.assertEqual(rows, [('methods', 1, 'Alpha one.'), ('methods', 1, 'Beta two.')])

    def test_tab_indented_code_yields_nothing(self):
        for lead in ('\t', '  \t'):
            md = f'# Methods\n\nAlpha one.\n\n{lead}tab code. more.\n\nBeta two.\n'
            self.assertEqual(types(md), [('methods', 1, 'Alpha one.'),
                                         ('methods', 1, 'Beta two.')], repr(lead))

    def test_blank_line_inside_indented_code_keeps_it(self):
        md = '# Methods\n\n    first code.\n\n      second code.\n\nBeta two.\n'
        self.assertEqual(types(md), [('methods', 1, 'Beta two.')])

    def test_indented_code_right_after_heading(self):
        self.assertEqual(types('# Methods\n    code here.\n\nBeta two.\n'),
                         [('methods', 1, 'Beta two.')])

    def test_indented_line_after_paragraph_is_continuation(self):
        rows = types('# Methods\n\nAlpha one\n    continues here.\n')
        self.assertEqual(' '.join(s for *_, s in rows).split(), 'Alpha one continues here.'.split())

    def test_indented_hash_is_not_heading(self):
        rows = types('# Methods\n\nAlpha one.\n\n    # Results\n\nBeta two.\n')
        self.assertEqual(rows, [('methods', 1, 'Alpha one.'), ('methods', 1, 'Beta two.')])

    def test_list_item_continuation_not_code(self):
        rows = types('# Methods\n\n- Item one.\n\n    Item more.\n')
        self.assertIn('Item more.', ' '.join(s for *_, s in rows))

class EmptyAtxTests(unittest.TestCase):
    def test_bare_hash_is_empty_heading_between_paragraphs(self):
        rows = a.document_sentences('d.md', 'Alpha one.\n#\nBeta two.\n', H)
        self.assertEqual([r['text'] for r in rows], ['Alpha one.', 'Beta two.'])
        self.assertEqual([r['section_index'] for r in rows], [0, 1])
        self.assertEqual(rows[1]['heading'], '')

    def test_empty_heading_variants(self):
        # Empty text maps like any unmapped heading: a level-1 one ends '# Methods'.
        for line, after in (('#', 'unknown'), ('#  ', 'unknown'), ('### ###', 'methods'),
                            ('##  ##', 'methods'), ('######', 'methods')):
            rows = types(f'# Methods\n\nAlpha one.\n{line}\nBeta two.\n')
            self.assertEqual([(t, ix) for t, ix, _ in rows], [('methods', 1), (after, 2)], line)
        for line in ('#######', '#5', '#hash'):
            rows = types(f'Alpha one.\n{line}\n')
            self.assertEqual(len({ix for _, ix, _ in rows}), 1, line)

    def test_sentence_counts_agree_with_corpus_stats(self):
        from experiments import corpus_stats
        md = ('Lead one.\n#\nAfter bare.\n\n##  ##\nAfter closed.\n\n'
              '```\n# not a heading\n```\nTail one. Tail two.\n')
        rows = a.document_sentences('a.md', md, {})
        self.assertNotIn('# not a heading', ' '.join(r['text'] for r in rows))
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, 'a.md'), 'w', encoding='utf-8') as f:
                f.write(md)
            report = corpus_stats.build_report(d)
        self.assertEqual(report['per_document']['a.md']['sentences'], len(rows))


class AtxClosingSequenceTests(unittest.TestCase):
    # CommonMark: a closing '#' run counts only after a space or tab (or as whole content).
    CASES = (('# foo#', 'foo#'), ('# foo #', 'foo'), ('# foo ##  ', 'foo'), ('#', ''),
             ('### ###', ''), ('# foo \\#', 'foo \\#'), ('## a#b ##', 'a#b'))

    def heading(self, line):
        rows = a.document_sentences('d.md', f'Lead one.\n{line}\nBody two.\n', {})
        return rows[-1]['heading']

    def test_heading_text(self):
        for line, want in self.CASES:
            self.assertEqual(self.heading(line), want, line)

    def test_genre_heading_with_trailing_hash_maps(self):
        h = {'foo#': 'methods'}
        self.assertEqual([t for t, _, _ in types('# foo#\n\nAlpha one.\n')], ['unknown'])
        rows = [r['section_type'] for r in a.document_sentences('d.md', '# foo#\n\nAlpha one.\n', h)]
        self.assertEqual(rows, ['methods'])
        rows = [r['section_type'] for r in a.document_sentences('d.md', '# foo\n\nAlpha one.\n', h)]
        self.assertEqual(rows, ['unknown'])

    def test_agrees_with_corpus_stats(self):
        from experiments import corpus_stats as cs
        for line, text in self.CASES:
            want = cs._heading_text(cs._ATX.match(line).group(2))
            self.assertEqual(self.heading(line).casefold(), want, line)



def long_doc(i, sentences):
    return '## 1. Findings\n\n' + ' '.join(
        f'Invented long finding {i} item {k}.' for k in range(sentences)) + '\n'


CAP_DOCS = [('big.md', long_doc(0, 40))] + [(f's{i}.md', doc(i)) for i in range(4)]
CAP_SPLIT = DocumentSplit(['train.md'], [d for d, _ in CAP_DOCS])


class MaxPerDocumentTests(unittest.TestCase):
    def build(self, **kw):
        return a.build_manifest(iter(CAP_DOCS), CAP_SPLIT, GENRE, **kw)

    @staticmethod
    def per_doc(m):
        out = {}
        for e in m['entries']:
            out[e['doc_id']] = out.get(e['doc_id'], 0) + 1
        return out

    def test_without_cap_one_document_dominates(self):
        m = self.build(n=20)
        self.assertIsNone(m['max_per_document'])
        self.assertGreater(self.per_doc(m)['big.md'], 5)
        self.assertEqual(m['drawn_per_document_max'], max(self.per_doc(m).values()))
        self.assertEqual(m['documents_drawn'], len(self.per_doc(m)))

    def test_cap_respected_and_excess_reallocated(self):
        m = self.build(n=20, max_per_document=5)
        counts = self.per_doc(m)
        self.assertEqual(m['n_drawn'], 20)
        self.assertLessEqual(max(counts.values()), 5)
        self.assertEqual(m['max_per_document'], 5)
        self.assertEqual(m['drawn_per_document_max'], max(counts.values()))
        self.assertEqual(m['documents_drawn'], 5)
        self.assertEqual(sum(m['drawn_per_stratum'].values()), 20)

    def test_cap_exhausts_capacity(self):
        m = self.build(n=50, max_per_document=3)
        self.assertEqual(m['n_drawn'], 15)
        self.assertLess(m['n_drawn'], m['n_requested'])
        self.assertTrue(all(v == 3 for v in self.per_doc(m).values()))

    def test_cap_one_with_many_types_and_seeds(self):
        for seed in range(30):
            for n in (3, 5, 9):
                m = self.build(n=n, max_per_document=1, seed=seed)
                self.assertTrue(all(v == 1 for v in self.per_doc(m).values()), (seed, n))
                self.assertEqual(m['n_drawn'], 5 if n >= 5 else n)
                cand = m['candidates_per_stratum']
                self.assertTrue(all(v <= cand[k] for k, v in m['drawn_per_stratum'].items()))

    def test_same_seed_byte_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            blobs = []
            for k in range(2):
                path = os.path.join(tmp, f'm{k}.json')
                a.write_manifest(path, self.build(n=20, max_per_document=4, seed=7))
                with open(path, 'rb') as fh:
                    blobs.append(fh.read())
        self.assertEqual(blobs[0], blobs[1])

    def test_invalid_cap_raises(self):
        for bad in (0, -1, 2.5, True):
            with self.assertRaises(ValueError):
                self.build(n=5, max_per_document=bad)


NOISY = ('## 1. Findings\n\nAn invented real sentence here. 12.5\n\n--- 3 ---\n\n'
         'Tiny one.\n\nAnother invented proper sentence follows.\n')
NOISY_SPLIT = DocumentSplit([], ['n.md'])


class CandidateFilterTests(unittest.TestCase):
    def build(self, **kw):
        return a.build_manifest(iter([('n.md', NOISY)]), NOISY_SPLIT, GENRE, n=50, **kw)

    def test_no_letter_candidates_never_drawn_and_counted(self):
        rows = a.document_sentences('n.md', NOISY, a.heading_map(GENRE))
        bare = {r['sentence_id'] for r in rows if not any(c.isalpha() for c in r['text'])}
        self.assertTrue(bare)  # document_sentences itself is unchanged
        m = self.build()
        self.assertEqual(m['excluded_non_prose'], len(bare))
        self.assertEqual(m['excluded_short'], 0)
        self.assertFalse(bare & {e['sentence_id'] for e in m['entries']})
        self.assertEqual(m['n_drawn'], len(rows) - len(bare))

    def test_min_chars(self):
        rows = a.document_sentences('n.md', NOISY, a.heading_map(GENRE))
        short = [r for r in rows if any(c.isalpha() for c in r['text']) and len(r['text']) < 12]
        self.assertTrue(short)
        m = self.build(min_chars=12)
        self.assertEqual(m['excluded_short'], len(short))
        self.assertTrue(all(len(r['text']) >= 12 for r in rows
                            if r['sentence_id'] in {e['sentence_id'] for e in m['entries']}))
        with self.assertRaises(ValueError):
            self.build(min_chars=-1)


class CapCliTests(unittest.TestCase):
    def cli(self, *extra):
        root = os.path.join(os.path.dirname(__file__), '..')
        with tempfile.TemporaryDirectory() as tmp:
            corpus = os.path.join(tmp, 'corpus')
            os.makedirs(corpus)
            for name, text in CAP_DOCS:
                with open(os.path.join(corpus, name), 'w', encoding='utf-8') as fh:
                    fh.write(text)
            out = os.path.join(tmp, 'out.json')
            r = subprocess.run([sys.executable, '-m', 'experiments.annotation_sample',
                                '--corpus', corpus, '--genre', GENRE_PATH, '--split-seed', '1',
                                '--test-fraction', '0.99', '--n', '20', '--out', out, *extra],
                               cwd=root, capture_output=True)
            m = json.load(open(out, encoding='utf-8')) if r.returncode == 0 else None
        return r.returncode, m

    def test_flags(self):
        code, m = self.cli('--max-per-document', '5', '--min-chars', '3')
        self.assertEqual(code, 0)
        self.assertEqual(m['max_per_document'], 5)
        self.assertLessEqual(m['drawn_per_document_max'], 5)

    def test_invalid_values_exit_2(self):
        for flag, bad in (('--max-per-document', '0'), ('--max-per-document', '-2'),
                          ('--max-per-document', 'x'), ('--max-per-document', '1.5'),
                          ('--min-chars', '-1'), ('--min-chars', 'y')):
            self.assertEqual(self.cli(flag, bad)[0], 2, (flag, bad))


if __name__ == '__main__':
    unittest.main()


class InferredSectionTests(unittest.TestCase):
    """CO-14(b): inferred section boundaries. LLM-built synthetic fixtures."""
    FLAT = ('---\ntitle: x\n---\nOpening invented line.\n\n**Part one**\n\n'
            'Invented alpha sentence. Invented beta sentence.\n\n'
            '**Part two**\n\nInvented gamma sentence.\n')
    # full-line indices: 5 = '**Part one**', 9 = '**Part two**' (front matter counted)
    SECS = [{'start_line': 5, 'level': 1, 'title_line': 5, 'inferred': True,
             'method': 'formatting'},
            {'start_line': 9, 'level': 1, 'title_line': 9, 'inferred': True,
             'method': 'formatting'}]

    def test_boundaries_advance_index_and_type(self):
        rows = a.document_sentences('f.md', self.FLAT, {}, inferred=self.SECS)
        got = [(r['section_type'], r['section_index'], r['heading']) for r in rows]
        self.assertEqual(got, [('unknown', 0, None), ('inferred', 1, None),
                               ('inferred', 1, None), ('inferred', 1, None),
                               ('inferred', 2, None), ('inferred', 2, None)])
        self.assertNotEqual(a.INFERRED, a.UNKNOWN)

    def test_backward_compatible_signature(self):
        self.assertEqual(a.document_sentences('f.md', self.FLAT, {}),
                         a.document_sentences('f.md', self.FLAT, {}, inferred=None))
        self.assertEqual({r['section_type'] for r in a.document_sentences('f.md', self.FLAT, {})},
                         {'unknown'})

    def test_manifest_strata_and_counts(self):
        split = DocumentSplit(['train.md'], ['f.md'])
        m = a.build_manifest(iter([('f.md', self.FLAT)]), split, GENRE, n=100,
                             inferred={'f.md': self.SECS})
        self.assertEqual(m['inferred_documents'], 1)
        self.assertEqual(m['inferred_sentences'], 5)
        self.assertEqual(m['candidates_per_stratum'], {'f.md|inferred': 5, 'f.md|unknown': 1})
        self.assertNotIn('Part', json.dumps(m))

    def test_no_inferred_is_byte_identical(self):
        base = json.dumps(a.build_manifest(iter(DOCS), SPLIT, GENRE, n=10), sort_keys=True)
        for inf in (None, {}, {'r0.md': []}):
            got = a.build_manifest(iter(DOCS), SPLIT, GENRE, n=10, inferred=inf)
            self.assertEqual(json.dumps(got, sort_keys=True), base)

    def test_heading_documents_ignore_inferred(self):
        bogus = {d: [{'start_line': 2, 'level': 1, 'title_line': 2, 'inferred': True,
                      'method': 'formatting'}] for d, _ in DOCS}
        base = a.build_manifest(iter(DOCS), SPLIT, GENRE, n=10)
        self.assertEqual(a.build_manifest(iter(DOCS), SPLIT, GENRE, n=10, inferred=bogus), base)

    def test_cli_sections_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = os.path.join(tmp, 'c')
            os.mkdir(corpus)
            with open(os.path.join(corpus, 'f.md'), 'w', encoding='utf-8') as fh:
                fh.write(self.FLAT)
            secs = os.path.join(tmp, 'sections.json')
            with open(secs, 'w', encoding='utf-8') as fh:
                json.dump({'schema': 1, 'documents': {
                    'f.md': {'status': 'inferred', 'sections': self.SECS}}}, fh)
            out = os.path.join(tmp, 'm.json')
            a.main(['--corpus', corpus, '--genre', GENRE_PATH, '--split-seed', '0',
                    '--test-fraction', '0.5', '--out', out, '--sections', secs])
            with open(out, encoding='utf-8') as fh:
                self.assertEqual(json.load(fh)['inferred_documents'], 1)
