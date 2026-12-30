import { describe, expect, it } from 'vitest';
import {
  mapLatexDocument,
  mapMarkdownDocument,
  mapCleanRangeToSource,
  mapSourceOffsetToCaret,
} from '../src/latex-mapper';

describe('latex-mapper (.tex)', () => {
  it('skips preamble before \\begin{document} and anything after \\end{document}', () => {
    const tex = [
      '\\documentclass{article}',
      '\\usepackage{amsmath}',
      '\\title{Ignored Preamble Title}',
      '\\begin{document}',
      '\\section{Introduction}',
      'First sentence in body. Second sentence in body.',
      '\\end{document}',
      'Trailing text after end document should never appear.',
    ].join('\n');

    const mapped = mapLatexDocument(tex);
    expect(mapped.paragraphs).toHaveLength(1);
    expect(mapped.paragraphs[0].sectionHeading).toBe('Introduction');
    expect(mapped.paragraphs[0].text).toBe('First sentence in body. Second sentence in body.');
    expect(mapped.paragraphs[0].sentences).toHaveLength(2);

    // Exact source-offset round-trip
    for (const s of mapped.paragraphs[0].sentences) {
      expect(tex.slice(s.sourceStart, s.sourceEnd)).toBe(s.text);
    }
  });

  it('skips % line comments while preserving escaped \\% in prose', () => {
    const tex = [
      '\\begin{document}',
      '% Whole line comment that must be ignored.',
      'Accuracy reached 94\\% on the held-out split. % inline comment ignored',
      'Recall stayed above 90\\% overall.',
      '\\end{document}',
    ].join('\n');

    const mapped = mapLatexDocument(tex);
    expect(mapped.paragraphs).toHaveLength(1);
    expect(mapped.paragraphs[0].text).toBe(
      'Accuracy reached 94% on the held-out split. Recall stayed above 90% overall.',
    );
    expect(mapped.paragraphs[0].sentences).toHaveLength(2);
    expect(tex.slice(mapped.paragraphs[0].sentences[0].sourceStart, mapped.paragraphs[0].sentences[0].sourceEnd))
      .toBe('Accuracy reached 94\\% on the held-out split.');
    expect(tex.slice(mapped.paragraphs[0].sentences[1].sourceStart, mapped.paragraphs[0].sentences[1].sourceEnd))
      .toBe('Recall stayed above 90\\% overall.');
  });

  it('keeps a % comment-only line between prose lines in ONE paragraph (LF and CRLF) with exact source offsets', () => {
    const texLf = '\\begin{document}\nLine 1.\n% comment-only line\nLine 2.\n\\end{document}';
    const mappedLf = mapLatexDocument(texLf);
    expect(mappedLf.paragraphs).toHaveLength(1);
    expect(mappedLf.paragraphs[0].text).toBe('Line 1. Line 2.');
    expect(mappedLf.paragraphs[0].sentences).toHaveLength(2);
    expect(
      texLf.slice(
        mappedLf.paragraphs[0].sentences[0].sourceStart,
        mappedLf.paragraphs[0].sentences[0].sourceEnd,
      ),
    ).toBe('Line 1.');
    expect(
      texLf.slice(
        mappedLf.paragraphs[0].sentences[1].sourceStart,
        mappedLf.paragraphs[0].sentences[1].sourceEnd,
      ),
    ).toBe('Line 2.');

    const texCrlf = '\\begin{document}\r\nLine 1.\r\n% comment-only line\r\nLine 2.\r\n\\end{document}';
    const mappedCrlf = mapLatexDocument(texCrlf);
    expect(mappedCrlf.paragraphs).toHaveLength(1);
    expect(mappedCrlf.paragraphs[0].text).toBe('Line 1. Line 2.');
    expect(mappedCrlf.paragraphs[0].sentences).toHaveLength(2);
    expect(
      texCrlf.slice(
        mappedCrlf.paragraphs[0].sentences[0].sourceStart,
        mappedCrlf.paragraphs[0].sentences[0].sourceEnd,
      ),
    ).toBe('Line 1.');
    expect(
      texCrlf.slice(
        mappedCrlf.paragraphs[0].sentences[1].sourceStart,
        mappedCrlf.paragraphs[0].sentences[1].sourceEnd,
      ),
    ).toBe('Line 2.');
  });

  it('splits into TWO paragraphs when a genuine blank line appears before or after a % comment-only line', () => {
    const blankBefore = '\\begin{document}\nLine 1.\n\n% comment-only line\nLine 2.\n\\end{document}';
    const mappedBefore = mapLatexDocument(blankBefore);
    expect(mappedBefore.paragraphs.map((p) => p.text)).toEqual(['Line 1.', 'Line 2.']);

    const blankAfter = '\\begin{document}\nLine 1.\n% comment-only line\n\nLine 2.\n\\end{document}';
    const mappedAfter = mapLatexDocument(blankAfter);
    expect(mappedAfter.paragraphs.map((p) => p.text)).toEqual(['Line 1.', 'Line 2.']);

    const blankAfterCrlf = '\\begin{document}\r\nLine 1.\r\n% comment-only line\r\n\r\nLine 2.\r\n\\end{document}';
    const mappedAfterCrlf = mapLatexDocument(blankAfterCrlf);
    expect(mappedAfterCrlf.paragraphs.map((p) => p.text)).toEqual(['Line 1.', 'Line 2.']);
  });

  it('skips all 9 non-prose environments (unstarred and starred) plus display math', () => {
    const envs = [
      'equation',
      'equation*',
      'align',
      'align*',
      'gather',
      'gather*',
      'table',
      'table*',
      'figure',
      'figure*',
      'tikzpicture',
      'lstlisting',
      'verbatim',
      'minted',
    ];
    const blocks = envs.map(
      (env) => `\\begin{${env}}\nNON_PROSE_${env.toUpperCase()}_MARKER = 123.\n\\end{${env}}`,
    );
    const tex = [
      '\\begin{document}',
      'Opening prose paragraph.',
      ...blocks,
      '\\[ x^2 + y^2 = z^2 \\]',
      '$$ E = mc^2 $$',
      'Closing prose paragraph.',
      '\\end{document}',
    ].join('\n\n');

    const mapped = mapLatexDocument(tex);
    expect(mapped.paragraphs.map((p) => p.text)).toEqual([
      'Opening prose paragraph.',
      'Closing prose paragraph.',
    ]);
    const joined = mapped.paragraphs.map((p) => p.text).join(' ');
    expect(joined).not.toContain('NON_PROSE_');
    expect(joined).not.toContain('mc^2');
    expect(joined).not.toContain('x^2');
  });

  it('unwraps nested inline formatting commands and preserves exact source spans', () => {
    const tex = [
      '\\begin{document}',
      'We \\textbf{highlight \\emph{nested \\textit{formatting} and \\texttt{code}}} here. Next sentence follows.',
      '\\end{document}',
    ].join('\n');

    const mapped = mapLatexDocument(tex);
    expect(mapped.paragraphs).toHaveLength(1);
    const p = mapped.paragraphs[0];
    expect(p.text).toBe('We highlight nested formatting and code here. Next sentence follows.');
    expect(p.sentences).toHaveLength(2);
    expect(tex.slice(p.sentences[0].sourceStart, p.sentences[0].sourceEnd)).toBe(
      'We \\textbf{highlight \\emph{nested \\textit{formatting} and \\texttt{code}}} here.',
    );
    expect(tex.slice(p.sentences[1].sourceStart, p.sentences[1].sourceEnd)).toBe(
      'Next sentence follows.',
    );
  });

  it('preserves \\cite, \\citep, and \\citet cues with optional arguments', () => {
    const tex = [
      '\\begin{document}',
      'Prior work \\cite{smith2024} established the baseline. Later studies \\citep[p.~12]{jones2025,lee2025} confirmed this, as \\citet[see][ch.~2]{doe2023} noted.',
      '\\end{document}',
    ].join('\n');

    const mapped = mapLatexDocument(tex);
    expect(mapped.paragraphs).toHaveLength(1);
    const p = mapped.paragraphs[0];
    expect(p.text).toContain('(smith2024)');
    expect(p.text).toContain('(jones2025,lee2025)');
    expect(p.text).toContain('(doe2023)');
    expect(p.sentences).toHaveLength(2);
    expect(tex.slice(p.sentences[0].sourceStart, p.sentences[0].sourceEnd)).toBe(
      'Prior work \\cite{smith2024} established the baseline.',
    );
  });

  it('does not split sentences on Fig.~\\ref{...}, Eq.~\\eqref{...}, Sec.~\\ref{...}, e.g., i.e., or et al.', () => {
    const tex = [
      '\\begin{document}',
      'As shown in Fig.~\\ref{fig:curve} and Eq.~\\eqref{eq:loss}, e.g. under noise, Smith et al. observed stable convergence (see Sec.~\\ref{sec:method}, i.e. the ablation). This is the second sentence.',
      '\\end{document}',
    ].join('\n');

    const mapped = mapLatexDocument(tex);
    expect(mapped.paragraphs).toHaveLength(1);
    const p = mapped.paragraphs[0];
    expect(p.sentences).toHaveLength(2);
    expect(p.sentences[0].text).toContain('Fig. 1');
    expect(p.sentences[0].text).toContain('Eq. (1)');
    expect(p.sentences[0].text).toContain('Sec. 1');
    expect(p.sentences[1].text).toBe('This is the second sentence.');

    // Round-trip source offsets
    expect(tex.slice(p.sentences[1].sourceStart, p.sentences[1].sourceEnd)).toBe(
      'This is the second sentence.',
    );
  });

  it('maps raw cursor offsets back to clean paragraph CaretInput', () => {
    const tex = '\\begin{document}\nFirst paragraph here.\n\nSecond paragraph here.\n\\end{document}';
    const mapped = mapLatexDocument(tex);
    expect(mapped.paragraphs).toHaveLength(2);

    const secondStart = tex.indexOf('Second');
    const caret = mapSourceOffsetToCaret(mapped.paragraphs, secondStart + 3);
    expect(caret).toEqual({ nodeId: 'p-1', offset: 3 });

    // Preamble offset returns null
    expect(mapSourceOffsetToCaret(mapped.paragraphs, 2)).toBeNull();

    // Clean range helper returns exact source bounds
    const r = mapCleanRangeToSource(mapped.paragraphs[1], 0, 6);
    expect(tex.slice(r.sourceStart, r.sourceEnd)).toBe('Second');
  });
});

describe('latex-mapper (.md)', () => {
  it('skips YAML frontmatter, fenced code blocks, display math, and tables with exact source offsets', () => {
    const md = [
      '---',
      'title: Draft Paper',
      'author: Test',
      '---',
      '',
      '# Methods',
      '',
      'We evaluate the model on three datasets. Results are reported in Section 3.',
      '',
      '```python',
      'def hidden_code(): return 42',
      '```',
      '',
      '$$',
      '\\sum_{i=1}^n x_i = 0',
      '$$',
      '',
      '| Model | Score |',
      '| --- | --- |',
      '| A | 0.91 |',
      '',
      'Final prose paragraph after skipped blocks.',
    ].join('\n');

    const mapped = mapMarkdownDocument(md);
    expect(mapped.paragraphs).toHaveLength(2);
    expect(mapped.paragraphs[0].sectionHeading).toBe('Methods');
    expect(mapped.paragraphs[0].sentences).toHaveLength(2);
    expect(mapped.paragraphs[1].text).toBe('Final prose paragraph after skipped blocks.');

    for (const p of mapped.paragraphs) {
      for (const s of p.sentences) {
        expect(md.slice(s.sourceStart, s.sourceEnd)).toBe(s.text);
      }
    }
  });
});
