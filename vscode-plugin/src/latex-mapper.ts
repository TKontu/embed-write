// D-219 / D-217: LaTeX (.tex) and Markdown (.md) prose extractor & exact source-offset mapper.
// Uses splitCompletedSentences directly from editor/src/writing-mode.js (zero duplicated sentence-splitting logic).

import {
  splitCompletedSentences,
  type BlockInput,
  type CaretInput,
} from '../../editor/src/writing-mode.js';

export type SupportedLanguageId = 'latex' | 'markdown';

export interface MappedSentence {
  index: number;
  text: string;
  cleanStart: number;
  cleanEnd: number;
  sourceStart: number;
  sourceEnd: number;
  completed: boolean;
}

export interface MappedParagraph {
  nodeId: string;
  sectionId: string;
  sectionHeading: string;
  text: string;
  sourceStart: number;
  sourceEnd: number;
  /** Exact source start offset for each character in `text`. */
  startOffsets: number[];
  /** Exact source exclusive end offset for each character in `text`. */
  endOffsets: number[];
  sentences: MappedSentence[];
}

export interface MappedDocument {
  languageId: SupportedLanguageId;
  paragraphs: MappedParagraph[];
  blocks: BlockInput[];
  textById: Map<string, string>;
  sectionTitleById: Map<string, string>;
}

const NON_PROSE_ENVS = new Set([
  'equation',
  'align',
  'gather',
  'table',
  'figure',
  'tikzpicture',
  'lstlisting',
  'verbatim',
  'minted',
]);

const INLINE_UNWRAP_CMDS = new Set([
  'textbf',
  'emph',
  'textit',
  'texttt',
  'underline',
  'textrm',
  'textsf',
  'textsc',
]);

const CITE_CMDS = new Set(['cite', 'citep', 'citet', 'citeauthor', 'citeyear', 'parencite', 'textcite']);

const SECTION_CMDS = new Set([
  'part',
  'chapter',
  'section',
  'subsection',
  'subsubsection',
  'paragraph',
]);

const SKIP_ARG_CMDS = new Set([
  'label',
  'index',
  'vspace',
  'hspace',
  'bibliography',
  'bibliographystyle',
  'addbibresource',
  'usepackage',
  'documentclass',
]);

function slugifySection(heading: string, fallbackIdx: number): string {
  const slug = heading
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
  return slug ? `sec-${slug}` : `sec-${fallbackIdx}`;
}

/**
 * Map a `[cleanStart, cleanEnd)` span inside a `MappedParagraph` back to exact
 * `[sourceStart, sourceEnd)` character offsets in the raw document.
 */
export function mapCleanRangeToSource(
  paragraph: Pick<MappedParagraph, 'startOffsets' | 'endOffsets' | 'sourceStart' | 'sourceEnd'>,
  cleanStart: number,
  cleanEnd: number,
): { sourceStart: number; sourceEnd: number } {
  const len = paragraph.startOffsets.length;
  if (len === 0 || cleanEnd <= cleanStart) {
    return { sourceStart: paragraph.sourceStart, sourceEnd: paragraph.sourceStart };
  }
  const sIdx = Math.max(0, Math.min(len - 1, cleanStart));
  const eIdx = Math.max(sIdx, Math.min(len - 1, cleanEnd - 1));
  return {
    sourceStart: paragraph.startOffsets[sIdx],
    sourceEnd: paragraph.endOffsets[eIdx],
  };
}

/**
 * Map a raw document cursor offset to a `CaretInput` (`{ nodeId, offset }`) in the mapped
 * prose paragraphs, or `null` if the cursor is outside all prose paragraphs (e.g. preamble/equation).
 */
export function mapSourceOffsetToCaret(
  paragraphs: readonly MappedParagraph[],
  sourceOffset: number,
): CaretInput | null {
  for (const p of paragraphs) {
    if (sourceOffset < p.sourceStart || sourceOffset > p.sourceEnd) continue;
    const len = p.startOffsets.length;
    if (len === 0) return { nodeId: p.nodeId, offset: 0 };
    for (let i = 0; i < len; i += 1) {
      if (sourceOffset <= p.startOffsets[i]) {
        return { nodeId: p.nodeId, offset: i };
      }
      if (sourceOffset < p.endOffsets[i]) {
        return { nodeId: p.nodeId, offset: i + 1 };
      }
    }
    return { nodeId: p.nodeId, offset: len };
  }
  return null;
}

class ParagraphBuilder {
  private chars: string[] = [];
  private starts: number[] = [];
  private ends: number[] = [];
  private lastWasSpace = true;

  pushChar(ch: string, srcStart: number, srcEnd: number): void {
    const isSpace = /\s/.test(ch);
    if (isSpace) {
      if (this.lastWasSpace) return;
      this.chars.push(' ');
      this.starts.push(srcStart);
      this.ends.push(srcEnd);
      this.lastWasSpace = true;
      return;
    }
    this.chars.push(ch);
    this.starts.push(srcStart);
    this.ends.push(srcEnd);
    this.lastWasSpace = false;
  }

  pushToken(token: string, srcStart: number, srcEnd: number): void {
    for (let i = 0; i < token.length; i += 1) {
      this.pushChar(token[i], srcStart, srcEnd);
    }
  }

  isEmpty(): boolean {
    return this.chars.length === 0 || (this.chars.length === 1 && this.chars[0] === ' ');
  }

  flush(
    nodeId: string,
    sectionId: string,
    sectionHeading: string,
    requireTrailingSpace = false,
  ): MappedParagraph | null {
    // Trim trailing whitespace
    while (this.chars.length > 0 && this.chars[this.chars.length - 1] === ' ') {
      this.chars.pop();
      this.starts.pop();
      this.ends.pop();
    }
    // Trim leading whitespace
    let lead = 0;
    while (lead < this.chars.length && this.chars[lead] === ' ') {
      lead += 1;
    }
    if (lead > 0) {
      this.chars.splice(0, lead);
      this.starts.splice(0, lead);
      this.ends.splice(0, lead);
    }
    if (this.chars.length === 0) {
      this.reset();
      return null;
    }

    const text = this.chars.join('');
    const startOffsets = this.starts.slice();
    const endOffsets = this.ends.slice();
    const sourceStart = startOffsets[0];
    const sourceEnd = endOffsets[endOffsets.length - 1];

    const split = splitCompletedSentences(text, { requireTrailingSpace });
    const sentences: MappedSentence[] = [];
    let idx = 0;
    for (const s of split.completed) {
      const range = mapCleanRangeToSource({ startOffsets, endOffsets, sourceStart, sourceEnd }, s.start, s.end);
      sentences.push({
        index: idx++,
        text: s.text,
        cleanStart: s.start,
        cleanEnd: s.end,
        sourceStart: range.sourceStart,
        sourceEnd: range.sourceEnd,
        completed: true,
      });
    }
    if (split.incomplete) {
      const s = split.incomplete;
      const range = mapCleanRangeToSource({ startOffsets, endOffsets, sourceStart, sourceEnd }, s.start, s.end);
      sentences.push({
        index: idx++,
        text: s.text,
        cleanStart: s.start,
        cleanEnd: s.end,
        sourceStart: range.sourceStart,
        sourceEnd: range.sourceEnd,
        completed: false,
      });
    }

    this.reset();
    return {
      nodeId,
      sectionId,
      sectionHeading,
      text,
      sourceStart,
      sourceEnd,
      startOffsets,
      endOffsets,
      sentences,
    };
  }

  reset(): void {
    this.chars = [];
    this.starts = [];
    this.ends = [];
    this.lastWasSpace = true;
  }
}

/**
 * Find the matching closing delimiter (`}` or `]`) starting from `openIdx` (which must point
 * at the opening `{` or `[`), respecting nested delimiters and escaped characters (`\{`, `\}`, `\%`).
 * Returns the index of the closing delimiter, or `-1` if unbalanced.
 */
function findMatchingDelimiter(src: string, openIdx: number, openCh: '{' | '[', closeCh: '}' | ']'): number {
  if (src[openIdx] !== openCh) return -1;
  let depth = 0;
  let i = openIdx;
  while (i < src.length) {
    const ch = src[i];
    if (ch === '\\') {
      i += 2;
      continue;
    }
    if (ch === '%') {
      // Skip line comment inside group
      const nl = src.indexOf('\n', i);
      if (nl === -1) return -1;
      i = nl + 1;
      continue;
    }
    if (ch === openCh) {
      depth += 1;
    } else if (ch === closeCh) {
      depth -= 1;
      if (depth === 0) return i;
    }
    i += 1;
  }
  return -1;
}

/** Skip horizontal whitespace and single newlines between command and its argument. */
function skipCmdSpaces(src: string, idx: number, end: number): number {
  let i = idx;
  while (i < end && (src[i] === ' ' || src[i] === '\t')) i += 1;
  return i;
}

/** Find `\begin{document}` body range if present; otherwise `[0, src.length)`. */
function findLatexDocumentBounds(src: string): { start: number; end: number } {
  // Ignore commented-out \begin{document}
  const beginRe = /\\begin\s*\{document\}/g;
  let bodyStart = 0;
  let m: RegExpExecArray | null;
  while ((m = beginRe.exec(src)) !== null) {
    if (!isPositionCommented(src, m.index)) {
      bodyStart = m.index + m[0].length;
      break;
    }
  }

  let bodyEnd = src.length;
  const endRe = /\\end\s*\{document\}/g;
  endRe.lastIndex = bodyStart;
  while ((m = endRe.exec(src)) !== null) {
    if (!isPositionCommented(src, m.index)) {
      bodyEnd = m.index;
      break;
    }
  }
  return { start: bodyStart, end: bodyEnd };
}

/** Check if `pos` lies inside a `%` line comment on its line. */
function isPositionCommented(src: string, pos: number): boolean {
  const lineStart = src.lastIndexOf('\n', pos - 1) + 1;
  for (let i = lineStart; i < pos; i += 1) {
    if (src[i] === '%') {
      let bs = 0;
      let j = i - 1;
      while (j >= lineStart && src[j] === '\\') {
        bs += 1;
        j -= 1;
      }
      if (bs % 2 === 0) return true;
    }
  }
  return false;
}

/** Strip simple LaTeX formatting from a section title string for clean display. */
function cleanLatexHeadingText(raw: string): string {
  return raw
    .replace(/\\(?:textbf|emph|textit|texttt|underline|textrm|textsf|textsc)\s*\{([^{}]*)\}/g, '$1')
    .replace(/~/g, ' ')
    .replace(/\\%/g, '%')
    .replace(/\s+/g, ' ')
    .trim();
}

/**
 * Extract clean prose paragraphs & exact source-offset maps from a LaTeX (`.tex`) document.
 */
export function mapLatexDocument(src: string): MappedDocument {
  const { start: docStart, end: docEnd } = findLatexDocumentBounds(src);
  const paragraphs: MappedParagraph[] = [];
  const builder = new ParagraphBuilder();
  let sectionCount = 0;
  let sectionId = 'doc';
  let sectionHeading = '';

  const flushParagraph = (): void => {
    const p = builder.flush(`p-${paragraphs.length}`, sectionId, sectionHeading);
    if (p) paragraphs.push(p);
  };

  /**
   * Process a slice `[rangeStart, rangeEnd)` of LaTeX source into `builder`.
   * When `inlineOnly` is true (e.g. inside `\textbf{...}`), paragraph breaks are not flushed.
   */
  const walk = (rangeStart: number, rangeEnd: number, inlineOnly: boolean): void => {
    let i = rangeStart;
    while (i < rangeEnd) {
      const ch = src[i];

      // 1. Line comment `%` (unescaped)
      if (ch === '%') {
        const nl = src.indexOf('\n', i);
        if (nl === -1 || nl >= rangeEnd) break;
        // Consume comment up to newline; treat newline as whitespace unless it's part of a blank line
        i = nl;
        continue;
      }

      // 2. Newlines and blank-line paragraph breaks
      if (ch === '\n' || ch === '\r') {
        let j = i;
        let newlines = 0;
        while (j < rangeEnd) {
          if (src[j] === '\r') {
            j += 1;
          } else if (src[j] === '\n') {
            newlines += 1;
            j += 1;
          } else if (src[j] === ' ' || src[j] === '\t') {
            j += 1;
          } else if (src[j] === '%') {
            // Comment-only line does not break a paragraph by itself unless already >= 2 newlines
            const nl = src.indexOf('\n', j);
            j = nl === -1 || nl >= rangeEnd ? rangeEnd : nl + 1;
          } else {
            break;
          }
        }
        if (!inlineOnly && newlines >= 2) {
          flushParagraph();
        } else {
          builder.pushChar(' ', i, j);
        }
        i = j;
        continue;
      }

      // 3. Display math $$ ... $$
      if (ch === '$' && i + 1 < rangeEnd && src[i + 1] === '$') {
        const close = src.indexOf('$$', i + 2);
        if (!inlineOnly) flushParagraph();
        if (close === -1 || close >= rangeEnd) {
          i = rangeEnd;
        } else {
          i = close + 2;
        }
        continue;
      }

      // 4. Inline math $ ... $ (preserve content cleanly without $ delimiters)
      if (ch === '$') {
        let close = i + 1;
        while (close < rangeEnd) {
          if (src[close] === '\\') {
            close += 2;
            continue;
          }
          if (src[close] === '$') break;
          close += 1;
        }
        if (close < rangeEnd && src[close] === '$') {
          const inner = src.slice(i + 1, close).replace(/\s+/g, ' ').trim();
          if (inner) {
            builder.pushToken(inner, i, close + 1);
          }
          i = close + 1;
          continue;
        }
        i += 1;
        continue;
      }

      // 5. Non-breaking space `~` -> single space
      if (ch === '~') {
        builder.pushChar(' ', i, i + 1);
        i += 1;
        continue;
      }

      // 6. Backslash commands and escapes
      if (ch === '\\') {
        if (i + 1 >= rangeEnd) {
          i += 1;
          continue;
        }
        const next = src[i + 1];

        // Display math \[ ... \]
        if (next === '[') {
          const close = src.indexOf('\\]', i + 2);
          if (!inlineOnly) flushParagraph();
          i = close === -1 || close >= rangeEnd ? rangeEnd : close + 2;
          continue;
        }

        // Inline math \( ... \)
        if (next === '(') {
          const close = src.indexOf('\\)', i + 2);
          if (close !== -1 && close < rangeEnd) {
            const inner = src.slice(i + 2, close).replace(/\s+/g, ' ').trim();
            if (inner) builder.pushToken(inner, i, close + 2);
            i = close + 2;
          } else {
            i += 2;
          }
          continue;
        }

        // Escaped punctuation: \%, \$, \&, \#, \_, \{, \}
        if ('%$&_#{}'.includes(next)) {
          builder.pushChar(next, i, i + 2);
          i += 2;
          continue;
        }

        // Line break \\ or explicit space `\ `
        if (next === '\\' || next === ' ' || next === ',' || next === ';' || next === ':') {
          builder.pushChar(' ', i, i + 2);
          i += 2;
          continue;
        }

        // Control word: \commandName[*]?
        if (/[A-Za-z]/.test(next)) {
          let cmdEnd = i + 1;
          while (cmdEnd < rangeEnd && /[A-Za-z]/.test(src[cmdEnd])) cmdEnd += 1;
          const cmdName = src.slice(i + 1, cmdEnd);
          let afterCmd = cmdEnd;
          if (afterCmd < rangeEnd && src[afterCmd] === '*') afterCmd += 1;

          // \par -> paragraph break
          if (cmdName === 'par') {
            if (!inlineOnly) flushParagraph();
            i = afterCmd;
            continue;
          }

          // \begin{env} ... \end{env}
          if (cmdName === 'begin') {
            const argStart = skipCmdSpaces(src, afterCmd, rangeEnd);
            if (argStart < rangeEnd && src[argStart] === '{') {
              const argClose = findMatchingDelimiter(src, argStart, '{', '}');
              if (argClose !== -1 && argClose < rangeEnd) {
                const rawEnv = src.slice(argStart + 1, argClose).trim();
                const baseEnv = rawEnv.endsWith('*') ? rawEnv.slice(0, -1) : rawEnv;
                if (NON_PROSE_ENVS.has(baseEnv)) {
                  if (!inlineOnly) flushParagraph();
                  const endTag = `\\end{${rawEnv}}`;
                  const endPos = src.indexOf(endTag, argClose + 1);
                  i = endPos === -1 || endPos >= rangeEnd ? rangeEnd : endPos + endTag.length;
                  continue;
                }
                // For prose environments (e.g. abstract, quote, itemize), skip the \begin{env} tag
                // and optional [...] args, flush paragraph boundary, and continue walking inside.
                if (!inlineOnly) flushParagraph();
                let nextPos = argClose + 1;
                const optStart = skipCmdSpaces(src, nextPos, rangeEnd);
                if (optStart < rangeEnd && src[optStart] === '[') {
                  const optClose = findMatchingDelimiter(src, optStart, '[', ']');
                  if (optClose !== -1 && optClose < rangeEnd) nextPos = optClose + 1;
                }
                i = nextPos;
                continue;
              }
            }
          }

          // \end{env} for prose environments
          if (cmdName === 'end') {
            const argStart = skipCmdSpaces(src, afterCmd, rangeEnd);
            if (argStart < rangeEnd && src[argStart] === '{') {
              const argClose = findMatchingDelimiter(src, argStart, '{', '}');
              if (argClose !== -1 && argClose < rangeEnd) {
                if (!inlineOnly) flushParagraph();
                i = argClose + 1;
                continue;
              }
            }
          }

          // Sectioning commands: \section[*][short]{Heading}
          if (SECTION_CMDS.has(cmdName)) {
            if (!inlineOnly) flushParagraph();
            let pos = skipCmdSpaces(src, afterCmd, rangeEnd);
            if (pos < rangeEnd && src[pos] === '[') {
              const optClose = findMatchingDelimiter(src, pos, '[', ']');
              if (optClose !== -1 && optClose < rangeEnd) {
                pos = skipCmdSpaces(src, optClose + 1, rangeEnd);
              }
            }
            if (pos < rangeEnd && src[pos] === '{') {
              const closeBrace = findMatchingDelimiter(src, pos, '{', '}');
              if (closeBrace !== -1 && closeBrace < rangeEnd) {
                sectionCount += 1;
                sectionHeading = cleanLatexHeadingText(src.slice(pos + 1, closeBrace));
                sectionId = slugifySection(sectionHeading, sectionCount);
                i = closeBrace + 1;
                continue;
              }
            }
            i = afterCmd;
            continue;
          }

          // Inline formatting unwrap: \textbf{...}, \emph{...}, \textit{...}, \texttt{...}, \underline{...}
          if (INLINE_UNWRAP_CMDS.has(cmdName)) {
            const argStart = skipCmdSpaces(src, afterCmd, rangeEnd);
            if (argStart < rangeEnd && src[argStart] === '{') {
              const argClose = findMatchingDelimiter(src, argStart, '{', '}');
              if (argClose !== -1 && argClose < rangeEnd) {
                walk(argStart + 1, argClose, true);
                i = argClose + 1;
                continue;
              }
            }
            i = afterCmd;
            continue;
          }

          // Citations: \cite[...][...]{key1,key2}, \citep{...}, \citet{...}
          if (CITE_CMDS.has(cmdName)) {
            let pos = skipCmdSpaces(src, afterCmd, rangeEnd);
            while (pos < rangeEnd && src[pos] === '[') {
              const optClose = findMatchingDelimiter(src, pos, '[', ']');
              if (optClose === -1 || optClose >= rangeEnd) break;
              pos = skipCmdSpaces(src, optClose + 1, rangeEnd);
            }
            if (pos < rangeEnd && src[pos] === '{') {
              const argClose = findMatchingDelimiter(src, pos, '{', '}');
              if (argClose !== -1 && argClose < rangeEnd) {
                const rawKeys = src.slice(pos + 1, argClose).replace(/\s+/g, ' ').trim();
                const citeText = rawKeys ? `(${rawKeys})` : '(cite)';
                builder.pushToken(citeText, i, argClose + 1);
                i = argClose + 1;
                continue;
              }
            }
            i = afterCmd;
            continue;
          }

          // Cross-references: \ref{...}, \eqref{...}, \autoref{...}, \cref{...}
          if (cmdName === 'ref' || cmdName === 'eqref' || cmdName === 'autoref' || cmdName === 'cref' || cmdName === 'Cref') {
            const argStart = skipCmdSpaces(src, afterCmd, rangeEnd);
            if (argStart < rangeEnd && src[argStart] === '{') {
              const argClose = findMatchingDelimiter(src, argStart, '{', '}');
              if (argClose !== -1 && argClose < rangeEnd) {
                const token = cmdName === 'eqref' ? '(1)' : '1';
                builder.pushToken(token, i, argClose + 1);
                i = argClose + 1;
                continue;
              }
            }
            i = afterCmd;
            continue;
          }

          // Skipped metadata/layout commands with `{...}` argument
          if (SKIP_ARG_CMDS.has(cmdName)) {
            let pos = skipCmdSpaces(src, afterCmd, rangeEnd);
            if (pos < rangeEnd && src[pos] === '[') {
              const optClose = findMatchingDelimiter(src, pos, '[', ']');
              if (optClose !== -1 && optClose < rangeEnd) {
                pos = skipCmdSpaces(src, optClose + 1, rangeEnd);
              }
            }
            if (pos < rangeEnd && src[pos] === '{') {
              const argClose = findMatchingDelimiter(src, pos, '{', '}');
              if (argClose !== -1 && argClose < rangeEnd) {
                i = argClose + 1;
                continue;
              }
            }
            i = afterCmd;
            continue;
          }

          // \item -> start a new prose block if in list
          if (cmdName === 'item') {
            if (!inlineOnly) flushParagraph();
            let pos = skipCmdSpaces(src, afterCmd, rangeEnd);
            if (pos < rangeEnd && src[pos] === '[') {
              const optClose = findMatchingDelimiter(src, pos, '[', ']');
              if (optClose !== -1 && optClose < rangeEnd) pos = optClose + 1;
            }
            i = pos;
            continue;
          }

          // Any other unknown command: skip command token itself (leave any following text intact)
          i = afterCmd;
          continue;
        }

        // Unknown single-char escape
        i += 2;
        continue;
      }

      // 7. Stray grouping braces `{` / `}` in prose
      if (ch === '{' || ch === '}') {
        i += 1;
        continue;
      }

      // 8. Normal prose character
      builder.pushChar(ch, i, i + 1);
      i += 1;
    }
  };

  walk(docStart, docEnd, false);
  flushParagraph();

  return buildMappedDocument('latex', paragraphs);
}

/**
 * Extract clean prose paragraphs & exact source-offset maps from a Markdown (`.md`) document.
 * Skips YAML frontmatter, fenced code blocks (``` / ~~~), display math ($$ ... $$), and tables (| ... |).
 */
export function mapMarkdownDocument(src: string): MappedDocument {
  const paragraphs: MappedParagraph[] = [];
  const builder = new ParagraphBuilder();
  let sectionCount = 0;
  let sectionId = 'doc';
  let sectionHeading = '';

  const flushParagraph = (): void => {
    const p = builder.flush(`p-${paragraphs.length}`, sectionId, sectionHeading);
    if (p) paragraphs.push(p);
  };

  // Split into lines while tracking exact character offsets
  const lines: Array<{ text: string; start: number; end: number }> = [];
  let offset = 0;
  while (offset <= src.length) {
    const nl = src.indexOf('\n', offset);
    if (nl === -1) {
      lines.push({ text: src.slice(offset), start: offset, end: src.length });
      break;
    }
    const lineText = src.slice(offset, nl).replace(/\r$/, '');
    lines.push({ text: lineText, start: offset, end: nl });
    offset = nl + 1;
  }

  let idx = 0;

  // 1. Skip YAML frontmatter at top of document
  if (lines.length > 0 && lines[0].text.trim() === '---') {
    let closeLine = -1;
    for (let k = 1; k < lines.length; k += 1) {
      const t = lines[k].text.trim();
      if (t === '---' || t === '...') {
        closeLine = k;
        break;
      }
    }
    if (closeLine !== -1) {
      idx = closeLine + 1;
    }
  }

  let inFence: string | null = null;
  let inDisplayMath = false;

  for (; idx < lines.length; idx += 1) {
    const line = lines[idx];
    const trimmed = line.text.trim();

    // Fenced code blocks (``` or ~~~)
    const fenceMatch = /^(`{3,}|~{3,})/.exec(trimmed);
    if (fenceMatch) {
      flushParagraph();
      const marker = fenceMatch[1][0];
      if (inFence === null) {
        inFence = marker;
      } else if (inFence === marker) {
        inFence = null;
      }
      continue;
    }
    if (inFence !== null) continue;

    // Display math blocks ($$ ... $$)
    if (trimmed.startsWith('$$')) {
      flushParagraph();
      if (trimmed.length > 2 && trimmed.endsWith('$$')) {
        // Single-line $$ ... $$
        continue;
      }
      inDisplayMath = !inDisplayMath;
      continue;
    }
    if (inDisplayMath) continue;

    // Blank line
    if (trimmed.length === 0) {
      flushParagraph();
      continue;
    }

    // Markdown table row (starts with `|` or contains `|` separator row)
    if (trimmed.startsWith('|') || /^:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+$/.test(trimmed)) {
      flushParagraph();
      continue;
    }

    // Heading (# .. ######)
    const headingMatch = /^(#{1,6})\s+(.+?)\s*#*$/.exec(trimmed);
    if (headingMatch) {
      flushParagraph();
      sectionCount += 1;
      sectionHeading = headingMatch[2].trim();
      sectionId = slugifySection(sectionHeading, sectionCount);
      continue;
    }

    // Horizontal rule
    if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
      flushParagraph();
      continue;
    }

    // Normal prose line: append characters with exact source offsets
    if (!builder.isEmpty()) {
      builder.pushChar(' ', line.start > 0 ? line.start - 1 : line.start, line.start);
    }
    for (let c = 0; c < line.text.length; c += 1) {
      builder.pushChar(line.text[c], line.start + c, line.start + c + 1);
    }
  }

  flushParagraph();
  return buildMappedDocument('markdown', paragraphs);
}

function buildMappedDocument(languageId: SupportedLanguageId, paragraphs: MappedParagraph[]): MappedDocument {
  const blocks: BlockInput[] = [];
  const textById = new Map<string, string>();
  const sectionTitleById = new Map<string, string>();

  for (const p of paragraphs) {
    blocks.push({
      nodeId: p.nodeId,
      text: p.text,
      sectionId: p.sectionId,
      sectionHeading: p.sectionHeading,
    });
    textById.set(p.nodeId, p.text);
    if (p.sectionHeading) {
      sectionTitleById.set(p.nodeId, p.sectionHeading);
    }
  }

  return {
    languageId,
    paragraphs,
    blocks,
    textById,
    sectionTitleById,
  };
}

/**
 * Dispatch to the appropriate mapper for a VS Code language ID (`latex` or `markdown`).
 */
export function mapDocumentText(src: string, languageId: SupportedLanguageId): MappedDocument {
  return languageId === 'latex' ? mapLatexDocument(src) : mapMarkdownDocument(src);
}
