# Probes for the stream audit's unmeasured table (R313/A8, SA-01): counts only

**LLM-built.** An LLM executor (Claude) wrote the probes and this record and ran them on this host on
2026-12-04 at base bbc5b9d. No expert has checked it. Nothing was repaired. The fixtures of probes 3
and 4 are synthetic and were chosen by the executor, so their counts are counts of cases, not rates.

| Probe | Result | Verdict |
| --- | --- | --- |
| 1 Model directory | 3 of 3 files equal to the freeze; 0 different, 0 missing, 0 extra | does not bind |
| 2 Converters | 65 of 65 converted documents on MinerU; 0 on the fallback, 0 with an error | does not bind |
| 3 Block ids | 0 of 17 ids survive save and reopen (0 of 18 after an insert) | **binds** |
| 3b Block hash | 5 of 5 mark-only changes leave the hash the same | does not bind |
| 4 Round trip | of 46 cases: 27 byte-equal, 8 respelled, 2 lose emphasis, 6 change text, 3 refused | **binds** |

"Binds" means the probe showed the effect on the path that runs today. The scripts are in the last
section. Python is `/work/embed-write/.venv/bin/python`.

## 1. Model directory: the files equal the freeze

Command: `python -I p1.py`. It hashes each regular file of the model directory in 1 MiB blocks and
compares with `model_sha256` in the r312 freeze.

Counts: frozen 3, equal 3, different 0, missing 0, extra 0.

**Does not bind** for r312: the directory holds the frozen files. The gap in the code is real, though.
`run` would not notice another model directory:

- `check_freeze` (`experiments/epistemic_dims.py:115-123`) compares files, definitions, units and frame.
  It never reads `model_sha256`, which only `freeze` writes (line 109).
- The vector check (`experiments/epistemic_dims.py:358-363`) compares the units hash and the done count.
- `main` (line 432) loads whatever `--model-dir` names, and `run` embeds the contrast pairs with it. A
  different model would give directions that do not belong to the stored vectors.

No row is proposed. If the pilot is run again, comparing `model_sha256` in `check_freeze` is a small
addition.

## 2. Converters: no document used the fallback

Command: `python -I p2.py`, over the records of the R261 intake.

| Count | Value |
| --- | ---: |
| Files in `converted/ingest_report.json` | 73 |
| Converted (`ok`) | 65 (65 expected) |
| Not converted (`unsupported`, all Markdown files, no parser value) | 8 |
| Converted with `parser` = `mineru` | 65 |
| Converted with `parser` = `pypdf` | 0 |
| Converted with no parser value | 0 |
| With a `mineru_error`, any exception type | 0 |
| MinerU attempts: first / second | 62 / 3 |
| Documents in the pilot's frame | 65, all matched to a converted file |
| Fallback documents in the frame | 0 |

`manifest.json` in that folder is the manifest of a sentence draw and holds no parser field; the
converter is recorded only in `converted/ingest_report.json`.

**Does not bind** for the frame: there are no fallback documents in it. The fallback itself still exists
(`experiments/ingest.py`, `convert_pdf`) and does occur: the R259 run had 16 of 65 on pypdf
(`docs/todo-09-corpus.md`, CO-04). A later intake needs the same count. No row is proposed.

## 3. Block ids: none survive a reopen

Command: `node ids.mjs` in the temporary copy. One synthetic fixture (heading, two paragraphs, list, quote,
table). The probe opens it with `createEditor`, sends the same no-change transaction as the demo page
(`editor/demo/app.js:237`), edits, saves `getMarkdown()` through the demo server's `writeSampleText`, and
reopens. Blocks are paired by position between the document as saved and as reopened.

| Document | Blocks | Same id | Changed id | No id | Ids kept inside the session |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unedited | 17 | 0 | 17 | 0 | 17 of 17 |
| One paragraph edited | 17 | 0 | 17 | 0 | 17 of 17 |
| One paragraph inserted | 18 | 0 | 18 | 0 | 17 of 17 |

- Directly after the reopen, before any transaction, all blocks have **no** id (17, 17 and 18). `idPlugin`
  then gives new ones.
- The save leaves one file, the Markdown. No `<doc>.stw.json` is written.
- The unwired code works on this fixture: `buildSidecar` at save and `reattachIds` at open give 17 of 17,
  17 of 17 and 18 of 18 same ids.

**Binds.** `docs/architecture.md` section 5.2 states persistent node ids in a sidecar file. `createEditor`
(`editor/src/index.js:56`) uses `parseMarkdown` and neither reads nor writes one. No stored data was found
to depend on the ids yet: the demo's corrections are keyed by block position. So the cost starts when
links, provenance or edit-log entries are stored by id.

Proposed row (subsystem 06, editor; could be part of AP-02):

> `[A]` Keep block ids across sessions: on save write the sidecar from `buildSidecar`, on open restore ids
> with `reattachIds` before the first transaction. Check: the R313 id probe gives 17/17, 17/17 and 18/18
> same ids through the real open and save path, and a Markdown file without a sidecar still opens.

### 3b. The block hash ignores marks, as documented

Same command. Hash before and after a change to one block:

| Change | Hash | `dirtySet` reports the block |
| --- | --- | --- |
| Emphasis added | same | yes |
| Strong added | same | yes |
| Code added | same | yes |
| Link added | same | yes |
| Link target changed | same | yes |
| Control: one word changed | changed | yes |

**Does not bind.** This is the written contract in `docmodel/src/hash.js`, and `dirtySet` still sees the
change. It would bind for a signal that reads marks or link targets and is cached by this hash; this
probe did not look for one in the analysis service. No row is proposed.

## 4. Round trip: emphasis that meets a code span or a footnote reference is damaged

Command: `node trip.mjs` in the temporary copy: source, `createEditor`, `getMarkdown()`, no edit. "Equal in
meaning" is judged by a separate remark parse of both texts, not by docmodel: same blocks, and the same
characters with the same set of marks. Marks on a line break are ignored, and emphasis inside emphasis
counts as emphasis.

| Group | Cases | Byte-equal | Respelled, same meaning | Text kept, emphasis lost | Text lost or changed | Refused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain control | 2 | 2 | 0 | 0 | 0 | 0 |
| Emphasis | 4 | 4 | 0 | 0 | 0 | 0 |
| Strong | 2 | 2 | 0 | 0 | 0 | 0 |
| Nested emphasis | 12 | 5 | 3 | 1 | 3 | 0 |
| Hard break | 6 | 4 | 2 | 0 | 0 | 0 |
| Footnote reference | 8 | 2 | 2 | 1 | 3 | 0 |
| Footnote definition | 9 | 8 | 1 | 0 | 0 | 0 |
| Not in the schema | 3 | 0 | 0 | 0 | 0 | 3 |
| Total | 46 | 27 | 8 | 2 | 6 | 3 |

Every case that is not byte-equal (strings as in JavaScript: `\n` is a line end, `\\` is one backslash; D stands for `\n\n[^1]: Made-up note.\n`):

| Kind | Before | After |
| --- | --- | --- |
| text changed | ``*soft `code`*\n`` | ``*soft *`code`\n`` |
| text changed | ``*`code` soft*\n`` | `` `code`* soft*\n `` |
| text changed | ``**loud `code`**\n`` | ``**loud **`code`\n`` |
| text changed | `*A claim [^1]*` D | `*A claim *[^1]` D |
| text changed | `**A claim [^1]**` D | `**A claim **[^1]` D |
| text changed | `A claim[^1][^1].` D | `A claim[^1].` D |
| emphasis lost | ``*`code`*\n`` | `` `code`\n `` |
| emphasis lost (on the reference only) | `*A claim[^1]*` D | `*A claim*[^1]` D |
| respelled | `**_both_**\n` | `_**both**_\n` |
| respelled | ``*soft `code` soft*\n`` | ``*soft *`code`* soft*\n`` |
| respelled | ``**loud `code` loud**\n`` | ``**loud **`code`** loud**\n`` |
| respelled | `*A claim [^1] here*` D | `*A claim *[^1]* here*` D |
| respelled | `one  \ntwo\n` (two spaces) | `one\\\ntwo\n` |
| respelled | `*one\\\ntwo*\n` | `*one*\\\n*two*\n` |
| respelled | `A claim[^none].\n` (no definition) | `A claim\\[^none\\].\n` |
| respelled | `A[^a] b[^b].\n\n[^a]: One.\n[^b]: Two.\n` | the same with an empty line between the definitions |

In the first five rows the asterisks no longer form emphasis and become visible characters of the text.

- **Hard break:** both spellings keep their meaning. The two-space spelling becomes a backslash.
- **Footnote text:** no definition text was lost or changed in 9 cases.
- **Cause, from the code:** the `code` and `footnote_reference` marks exclude every other mark
  (`docmodel/src/schema.js:54-55`), so emphasis stops before them and restarts after them, and a space
  then stands inside the closing or opening asterisks. For the repeated reference,
  `docmodel/src/serialize.js:416` drops a second reference with the same label.
- **Guard not in use:** `openMarkdown` would open all 6 text-changing cases read-only, and neither of the 2
  that lose emphasis. `createEditor` does not call it, so a save writes the changed text.
- **Not supported by the schema:** strikethrough (`~~x~~`), an HTML line break (`<br>`) and inline HTML
  emphasis (`<em>`). `createEditor` refuses these 3 with `UnsupportedNodeError`, so nothing is saved.

**Binds.** A save without any edit changes the text in 6 synthetic cases, against invariant I1 and the
round trip of section 5.2. How often real reports hold such text was not measured.

Proposed rows:

> Subsystem 03 (document model): `[A]` Keep emphasis and strong around a code span or a footnote
> reference, and keep a repeated reference. Check: the 8 text-changed and emphasis-lost cases of the R313
> round-trip probe are byte-equal or respelled, the 27 byte-equal cases stay so, and a counts-only run over
> the converted documents reports how many lines change.

> Subsystem 06 (editor): `[A]` Open through `openMarkdown`, so that a document that does not round-trip is
> read-only with its warning. Check: the 6 text-changed cases cannot be saved over, and the 3 refused
> cases show the warning instead of an exception.

## What this does not show

- Probe 1 shows that the directory equals the freeze now. The stored vectors carry only a model name, so
  it does not prove which files made them. The file dates agree with it: the model files are from
  2026-11-26, the vectors from 2026-12-02.
- Probe 2 covers one intake. It says nothing about the quality of MinerU's text.
- Probes 3 and 4 ran in node with jsdom, not in a real browser, through the demo's read and write functions
  and not over HTTP. There is no desktop shell to test yet.
- Probe 3 has one small fixture. It did not test moved, split or merged blocks, or a file changed by another
  program. The 17/17 with the sidecar is for an unchanged saved file only.
- Probe 4 cases were picked, partly after seeing the first damage. More cases of the same kind would
  raise the count. No corpus document was opened.

## Other entries of the table: not run

| Probe in the audit's table | Reason |
| --- | --- |
| Run on stored G-02 candidates once a run exists (C22, C23) | waits for a G-02 run |
| Read after the first G-02 run | waits for a G-02 run |
| Not measurable until signals carry dimensions (C19, C20) | waits for dimension signals |
| Count refused advances in the sitting log (C26) | outside this assignment, which names four probes |

## Scripts

Save each block under the name in its heading. For probes 3 and 4 make a copy of the checkout's `editor/` and
`docmodel/` outside the repository. The installed packages are linked, and `docmodel` is the copy:

```sh
T=$(mktemp -d); cp -r editor docmodel "$T/"; mkdir -p "$T/editor/node_modules"
for p in /work/embed-write/editor/node_modules/*; do ln -s "$p" "$T/editor/node_modules/"; done
rm "$T/editor/node_modules/docmodel"
ln -s "$T/docmodel" "$T/editor/node_modules/docmodel"
ln -s "$T/editor/node_modules" "$T/docmodel/node_modules"
# put ids.mjs and trip.mjs in $T/editor, then:
cd "$T/editor"
node --input-type=module -e "console.log(import.meta.resolve('docmodel'))"   # must be under $T
node ids.mjs
node trip.mjs
```

`docmodel/node_modules` points at the editor's packages so that both use one ProseMirror, as in an
installed editor. Node was v22.23.2.

### p1.py

```python
import hashlib, json
from pathlib import Path
want = json.load(open('/work/embed-write/output/epistemic-dims/r312/freeze.json'))['model_sha256']
got = {}
for p in sorted(Path('/home/dev/.cache/embed-write/models/bge-m3').iterdir()):
    if p.is_file():
        h = hashlib.sha256()
        with p.open('rb') as f:
            while b := f.read(1 << 20): h.update(b)
        got[p.name] = h.hexdigest()
both = want.keys() & got.keys()
print('frozen', len(want), 'equal', sum(want[k] == got[k] for k in both),
      'different', sum(want[k] != got[k] for k in both),
      'missing', len(want.keys() - got.keys()), 'extra', len(got.keys() - want.keys()))
```

### p2.py

```python
import json
from collections import Counter
R = '/work/embed-write-worktrees/r261-a1-out/'
CONV = '/work/embed-write-worktrees/r261-a1-out/converted/'
files = json.load(open(R + 'converted/ingest_report.json'))['files']
ok = [f for f in files if f['status'] == 'ok']
frame = {json.loads(l)['doc_id'] for l in open('/work/embed-write/output/epistemic-corpus/frame.jsonl')}
rel = lambda f: f['output'].removeprefix(CONV)
back = [f for f in ok if f.get('parser') != 'mineru' or f.get('mineru_error')]
print('status', dict(Counter(f['status'] for f in files)))
print('parser of converted', dict(Counter(f.get('parser') for f in ok)))
print('mineru_error by type', dict(Counter(f['mineru_error'] for f in files if f.get('mineru_error'))))
print('mineru_attempts', dict(Counter(f.get('mineru_attempts') for f in ok)))
print('frame documents', len(frame), 'matched to a converted file', len(frame & {rel(f) for f in ok}),
      'fallback documents in frame', len(frame & {rel(f) for f in back}))
print('manifest.json has parser keys', 'parser' in open(R + 'manifest.json').read())
```

### ids.mjs

```js
import { mkdtemp, readdir } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setupDom } from './test/dom.js';
setupDom();
const { Transform } = await import('prosemirror-transform');
const { createEditor } = await import('./src/index.js');
const { readSampleText, writeSampleText } = await import('./demo/server.js');
const { buildSidecar, serializeSidecar, parseSidecar, reattachIds, parseMarkdown, nodeHash, dirtySet } = await import('docmodel');
const SRC = `# Synthetic title

First made-up paragraph.

Second made-up paragraph.

- item one
- item two

> quoted line

| a | b |
| --- | --- |
| 1 | 2 |
`;
const dir = await mkdtemp(join(tmpdir(), 'ids-'));
const ids = (doc) => { const o = []; doc.descendants((n) => { if ('id' in n.attrs) o.push(n.attrs.id); }); return o; };
const open = async () => createEditor({ root: document.body.appendChild(document.createElement('div')), markdown: await readSampleText(dir, 's.md') });
// The demo page sends this no-change transaction after load (demo/app.js); idPlugin then gives ids.
const touch = (ed) => ed.view.dispatch(ed.view.state.tr.setMeta('demo:loaded', true));
const count = (a, b) => ({ blocks: a.length, same: a.filter((x, i) => x != null && x === b[i]).length,
  changed: a.filter((x, i) => b[i] != null && x !== b[i]).length, none: b.filter((x) => x == null).length });
const at = (doc, k) => { let p = 0; for (let i = 0; i < k; i++) p += doc.child(i).nodeSize; return p; };
const edits = {
  unedited: () => {},
  'one paragraph edited': (v) => v.dispatch(v.state.tr.insertText('Changed. ', at(v.state.doc, 1) + 1)),
  'one paragraph inserted': (v) => v.dispatch(v.state.tr.insert(at(v.state.doc, 2),
    v.state.schema.node('paragraph', null, v.state.schema.text('Inserted made-up paragraph.')))),
};
for (const [name, edit] of Object.entries(edits)) {
  await writeSampleText(dir, 's.md', SRC);
  const a = await open(); touch(a);
  const start = ids(a.view.state.doc);
  edit(a.view);
  const saved = a.view.state.doc, before = ids(saved);
  await writeSampleText(dir, 's.md', a.getMarkdown());
  const side = serializeSidecar(buildSidecar(saved)); // what the unwired sidecar would have stored
  await a.destroy();
  const b = await open();
  const atOpen = ids(b.view.state.doc); touch(b);
  const after = ids(b.view.state.doc);
  await b.destroy();
  const re = ids(reattachIds(parseMarkdown(await readSampleText(dir, 's.md')), parseSidecar(side)).doc);
  console.log(name, JSON.stringify({ keptInSession: start.filter((x) => before.includes(x)).length + '/' + start.length,
    reopenBeforeFirstTransaction: count(before, atOpen), reopened: count(before, after), withSidecar: count(before, re) }));
}
console.log('files stored:', (await readdir(dir)).length);
const P = (s) => parseMarkdown(s).firstChild;
for (const [n, x, y] of [['emphasis added', 'a word here', 'a *word* here'], ['strong added', 'a word here', 'a **word** here'],
  ['code added', 'a word here', 'a `word` here'], ['link added', 'a word here', 'a [word](https://a.example) here'],
  ['link target changed', 'a [word](https://a.example) here', 'a [word](https://b.example) here'],
  ['control: text changed', 'a word here', 'a term here']]) {
  const d = parseMarkdown(x); // one in-session change of a block that keeps its id
  const tr = new Transform(d.type.create(null, d.firstChild.type.create({ id: 'X' }, d.firstChild.content)));
  tr.replaceWith(1, 1 + P(x).content.size, P(y).content);
  console.log(n, 'hash', nodeHash(P(x)) === nodeHash(P(y)) ? 'same' : 'changed', 'dirtySet', [...dirtySet(tr)].length);
}
process.exit(0);
```

### trip.mjs

```js
import { setupDom } from './test/dom.js';
import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkGfm from 'remark-gfm';
setupDom();
const { createEditor } = await import('./src/index.js');
const { openMarkdown } = await import('docmodel');
const D = '\n\n[^1]: Made-up note.\n';
const CASES = {
  control: ['Plain made-up line.\n', 'Two lines\nof one paragraph.\n'],
  emphasis: ['A *soft* word.\n', 'A _soft_ word.\n', 'un*real*istic\n', '*One. Two.*\n'],
  strong: ['A **loud** word.\n', 'A __loud__ word.\n'],
  nested: ['**loud *both* loud**\n', '*soft **both** soft*\n', '***both***\n', '**_both_**\n', '_**both**_\n',
    '*soft [link](https://a.example) soft*\n', '*soft `code` soft*\n', '**loud `code` loud**\n', '*`code`*\n',
    '*soft `code`*\n', '*`code` soft*\n', '**loud `code`**\n'],
  'hard break': ['one\\\ntwo\n', 'one  \ntwo\n', '*one\\\ntwo*\n', '- one\\\n  two\n', '> one\\\n> two\n', 'one\\\ntwo\n===\n'],
  'footnote reference': ['A claim[^1].' + D, 'A claim[^1] and again[^1].' + D, 'A claim[^1][^1].' + D,
    '*A claim[^1]*' + D, '*A claim [^1] here*' + D, '*A claim [^1]*' + D, '**A claim [^1]**' + D, 'A claim[^none].\n'],
  'footnote definition': ['A claim[^1].' + D, 'A[^a].\n\n[^a]: Note with *soft* and **loud**.\n',
    'A[^a].\n\n[^a]: First part.\n\n    Second part.\n', 'A[^a].\n\n[^a]: one\\\n    two\n',
    'A[^a].\n\n[^a]: one\n    two\n', 'A[^a].\n\n[^a]: - item\n    - item\n', '[^a]: Note first.\n\nA[^a].\n',
    'A[^a] b[^b].\n\n[^a]: One.\n[^b]: Two.\n', 'No reference.\n\n[^a]: Unused note.\n'],
  'not in the schema': ['A ~~struck~~ word.\n', 'one<br>two\n', 'A <em>soft</em> word.\n'],
};
// Meaning by a separate remark parse, not by docmodel: blocks, and each character with its marks.
const md = unified().use(remarkParse).use(remarkGfm);
const flat = (src, marksToo) => {
  const out = [];
  const walk = (n, m) => {
    if (n.type === 'text' || n.type === 'inlineCode') {
      const k = marksToo ? [...new Set(n.type === 'inlineCode' ? [...m, 'code'] : m)].sort().join('+') : '';
      for (const c of n.value) out.push(c + k);
    } else if (n.type === 'break') out.push('BREAK');
    else if (n.type === 'footnoteReference') out.push('REF ' + n.identifier + (marksToo ? [...new Set(m)].sort().join('+') : ''));
    else if (['emphasis', 'strong', 'link'].includes(n.type)) n.children.forEach((c) => walk(c, [...m, n.type + (n.url ?? '')]));
    else { out.push('<' + n.type + (n.identifier ?? n.depth ?? '')); (n.children ?? []).forEach((c) => walk(c, m)); out.push('>'); }
  };
  walk(md.parse(src), []);
  return JSON.stringify(out);
};
const trip = async (markdown) => {
  const ed = await createEditor({ root: document.body.appendChild(document.createElement('div')), markdown });
  try { return ed.getMarkdown(); } finally { await ed.destroy(); }
};
const total = {};
for (const [group, list] of Object.entries(CASES)) {
  const n = { equal: 0, respelled: 0, 'marks changed': 0, 'text changed': 0, refused: 0 };
  for (const src of list) {
    let kind, out = null;
    try { out = await trip(src); } catch (e) { if (e.name !== 'UnsupportedNodeError') throw e; }
    if (out == null) kind = 'refused';
    else if (out === src) kind = 'equal';
    else if (flat(out, true) === flat(src, true)) kind = 'respelled';
    else kind = flat(out, false) === flat(src, false) ? 'marks changed' : 'text changed';
    n[kind]++;
    if (kind !== 'equal') console.log(' ', kind, JSON.stringify(src), '->', JSON.stringify(out),
      'openMarkdown readOnly', openMarkdown(src).readOnly, out == null ? '' : 'second save stable ' + (await trip(out) === out));
  }
  console.log(group, list.length, JSON.stringify(n));
  for (const k in n) total[k] = (total[k] ?? 0) + n[k];
}
console.log('total', JSON.stringify(total));
process.exit(0);
```
