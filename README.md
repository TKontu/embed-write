# Semantic Text Workbench

A WYSIWYG Markdown editor that learns the **patterns of a report genre** from good examples, shows an expert how a draft fits those patterns, and proposes edits in the genre's own style. The longer-term aim is to draft such reports automatically, with the expert reviewing.

Markdown is the storage format. It is never shown raw: formatting shortcuts (`Ctrl+I`, `Ctrl+B`, `Ctrl+K`, `#`) apply styling in the editor and inject the corresponding Markdown into the file.

---

## v1.0 Quickstart

### Live model and demo

- **Hugging Face model (`v1`):** [kontitu/rhetorical-moves-modernbert-large](https://huggingface.co/kontitu/rhetorical-moves-modernbert-large) (ModernBERT-large 9-head rhetorical-role & discourse-mark classifier)
- **Interactive scroll-triggered PDF overlay demo:** [demos.tuomovendelin.fi/embed-write/](https://demos.tuomovendelin.fi/embed-write/)

### Run the Stage-1 Workbench locally (offline loopback)

Launch the offline loopback Stage-1 Workbench (`service.live_analysis_server` + `editor/demo/server.js`, bound to `127.0.0.1` only per invariant I9) on a Markdown manuscript:

```bash
python3 -m service.workbench_launcher \
  --profile gpu \
  --preset stage1-live \
  --report /path/to/paper.md
```

**Optional source-grounding mode (`D-211` M2):** attach a source file (`.json`, `.csv`, `.tsv`, `.md`, `.txt`) or directory to enable opt-in source coverage, numeric consistency checks (`SP-04`), and `stw.signal/v2` LLM-context export:

```bash
python3 -m service.workbench_launcher \
  --profile gpu \
  --preset stage1-live \
  --report /path/to/paper.md \
  --sources /path/to/sources_dir
```

**CPU-only fallback:** run without a GPU using the local ONNX MLP + hash-stub profile (omitting `--preset` keeps all opt-in `I6` signal flags OFF by default):

```bash
python3 -m service.workbench_launcher \
  --profile cpu \
  --report /path/to/paper.md
```

### Obsidian Plugin (MVP)

Use the native Obsidian plugin (`obsidian-plugin/`) for calm, completed-sentence-only overlays and paragraph guiding notes directly inside an Obsidian vault:

1. **Install the prebuilt bundle** by copying `obsidian-plugin/manifest.json`, `obsidian-plugin/main.js`, and `obsidian-plugin/styles.css` into your vault's plugin directory:

```bash
mkdir -p /path/to/vault/.obsidian/plugins/semantic-text-workbench
cp obsidian-plugin/manifest.json obsidian-plugin/main.js obsidian-plugin/styles.css \
  /path/to/vault/.obsidian/plugins/semantic-text-workbench/
```

*(Optional local build from source: `cd obsidian-plugin && npm ci && npm run build`.)*

2. **Enable & connect:** Open Obsidian **Settings → Community plugins**, enable **Semantic Text Workbench**, and set the loopback backend URL (`http://127.0.0.1:<port>`, strictly loopback-only per `I9`) to a running local `service.workbench_launcher` or `service.live_analysis_server serve` instance. Press `Mod+Shift+O` to toggle overlays on or off.

### VS Code (LaTeX Workshop) Plugin

Use the offline VS Code extension (`vscode-plugin/`) for calm, completed-sentence-only overlays, exact `.tex`/`.md` source-offset mapping (skipping preambles, `%` comments, and equations/tables/figures while preserving `\cite` cues), and the sidebar (`Issues`, `Sources`, `Legend`, `Export`) alongside LaTeX Workshop:

1. **Build or load locally:**

```bash
cd vscode-plugin && npm ci && npm run build
code --extensionDevelopmentPath="$(pwd)" /path/to/paper-workspace
```

2. **Connect & use:** Configure `semanticTextWorkbench.backendUrl` (`http://127.0.0.1:8765`, strictly loopback-only per `I9`) to point at your running local `service.workbench_launcher` or `service.live_analysis_server serve` instance. Press `Mod+Shift+O` to toggle calm overlays, open the **Semantic Text Workbench** activity-bar view for `Issues`/`Sources`/`Legend`/`Export`, and (when `semanticTextWorkbench.proposalsEnabled` is opted in) press `Mod+Shift+P` on a non-empty selection for a non-mutating diff preview.

### On-request rewrite proposals (`Mod+Shift+P`)

When proposals are explicitly enabled (default-OFF behind opt-in flag `I6` until `G-02`/`G-08` `[H]` gate verdicts pass), pressing `Mod+Shift+P` on a non-empty selection streams candidates over SSE (`POST /api/proposals/stream`) into a non-mutating preview (`Cancel` / `Escape` aborts cleanly), followed by a word-level diff, a 6-axis `VF-07` verification panel (move preserved, meaning preserved, support preserved, register fit, grammar, length delta — never combined into a single quality score per `I8`), and local `EL-02` (`I7`) provenance logging on accept, reject, or subsequent manual edits.

### Offline verification suites

```bash
python3 scripts/run_gate.py --jobs 8
cd editor && npm test
cd obsidian-plugin && npm test
cd vscode-plugin && npm test
```

### Current status & honest scope

- **Gates:** Two gates read `passed` — **`G-03`** (`BAAI/bge-m3` independent sentence embeddings + `128`-dim PCA for `EX-01`, D-193) and **`G-04`** (`move` in `cautious` mode at frozen `tau = 0.7302`, `T = 1.7188`, plus `7` kept discourse marks, `states_own_conclusion` at `0.50`, and objective `redundancy` in `show_provisional` mode, D-194). All other gates (`G-01`, `G-02`, `G-05`–`G-12`) remain pending human `[H]` verdicts; gated features stay default-OFF (`I6`).
- **Model provenance:** The `v1` model (`kontitu/rhetorical-moves-modernbert-large`) was trained on dual-LLM consensus labels with `expert_count = 0` (provisional; not expert-validated).
- **Offline by default (`I9`):** The Workbench binds strictly to loopback (`127.0.0.1` / `localhost`) and makes no outbound network calls unless a remote endpoint is explicitly opted in.

---

## Premise

Good reports in one genre follow recurring patterns: a fixed format, an expected sequence of functional steps (**moves**) such as observation, evidence, interpretation and conclusion, and a particular register. A general-purpose LLM writes in its own default style instead.

Those patterns can be learned from a corpus of good reports and used in three ways:

1. **Show** the expert how a draft fits the pattern.
2. **Steer** LLM output toward the genre.
3. **Collect** the expert's corrections as training data for automatic writing.

---

## Two stages

| Stage | What the system does | What the expert does |
|---|---|---|
| **1. Assisted writing** | Overlays and on-request rewrite proposals | Writes; accepts, rejects or corrects proposals |
| **2. Automatic writing** | Drafts the report from source material | Reviews and corrects the draft |

---

## Core features

### Pattern overlays

Colour is the main channel. Each move has a fixed colour per genre, so the legend is learned once.

| Level | What is shown |
|---|---|
| Section | Margin ribbon with the sequence of moves; markers for missing or misplaced moves |
| Paragraph, sentence | Tint by move |
| Second channel | Underline or saturation for off-register, unsupported or out-of-place passages |

### Two-layer analysis

- **Fast layer:** embeddings plus a small classifier. Runs on every edit, gives a first approximation in milliseconds.
- **Slow layer:** an LLM reviews the section in parallel and confirms or corrects.

First-approximation results render as provisional, confirmed results as solid. The slow layer's verdicts retrain the fast layer, so the two converge over time.

### Edit proposals

On request, the system retrieves passages performing the same move in good reports, generates rewrites conditioned on them, and shows each candidate as a diff with a panel of separate checks: move preserved, meaning preserved, support preserved, register fit, grammar. There is no combined score and no auto-apply.

### Edit log

Every correction of machine text is stored locally as a before-and-after pair. This is the training data for stage 2.

---

## What the tool does not claim

- **Pattern fit is not correctness.** A report can follow the format and be wrong. Support for conclusions is checked separately.
- **No quality score.** Each signal is named for what it measures and shows its confidence.

---

## Documents

| File | Content |
|---|---|
| [`architecture.md`](docs/architecture.md) | Design, invariants, gates, stack, phasing |
| [`todo.md`](docs/todo.md) | Master tracker |
| [`todo-01-experiments.md`](docs/todo-01-experiments.md) | Gates G-01 to G-11 |
| [`todo-02-embedding.md`](docs/todo-02-embedding.md) | Embedding service and cache |
| [`todo-03-document-model.md`](docs/todo-03-document-model.md) | Markdown round-trip, node identity |
| [`todo-04-analysis.md`](docs/todo-04-analysis.md) | Pattern model and two-layer analysis |
| [`todo-05-visualization.md`](docs/todo-05-visualization.md) | Overlays and legend |
| [`todo-06-editor.md`](docs/todo-06-editor.md) | Editor and app shell |
| [`todo-07-proposals.md`](docs/todo-07-proposals.md) | Proposals, verification, edit log, automatic drafting |
| [`todo-08-evaluation.md`](docs/todo-08-evaluation.md) | Evaluation harness |
| [`todo-09-corpus.md`](docs/todo-09-corpus.md) | Reference corpus, annotation, source items |

---

## Development order

1. **Fatal gates first, without an editor.** G-01: can the genre's moves be recovered reliably from the corpus? G-02: do exemplars plus a critic move LLM output toward the genre, judged blind by the expert?
2. **In parallel:** the engineering with no research risk (document model, editor, embedding service).
3. **Then:** pattern model, overlays, two-layer analysis, proposals, automatic drafting, fine-tuning.

## Third-party components

Third-party components: document parsing uses MinerU ([github.com/opendatalab/MinerU](https://github.com/opendatalab/MinerU)) under the MinerU Open Source License; this notice satisfies that licence's attribution condition.
