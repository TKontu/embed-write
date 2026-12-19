"""MV-125: do the FactCG negatives of MV-115 and MV-121 hold in the model's published input format?

MV-115 (G-07.2 support retrieval) and MV-121 (G-05 placement) gave ``yaxili96/FactCG-DeBERTa-v3-Large``
plain (premise, hypothesis) pairs. The authors' public code (https://github.com/derenlei/FactCG, commit
``41f185413312ed9b3904ec03963fe899693498e0``) wraps both texts in one instruction prompt. This module
freezes a re-score of MV-115's top-40 pool and of MV-121's 989-candidate funnel in which only the FactCG
features are replaced: the same rows, folds, arms, bars and verdict rules, read by the two rows' own
audited evaluators, which this module calls and does not re-implement.

The pinned format (planner's ruling of supervised round 257, decision D-124): the call the authors' own
scorer makes on this checkpoint. Primary arm: the inference template (option line ``- No``) through the
direct ``Inferencer.tokenize`` form. Sensitivity arm: the training template (option line ``-No``) in the
same call. The plain-pair call of MV-115 and MV-121 is kept as the third call for the control check and
for a replay that guards the pair order. No chunking and no new dependency.

Planner amendment before the D-034 audit (supervised round 257; delegated, D-031; item 3 of D-124): the
length bound is the authors' own. ``score`` refuses only if a prompt of either template exceeds 2048
tokens; prompts longer than 512 tokens are counted for each row and call and ``evaluate`` reports the
counts with their shares (descriptive; no verdict rule reads them). Batches are formed under a fixed
bound, so a long prompt cannot exhaust the card. This supersedes the freeze of head ``993958ae``
(``freeze.json`` sha256 ``b4cf9748...``); it was fixed with 0 data reads.

LLM-built and provisional (D-023, D-034, D-069, D-081, D-102, D-112, D-118, D-123, D-124): not a G-05 or
G-07 pass, no expert judgment, private ``test_half`` untouched, 0 LLM calls, ``$0.00`` USD.

Step 1 blindness (D-034): ``freeze`` and ``verify-freeze`` hash upstream files as raw bytes through
``os.path.realpath`` and nothing else. They parse no upstream JSON, JSONL or NPZ file, call no
``numpy.load``, load no model weights and no tokenizer, and run no GPU job. Step 1 writes one private
file: ``/work/embed-write/output/moves/mv125-r313/freeze.json``.

Caller: its own command line; unwired by design (D-112). MV-125 Step 2 is the only caller::

    python -m experiments.d112_mv125_factcg_published_format_rescore freeze
    python -m experiments.d112_mv125_factcg_published_format_rescore verify-freeze
    python -m experiments.d112_mv125_factcg_published_format_rescore score
    python -m experiments.d112_mv125_factcg_published_format_rescore evaluate
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any, Iterator

import numpy as np

from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_5x_g05_operational_rescue as rescue
from experiments import d112_g05_nli_relocation_placement_rescue as mv121
from experiments import d112_g07_support_retrieval_and_cross_para as mv104
from experiments import d112_g07_zeroshot_nli_support_rescue as mv115
from experiments import d112_two_layer_slow_verifier as slow
from experiments import d116_public_ood_eval as ood
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-125'
GATE = 'd112_mv125_factcg_published_format_rescore'
DECISION = 'D-112'
FORMAT_RULING = 'D-124'
VERSION = 'd112-mv125-factcg-published-format-rescore-v2'
SUPERSEDED_VERSION = 'd112-mv125-factcg-published-format-rescore-v1'
SUPERSEDED_FREEZE_SHA256 = 'b4cf9748ab5a201569f65a6361926d8fa60d229cc24d60189aa672799b9bd4cd'
SUPERSEDED_HEAD = '993958ae28b278444fd9aad61d57c4a632bf16c0'

ROW_MV115 = 'MV-115'
ROW_MV121 = 'MV-121'
ROWS = (ROW_MV115, ROW_MV121)

OUT = Path('/work/embed-write/output/moves/mv125-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'
PUBLIC_SRC_DIR = Path('/work/embed-write/output/public-src/factcg')
TRAIN_PYTHON = mv115.TRAIN_PYTHON
CPU_PYTHON = '/work/embed-write/.venv/bin/python'

STEP1_FILES = ('freeze.json',)
REPLAY_DIRNAME = 'replay'
STEP2_ONLY_FILES = (
    'control_check.json',
    'factcg_rescore.npz',
    'latency_benchmark.json',
    'score_summary.json',
    'results.json',
    REPLAY_DIRNAME,
)

# --- The published input format (authors' public source, pinned by URL, commit and SHA-256) -----------------------

PUBLIC_REPO_URL = 'https://github.com/derenlei/FactCG'
PUBLIC_REPO_COMMIT = '41f185413312ed9b3904ec03963fe899693498e0'
MODEL_CARD_URL = 'https://huggingface.co/yaxili96/FactCG-DeBERTa-v3-Large/raw/main/README.md'
MODEL_CARD_REPO_COMMIT = '0430e3509dbd28d2dff7a117c0eae25359ff3e80'

PLAIN_CALL = 'plain_pair'
PRIMARY_CALL = 'inference_template'
SENSITIVITY_CALL = 'training_template'
TEMPLATE_CALLS = (PRIMARY_CALL, SENSITIVITY_CALL)
CALLS = (PLAIN_CALL, PRIMARY_CALL, SENSITIVITY_CALL)

# One prompt, one sequence: document, question with the claim in double quotes, the two options, answer stub.
# The two public templates differ in one character of the second option line.
PROMPT_AFTER_DOCUMENT = '\n\nChoose your answer: based on the paragraph above can we conclude that "'
PROMPT_AFTER_CLAIM = '"?\n\nOPTIONS:\n- Yes\n'
PROMPT_SECOND_OPTION = {
    PRIMARY_CALL: '- No\n',      # factcg/utils.py INSTRUCTION_TEMPLATE, used by factcg/inference.py Inferencer.tokenize
    SENSITIVITY_CALL: '-No\n',   # factcg/dataloader.py AlignmentDataset.encode
}
PROMPT_ANSWER_STUB = 'I think the answer is '
PLACEHOLDER_TEXT_A = '{text_a}'
PLACEHOLDER_TEXT_B = '{text_b}'
# SHA-256 of the prompt built on the two placeholders; equal to the template hashes of the private pins.json.
TEMPLATE_SHA256 = {
    PRIMARY_CALL: 'e153b26f5893ca0c2b4eaede9529fc653ff0b3d98fe4d87a8ab6eee2b7116489',
    SENSITIVITY_CALL: 'fc8031fc3feb44d6e760dfc9b82f4673f727cd59ccbff872a51b33e105b8b4c3',
}

AUTHORS_MAX_LENGTH = 2048
AUTHORS_TRUNCATION = 'only_first'
AUTHORS_PADDING = 'longest'
AUTHORS_CHUNK_WORD_TOKENS = 550
MAX_PROMPT_TOKENS = AUTHORS_MAX_LENGTH  # the stop bound: at or under it the authors' call truncates nothing
REPORT_PROMPT_TOKENS = mv115.MAX_LENGTH  # 512, the length MV-115 and MV-121 froze; counted and reported only
MAX_PREMISE_WS_TOKENS = AUTHORS_CHUNK_WORD_TOKENS
TOKEN_COUNT_CHUNK = 256

FACTCG_GROUNDED_LABEL_IDX = mv115.FACTCG_GROUNDED_LABEL_IDX  # 1
FACTCG_UNGROUNDED_LABEL_IDX = mv115.FACTCG_UNGROUNDED_LABEL_IDX  # 0
SCORE_DEFINITION = 'logits[:, 1] - logits[:, 0]'

MV115_BATCH_SIZE = mv115.TOP_K_XENC  # 40: one query's pool is one batch, as in MV-115's benchmark
MV121_BATCH_SIZE = mv121.SCORE_BATCH_SIZE  # 32, as in MV-121
BATCH_SIZE = {ROW_MV115: MV115_BATCH_SIZE, ROW_MV121: MV121_BATCH_SIZE}
# A batch of n prompts padded to its longest prompt of L tokens obeys n * L * L <= 40 * 512 * 512, the worst
# case of the frozen plain-pair call (40 pairs of 512 tokens). Attention memory grows with n * L * L, so the
# attention tensors of a batch of long prompts are no larger than in that case: at 2,048 tokens a batch
# holds 2 prompts. With n <= 40 the bound also gives n * L <= 40 * 512 padded tokens.
BATCH_QUADRATIC_CAP = MV115_BATCH_SIZE * mv115.MAX_LENGTH * mv115.MAX_LENGTH  # 10,485,760
BATCH_PADDED_TOKEN_CAP = MV115_BATCH_SIZE * mv115.MAX_LENGTH  # 20,480
UNIT_NAMES = {ROW_MV115: 'query', ROW_MV121: 'candidate'}
PROMPT_NAMES = {
    ROW_MV115: 'one candidate sentence of the query\'s top-40 pool against the query text',
    ROW_MV121: 'one pass: the target sentence against another sentence of its section, in either direction',
}
PROMPT_LENGTH_READING = (
    'descriptive; no verdict rule reads these counts. The plain-pair calls of MV-115 and MV-121 truncated at '
    '512 tokens; the published-format call does not (its bound is the authors\' 2048, and score refuses above '
    'it). The count for the plain-pair call is the number of pairs that call truncates; the counts for the two '
    'templates are the prompts that a 512-token call would not have held in full.'
)
LATENCY_WARMUP_UNITS = 5
LATENCY_BUDGET_MS = 250.0
TIMING_SCOPE = 'gpu_forward_passes_of_one_unit_with_h2d_copy_after_pretokenization_all_units_timed'

PUBLIC_SOURCE_FILES = (
    'pins.json',
    'repo/factcg/utils.py',
    'repo/factcg/inference.py',
    'repo/factcg/dataloader.py',
    'repo/factcg/factcg_score.py',
    'repo/factcg/grounding_model.py',
    'repo/train.py',
    'repo/train.sh',
    'repo/benchmark.py',
    'repo/README.md',
    'model-card/README.md',
)
FACTCG_SNAPSHOT_EXTRA_FILES = (
    'special_tokens_map.json',
    'added_tokens.json',
    'README.md',
)
MV115_OUTPUT_FILES = (
    'freeze.json',
    'latency_benchmark.json',
    'results.json',
    'score_summary.json',
    'zeroshot_scores.npz',
)
MV121_OUTPUT_FILES = (
    'freeze.json',
    'latency_benchmark.json',
    'nli_relocation_scores.npz',
    'results.json',
    'score_summary.json',
)
OWN_UPSTREAM_GROUPS = ('mv115_outputs', 'mv121_outputs', 'factcg_public_source', 'factcg_snapshot_extra')
UPSTREAM_GROUPS = ('mv115_inputs', 'mv121_inputs') + OWN_UPSTREAM_GROUPS

DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv115_outputs': {
        'freeze.json': 'efc6bc2b999ce50a432a4adad91d82926efe94036af3f095f6f44624869aad39',
        'latency_benchmark.json': 'b362126cc3177931b9904a7d316a54567258fb7c0f4d146ba4044a5f5aa51c71',
        'results.json': 'f92455ed06ff6489947b09bdabe7efdaaa692d0be36b83c973e856b08197a1dd',
        'score_summary.json': 'b3abe3e07f80d26767615dda56ada2f794017c573e70dba9a7bbf98dbae4178f',
        'zeroshot_scores.npz': '82ec18131d142e42de16bbba7e2ce574566bd46ed64628b7711ee3cf3e038c91',
    },
    'mv121_outputs': {
        'freeze.json': '988bf2d14e426bdd0a64fb0d9f6da3f2d265c21a54a287ad48546107aafe829e',
        'latency_benchmark.json': '13c0f37ce31501163fb4117f7171c17cd37c13344515507259770ec3fc2a0ab0',
        'nli_relocation_scores.npz': 'df2ca07bc360f2c400568a10350af93fad0b5c42269fdf97b0638ce80096519c',
        'results.json': '187f721728b31632883e786a850360fabf681ae9b32122ce468c06141ed90818',
        'score_summary.json': 'cf2c0d9b734b75005c848bb08a6290bf3356b08a5cd7a42f1227dd7978261fa7',
    },
    'factcg_public_source': {
        'pins.json': '351bf289a221d86043cc587b73db73aa366585a189e4c4676f7ad0cb8dd93e2f',
        'repo/factcg/utils.py': 'f6186fec546372d2d451abb9c1cd3fa28749d512364ddc01fdd84f2e55005653',
        'repo/factcg/inference.py': 'db968b0952310e95ba93213b12914a62af4fe594a25dc4a1dd42322c18f9c8f2',
        'repo/factcg/dataloader.py': 'ea1f94118ccfbae52fe82377aafbe8ca7a81afcea04519d221add42c62a08eb6',
        'repo/factcg/factcg_score.py': 'c2e54e97a92e6f4d6bf5e242b40da0cceb7d2082f1af0b4f18d5a3ef461a3542',
        'repo/factcg/grounding_model.py': '6941c611dd7352e2f802f51aad16be4f457dc8c2a90d0b65436c79ebe8cc250a',
        'repo/train.py': '6051ae5c6f83d61627e797427a5531786be39b62b9c0bcaec99b89e29a53e1e4',
        'repo/train.sh': 'a1745512ca4ae5bb36d61ba114567a4e8d4e6baa26384aa0d6363b95bce26646',
        'repo/benchmark.py': 'ec35c4dfcd262a6b88d67818f9c7afd81f0c9495c7bdee8a13fa6afd44a17855',
        'repo/README.md': '2c6e3caa52f72e52f1af469e10ef63442b0ea305e26b75900bec3f51bbac1326',
        'model-card/README.md': '133ac0d64db295f235264ec8faba70dc1de1509d04f433c2038388db4df7eb4e',
    },
    'factcg_snapshot_extra': {
        'special_tokens_map.json': '9463f61e1b109a8eb4688b829260d7c6b1e6dff04c98ff7269bb89e2b92369b9',
        'added_tokens.json': 'dc046d04c9b0ada7ae6f1dc89c465801799acdf0c9a6aab8c15a1b2d5ca4e91f',
        'README.md': '133ac0d64db295f235264ec8faba70dc1de1509d04f433c2038388db4df7eb4e',
    },
}

# --- Control check, fixed now (synthetic pairs, no corpus text) ---------------------------------------------------

CONTROL_PREMISES = (
    'The bridge is 42 meters long and was opened to traffic in 1998.',
    'Maria bought three apples and two pears at the market on Monday.',
    'The river froze completely during the winter of 2010, so the ferry service was suspended.',
    'All twelve students in the class passed the final mathematics exam.',
    'The museum is closed on Mondays and opens at nine on every other day.',
    'The committee approved the budget after a two-hour debate.',
    'The train from Oslo arrived forty minutes late because of heavy snow.',
    'The laboratory measured the sample at a temperature of 21 degrees Celsius.',
)
CONTROL_HYPOTHESES = (
    'The bridge was opened in 1998.',
    'Maria bought fruit at the market.',
    'The ferry service was suspended.',
    'The students passed the mathematics exam.',
    'The museum is closed on Mondays.',
    'The budget was approved by the committee.',
    'The train from Oslo arrived late.',
    'The sample was measured at 21 degrees Celsius.',
)
CONTROL_UNRELATED_SHIFT = 3
CONTROL_CLASSES = ('entailed', 'unrelated', 'identical')
CONTROL_MARGIN = 2.0
CONTROL_MIN_ORDER_FRACTION = 0.9
CONTROL_SEPARATES = 'separates_entailed_from_unrelated'
CONTROL_DOES_NOT_SEPARATE = 'does_not_separate'
IDENTICAL_GROUNDED = 'identical_reads_grounded'
IDENTICAL_NOT_GROUNDED = 'identical_reads_not_grounded'

# --- Replay of the plain-pair call on the real pairs (guards the pair order of this module's loops) ---------------

REPLAY_MAX_MEDIAN_ABS_DIFF = 0.1
REPLAY_MIN_PEARSON = 0.99
MV121_FACTCG_FEATURE_KEYS = tuple(k for k in mv121.FEATURE_KEYS if 'factcg' in k)
MV121_FACTCG_LEVEL_KEYS = tuple(k for k in MV121_FACTCG_FEATURE_KEYS if 'minus' not in k)
MV115_FACTCG_ARRAYS = ('factcg_grounded_logit', 'factcg_grounded_prob')

# --- Evaluation: the two rows' own evaluators, parity lock, paired differences, verdicts --------------------------

AUDITED_KIND = 'audited_inputs'
REPLAY_KINDS = (AUDITED_KIND, PRIMARY_CALL, SENSITIVITY_CALL)
PARITY_ATOL = 1e-12
BOOTSTRAP_DRAWS = 2000
PAIRED_BOOT_SEED = 125100
MV121_SEED_OFFSET = 5000
COMPARISONS = (
    (PRIMARY_CALL, AUDITED_KIND),
    (SENSITIVITY_CALL, AUDITED_KIND),
    (PRIMARY_CALL, SENSITIVITY_CALL),
)

# Audited verdicts, as recorded in rows MV-115 and MV-121 of docs/todo-09-corpus.md (PR #1623, PR #1641).
AUDITED_VERDICTS = {
    ROW_MV115: {
        'g07_2_nli_rescue_bar_verdict': 'no_gain_over_mv110',
        'g07_2_fast_nli_vs_slow_llm_verdict': 'slow_llm_beats_fast_nli_significantly',
        'g07_2_b2_slice_nli_verdict': 'b2_slice_below_g07_2_bar',
        'nli_latency_viability_verdict': 'under_250ms_per_query',
    },
    ROW_MV121: {
        'mv121_placement_g05_rescue_verdict': 'no_gain_over_mv108_and_mv111',
        'mv121_fast_nli_vs_stage1_verdict': 'fast_nli_neutral_or_worse',
        'mv121_target_para_hit_verdict': 'nli_target_para_hit_below_80pct',
        'nli_relocation_latency_viability_verdict': 'under_250ms_per_candidate',
    },
}
LATENCY_AXES = {
    ROW_MV115: 'nli_latency_viability_verdict',
    ROW_MV121: 'nli_relocation_latency_viability_verdict',
}
NEGATIVE_AXES = {
    row: tuple(axis for axis in AUDITED_VERDICTS[row] if axis != LATENCY_AXES[row])
    for row in ROWS
}
UPSTREAM_VERDICT_RULES = {ROW_MV115: mv115.VERDICT_RULES, ROW_MV121: mv121.VERDICT_RULES}
AXIS_VALUES = {
    row: {
        axis: tuple(k for k in rules if k != 'target')
        for axis, rules in UPSTREAM_VERDICT_RULES[row].items()
    }
    for row in ROWS
}

CONTROL_PASSED = 'control_passed_primary_call'
CONTROL_STOPPED = 'control_stopped_run'
NEGATIVES_HOLD = 'factcg_negatives_hold_in_published_format'
NEGATIVES_CHANGE = 'factcg_negatives_change_in_published_format'
TEMPLATES_AGREE = 'templates_agree_on_every_axis'
TEMPLATES_DIFFER = 'templates_differ_on_an_axis'
NOT_EVALUATED = 'not_evaluated_control_stopped_run'
CI_ABOVE = 'ci_above_zero'
CI_BELOW = 'ci_below_zero'
CI_INCLUDES = 'ci_includes_zero'
CI_NOT_EVALUABLE = 'not_evaluable'

DISCLAIMER = (
    'LLM-built and provisional re-score of two audited negatives (MV-115, G-07.2 support retrieval on 250 '
    'queries with their top-40 pools; MV-121, G-05 placement on 5,208 items with a 989-candidate funnel and '
    'code-planted positives; 24 non-MV-33 discovery documents, 5 MV-84 folds) in which only the FactCG '
    'features change: yaxili96/FactCG-DeBERTa-v3-Large called in the input format of its authors\' public '
    'code instead of as a plain sentence pair. Not a G-05 or G-07 pass, no expert judgment, private '
    'test_half untouched, 0 LLM calls, $0.00 USD. Decides nothing for MV-33, MV-43, MV-44 or MV-46.'
)

VERDICT_RULES = {
    'mv125_control_verdict': {
        'target': (
            'z1 - z0 of the 24 synthetic control pairs (8 entailed, 8 unrelated, 8 identical) under the '
            'primary call (inference template), scored on the GPU before any real data is opened'
        ),
        CONTROL_PASSED: (
            'all 24 scores are finite numbers AND median(entailed) - median(unrelated) >= 2.0 AND '
            'median(entailed) > 0.0 AND median(unrelated) < 0.0 AND the share of the 64 (entailed, unrelated) '
            'score pairs with entailed > unrelated is >= 0.9'
        ),
        CONTROL_STOPPED: (
            'otherwise; score writes control_check.json and score_summary.json, opens no real data and '
            'scores nothing; evaluate records this outcome and re-reads no axis'
        ),
        'identical_reading': (
            'reported for each call, not part of the stop rule: identical_reads_grounded when '
            'median(identical) > 0.0 AND median(identical) - median(unrelated) >= 2.0, else '
            'identical_reads_not_grounded'
        ),
        'other_calls': 'the same statistics are reported for the plain-pair call and the training template',
    },
    'row_axes_reread': {
        'target': (
            'the 4 verdict axes of MV-115 and the 4 of MV-121, each computed by the row\'s own audited '
            'evaluate() on the row\'s stored scores with only the FactCG features replaced, shown beside the '
            'audited value for the inference template and for the training template'
        ),
        'rules': 'unchanged: VERDICT_RULES of the two rows\' modules, quoted under upstream_verdict_rules',
    },
    'mv125_template_agreement_verdict': {
        'target': 'the 8 re-read axes under the inference template against the training template',
        TEMPLATES_AGREE: 'all 8 axes have the same value under both templates',
        TEMPLATES_DIFFER: 'otherwise; the differing axes are listed',
        NOT_EVALUATED: 'the control stopped the run',
    },
    'mv125_factcg_negatives_summary_verdict': {
        'target': (
            'the 6 non-latency axes (3 of MV-115, 3 of MV-121) under the primary call against their audited '
            'values, all of which are negatives'
        ),
        CONTROL_STOPPED: 'the primary call failed the control check',
        NEGATIVES_HOLD: 'else, all 6 axes equal their audited values',
        NEGATIVES_CHANGE: 'otherwise; the changed axes are listed',
    },
    'paired_difference_direction': {
        'target': 'each paired difference (figure with a 95 % interval from 2,000 whole-document draws)',
        CI_ABOVE: 'ci_lo is a finite number > 0.0',
        CI_BELOW: 'ci_hi is a finite number < 0.0',
        CI_INCLUDES: 'ci_lo and ci_hi are finite numbers and neither of the above holds',
        CI_NOT_EVALUABLE: 'ci_lo or ci_hi is missing, not a number, not finite, or a bool',
    },
    'fail_closed': (
        'None, NaN, inf and bool never count as a passing number. A re-read axis whose value is not one of '
        'the row\'s own verdict names, a failed parity lock, a failed unit check or a failed replay guard '
        'refuses the run instead of giving a verdict.'
    ),
}

STEP2_PRECONDITIONS = {
    'requires_step1_d034_audit_and_merge': (
        'MV-125 Step 1 passes an independent strong-model D-034 audit and is merged before any Step 2 command.'
    ),
    'runs_from_the_pinned_tree': (
        'D-123 item 1: if a pinned code file has changed on main, Step 2 runs from a worktree at the audited '
        'head of the freeze PR and the results record names that tree.'
    ),
    'leases': (
        'verify-freeze under cpu:2; score under gpu.3090:1 and cpu:4 given as two -c options (D-123 item 2); '
        'evaluate under cpu:4; math threads capped at the cpu claim (D-081); 0 LLM calls, 0 fine-tuning.'
    ),
    'interpreters': (
        f'score needs transformers and torch: {TRAIN_PYTHON}, as MV-121 Step 2 did; verify-freeze and '
        f'evaluate run on {CPU_PYTHON}.'
    ),
}


def _refuse(msg: str) -> SystemExit:
    return SystemExit(f'refused: {msg}')


# --- The prompt builder (pure string code, pinned by hash in the tests) -------------------------------------------

def build_prompt(text_a: str, text_b: str, template: str = PRIMARY_CALL) -> str:
    """One instruction prompt: ``text_a`` is the document or premise, ``text_b`` the claim or hypothesis."""
    if template not in PROMPT_SECOND_OPTION:
        raise _refuse(f'unknown template {template!r}; expected one of {list(TEMPLATE_CALLS)}')
    if not isinstance(text_a, str) or not isinstance(text_b, str):
        raise _refuse('build_prompt takes two strings')
    return (
        text_a
        + PROMPT_AFTER_DOCUMENT
        + text_b
        + PROMPT_AFTER_CLAIM
        + PROMPT_SECOND_OPTION[template]
        + PROMPT_ANSWER_STUB
    )


def template_sha256(template: str) -> str:
    prompt = build_prompt(PLACEHOLDER_TEXT_A, PLACEHOLDER_TEXT_B, template)
    return hashlib.sha256(prompt.encode('utf-8')).hexdigest()


# --- The control check (pure; scores are z1 - z0) -----------------------------------------------------------------

def control_pairs() -> dict[str, list[tuple[str, str]]]:
    """8 entailed, 8 unrelated and 8 identical pairs built from the same 8 premises and 8 hypotheses."""
    n = len(CONTROL_PREMISES)
    return {
        'entailed': [(CONTROL_PREMISES[i], CONTROL_HYPOTHESES[i]) for i in range(n)],
        'unrelated': [
            (CONTROL_PREMISES[i], CONTROL_HYPOTHESES[(i + CONTROL_UNRELATED_SHIFT) % n]) for i in range(n)
        ],
        'identical': [(CONTROL_PREMISES[i], CONTROL_PREMISES[i]) for i in range(n)],
    }


def _finite_list(vals: object, n: int) -> list[float] | None:
    if not isinstance(vals, (list, tuple)) or len(vals) != n:
        return None
    out: list[float] = []
    for v in vals:
        if not g05._is_finite_num(v):
            return None
        out.append(float(v))
    return out


def evaluate_control_call(scores: object) -> dict[str, Any]:
    """Control statistics and reading for one call; fail-closed on None, NaN, inf, bool and wrong counts."""
    n = len(CONTROL_PREMISES)
    by_class = scores if isinstance(scores, dict) else {}
    ent = _finite_list(by_class.get('entailed'), n)
    unr = _finite_list(by_class.get('unrelated'), n)
    ide = _finite_list(by_class.get('identical'), n)
    if ent is None or unr is None or ide is None:
        return {
            'well_formed': False,
            'verdict': CONTROL_DOES_NOT_SEPARATE,
            'identical_reading': IDENTICAL_NOT_GROUNDED,
        }
    med_ent = float(np.median(ent))
    med_unr = float(np.median(unr))
    med_ide = float(np.median(ide))
    wins = sum(1 for e in ent for u in unr if e > u)
    order_fraction = wins / float(len(ent) * len(unr))
    separation = med_ent - med_unr
    separates = (
        separation >= CONTROL_MARGIN
        and med_ent > 0.0
        and med_unr < 0.0
        and order_fraction >= CONTROL_MIN_ORDER_FRACTION
    )
    identical_grounded = med_ide > 0.0 and (med_ide - med_unr) >= CONTROL_MARGIN
    return {
        'well_formed': True,
        'median_entailed': med_ent,
        'median_unrelated': med_unr,
        'median_identical': med_ide,
        'separation_entailed_minus_unrelated': separation,
        'identical_minus_unrelated': med_ide - med_unr,
        'order_fraction_entailed_over_unrelated': order_fraction,
        'margin': CONTROL_MARGIN,
        'min_order_fraction': CONTROL_MIN_ORDER_FRACTION,
        'verdict': CONTROL_SEPARATES if separates else CONTROL_DOES_NOT_SEPARATE,
        'identical_reading': IDENTICAL_GROUNDED if identical_grounded else IDENTICAL_NOT_GROUNDED,
    }


def evaluate_control(scores_by_call: object) -> dict[str, Any]:
    """The margin rule governs the primary call; the other two calls are reported."""
    by_call = scores_by_call if isinstance(scores_by_call, dict) else {}
    calls = {call: evaluate_control_call(by_call.get(call)) for call in CALLS}
    primary_passed = calls[PRIMARY_CALL]['verdict'] == CONTROL_SEPARATES
    return {
        'primary_call': PRIMARY_CALL,
        'calls': calls,
        'primary_passed': primary_passed,
        'run_stops': not primary_passed,
        'mv125_control_verdict': CONTROL_PASSED if primary_passed else CONTROL_STOPPED,
    }


# --- Unit checks, latency summary and the replay guard (pure) -----------------------------------------------------

def _checked_offsets(offsets: object, n_pairs: int) -> list[int]:
    """Unit boundaries: strict integers from 0 to the number of pairs, never decreasing."""
    if not isinstance(offsets, (list, tuple)) or len(offsets) < 2:
        raise _refuse('unit offsets are missing')
    offs = list(offsets)
    if any(not slow._is_strict_int(o) for o in offs):
        raise _refuse('unit offsets must be integers')
    if offs[0] != 0 or offs[-1] != n_pairs or any(b < a for a, b in zip(offs, offs[1:])):
        raise _refuse('unit offsets do not cover the pairs in order')
    return offs


def check_units(
    prompt_token_counts: dict[str, list[int]], premises: list[str], offsets: list[int],
) -> dict[str, Any]:
    """Refuse a template prompt over 2048 tokens or a premise of more than one chunk; count prompts over 512.

    The stop bound is the authors' own ``max_length``: at or under it their call truncates nothing. The
    counts of prompts longer than 512 tokens (the length MV-115 and MV-121 truncated at) are descriptive:
    for each call the number of prompts, their share, and the number and share of units (queries of MV-115,
    candidates of MV-121) with at least one such prompt.
    """
    offs = _checked_offsets(offsets, len(premises))
    n_units = len(offs) - 1
    out: dict[str, Any] = {
        'max_prompt_tokens_allowed': MAX_PROMPT_TOKENS,
        'report_threshold_tokens': REPORT_PROMPT_TOKENS,
        'n_units': n_units,
        'calls': {},
    }
    for call in CALLS:
        counts = prompt_token_counts.get(call)
        if not isinstance(counts, list) or len(counts) != len(premises):
            raise _refuse(f'token counts for {call} missing or not one for each pair')
        if any((not slow._is_strict_int(c)) or c <= 0 for c in counts):
            raise _refuse(f'token counts for {call} must be positive integers')
        n_over_stop = sum(1 for c in counts if c > MAX_PROMPT_TOKENS)
        n_over = sum(1 for c in counts if c > REPORT_PROMPT_TOKENS)
        n_units_over = sum(
            1 for u in range(n_units) if any(c > REPORT_PROMPT_TOKENS for c in counts[offs[u]:offs[u + 1]])
        )
        out['calls'][call] = {
            'n_prompts': len(counts),
            'max_tokens': max(counts) if counts else 0,
            'n_over_2048': n_over_stop,
            'n_over_512': n_over,
            'share_over_512': (n_over / len(counts)) if counts else None,
            'n_units_with_a_prompt_over_512': n_units_over,
            'share_of_units_with_a_prompt_over_512': (n_units_over / n_units) if n_units else None,
        }
        if call in TEMPLATE_CALLS and n_over_stop != 0:
            raise _refuse(
                f'{n_over_stop} prompts of {call} exceed {MAX_PROMPT_TOKENS} tokens, the authors\' max_length; '
                'the frozen unit check allows 0 (nothing may be truncated)'
            )
    ws_counts = [len(p.split()) for p in premises]
    max_ws = max(ws_counts) if ws_counts else 0
    n_ws_over = sum(1 for c in ws_counts if c > MAX_PREMISE_WS_TOKENS)
    out['max_premise_whitespace_tokens'] = max_ws
    out['max_premise_whitespace_tokens_allowed'] = MAX_PREMISE_WS_TOKENS
    out['n_premises_over_550_whitespace_tokens'] = n_ws_over
    if n_ws_over != 0:
        raise _refuse(
            f'{n_ws_over} premises have more than {MAX_PREMISE_WS_TOKENS} whitespace-separated tokens; '
            'the frozen unit is one chunk'
        )
    out['ok'] = True
    return out


def form_batches(token_counts: list[int], max_prompts: int) -> list[tuple[int, int]]:
    """Consecutive batches ``(start, stop)`` over the prompts of one unit, in pair order.

    A batch holds at most ``max_prompts`` prompts and, padded to its longest prompt of ``L`` tokens,
    obeys ``n * L * L <= BATCH_QUADRATIC_CAP``. Greedy: a batch closes when the next prompt does not fit.
    """
    if not slow._is_strict_int(max_prompts) or max_prompts < 1:
        raise _refuse('the batch size must be an integer >= 1')
    if not isinstance(token_counts, (list, tuple)):
        raise _refuse('token counts for batching are missing')
    counts = list(token_counts)
    for c in counts:
        if not slow._is_strict_int(c) or c <= 0:
            raise _refuse('token counts for batching must be positive integers')
        if c * c > BATCH_QUADRATIC_CAP:
            raise _refuse(f'a prompt of {c} tokens does not fit the batch bound on its own')
    batches: list[tuple[int, int]] = []
    start = 0
    while start < len(counts):
        stop = start + 1
        longest = counts[start]
        while stop < len(counts) and (stop - start) < max_prompts:
            grown = max(longest, counts[stop])
            if (stop - start + 1) * grown * grown > BATCH_QUADRATIC_CAP:
                break
            longest = grown
            stop += 1
        batches.append((start, stop))
        start = stop
    return batches


def plan_batches(token_counts: list[int], offsets: list[int], max_prompts: int) -> dict[str, Any]:
    """The batches of every unit (absolute pair indices) and a summary that says how they were formed."""
    if not isinstance(token_counts, (list, tuple)):
        raise _refuse('token counts for batching are missing')
    counts = list(token_counts)
    offs = _checked_offsets(offsets, len(counts))
    units: list[list[tuple[int, int]]] = []
    n_batches = n_closed = n_units_closed = 0
    max_n = max_padded = max_quadratic = 0
    for u in range(len(offs) - 1):
        lo, hi = offs[u], offs[u + 1]
        unit_batches = [(lo + s, lo + e) for s, e in form_batches(counts[lo:hi], max_prompts)]
        closed_here = 0
        for s, e in unit_batches:
            n, longest = e - s, max(counts[s:e])
            max_n = max(max_n, n)
            max_padded = max(max_padded, n * longest)
            max_quadratic = max(max_quadratic, n * longest * longest)
            if e < hi and n < max_prompts:  # closed by the token bound, not by the batch size or the unit end
                closed_here += 1
        n_batches += len(unit_batches)
        n_closed += closed_here
        n_units_closed += 1 if closed_here else 0
        units.append(unit_batches)
    return {
        'units': units,
        'summary': {
            'max_prompts_per_batch': max_prompts,
            'n_batches': n_batches,
            'n_batches_closed_by_token_bound': n_closed,
            'n_units_with_a_batch_closed_by_token_bound': n_units_closed,
            'max_prompts_in_a_batch': max_n,
            'max_padded_tokens_in_a_batch': max_padded,
            'max_prompts_times_longest_squared': max_quadratic,
        },
    }


def prompt_length_report(unit_checks: object) -> dict[str, Any]:
    """The counts of prompts longer than 512 tokens, with their shares, from the unit checks of ``score``.

    Descriptive: no verdict rule reads it. Fail-closed: a count that is missing, not a strict integer,
    out of range or at odds with another count, or a share that does not follow from its counts, refuses.
    """
    def _bad(why: str) -> SystemExit:
        return _refuse(f'prompt length counts of score_summary.json do not hold: {why}')

    def _count(obj: dict[str, Any], key: str, where: str) -> int:
        val = obj.get(key)
        if not slow._is_strict_int(val) or val < 0:
            raise _bad(f'{where}.{key} is not an integer >= 0')
        return int(val)

    def _share(obj: dict[str, Any], key: str, num: int, den: int, where: str) -> float | None:
        val = obj.get(key)
        if den == 0:
            if val is not None:
                raise _bad(f'{where}.{key} must be null without a denominator')
            return None
        if not g05._is_finite_num(val) or float(val) != num / den:
            raise _bad(f'{where}.{key} does not follow from its counts')
        return num / den

    if not isinstance(unit_checks, dict) or set(unit_checks) != set(ROWS):
        raise _bad('the unit checks of both rows are missing')
    rows: dict[str, Any] = {}
    for row in ROWS:
        chk = unit_checks[row]
        if not isinstance(chk, dict) or chk.get('ok') is not True:
            raise _bad(f'{row} has no passed unit check')
        if (
            chk.get('max_prompt_tokens_allowed') != MAX_PROMPT_TOKENS
            or isinstance(chk.get('max_prompt_tokens_allowed'), bool)
            or chk.get('report_threshold_tokens') != REPORT_PROMPT_TOKENS
            or isinstance(chk.get('report_threshold_tokens'), bool)
        ):
            raise _bad(f'{row} was checked against other bounds than the frozen ones')
        if _count(chk, 'n_premises_over_550_whitespace_tokens', row) != 0:
            raise _bad(f'{row} has a premise of more than one chunk')
        n_units = _count(chk, 'n_units', row)
        calls = chk.get('calls')
        if not isinstance(calls, dict) or set(calls) != set(CALLS):
            raise _bad(f'{row} does not give the three calls')
        cells: dict[str, Any] = {}
        n_prompts_row: int | None = None
        for call in CALLS:
            cell = calls[call]
            where = f'{row}.{call}'
            if not isinstance(cell, dict):
                raise _bad(f'{where} is not an object')
            n_prompts = _count(cell, 'n_prompts', where)
            max_tokens = _count(cell, 'max_tokens', where)
            n_over_stop = _count(cell, 'n_over_2048', where)
            n_over = _count(cell, 'n_over_512', where)
            n_units_over = _count(cell, 'n_units_with_a_prompt_over_512', where)
            if n_prompts_row is None:
                n_prompts_row = n_prompts
            if n_prompts != n_prompts_row:
                raise _bad(f'{where} counts another number of prompts than the other calls')
            if n_over > n_prompts or n_over_stop > n_over:
                raise _bad(f'{where} counts more long prompts than there are')
            if n_units_over > n_units or n_units_over > n_over or (n_over > 0) != (n_units_over > 0):
                raise _bad(f'{where} counts units that its prompts cannot touch')
            if (
                (n_over > 0) != (max_tokens > REPORT_PROMPT_TOKENS)
                or (n_over_stop > 0) != (max_tokens > MAX_PROMPT_TOKENS)
            ):
                raise _bad(f'{where} max_tokens is at odds with its counts')
            if call in TEMPLATE_CALLS and n_over_stop != 0:
                raise _bad(f'{where} has prompts over {MAX_PROMPT_TOKENS} tokens; score must have refused')
            cells[call] = {
                'n_prompts': n_prompts,
                'max_tokens': max_tokens,
                'n_prompts_over_512': n_over,
                'share_of_prompts_over_512': _share(cell, 'share_over_512', n_over, n_prompts, where),
                'n_units': n_units,
                'n_units_with_a_prompt_over_512': n_units_over,
                'share_of_units_with_a_prompt_over_512': _share(
                    cell, 'share_of_units_with_a_prompt_over_512', n_units_over, n_units, where,
                ),
                # The plain-pair call truncates at 512 tokens, as the audited calls did; the templates do not.
                'n_prompts_truncated_in_this_call': n_over if call == PLAIN_CALL else 0,
            }
        rows[row] = {'unit': UNIT_NAMES[row], 'prompt': PROMPT_NAMES[row], 'calls': cells}
    return {
        'threshold_tokens': REPORT_PROMPT_TOKENS,
        'stop_bound_tokens': MAX_PROMPT_TOKENS,
        'read_by_a_verdict_rule': False,
        'reading': PROMPT_LENGTH_READING,
        'rows': rows,
    }


def summarize_latency(unit_ms: object, unit_pairs: object) -> dict[str, Any]:
    """Latency over all timed units: per unit (query or candidate) and per forward pass."""
    ms = np.asarray(unit_ms, dtype=np.float64)
    pairs = np.asarray(unit_pairs, dtype=np.int64)
    if ms.shape != pairs.shape or ms.ndim != 1:
        raise _refuse('latency arrays must be one value for each unit')
    timed = pairs > 0
    if not np.any(timed):
        raise _refuse('no unit with at least one pair to time')
    ms_t = ms[timed]
    pairs_t = pairs[timed].astype(np.float64)
    if not np.all(np.isfinite(ms_t)) or np.any(ms_t <= 0.0):
        raise _refuse('latency of a timed unit is not a finite number > 0')
    return {
        'model_key': 'factcg',
        'n_warmup': int(min(LATENCY_WARMUP_UNITS, int(timed.sum()))),
        'n_bench': int(timed.sum()),
        'n_units_without_pairs': int((~timed).sum()),
        'n_pairs': int(pairs_t.sum()),
        'median_ms': float(np.median(ms_t)),
        'p95_ms': float(np.percentile(ms_t, 95)),
        'mean_ms': float(np.mean(ms_t)),
        'pct_under_250ms': float(np.mean(ms_t <= LATENCY_BUDGET_MS) * 100.0),
        'median_pairs_per_unit': float(np.median(pairs_t)),
        'ms_per_pair_total': float(ms_t.sum() / pairs_t.sum()),
        'ms_per_pair_median_of_units': float(np.median(ms_t / pairs_t)),
    }


def replay_agreement(new: object, stored: object) -> dict[str, Any]:
    """How far the plain-pair call, scored again here, lies from the stored scores of the audited run."""
    a = np.asarray(new, dtype=np.float64)
    b = np.asarray(stored, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise _refuse(f'replay arrays differ in shape: {a.shape} vs {b.shape}')
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise _refuse('replay arrays hold non-finite values')
    diff = np.abs(a - b)
    pearson = None
    if a.size >= 2 and float(np.std(a)) > 0.0 and float(np.std(b)) > 0.0:
        pearson = float(np.corrcoef(a, b)[0, 1])
    return {
        'n': int(a.size),
        'max_abs_diff': float(np.max(diff)),
        'median_abs_diff': float(np.median(diff)),
        'p99_abs_diff': float(np.percentile(diff, 99)),
        'pearson': pearson,
    }


def check_replay_agreement(diag: dict[str, Any], label: str, *, require_pearson: bool) -> None:
    med = diag.get('median_abs_diff')
    if not g05._is_finite_num(med) or float(med) > REPLAY_MAX_MEDIAN_ABS_DIFF:
        raise _refuse(
            f'plain-pair replay of {label} is off the stored scores (median abs diff {med}, allowed '
            f'{REPLAY_MAX_MEDIAN_ABS_DIFF}); the pair order of this run is not the audited one'
        )
    if require_pearson:
        r = diag.get('pearson')
        if not g05._is_finite_num(r) or float(r) < REPLAY_MIN_PEARSON:
            raise _refuse(
                f'plain-pair replay of {label} does not follow the stored scores (Pearson {r}, needed '
                f'{REPLAY_MIN_PEARSON})'
            )


# --- Parity lock and verdicts (pure) ------------------------------------------------------------------------------

def _is_num(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def check_results_parity(replayed: object, audited: object, *, atol: float = PARITY_ATOL) -> dict[str, Any]:
    """Every leaf of a replayed results object against the audited ``results.json``; refuses on any gap."""
    stats = {'numeric_leaves': 0, 'other_leaves': 0, 'max_abs_diff': 0.0}

    def _walk(a: object, b: object, path: str) -> None:
        if isinstance(a, dict) or isinstance(b, dict):
            if not (isinstance(a, dict) and isinstance(b, dict)) or set(a) != set(b):
                raise _refuse(f'parity lock: keys differ at {path}')
            for key in a:
                _walk(a[key], b[key], f'{path}.{key}')
            return
        if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
            if not (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple))) or len(a) != len(b):
                raise _refuse(f'parity lock: lists differ at {path}')
            for i, (x, y) in enumerate(zip(a, b)):
                _walk(x, y, f'{path}[{i}]')
            return
        if _is_num(a) and _is_num(b):
            fa, fb = float(a), float(b)
            if math.isfinite(fa) and math.isfinite(fb):
                diff = abs(fa - fb)
                if diff > atol:
                    raise _refuse(f'parity lock: {path} differs by {diff:.3e} > {atol:.1e}')
                stats['max_abs_diff'] = max(stats['max_abs_diff'], diff)
            elif not ((math.isnan(fa) and math.isnan(fb)) or fa == fb):
                raise _refuse(f'parity lock: non-finite values differ at {path}')
            stats['numeric_leaves'] += 1
            return
        if type(a) is not type(b) or a != b:
            raise _refuse(f'parity lock: {path} differs ({a!r} vs {b!r})')
        stats['other_leaves'] += 1

    _walk(replayed, audited, 'results')
    return {'ok': True, 'atol': atol, **stats}


def ci_direction(stat: object) -> str:
    lo = stat.get('ci_lo') if isinstance(stat, dict) else None
    hi = stat.get('ci_hi') if isinstance(stat, dict) else None
    if not g05._is_finite_num(lo) or not g05._is_finite_num(hi):
        return CI_NOT_EVALUABLE
    if float(lo) > 0.0:
        return CI_ABOVE
    if float(hi) < 0.0:
        return CI_BELOW
    return CI_INCLUDES


def _validated_row_verdicts(row: str, verdicts: object, label: str) -> dict[str, str]:
    if not isinstance(verdicts, dict) or set(verdicts) != set(AXIS_VALUES[row]):
        raise _refuse(f'{label}: verdict axes of {row} are missing or unknown')
    for axis, val in verdicts.items():
        if not isinstance(val, str) or val not in AXIS_VALUES[row][axis]:
            raise _refuse(f'{label}: {row}.{axis} = {val!r} is not one of the row\'s verdict names')
    return {axis: verdicts[axis] for axis in AXIS_VALUES[row]}


def evaluate_verdicts(control_scores: object, reread: object) -> dict[str, Any]:
    """All MV-125 verdict axes. ``reread`` maps each template call to the two rows' re-read verdicts."""
    control = evaluate_control(control_scores)
    out: dict[str, Any] = {'mv125_control_verdict': control['mv125_control_verdict']}
    if control['run_stops']:
        out['row_axes_reread'] = None
        out['mv125_template_agreement_verdict'] = NOT_EVALUATED
        out['mv125_template_axes_differing'] = []
        out['mv125_factcg_negatives_summary_verdict'] = CONTROL_STOPPED
        out['mv125_negative_axes_changed'] = []
        return out

    if not isinstance(reread, dict) or set(reread) != set(TEMPLATE_CALLS):
        raise _refuse('re-read verdicts must be given for the inference and the training template')
    per_call = {
        call: {
            row: _validated_row_verdicts(row, (reread[call] or {}).get(row), f're-read under {call}')
            for row in ROWS
        }
        for call in TEMPLATE_CALLS
    }
    table: dict[str, dict[str, dict[str, Any]]] = {}
    differing: list[str] = []
    changed: list[str] = []
    for row in ROWS:
        table[row] = {}
        for axis, audited in AUDITED_VERDICTS[row].items():
            prim = per_call[PRIMARY_CALL][row][axis]
            sens = per_call[SENSITIVITY_CALL][row][axis]
            table[row][axis] = {
                'audited': audited,
                PRIMARY_CALL: prim,
                SENSITIVITY_CALL: sens,
                'primary_same_as_audited': prim == audited,
                'templates_same': prim == sens,
                'counts_for_summary': axis in NEGATIVE_AXES[row],
            }
            if prim != sens:
                differing.append(f'{row}.{axis}')
            if axis in NEGATIVE_AXES[row] and prim != audited:
                changed.append(f'{row}.{axis}')
    out['row_axes_reread'] = table
    out['mv125_template_agreement_verdict'] = TEMPLATES_DIFFER if differing else TEMPLATES_AGREE
    out['mv125_template_axes_differing'] = differing
    out['mv125_factcg_negatives_summary_verdict'] = NEGATIVES_CHANGE if changed else NEGATIVES_HOLD
    out['mv125_negative_axes_changed'] = changed
    return out


# --- Row configuration and code pins ------------------------------------------------------------------------------

def default_mv115_cfg() -> dict[str, Any]:
    return {
        'out': mv115.OUT,
        'record_path': mv115.RECORD,
        'expected_sha256': mv115.DEFAULT_EXPECTED_SHA256,
        'dirs': {
            'mv84_dir': mv115.MV84_DIR,
            'mv90_results_path': mv115.MV90_RESULTS_PATH,
            'mv92_dir': mv115.MV92_DIR,
            'mv94_dir': mv115.MV94_DIR,
            'mv104_dir': mv115.MV104_DIR,
            'mv110_dir': mv115.MV110_DIR,
            'mv112_dir': mv115.MV112_DIR,
            'factcg_dir': mv115.FACTCG_MODEL_DIR,
            'nli_dir': mv115.NLI_MODEL_DIR,
        },
    }


def default_mv121_cfg() -> dict[str, Any]:
    return {
        'out': mv121.OUT,
        'record_path': mv121.RECORD,
        'expected_sha256': mv121.DEFAULT_EXPECTED_SHA256,
        'dirs': {
            'mv84_dir': mv121.MV84_DIR,
            'mv102_dir': mv121.MV102_DIR,
            'mv103_dir': mv121.MV103_DIR,
            'mv108_dir': mv121.MV108_DIR,
            'mv111_dir': mv121.MV111_DIR,
            'factcg_dir': mv121.FACTCG_MODEL_DIR,
            'nli_dir': mv121.NLI_MODEL_DIR,
        },
    }


def _code_hashes() -> dict[str, str]:
    """This file and the code files the two audited evaluators pin for themselves; nothing else."""
    hashes = {Path(__file__).name: mtm._sha256_file(__file__)}
    hashes.update(mv115._code_hashes())
    hashes.update(mv121._code_hashes())
    return dict(sorted(hashes.items()))


def _seeds_dict() -> dict[str, Any]:
    return {
        'paired_boot_seed': PAIRED_BOOT_SEED,
        'mv115_rule': 'seed = 125100 + 1000 * comparison + 100 * slice + 10 * arm + metric',
        'mv121_rule': 'seed = 125100 + 5000 + 1000 * comparison + arm',
        'comparisons': [f'{a}_minus_{b}' for a, b in COMPARISONS],
        'mv115_slices': ['all_eligible', 'mv94_b2_74_slice'],
        'mv115_arms': list(mv115.PRIMARY_ARMS),
        'mv115_metrics': list(mv115.DELTA_METRIC_KEYS),
        'mv121_arms': list(mv121.PRIMARY_ARMS),
        'rows_own_seeds_unchanged': {
            ROW_MV115: {'boot_seed': mv115.BOOT_SEED, 'b2_slice_boot_seed': mv115.B2_SLICE_BOOT_SEED},
            ROW_MV121: {'boot': mv121.BOOT_SEED},
        },
    }


def _step2_commands(out: Path, record_path: Path | None) -> dict[str, str]:
    rec_flag = ' --no-record'
    if record_path is not None:
        rp = Path(record_path)
        try:
            rp_display = rp.resolve().relative_to(mtm.REPO)
        except ValueError:
            rp_display = rp
        rec_flag = f' --record {rp_display}'

    def _threads(n: int) -> str:
        return (
            f'env PYTHONPATH=. OPENBLAS_NUM_THREADS={n} OMP_NUM_THREADS={n} MKL_NUM_THREADS={n} '
            'PYTHONDONTWRITEBYTECODE=1'
        )

    return {
        'verify_freeze': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 4m -n "embed-write MV-125 verify-freeze (thread cap 2)" -- '
            f'{_threads(2)} {CPU_PYTHON} -m experiments.{GATE} verify-freeze --out {out}{rec_flag}'
        ),
        'score': (
            '/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:4 -e 35m '
            '-n "embed-write MV-125 Step 2 score (thread cap 4)" -- '
            f'{_threads(4)} RAYON_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO '
            f'{TRAIN_PYTHON} -m experiments.{GATE} score --out {out}{rec_flag}'
        ),
        'evaluate': (
            '/work/gpuqueue/bin/gq run -c cpu:4 -e 15m -n "embed-write MV-125 evaluate (thread cap 4)" -- '
            f'{_threads(4)} {CPU_PYTHON} -m experiments.{GATE} evaluate --out {out}{rec_flag}'
        ),
    }


# --- Step 1: verify_inputs, freeze, verify_freeze (raw-byte hashing only) -----------------------------------------

def verify_inputs(
    mv115_cfg: dict[str, Any] | None = None,
    mv121_cfg: dict[str, Any] | None = None,
    public_src_dir: Path = PUBLIC_SRC_DIR,
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Hash every pinned upstream file as raw bytes through realpath (0 JSON, NPZ or weight loads)."""
    cfg115 = mv115_cfg or default_mv115_cfg()
    cfg121 = mv121_cfg or default_mv121_cfg()
    if Path(cfg115['dirs']['factcg_dir']) != Path(cfg121['dirs']['factcg_dir']):
        raise _refuse('MV-115 and MV-121 must name the same FactCG snapshot')
    exp = expected_sha256 or {}

    def _own(group: str, base: Path, files: tuple[str, ...]) -> dict[str, str]:
        return mv115._verify_file_hashes_realpath(Path(base), files, exp.get(group), group)

    upstream = {
        'mv115_inputs': mv115.verify_inputs(
            **cfg115['dirs'], expected_sha256=cfg115['expected_sha256'],
        )['upstream_sha256'],
        'mv121_inputs': mv121.verify_inputs(
            **cfg121['dirs'], expected_sha256=cfg121['expected_sha256'],
        )['upstream_sha256'],
        'mv115_outputs': _own('mv115_outputs', cfg115['out'], MV115_OUTPUT_FILES),
        'mv121_outputs': _own('mv121_outputs', cfg121['out'], MV121_OUTPUT_FILES),
        'factcg_public_source': _own('factcg_public_source', public_src_dir, PUBLIC_SOURCE_FILES),
        'factcg_snapshot_extra': _own(
            'factcg_snapshot_extra', cfg115['dirs']['factcg_dir'], FACTCG_SNAPSHOT_EXTRA_FILES,
        ),
    }
    return {'upstream_sha256': upstream}


def _published_format_spec() -> dict[str, Any]:
    return {
        'ruling': f'{FORMAT_RULING} (planner, supervised round 257): the call the authors\' own scorer makes',
        'source': {
            'repository': PUBLIC_REPO_URL,
            'commit': PUBLIC_REPO_COMMIT,
            'model_card': MODEL_CARD_URL,
            'model_card_repo_commit': MODEL_CARD_REPO_COMMIT,
            'private_copy': str(PUBLIC_SRC_DIR),
            'files': {
                rel: f'{PUBLIC_REPO_URL}/blob/{PUBLIC_REPO_COMMIT}/{rel[len("repo/"):]}'
                for rel in PUBLIC_SOURCE_FILES if rel.startswith('repo/')
            },
            'sha256': 'upstream_sha256.factcg_public_source',
        },
        'calls': {
            PRIMARY_CALL: {
                'role': 'primary arm; the summary axis is read from it',
                'source': 'factcg/utils.py INSTRUCTION_TEMPLATE through factcg/inference.py Inferencer.tokenize',
                'second_option_line': PROMPT_SECOND_OPTION[PRIMARY_CALL],
                'template_sha256': TEMPLATE_SHA256[PRIMARY_CALL],
            },
            SENSITIVITY_CALL: {
                'role': 'sensitivity arm, frozen beside the primary arm',
                'source': 'factcg/dataloader.py AlignmentDataset.encode',
                'second_option_line': PROMPT_SECOND_OPTION[SENSITIVITY_CALL],
                'template_sha256': TEMPLATE_SHA256[SENSITIVITY_CALL],
            },
            PLAIN_CALL: {
                'role': 'the call of MV-115 and MV-121; control check and replay guard only',
                'tokenizer_call': (
                    'tokenizer(premises, hypotheses, padding=True, truncation=True, max_length=512); '
                    'the model gets input_ids and attention_mask'
                ),
            },
        },
        'template_hash_basis': (
            'SHA-256 of the UTF-8 prompt built on the placeholders {text_a} and {text_b}; equal to the '
            'template hashes in the private pins.json'
        ),
        'prompt_layout': [
            'text_a', PROMPT_AFTER_DOCUMENT, 'text_b', PROMPT_AFTER_CLAIM, '<second option line>',
            PROMPT_ANSWER_STUB,
        ],
        'text_a': 'the document or premise',
        'text_b': 'the claim or hypothesis, placed inside double quotes',
        'tokenizer_call': {
            'form': 'one sequence (the whole prompt), not a pair',
            'truncation': AUTHORS_TRUNCATION,
            'truncation_side': 'right (the tokenizer default)',
            'max_length': AUTHORS_MAX_LENGTH,
            'padding': AUTHORS_PADDING,
            'pad_token': 'set to the tokenizer eos_token before the call, as the inference code does',
            'model_inputs': 'every tensor the tokenizer returns',
        },
        'label_index': {
            'grounded': FACTCG_GROUNDED_LABEL_IDX,
            'ungrounded': FACTCG_UNGROUNDED_LABEL_IDX,
            'basis': 'training: cross-entropy on the binary label over 2 logits; inference: softmax, column 1',
        },
        'score_definition': SCORE_DEFINITION,
        'score_note': 'the log-odds of the grounded class; gauge-invariant, as in MV-121\'s repaired freeze',
        'chunking': {
            'done': False,
            'authors_entry_point': (
                'FactCGScore splits a document with nltk into chunks of at most 550 word tokens and takes '
                'the maximum over chunks'
            ),
            'here': 'the premise is the unit MV-115 and MV-121 already score; one chunk, checked in score',
            'residual': 'nltk\'s sentence re-joining of a multi-sentence premise is not reproduced',
        },
        'new_dependency': None,
    }


def _units_spec() -> dict[str, Any]:
    return {
        ROW_MV115: {
            'source_file': 'mv112-r313/candidates_manifest.json (queries[].xenc_candidates[])',
            'premise_text_a': 'the text of one candidate sentence of the query\'s Stage-1 top-40 pool',
            'hypothesis_text_b': (
                'the query_text of that query: the sentences of the claim paragraph that remain after the '
                'evidence sentences are taken out, joined by one space (MV-104 code)'
            ),
            'directions': 1,
            'scoring_unit': (
                'one query; its pool (at most 40 pairs) is one batch unless the token bound of '
                'scoring_spec.batching closes a batch earlier'
            ),
            'batch_size': MV115_BATCH_SIZE,
            'stated_from': 'experiments/d112_g07_zeroshot_nli_support_rescue.py and the MV-104 module; no data read',
        },
        ROW_MV121: {
            'source_file': 'mv108-r313/funnel_manifest.json (part_a.funnel_items[].paragraphs)',
            'premise_text_a': 'one sentence: the target sentence, or another sentence of its section',
            'hypothesis_text_b': 'one sentence: the other of the two',
            'directions': 2,
            'direction_order': '[(target, s), (s, target)] for every other sentence s of the section',
            'scoring_unit': (
                'one funnel candidate; the pairs of its one section, in batches of at most 32 under the token '
                'bound of scoring_spec.batching'
            ),
            'batch_size': MV121_BATCH_SIZE,
            'stated_from': 'experiments/d112_g05_nli_relocation_placement_rescue.py; no data read',
        },
        'unit_checks_in_score': {
            'when': 'after the control check, before any forward pass on real data; fail-closed',
            'prompt_tokens': (
                f'0 prompts of either template may exceed {MAX_PROMPT_TOKENS} tokens, the authors\' own '
                'max_length (counted with the tokenizer, special tokens included, no truncation); at or under '
                'it the authors\' call truncates nothing'
            ),
            'stop_bound_tokens': MAX_PROMPT_TOKENS,
            'prompts_over_512_tokens': (
                f'not a stop condition: for each row and each call the prompts longer than '
                f'{REPORT_PROMPT_TOKENS} tokens are counted, with their share of the prompts and the number '
                'and share of units (queries of MV-115, candidates of MV-121) with at least one such prompt; '
                'evaluate reports them and no verdict rule reads them'
            ),
            'report_threshold_tokens': REPORT_PROMPT_TOKENS,
            'premise_chunk': (
                f'every premise has at most {MAX_PREMISE_WS_TOKENS} whitespace-separated tokens (one chunk)'
            ),
            'premise_whitespace_tokens_allowed': MAX_PREMISE_WS_TOKENS,
            'plain_pair_tokens': 'counted and reported only (the audited call truncated at 512)',
        },
        'gpu_memory_bound': (
            'one batch on the GPU at a time: at most 40 prompts, at most '
            f'{BATCH_PADDED_TOKEN_CAP} padded tokens and n * L * L <= {BATCH_QUADRATIC_CAP} (n prompts padded '
            'to L tokens), plus the logits of the unit in progress; never more than one section\'s pairs'
        ),
    }


def _control_spec() -> dict[str, Any]:
    pairs = control_pairs()
    return {
        'premises': list(CONTROL_PREMISES),
        'hypotheses': list(CONTROL_HYPOTHESES),
        'classes': {
            'entailed': '(premise i, hypothesis i)',
            'unrelated': f'(premise i, hypothesis (i + {CONTROL_UNRELATED_SHIFT}) mod 8)',
            'identical': '(premise i, premise i)',
        },
        'n_pairs': {k: len(v) for k, v in pairs.items()},
        'score': SCORE_DEFINITION,
        'statistic': (
            'median score of each class; separation = median(entailed) - median(unrelated); order fraction = '
            'share of the 64 (entailed, unrelated) score pairs with entailed > unrelated'
        ),
        'margin': CONTROL_MARGIN,
        'min_order_fraction': CONTROL_MIN_ORDER_FRACTION,
        'calls_shown': list(CALLS),
        'governing_call': PRIMARY_CALL,
        'fixed_without_model': (
            'the margin and the pairs were fixed in Step 1 with 0 model weight loads; no control pair was '
            'tokenized or scored before the freeze'
        ),
        'runs': 'in score, on the GPU, before any real data is opened',
    }


def _reuse_spec() -> dict[str, Any]:
    return {
        'evaluators': {
            ROW_MV115: 'experiments.d112_g07_zeroshot_nli_support_rescue.evaluate (called, not re-implemented)',
            ROW_MV121: 'experiments.d112_g05_nli_relocation_placement_rescue.evaluate (called, not re-implemented)',
        },
        'how': (
            'for each row and each of audited_inputs, inference_template, training_template, a work folder '
            'under replay/ gets a byte copy of the row\'s freeze.json and the row\'s stored score file; for '
            'the two templates only the FactCG arrays of that file and the FactCG latency block are '
            'replaced; the row\'s own evaluate() then runs on the work folder with the row\'s own inputs'
        ),
        'only_factcg_changes': {
            ROW_MV115: list(MV115_FACTCG_ARRAYS),
            ROW_MV121: list(MV121_FACTCG_FEATURE_KEYS),
            'mv121_aggregation': (
                'the 6 FactCG features come from mv121.aggregate_relocation_features on the new FactCG '
                'scores (its NLI input is a zero placeholder whose outputs are discarded)'
            ),
        },
        'deberta_nli_features': {
            ROW_MV115: 'stored in mv115-r313/zeroshot_scores.npz; taken from there, not re-scored',
            ROW_MV121: 'stored in mv121-r313/nli_relocation_scores.npz (17 features and nli_best_alt_para_idx); '
                       'taken from there, not re-scored',
            'deberta_nli_model_loaded_in_step2': False,
        },
        'parity_lock': {
            'what': (
                'the audited_inputs replay must reproduce every leaf of the row\'s audited results.json: '
                'numbers within 1e-12, everything else equal'
            ),
            'atol': PARITY_ATOL,
            'also': 'the stored verdicts must equal audited_verdicts of this record',
        },
        'per_row_values_for_paired_differences': {
            ROW_MV115: 'the per-query metric arrays the row hands to its own _eval_slice (observed by a wrapper)',
            ROW_MV121: (
                'the per-item arm scores the row hands to rescue.evaluate_oof_operational_metrics_safe '
                '(observed by a wrapper; the call order is checked against the returned results)'
            ),
        },
        'integrity_checks': [
            'MV-115 arm deberta_nli_zeroshot_top40 has 0 changed rows in every comparison',
            'MV-121 baseline arm scores are identical in every replay',
        ],
        'replay_guard': {
            'what': (
                'the plain-pair call is scored again on the real pairs by this module\'s loops and compared '
                'with the stored FactCG scores of the audited runs'
            ),
            'max_median_abs_diff': REPLAY_MAX_MEDIAN_ABS_DIFF,
            'min_pearson': REPLAY_MIN_PEARSON,
            'pearson_required_for': ['MV-115 factcg_grounded_logit', *[f'MV-121 {k}' for k in MV121_FACTCG_LEVEL_KEYS]],
        },
    }


def _batching_spec() -> dict[str, Any]:
    return {
        'rule': (
            'within one unit, consecutive prompts in pair order; a batch closes when the next prompt would '
            'make it longer than max_prompts_per_batch or would make n * L * L exceed '
            'max_prompts_times_longest_squared (n prompts, L tokens of the longest prompt of the batch, to '
            'which the batch is padded); no sorting by length'
        ),
        'max_prompts_per_batch': dict(BATCH_SIZE),
        'max_prompts_times_longest_squared': BATCH_QUADRATIC_CAP,
        'max_padded_tokens_per_batch': BATCH_PADDED_TOKEN_CAP,
        'max_prompts_of_2048_tokens_in_a_batch': BATCH_QUADRATIC_CAP // (AUTHORS_MAX_LENGTH * AUTHORS_MAX_LENGTH),
        'basis': (
            'the bound is the worst case of the frozen plain-pair call, 40 pairs of 512 tokens: '
            '40 * 512 * 512. Attention memory grows with n * L * L, so the attention tensors of a batch of '
            'long prompts are no larger than in that case; with n <= 40 the bound also keeps n * L <= 40 * 512 '
            'padded tokens'
        ),
        'lengths_used': (
            'the token counts of the unit check: the full prompt for the two templates (nothing is '
            'truncated at or under 2048); min(count, 512) for the plain-pair call, which truncates at 512'
        ),
        'where_no_prompt_is_long': (
            'a unit whose prompts all have at most 512 tokens gets the fixed-size batches of the superseded '
            'freeze (40 for MV-115, 32 for MV-121); the plain-pair call always does'
        ),
        'control_check': 'the 24 synthetic control pairs of a call are one batch, as before',
        'not_measured': (
            'fixed without a GPU run: the memory of a batch at the bound is an analytic bound, not a '
            'measurement; score reports peak_vram_mb for each row and call'
        ),
    }


def _amendment_spec() -> dict[str, Any]:
    return {
        'what': (
            'planner amendment before the D-034 audit (supervised round 257; delegated, D-031) to item 3 of '
            f'ruling {FORMAT_RULING}, made from a residual of the superseded head'
        ),
        'supersedes': {
            'freeze_sha256': SUPERSEDED_FREEZE_SHA256,
            'head': SUPERSEDED_HEAD,
            'version': SUPERSEDED_VERSION,
            'audited': False,
            'step2_run': False,
        },
        'changes': [
            (
                f'the length bound is the authors\' own: score refuses only if a prompt of either template '
                f'exceeds {MAX_PROMPT_TOKENS} tokens; "0 prompts exceed {REPORT_PROMPT_TOKENS} tokens" is no '
                'longer a stop condition'
            ),
            (
                f'score counts, for each row and each call, the prompts longer than {REPORT_PROMPT_TOKENS} '
                'tokens; evaluate reports the counts with the share of prompts and of units they touch; '
                'descriptive, no verdict rule reads them; the results record of Step 2 states them beside the '
                'verdicts'
            ),
            (
                'batches are formed under a fixed bound (scoring_spec.batching), so a prompt of 2048 tokens '
                'cannot exhaust a 24 GB card; the latency file says how the batches were formed'
            ),
            'the version is v2 and this block names the superseded freeze',
        ],
        'unchanged': (
            'the check that every premise has at most 550 whitespace-separated tokens; both template arms '
            'and the plain-pair call; the control check and its margin; the reuse and the parity lock; the '
            'verdict rules; the seeds; the Step 2 commands; the pinned upstream files; the pinned code files '
            'other than this module'
        ),
        'decided_with': {
            'real_data_reads': 0,
            'tokenizer_outputs_on_real_data': 0,
            'model_weight_loads': 0,
            'gpu_runs': 0,
        },
    }


def _static_spec() -> dict[str, Any]:
    """Everything the freeze fixes that does not depend on a path or a hash; verify-freeze compares it."""
    return {
        'gate': GATE,
        'row': ROW,
        'decision': DECISION,
        'format_ruling': FORMAT_RULING,
        'version': VERSION,
        'provisional_rehearsal': True,
        'not_a_gate_pass': True,
        'disclaimer': DISCLAIMER,
        'step2_run': False,
        'upstream_json_parsed': False,
        'np_load_called': False,
        'model_weights_loaded': False,
        'gpu_runs': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'published_format': _published_format_spec(),
        'units': _units_spec(),
        'control_check': _control_spec(),
        'scoring_spec': {
            'model_id': mv115.FACTCG_MODEL_ID,
            'local_files_only': True,
            'fine_tuning': False,
            'precision_cuda': 'bfloat16_autocast',
            'calls_scored_on_real_pairs': list(CALLS),
            'batch_size': dict(BATCH_SIZE),
            'batching': _batching_spec(),
            'runs_once': 'score refuses when score_summary.json already exists',
            'latency_spec': {
                'units': {ROW_MV115: 'query', ROW_MV121: 'candidate'},
                'timed': 'all units with at least one pair (no sample)',
                'warmup_units': LATENCY_WARMUP_UNITS,
                'cuda_synchronize': True,
                'budget_ms': LATENCY_BUDGET_MS,
                'timing_scope': TIMING_SCOPE,
                'batches': (
                    'latency_benchmark.json repeats the batching rule and gives, for each row and call, the '
                    'number of batches, how many the token bound closed early, in how many units, and the '
                    'largest batch (prompts, padded tokens, n * L * L)'
                ),
                'reported': [
                    'median_ms', 'p95_ms', 'mean_ms', 'pct_under_250ms', 'ms_per_pair_total',
                    'ms_per_pair_median_of_units', 'median_pairs_per_unit', 'peak_vram_mb',
                ],
                'row_latency_axis': (
                    'the row\'s own latency axis is re-read with the FactCG block replaced by this run\'s '
                    'median over all units; the DeBERTa-NLI figure stays the audited one'
                ),
            },
        },
        'reuse': _reuse_spec(),
        'evaluation_spec': {
            'replay_kinds': list(REPLAY_KINDS),
            'comparisons': [f'{a}_minus_{b}' for a, b in COMPARISONS],
            'paired_differences': {
                ROW_MV115: (
                    'mean per-query difference of recall_at_5, hit_at_5, mrr and ndcg_at_5 for each of the 5 '
                    'primary arms on all_eligible and mv94_b2_74_slice (slow._cluster_boot_stat)'
                ),
                ROW_MV121: (
                    'delta_pr_auc and delta_recall_at_1ff for each of the 4 primary arms on the 5,208-item '
                    'denominator (rescue.paired_operational_diff_bootstrap)'
                ),
                'interval': '95 %, whole-document cluster bootstrap',
            },
            'audited_verdicts': AUDITED_VERDICTS,
            'negative_axes': {row: list(NEGATIVE_AXES[row]) for row in ROWS},
            'latency_axes': dict(LATENCY_AXES),
            'prompt_length_report': {
                'what': (
                    f'for each row and each call: the prompts longer than {REPORT_PROMPT_TOKENS} tokens, their '
                    'share of the prompts, and the number and share of units (queries of MV-115, candidates '
                    'of MV-121) with at least one such prompt; taken from the unit checks of score and '
                    'checked for consistency, fail-closed'
                ),
                'threshold_tokens': REPORT_PROMPT_TOKENS,
                'units': dict(UNIT_NAMES),
                'prompts': dict(PROMPT_NAMES),
                'read_by_a_verdict_rule': False,
                'reading': PROMPT_LENGTH_READING,
                'results_record': 'the results record of Step 2 states these counts beside the verdicts',
            },
        },
        'bootstrap_draws': BOOTSTRAP_DRAWS,
        'seeds': _seeds_dict(),
        'verdict_rules': VERDICT_RULES,
        'upstream_verdict_rules': UPSTREAM_VERDICT_RULES,
        'step2_preconditions': STEP2_PRECONDITIONS,
        'amendment': _amendment_spec(),
    }


def freeze(
    *,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    mv115_cfg: dict[str, Any] | None = None,
    mv121_cfg: dict[str, Any] | None = None,
    public_src_dir: Path = PUBLIC_SRC_DIR,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Step 1 blind freeze: hash the pinned files as raw bytes and write ``freeze.json`` (one file)."""
    out = Path(out)
    resolved_out = out.resolve()
    if resolved_out.is_relative_to(mtm.REPO) and not resolved_out.is_relative_to(mtm.REPO / 'output'):
        raise _refuse('output folder must lie outside tracked repository files (use output/...)')
    for fname in STEP2_ONLY_FILES:
        if (out / fname).exists():
            raise _refuse(f'Step 2 output already exists at {out / fname}')
    for call in TEMPLATE_CALLS:
        if template_sha256(call) != TEMPLATE_SHA256[call]:
            raise _refuse(f'the prompt builder no longer gives the pinned {call}')
    out.mkdir(mode=0o700, parents=True, exist_ok=True)

    verified = verify_inputs(mv115_cfg, mv121_cfg, public_src_dir, expected_sha256=expected_sha256)
    code_sha = _code_hashes()
    freeze_obj = {
        **_static_spec(),
        'step2_commands': _step2_commands(out, record_path),
        'step2_outputs': list(STEP2_ONLY_FILES),
        'code_files_pinned': sorted(code_sha),
        'code_sha256': code_sha,
        'upstream_sha256': verified['upstream_sha256'],
    }

    frz_path = out / 'freeze.json'
    ood._atomic_json(frz_path, freeze_obj)
    frz_sha = mtm._sha256_file(frz_path)
    if record_path is not None:
        ood._atomic_json(Path(record_path), {'status': 'frozen', 'freeze_sha256': frz_sha, **freeze_obj})
    return freeze_obj


def verify_freeze(
    *,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    mv115_cfg: dict[str, Any] | None = None,
    mv121_cfg: dict[str, Any] | None = None,
    public_src_dir: Path = PUBLIC_SRC_DIR,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed check of the Step 1 freeze (raw-byte hashes only; reads its own freeze and record)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv125/freeze.json')
    if frz.get('row') != ROW or frz.get('gate') != GATE or frz.get('version') != VERSION:
        raise _refuse('freeze.json row, gate or version mismatch')
    for flag in ('step2_run', 'upstream_json_parsed', 'np_load_called', 'model_weights_loaded'):
        if frz.get(flag) is not False:
            raise _refuse(f'Step 1 freeze.json must record {flag}=false')
    gpu_runs = frz.get('gpu_runs')
    requests_sent = frz.get('requests_sent')
    cloud_spend = frz.get('cloud_spend_usd')
    if (
        not slow._is_strict_int(gpu_runs) or gpu_runs != 0
        or not slow._is_strict_int(requests_sent) or requests_sent != 0
        or not g05._is_finite_num(cloud_spend) or float(cloud_spend) != 0.0
    ):
        raise _refuse('Step 1 freeze.json must record gpu_runs=0, requests_sent=0, cloud_spend_usd=0.0')
    for call in TEMPLATE_CALLS:
        if template_sha256(call) != TEMPLATE_SHA256[call]:
            raise _refuse(f'the prompt builder no longer gives the pinned {call}')
    static = json.loads(json.dumps(_static_spec()))
    for key, val in static.items():
        if frz.get(key) != val:
            raise _refuse(f'freeze.json field {key} does not match this code')
    if frz.get('step2_outputs') != list(STEP2_ONLY_FILES):
        raise _refuse('freeze.json step2_outputs does not match this code')
    if frz.get('step2_commands') != _step2_commands(out, record_path):
        raise _refuse('freeze.json step2_commands do not match this code, out dir and record path')

    present = sorted(p.name for p in out.iterdir())
    if not allow_step2_outputs and present != sorted(STEP1_FILES):
        raise _refuse(f'Step 1 out dir must contain strictly {list(STEP1_FILES)}, found {present}')
    if 'freeze.json' not in present:
        raise _refuse('missing required Step 1 file freeze.json')
    unknown = sorted(set(present) - set(STEP1_FILES) - set(STEP2_ONLY_FILES))
    if unknown:
        raise _refuse(f'unknown files in the out dir: {unknown}')

    cur_code = _code_hashes()
    if frz.get('code_sha256') != cur_code:
        raise _refuse('code has changed since freeze.json')

    pinned_upstream = frz.get('upstream_sha256')
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != set(UPSTREAM_GROUPS):
        raise _refuse('freeze.json is missing upstream_sha256 groups')
    check_expected = (
        expected_sha256 if expected_sha256 is not None
        else {g: pinned_upstream[g] for g in OWN_UPSTREAM_GROUPS}
    )
    verified = verify_inputs(mv115_cfg, mv121_cfg, public_src_dir, expected_sha256=check_expected)
    if pinned_upstream != verified['upstream_sha256']:
        raise _refuse('upstream_sha256 in freeze.json does not match disk')

    frz_sha = mtm._sha256_file(frz_path)
    record_sha = None
    if record_path is not None:
        rec = mtm._load_json(Path(record_path), 'preregistration record')
        if rec.get('status') != 'frozen' or rec.get('freeze_sha256') != frz_sha:
            raise _refuse('preregistration record status or freeze_sha256 mismatch')
        rec_body = {k: v for k, v in rec.items() if k not in ('status', 'freeze_sha256')}
        if rec_body != frz:
            raise _refuse('preregistration record body does not match freeze.json')
        record_sha = mtm._sha256_file(Path(record_path))

    return {
        'ok': True,
        'row': ROW,
        'gate': GATE,
        'step2_run': False,
        'upstream_json_parsed': False,
        'np_load_called': False,
        'model_weights_loaded': False,
        'gpu_runs': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'freeze_sha256': frz_sha,
        'record_sha256': record_sha,
        'files': present,
        'freeze': frz,
    }


# --- Step 2a: pair builders and FactCG features -------------------------------------------------------------------

def build_mv115_pairs(queries: list[dict]) -> dict[str, Any]:
    """(premise = candidate sentence, hypothesis = query text) in manifest order; one unit for each query."""
    premises: list[str] = []
    hypotheses: list[str] = []
    offsets = [0]
    query_ids: list[str] = []
    cand_eis: list[int] = []
    for q in queries:
        q_text = str(q['query_text'])
        query_ids.append(str(q['query_id']))
        for c in q['xenc_candidates']:
            premises.append(str(c['text']))
            hypotheses.append(q_text)
            cand_eis.append(int(c['eval_idx']))
        offsets.append(len(premises))
    return {
        'premises': premises,
        'hypotheses': hypotheses,
        'offsets': offsets,
        'query_ids': query_ids,
        'candidate_eval_idxs': cand_eis,
    }


def build_mv121_pairs(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Both directions for every other sentence of the section, in MV-121's order; one unit for each candidate."""
    premises: list[str] = []
    hypotheses: list[str] = []
    offsets = [0]
    for c in candidates:
        t_sent = str(c['target_sent'])
        for _p_i, _s_i, s_text in c['other_sents']:
            premises.append(t_sent)
            hypotheses.append(str(s_text))
            premises.append(str(s_text))
            hypotheses.append(t_sent)
        offsets.append(len(premises))
    return {
        'premises': premises,
        'hypotheses': hypotheses,
        'offsets': offsets,
        'item_ids': [str(c['item_id']) for c in candidates],
        'fold_ids': [int(c['fold']) for c in candidates],
    }


def mv121_factcg_features(candidates: list[dict[str, Any]], pass_scores: np.ndarray) -> dict[str, np.ndarray]:
    """The 6 FactCG features of MV-121 from new scores (z1 - z0 for each pass), by MV-121's own aggregator."""
    d = np.asarray(pass_scores, dtype=np.float64)
    if d.ndim != 1:
        raise _refuse('FactCG pass scores must be one value for each pass')
    fcg_logits = np.column_stack([np.zeros_like(d), d])
    nli_placeholder = np.zeros((d.shape[0], 3), dtype=np.float64)
    feats, _ = mv121.aggregate_relocation_features(candidates, nli_placeholder, fcg_logits)
    return {k: np.asarray(feats[k], dtype=np.float64) for k in MV121_FACTCG_FEATURE_KEYS}


def _load_real_units(cfg115: dict[str, Any], cfg121: dict[str, Any]) -> dict[str, Any]:
    """The first and only place where score opens real data; called after the control check has passed."""
    manifest = mtm._load_json(
        Path(cfg115['dirs']['mv112_dir']) / 'candidates_manifest.json', 'mv112/candidates_manifest.json',
    )
    queries = manifest.get('queries') or []
    if not queries:
        raise _refuse('mv112/candidates_manifest.json contains 0 queries')
    candidates = mv121._load_funnel_candidates_zero_oracle(Path(cfg121['dirs']['mv108_dir']))
    return {
        ROW_MV115: build_mv115_pairs(queries),
        ROW_MV121: build_mv121_pairs(candidates),
        'mv121_candidates': candidates,
    }


def _load_npz(path: Path, label: str) -> dict[str, np.ndarray]:
    if not Path(path).is_file():
        raise _refuse(f'missing {label} at {path}')
    with np.load(path, allow_pickle=False) as data:
        return {k: np.array(data[k]) for k in data.files}


def _save_npz(path: Path, payload: dict[str, np.ndarray]) -> None:
    path = Path(path)
    tmp = path.with_name(f'.{path.stem}.tmp.npz')
    np.savez(tmp, **payload)
    os.replace(tmp, path)


# --- Step 2a: score (GPU) -----------------------------------------------------------------------------------------

def score(
    *,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    mv115_cfg: dict[str, Any] | None = None,
    mv121_cfg: dict[str, Any] | None = None,
    public_src_dir: Path = PUBLIC_SRC_DIR,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Control check first; then FactCG in three calls over both rows' pairs, timed for every unit."""
    out = Path(out)
    cfg115 = mv115_cfg or default_mv115_cfg()
    cfg121 = mv121_cfg or default_mv121_cfg()
    ver = verify_freeze(
        out=out, record_path=record_path, mv115_cfg=cfg115, mv121_cfg=cfg121,
        public_src_dir=public_src_dir, expected_sha256=expected_sha256, allow_step2_outputs=True,
    )
    if (out / 'score_summary.json').exists():
        raise _refuse('score_summary.json exists: score has already run for this freeze')

    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_HUB_KERNELS='NO')
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device_str = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device_str)
    on_cuda = device_str.startswith('cuda')
    if on_cuda and torch.cuda.is_bf16_supported():
        amp_dtype: Any = torch.bfloat16
        precision = 'bfloat16_autocast'
    elif on_cuda:
        amp_dtype = torch.float16
        precision = 'float16_autocast'
    else:
        amp_dtype = None
        precision = 'float32_cpu'

    factcg_dir = str(cfg115['dirs']['factcg_dir'])
    tok_plain = AutoTokenizer.from_pretrained(factcg_dir, local_files_only=True)
    tok_template = AutoTokenizer.from_pretrained(factcg_dir, local_files_only=True)
    tok_template.pad_token = tok_template.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(factcg_dir, local_files_only=True).to(device)
    model.eval()

    def _ctx() -> Any:
        return torch.autocast('cuda', dtype=amp_dtype) if on_cuda else torch.autocast('cpu', enabled=False)

    def _sync() -> None:
        if on_cuda:
            torch.cuda.synchronize(device)

    def _encode(call: str, premises: list[str], hypotheses: list[str]) -> Any:
        if call == PLAIN_CALL:
            return tok_plain(
                premises, hypotheses, padding=True, truncation=True, max_length=mv115.MAX_LENGTH,
                return_tensors='pt',
            )
        texts = [build_prompt(p, h, call) for p, h in zip(premises, hypotheses)]
        return tok_template(
            texts, max_length=AUTHORS_MAX_LENGTH, truncation=AUTHORS_TRUNCATION, padding=AUTHORS_PADDING,
            return_tensors='pt',
        )

    def _forward(call: str, enc: Any) -> Any:
        if call == PLAIN_CALL:
            inputs = {
                'input_ids': enc['input_ids'].to(device),
                'attention_mask': enc['attention_mask'].to(device),
            }
        else:
            inputs = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad(), _ctx():
            return model(**inputs).logits

    def _scores_of(logits_list: list[Any]) -> np.ndarray:
        rows = [lg.float().detach().cpu().numpy().astype(np.float64) for lg in logits_list]
        arr = np.concatenate(rows, axis=0) if rows else np.zeros((0, 2), dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise _refuse(f'FactCG must give 2 logits for each pair, got shape {arr.shape}')
        if not np.all(np.isfinite(arr)):
            raise _refuse('non-finite FactCG logits')
        return arr[:, FACTCG_GROUNDED_LABEL_IDX] - arr[:, FACTCG_UNGROUNDED_LABEL_IDX]

    def _count_tokens(call: str, premises: list[str], hypotheses: list[str]) -> list[int]:
        counts: list[int] = []
        for s in range(0, len(premises), TOKEN_COUNT_CHUNK):
            p_chunk = premises[s:s + TOKEN_COUNT_CHUNK]
            h_chunk = hypotheses[s:s + TOKEN_COUNT_CHUNK]
            if call == PLAIN_CALL:
                ids = tok_plain(p_chunk, h_chunk, truncation=False, padding=False)['input_ids']
            else:
                texts = [build_prompt(p, h, call) for p, h in zip(p_chunk, h_chunk)]
                ids = tok_template(texts, truncation=False, padding=False)['input_ids']
            counts.extend(int(len(x)) for x in ids)
        return counts

    def _score_units(
        call: str, pairs: dict[str, Any], batch_size: int, token_counts: list[int],
    ) -> tuple[np.ndarray, np.ndarray, float, dict[str, Any]]:
        prem, hyp, offs = pairs['premises'], pairs['hypotheses'], pairs['offsets']
        n_units = len(offs) - 1
        scores = np.full(len(prem), np.nan, dtype=np.float64)
        unit_ms = np.full(n_units, np.nan, dtype=np.float64)
        non_empty = [u for u in range(n_units) if offs[u + 1] > offs[u]]
        # The plain-pair call truncates at 512 tokens, so that is the length its batches are padded to.
        lengths = [min(c, mv115.MAX_LENGTH) for c in token_counts] if call == PLAIN_CALL else list(token_counts)
        plan = plan_batches(lengths, offs, batch_size)

        def _pretokenize(u: int) -> list[Any]:
            return [_encode(call, prem[s:e], hyp[s:e]) for s, e in plan['units'][u]]

        gc.collect()
        if on_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        for u in non_empty[:LATENCY_WARMUP_UNITS]:
            for enc in _pretokenize(u):
                _forward(call, enc)
        _sync()
        for u in non_empty:
            batches = _pretokenize(u)
            _sync()
            t0 = time.perf_counter()
            logits_list = [_forward(call, enc) for enc in batches]
            _sync()
            unit_ms[u] = (time.perf_counter() - t0) * 1000.0
            scores[offs[u]:offs[u + 1]] = _scores_of(logits_list)
        if not np.all(np.isfinite(scores)):
            raise _refuse(f'{call}: a pair was left without a score')
        peak_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if on_cuda else 0.0
        return scores, unit_ms, peak_mb, plan['summary']

    t_start = time.perf_counter()
    base_summary = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'lease_id': slow._active_lease_id(),
        'device': device_str,
        'card': torch.cuda.get_device_name(device) if on_cuda else None,
        'precision': precision,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'deberta_nli_model_loaded': False,
    }

    # 1. Control check on the GPU, three calls, before any real data is opened.
    pairs_by_class = control_pairs()
    control_scores: dict[str, dict[str, list[float]]] = {}
    for call in CALLS:
        flat = [pair for cls in CONTROL_CLASSES for pair in pairs_by_class[cls]]
        enc = _encode(call, [p for p, _ in flat], [h for _, h in flat])
        flat_scores = _scores_of([_forward(call, enc)])
        control_scores[call] = {}
        cursor = 0
        for cls in CONTROL_CLASSES:
            n_cls = len(pairs_by_class[cls])
            control_scores[call][cls] = [float(x) for x in flat_scores[cursor:cursor + n_cls]]
            cursor += n_cls
    control = evaluate_control(control_scores)
    control_obj = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'device': device_str,
        'precision': precision,
        'real_data_opened_before_this_check': False,
        'scores': control_scores,
        **control,
    }
    ood._atomic_json(out / 'control_check.json', control_obj)
    if control['run_stops']:
        summary = {
            **base_summary,
            'stopped_by_control': True,
            'real_data_opened': False,
            'mv125_control_verdict': control['mv125_control_verdict'],
            'elapsed_s': float(time.perf_counter() - t_start),
        }
        ood._atomic_json(out / 'score_summary.json', summary)
        return summary

    # 2. Real data, then the unit checks, before any forward pass on a real pair.
    units = _load_real_units(cfg115, cfg121)
    unit_checks: dict[str, Any] = {}
    token_counts: dict[str, dict[str, list[int]]] = {}
    for row in ROWS:
        pairs = units[row]
        token_counts[row] = {
            call: _count_tokens(call, pairs['premises'], pairs['hypotheses']) for call in CALLS
        }
        unit_checks[row] = check_units(token_counts[row], pairs['premises'], pairs['offsets'])
    prompt_length_report(json.loads(json.dumps(unit_checks)))  # what evaluate will read holds, or the run refuses

    # 3. Three calls over both rows, one unit at a time, every unit timed.
    scores: dict[str, dict[str, np.ndarray]] = {row: {} for row in ROWS}
    unit_ms: dict[str, dict[str, np.ndarray]] = {row: {} for row in ROWS}
    latency_rows: dict[str, dict[str, Any]] = {row: {} for row in ROWS}
    for row in ROWS:
        pairs = units[row]
        unit_pairs = np.diff(np.asarray(pairs['offsets'], dtype=np.int64))
        for call in CALLS:
            sc, ms, peak_mb, batching = _score_units(call, pairs, BATCH_SIZE[row], token_counts[row][call])
            scores[row][call] = sc
            unit_ms[row][call] = ms
            latency_rows[row][call] = {
                **summarize_latency(ms, unit_pairs), 'peak_vram_mb': peak_mb, 'batching': batching,
            }

    del model, tok_plain, tok_template
    gc.collect()
    if on_cuda:
        torch.cuda.empty_cache()

    # 4. MV-121 FactCG features by the row's own aggregator; replay guard against the stored plain-pair scores.
    candidates = units['mv121_candidates']
    feats121 = {call: mv121_factcg_features(candidates, scores[ROW_MV121][call]) for call in CALLS}
    stored115 = _load_npz(Path(cfg115['out']) / 'zeroshot_scores.npz', 'mv115/zeroshot_scores.npz')
    stored121 = _load_npz(Path(cfg121['out']) / 'nli_relocation_scores.npz', 'mv121/nli_relocation_scores.npz')
    p115, p121 = units[ROW_MV115], units[ROW_MV121]
    if (
        [str(x) for x in stored115['query_ids'].tolist()] != p115['query_ids']
        or stored115['query_offsets'].astype(np.int64).tolist() != p115['offsets']
        or stored115['candidate_eval_idxs'].astype(np.int64).tolist() != p115['candidate_eval_idxs']
    ):
        raise _refuse('MV-115 pairs of this run are not the pairs of mv115/zeroshot_scores.npz')
    if (
        [str(x) for x in stored121['item_ids'].tolist()] != p121['item_ids']
        or stored121['fold_ids'].astype(np.int64).tolist() != p121['fold_ids']
    ):
        raise _refuse('MV-121 candidates of this run are not those of mv121/nli_relocation_scores.npz')
    replay = {
        ROW_MV115: {
            'factcg_grounded_logit': replay_agreement(
                scores[ROW_MV115][PLAIN_CALL], stored115['factcg_grounded_logit'],
            ),
        },
        ROW_MV121: {
            k: replay_agreement(feats121[PLAIN_CALL][k], stored121[k]) for k in MV121_FACTCG_FEATURE_KEYS
        },
    }
    check_replay_agreement(
        replay[ROW_MV115]['factcg_grounded_logit'], 'MV-115 factcg_grounded_logit', require_pearson=True,
    )
    for k in MV121_FACTCG_FEATURE_KEYS:
        check_replay_agreement(replay[ROW_MV121][k], f'MV-121 {k}', require_pearson=k in MV121_FACTCG_LEVEL_KEYS)

    # 5. Outputs.
    payload: dict[str, np.ndarray] = {
        'freeze_sha256': np.asarray(ver['freeze_sha256']),
        'mv115_query_ids': np.asarray(p115['query_ids'], dtype=str),
        'mv115_query_offsets': np.asarray(p115['offsets'], dtype=np.int64),
        'mv115_candidate_eval_idxs': np.asarray(p115['candidate_eval_idxs'], dtype=np.int64),
        'mv121_item_ids': np.asarray(p121['item_ids'], dtype=str),
        'mv121_fold_ids': np.asarray(p121['fold_ids'], dtype=np.int64),
        'mv121_pass_offsets': np.asarray(p121['offsets'], dtype=np.int64),
    }
    for call in CALLS:
        payload[f'mv115__{call}__grounded_logit'] = scores[ROW_MV115][call]
        payload[f'mv115__{call}__unit_ms'] = unit_ms[ROW_MV115][call]
        payload[f'mv121__{call}__pass_grounded_logit'] = scores[ROW_MV121][call]
        payload[f'mv121__{call}__unit_ms'] = unit_ms[ROW_MV121][call]
        for k in MV121_FACTCG_FEATURE_KEYS:
            payload[f'mv121__{call}__{k}'] = feats121[call][k]
    npz_path = out / 'factcg_rescore.npz'
    _save_npz(npz_path, payload)

    latency_obj = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'device': device_str,
        'card': base_summary['card'],
        'precision': precision,
        'budget_ms': LATENCY_BUDGET_MS,
        'timing_scope': TIMING_SCOPE,
        'batch_size': dict(BATCH_SIZE),
        'batching_rule': _batching_spec(),
        'units': {ROW_MV115: 'query', ROW_MV121: 'candidate'},
        'rows': latency_rows,
    }
    ood._atomic_json(out / 'latency_benchmark.json', latency_obj)

    summary = {
        **base_summary,
        'stopped_by_control': False,
        'real_data_opened': True,
        'mv125_control_verdict': control['mv125_control_verdict'],
        'n_units': {row: len(units[row]['offsets']) - 1 for row in ROWS},
        'n_pairs': {row: len(units[row]['premises']) for row in ROWS},
        'unit_checks': unit_checks,
        'plain_pair_replay': replay,
        'factcg_rescore_sha256': mtm._sha256_file(npz_path),
        'elapsed_s': float(time.perf_counter() - t_start),
    }
    ood._atomic_json(out / 'score_summary.json', summary)
    return summary


# --- Step 2b: evaluate (CPU) --------------------------------------------------------------------------------------

@contextlib.contextmanager
def _observe_calls(module: Any, attr: str) -> Iterator[list[dict[str, Any]]]:
    """Record the arguments and result of every call of ``module.attr``; the function itself is untouched."""
    original = getattr(module, attr)
    calls: list[dict[str, Any]] = []

    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        calls.append({'args': args, 'kwargs': kwargs, 'result': result})
        return result

    setattr(module, attr, _wrapped)
    try:
        yield calls
    finally:
        setattr(module, attr, original)


def _fresh_dir(path: Path) -> Path:
    path = Path(path)
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(mode=0o700, parents=True)
    return path


def _factcg_latency_block(lat_row_call: dict[str, Any]) -> dict[str, Any]:
    keys = ('model_key', 'n_warmup', 'n_bench', 'median_ms', 'p95_ms', 'mean_ms', 'pct_under_250ms', 'peak_vram_mb')
    block = {k: lat_row_call.get(k) for k in keys}
    if not g05._is_finite_num(block['median_ms']) or float(block['median_ms']) <= 0.0:
        raise _refuse('FactCG latency of this run is not a finite number > 0')
    return block


def prepare_mv115_workdir(
    work: Path,
    cfg: dict[str, Any],
    kind: str,
    *,
    new_logit: np.ndarray | None = None,
    factcg_latency: dict[str, Any] | None = None,
) -> Path:
    """A work folder for MV-115's own evaluate(): the stored inputs, with only FactCG replaced for a template."""
    src = Path(cfg['out'])
    work = _fresh_dir(work)
    shutil.copyfile(src / 'freeze.json', work / 'freeze.json')
    if kind == AUDITED_KIND:
        for name in ('zeroshot_scores.npz', 'score_summary.json', 'latency_benchmark.json'):
            shutil.copyfile(src / name, work / name)
        return work
    payload = _load_npz(src / 'zeroshot_scores.npz', 'mv115/zeroshot_scores.npz')
    logit = np.asarray(new_logit, dtype=np.float64)
    if logit.shape != payload['factcg_grounded_logit'].shape or not np.all(np.isfinite(logit)):
        raise _refuse(f'new MV-115 FactCG scores for {kind} do not fit the stored pairs')
    payload['factcg_grounded_logit'] = logit
    payload['factcg_grounded_prob'] = 1.0 / (1.0 + np.exp(-logit))
    _save_npz(work / 'zeroshot_scores.npz', payload)
    summ = mtm._load_json(src / 'score_summary.json', 'mv115/score_summary.json')
    summ['zeroshot_scores_sha256'] = mtm._sha256_file(work / 'zeroshot_scores.npz')
    summ['mv125_replay_kind'] = kind
    ood._atomic_json(work / 'score_summary.json', summ)
    lat = mtm._load_json(src / 'latency_benchmark.json', 'mv115/latency_benchmark.json')
    lat['factcg'] = dict(factcg_latency or {})
    nli_med = (lat.get('deberta_nli') or {}).get('median_ms')
    if g05._is_finite_num(nli_med):
        lat['min_median_ms'] = float(min(float(lat['factcg']['median_ms']), float(nli_med)))
    lat['mv125_replay_kind'] = kind
    ood._atomic_json(work / 'latency_benchmark.json', lat)
    return work


def prepare_mv121_workdir(
    work: Path,
    cfg: dict[str, Any],
    kind: str,
    *,
    new_features: dict[str, np.ndarray] | None = None,
    factcg_latency: dict[str, Any] | None = None,
) -> Path:
    """A work folder for MV-121's own evaluate(): the stored inputs, with only FactCG replaced for a template."""
    src = Path(cfg['out'])
    work = _fresh_dir(work)
    shutil.copyfile(src / 'freeze.json', work / 'freeze.json')
    if kind == AUDITED_KIND:
        for name in ('nli_relocation_scores.npz', 'score_summary.json', 'latency_benchmark.json'):
            shutil.copyfile(src / name, work / name)
        return work
    payload = _load_npz(src / 'nli_relocation_scores.npz', 'mv121/nli_relocation_scores.npz')
    feats = new_features or {}
    if set(feats) != set(MV121_FACTCG_FEATURE_KEYS):
        raise _refuse(f'new MV-121 FactCG features for {kind} must be exactly {list(MV121_FACTCG_FEATURE_KEYS)}')
    for k in MV121_FACTCG_FEATURE_KEYS:
        arr = np.asarray(feats[k], dtype=np.float64)
        if arr.shape != payload[k].shape or not np.all(np.isfinite(arr)):
            raise _refuse(f'new MV-121 feature {k} for {kind} does not fit the stored candidates')
        payload[k] = arr
    _save_npz(work / 'nli_relocation_scores.npz', payload)
    lat = mtm._load_json(src / 'latency_benchmark.json', 'mv121/latency_benchmark.json')
    models = dict(lat.get('models') or {})
    models['factcg'] = dict(factcg_latency or {})
    lat['models'] = models
    lat['mv125_replay_kind'] = kind
    ood._atomic_json(work / 'latency_benchmark.json', lat)
    return work


def replay_mv115(work: Path, cfg: dict[str, Any], *, bootstrap_draws: int) -> dict[str, Any]:
    """Run MV-115's own evaluate() on a work folder and keep the per-query metric arrays it evaluated."""
    with _observe_calls(mv115, '_eval_slice') as calls:
        res = mv115.evaluate(
            out=work, **cfg['dirs'], record_path=cfg['record_path'], expected_sha256=cfg['expected_sha256'],
            bootstrap_draws=bootstrap_draws,
        )
    expected = (('all_eligible', mv115.BOOT_SEED), ('mv94_b2_74_slice', mv115.B2_SLICE_BOOT_SEED))
    if len(calls) != len(expected):
        raise _refuse(f'MV-115 evaluate made {len(calls)} slice evaluations, expected {len(expected)}')
    slices: dict[str, Any] = {}
    for (name, seed), call in zip(expected, calls):
        indices, query_docs, all_docs, arm_metrics = call['args']
        if call['kwargs'].get('seed') != seed or call['result'] is not res['slices'][name]:
            raise _refuse(f'MV-115 slice evaluation {name} is not where this module expects it')
        slices[name] = {
            'indices': [int(i) for i in indices],
            'query_docs': [str(d) for d in query_docs],
            'all_docs': [str(d) for d in all_docs],
            'arm_metrics': {
                arm: {
                    mk: np.array(arm_metrics[arm][mk], dtype=np.float64) for mk in mv115.DELTA_METRIC_KEYS
                }
                for arm in mv115.PRIMARY_ARMS
            },
        }
    return {'results': res, 'slices': slices}


def replay_mv121(work: Path, cfg: dict[str, Any], *, bootstrap_draws: int) -> dict[str, Any]:
    """Run MV-121's own evaluate() on a work folder and keep the per-item arm scores it evaluated."""
    with _observe_calls(rescue, 'evaluate_oof_operational_metrics_safe') as calls:
        res = mv121.evaluate(
            out=work, **cfg['dirs'], record_path=cfg['record_path'], expected_sha256=cfg['expected_sha256'],
            bootstrap_draws=bootstrap_draws,
        )
    names = tuple(mv121.BASELINE_ARMS) + tuple(mv121.PRIMARY_ARMS)
    if len(calls) != len(names):
        raise _refuse(f'MV-121 evaluate made {len(calls)} arm evaluations, expected {len(names)}')
    arms: dict[str, Any] = {}
    for name, call in zip(names, calls):
        if call['result'] is not res['part_a_placement']['arms'][name]:
            raise _refuse(f'MV-121 arm evaluation {name} is not where this module expects it')
        arm_scores, y, docs, folds = call['args']
        arms[name] = {
            'scores': np.array(arm_scores, dtype=np.float64),
            'y': np.array(y, dtype=np.int8),
            'docs': [str(d) for d in docs],
            'folds': np.array(folds, dtype=np.int64),
            'all_docs': [str(d) for d in call['kwargs']['all_docs']],
            'fold_of_doc': {str(k): int(v) for k, v in call['kwargs']['fold_of_doc'].items()},
        }
    return {'results': res, 'arms': arms}


def paired_differences_mv115(a: dict[str, Any], b: dict[str, Any], *, draws: int, seed_base: int) -> dict[str, Any]:
    """Mean per-query difference (a - b) with a 95 % whole-document bootstrap interval, MV-115's own statistic."""
    out: dict[str, Any] = {}
    for s_idx, name in enumerate(('all_eligible', 'mv94_b2_74_slice')):
        sa, sb = a['slices'][name], b['slices'][name]
        if sa['indices'] != sb['indices'] or sa['query_docs'] != sb['query_docs'] or sa['all_docs'] != sb['all_docs']:
            raise _refuse(f'MV-115 replays do not share the rows of {name}')
        idx = sa['indices']
        s_docs = [sa['query_docs'][i] for i in idx]
        out[name] = {'n_queries': len(idx), 'arms': {}}
        for a_idx, arm in enumerate(mv115.PRIMARY_ARMS):
            out[name]['arms'][arm] = {}
            for m_idx, mk in enumerate(mv115.DELTA_METRIC_KEYS):
                diff = sa['arm_metrics'][arm][mk][idx] - sb['arm_metrics'][arm][mk][idx]
                n_changed = int(np.count_nonzero(diff))
                if arm == 'deberta_nli_zeroshot_top40' and n_changed != 0:
                    raise _refuse('the DeBERTa-NLI arm of MV-115 changed although only FactCG was replaced')
                stat = slow._cluster_boot_stat(
                    s_docs, sa['all_docs'], mv104._wmean_fn(diff), draws=draws,
                    seed=seed_base + 100 * s_idx + 10 * a_idx + m_idx,
                )
                stat['n_rows_changed'] = n_changed
                stat['direction'] = ci_direction(stat)
                out[name]['arms'][arm][mk] = stat
    return out


def paired_differences_mv121(a: dict[str, Any], b: dict[str, Any], *, draws: int, seed_base: int) -> dict[str, Any]:
    """delta_pr_auc and delta_recall_at_1ff (a - b) with 95 % intervals, by MV-121's own paired bootstrap."""
    for arm in mv121.BASELINE_ARMS:
        if not np.array_equal(a['arms'][arm]['scores'], b['arms'][arm]['scores']):
            raise _refuse(f'baseline arm {arm} of MV-121 changed although only FactCG was replaced')
    out: dict[str, Any] = {}
    for a_idx, arm in enumerate(mv121.PRIMARY_ARMS):
        ca, cb = a['arms'][arm], b['arms'][arm]
        if (
            not np.array_equal(ca['y'], cb['y']) or ca['docs'] != cb['docs']
            or not np.array_equal(ca['folds'], cb['folds']) or ca['all_docs'] != cb['all_docs']
            or ca['fold_of_doc'] != cb['fold_of_doc']
        ):
            raise _refuse(f'MV-121 replays do not share the rows of {arm}')
        stat = rescue.paired_operational_diff_bootstrap(
            ca['scores'], cb['scores'], ca['y'], ca['docs'], ca['folds'],
            all_docs=ca['all_docs'], fold_of_doc=ca['fold_of_doc'], n_folds=mv121.N_FOLDS,
            bootstrap_draws=draws, bootstrap_seed=seed_base + a_idx,
        )
        for key in ('delta_pr_auc', 'delta_recall_at_1ff'):
            stat[key]['direction'] = ci_direction(stat[key])
        stat['n_items'] = int(ca['scores'].shape[0])
        stat['n_items_changed'] = int(np.count_nonzero(ca['scores'] != cb['scores']))
        out[arm] = stat
    return out


def _headline_mv115(res: dict[str, Any]) -> dict[str, Any]:
    return {
        sl: {arm: res['slices'][sl]['arms'][arm]['recall_at_5'] for arm in mv115.PRIMARY_ARMS}
        for sl in ('all_eligible', 'mv94_b2_74_slice')
    }


def _headline_mv121(res: dict[str, Any]) -> dict[str, Any]:
    keys = ('pr_auc', 'recall_at_1ff', 'precision_at_r50', 'recall_at_r50', 'unperturbed_ff_per_doc_at_r50')
    arms = res['part_a_placement']['arms']
    return {arm: {k: arms[arm].get(k) for k in keys} for arm in mv121.PRIMARY_ARMS}


def evaluate(
    *,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    mv115_cfg: dict[str, Any] | None = None,
    mv121_cfg: dict[str, Any] | None = None,
    public_src_dir: Path = PUBLIC_SRC_DIR,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Re-read both rows' verdict axes with the corrected FactCG features, beside the audited values."""
    out = Path(out)
    cfg115 = mv115_cfg or default_mv115_cfg()
    cfg121 = mv121_cfg or default_mv121_cfg()
    ver = verify_freeze(
        out=out, record_path=record_path, mv115_cfg=cfg115, mv121_cfg=cfg121,
        public_src_dir=public_src_dir, expected_sha256=expected_sha256, allow_step2_outputs=True,
    )
    frz_sha = ver['freeze_sha256']
    control_obj = mtm._load_json(out / 'control_check.json', 'mv125/control_check.json')
    summary = mtm._load_json(out / 'score_summary.json', 'mv125/score_summary.json')
    if control_obj.get('freeze_sha256') != frz_sha or summary.get('freeze_sha256') != frz_sha:
        raise _refuse('control_check.json or score_summary.json belongs to another freeze')
    control_scores = control_obj.get('scores')
    control = evaluate_control(control_scores)
    for key in ('primary_passed', 'run_stops', 'mv125_control_verdict', 'calls'):
        if control_obj.get(key) != json.loads(json.dumps(control[key])):
            raise _refuse(f'control_check.json field {key} does not follow from its scores')
    if summary.get('stopped_by_control') is not control['run_stops']:
        raise _refuse('score_summary.json and control_check.json disagree on the control outcome')

    base = {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'format_ruling': FORMAT_RULING,
        'version': VERSION,
        'disclaimer': DISCLAIMER,
        'freeze_sha256': frz_sha,
        'record_sha256': ver['record_sha256'],
        'bootstrap_draws': bootstrap_draws,
        'seeds': _seeds_dict(),
        'audited_verdicts': AUDITED_VERDICTS,
        'control_check': {'scores': control_scores, **control},
    }
    if control['run_stops']:
        results = {
            **base,
            'stopped_by_control': True,
            'prompt_length_report': None,  # no real data was opened, so nothing was counted
            'verdicts': evaluate_verdicts(control_scores, None),
        }
        ood._atomic_json(out / 'results.json', results)
        return results

    # Descriptive counts of prompts over 512 tokens; checked before any replay, read by no verdict rule.
    length_report = prompt_length_report(summary.get('unit_checks'))

    npz_path = out / 'factcg_rescore.npz'
    if summary.get('factcg_rescore_sha256') != mtm._sha256_file(npz_path):
        raise _refuse('factcg_rescore.npz sha256 mismatch vs score_summary.json')
    data = _load_npz(npz_path, 'mv125/factcg_rescore.npz')
    if str(data['freeze_sha256'].item()) != frz_sha:
        raise _refuse('factcg_rescore.npz belongs to another freeze')
    latency = mtm._load_json(out / 'latency_benchmark.json', 'mv125/latency_benchmark.json')
    if latency.get('freeze_sha256') != frz_sha:
        raise _refuse('latency_benchmark.json belongs to another freeze')

    stored115 = _load_npz(Path(cfg115['out']) / 'zeroshot_scores.npz', 'mv115/zeroshot_scores.npz')
    stored121 = _load_npz(Path(cfg121['out']) / 'nli_relocation_scores.npz', 'mv121/nli_relocation_scores.npz')
    if (
        data['mv115_query_ids'].tolist() != stored115['query_ids'].tolist()
        or not np.array_equal(data['mv115_query_offsets'], stored115['query_offsets'])
        or not np.array_equal(data['mv115_candidate_eval_idxs'], stored115['candidate_eval_idxs'])
    ):
        raise _refuse('factcg_rescore.npz does not hold the pairs of mv115/zeroshot_scores.npz')
    if (
        data['mv121_item_ids'].tolist() != stored121['item_ids'].tolist()
        or not np.array_equal(data['mv121_fold_ids'], stored121['fold_ids'])
    ):
        raise _refuse('factcg_rescore.npz does not hold the candidates of mv121/nli_relocation_scores.npz')

    audited_results = {
        ROW_MV115: mtm._load_json(Path(cfg115['out']) / 'results.json', 'mv115/results.json'),
        ROW_MV121: mtm._load_json(Path(cfg121['out']) / 'results.json', 'mv121/results.json'),
    }
    for row in ROWS:
        stored_verdicts = _validated_row_verdicts(row, audited_results[row].get('verdicts'), 'stored results')
        if stored_verdicts != AUDITED_VERDICTS[row]:
            raise _refuse(f'the stored verdicts of {row} are not the audited verdicts this freeze names')

    replay_root = out / REPLAY_DIRNAME
    replays: dict[str, dict[str, Any]] = {row: {} for row in ROWS}
    for kind in REPLAY_KINDS:
        w115 = replay_root / 'mv115' / kind
        w121 = replay_root / 'mv121' / kind
        if kind == AUDITED_KIND:
            prepare_mv115_workdir(w115, cfg115, kind)
            prepare_mv121_workdir(w121, cfg121, kind)
        else:
            prepare_mv115_workdir(
                w115, cfg115, kind,
                new_logit=data[f'mv115__{kind}__grounded_logit'],
                factcg_latency=_factcg_latency_block(latency['rows'][ROW_MV115][kind]),
            )
            prepare_mv121_workdir(
                w121, cfg121, kind,
                new_features={k: data[f'mv121__{kind}__{k}'] for k in MV121_FACTCG_FEATURE_KEYS},
                factcg_latency=_factcg_latency_block(latency['rows'][ROW_MV121][kind]),
            )
        replays[ROW_MV115][kind] = replay_mv115(w115, cfg115, bootstrap_draws=bootstrap_draws)
        replays[ROW_MV121][kind] = replay_mv121(w121, cfg121, bootstrap_draws=bootstrap_draws)

    parity = {
        row: check_results_parity(
            json.loads(json.dumps(replays[row][AUDITED_KIND]['results'])), audited_results[row],
        )
        for row in ROWS
    }

    paired: dict[str, dict[str, Any]] = {row: {} for row in ROWS}
    for c_idx, (kind_a, kind_b) in enumerate(COMPARISONS):
        key = f'{kind_a}_minus_{kind_b}'
        paired[ROW_MV115][key] = paired_differences_mv115(
            replays[ROW_MV115][kind_a], replays[ROW_MV115][kind_b],
            draws=bootstrap_draws, seed_base=PAIRED_BOOT_SEED + 1000 * c_idx,
        )
        paired[ROW_MV121][key] = paired_differences_mv121(
            replays[ROW_MV121][kind_a], replays[ROW_MV121][kind_b],
            draws=bootstrap_draws, seed_base=PAIRED_BOOT_SEED + MV121_SEED_OFFSET + 1000 * c_idx,
        )

    reread = {
        call: {row: dict(replays[row][call]['results']['verdicts']) for row in ROWS}
        for call in TEMPLATE_CALLS
    }
    verdicts = evaluate_verdicts(control_scores, reread)

    results = {
        **base,
        'stopped_by_control': False,
        'score_lease_id': summary.get('lease_id'),
        'unit_checks': summary.get('unit_checks'),
        'prompt_length_report': length_report,
        'plain_pair_replay': summary.get('plain_pair_replay'),
        'parity_lock': parity,
        'replays': {
            row: {
                kind: {
                    'work_dir': f'{REPLAY_DIRNAME}/{"mv115" if row == ROW_MV115 else "mv121"}/{kind}',
                    'results_sha256': mtm._sha256_file(
                        replay_root / ('mv115' if row == ROW_MV115 else 'mv121') / kind / 'results.json',
                    ),
                    'verdicts': dict(replays[row][kind]['results']['verdicts']),
                    'headline': (
                        _headline_mv115(replays[row][kind]['results']) if row == ROW_MV115
                        else _headline_mv121(replays[row][kind]['results'])
                    ),
                }
                for kind in REPLAY_KINDS
            }
            for row in ROWS
        },
        'paired_differences': paired,
        'latency': latency,
        'verdicts': verdicts,
    }
    ood._atomic_json(out / 'results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=f'{ROW}: FactCG re-score of MV-115 and MV-121 in the published input format',
    )
    sub = parser.add_subparsers(dest='cmd', required=True)
    for name in ('freeze', 'verify-freeze', 'score', 'evaluate'):
        sp = sub.add_parser(name)
        sp.add_argument('--out', type=Path, default=OUT)
        sp.add_argument('--record', type=Path, default=RECORD)
        sp.add_argument('--no-record', action='store_true')
        if name == 'verify-freeze':
            sp.add_argument('--allow-step2-outputs', action='store_true')
        elif name == 'evaluate':
            sp.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)

    args = parser.parse_args(argv)
    rec = None if args.no_record else args.record
    if args.cmd == 'freeze':
        res = freeze(out=args.out, record_path=rec)
        print(json.dumps({'ok': True, 'row': ROW, 'step2_run': res['step2_run'], 'out': str(args.out)}))
    elif args.cmd == 'verify-freeze':
        res = verify_freeze(out=args.out, record_path=rec, allow_step2_outputs=args.allow_step2_outputs)
        print(json.dumps({
            'ok': res['ok'],
            'row': res['row'],
            'freeze_sha256': res['freeze_sha256'],
            'record_sha256': res['record_sha256'],
            'files': res['files'],
        }))
    elif args.cmd == 'score':
        res = score(out=args.out, record_path=rec)
        print(json.dumps({
            'ok': True,
            'row': ROW,
            'mv125_control_verdict': res['mv125_control_verdict'],
            'stopped_by_control': res['stopped_by_control'],
            'n_pairs': res.get('n_pairs'),
            'factcg_rescore_sha256': res.get('factcg_rescore_sha256'),
        }))
    elif args.cmd == 'evaluate':
        res = evaluate(out=args.out, record_path=rec, bootstrap_draws=args.bootstrap_draws)
        print(json.dumps({
            'ok': True,
            'row': ROW,
            'stopped_by_control': res['stopped_by_control'],
            'parity_lock': res.get('parity_lock'),
            'prompt_length_report': res.get('prompt_length_report'),
            'verdicts': {k: v for k, v in res['verdicts'].items() if k != 'row_axes_reread'},
        }))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
