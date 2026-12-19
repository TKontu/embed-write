"""MV-123 (D-119): the one-shot evaluation of MV-122's frozen serve bundle on the 29 locked ``test_half`` documents.

Step 1 (this freeze) runs nothing on ``test_half``. ``freeze`` and ``verify-freeze`` hash the pinned files as raw bytes
and parse none of them. Step 2 is the operator's alone: every other stage refuses unless the tracked file
``experiments/preregistration/d119_mv123_operator_authorization.json`` stands at ``HEAD``, names this freeze's hash and
names the decision in ``docs/decisions.md`` that carries the operator's words. No flag or variable opens the lock.

The evaluation is OOD-01's protocol with MV-122's bundle in the place of MV-84: its sentence planner, its D-112 v3
dual-reader labelling, agreement rule, completeness mask, relabel subset, statistics and verdict rules are called from
``experiments/d116_public_ood_eval.py``, not copied. What differs is the input adapter, listed in ``SPEC``.

Caller: its own command line, unwired in product code by design; MV-123 Step 2 is the only user::

    python -m experiments.d119_mv123_test_half_one_shot_eval COMMAND

with COMMAND one of ``freeze``, ``verify-freeze``, ``open``, ``predict``, ``label``, ``label-certainty``, ``evaluate``.

``open`` is the only stage that reads the corpus. It writes ``opened.json`` before its first read, and that marker makes
the shot spent. All later stages work from the files ``open`` stored under ``run/``.

Memory: the sections of 29 documents and at most 2,436 planned sentences are held; corpus files are streamed, one
document's text at a time; prediction takes one section at a time and labelling at most 10 sentences a request.
Everything is LLM-built and provisional: no expert or operator judgment, not a gate pass.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
import datetime
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

# The last three are imported inside functions of moves_zones; loading them here makes the pinned list complete.
from experiments import annotation_sample, moves_paragraphs, preregistration  # noqa: F401
from experiments import candidate_test as ct
from experiments import d112_confidence_triage_discovery as mv89
from experiments import d112_v3_runner as v3run
from experiments import d112_v3_scheme as v3
from experiments import d112_v4_hybrid_scheme as v4
from experiments import d116_public_ood_eval as ood
from experiments import d119_mv122_production_checkpoint as mv122
from experiments import move_tagger_multi as mtm
from experiments import move_tagger_serve as mts
from experiments import moves_reader_budget as budget
from experiments import moves_zones as mz
from experiments import open_labels as ol

ROW, GATE = 'MV-123', 'd119_mv123_test_half_one_shot_eval'
REPO = Path(__file__).resolve().parents[1]
OUTPUT = Path('/work/embed-write/output')
MOVES = OUTPUT / 'moves'
OUT = MOVES / 'mv123-r313'
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'
AUTHORIZATION = 'experiments/preregistration/d119_mv123_operator_authorization.json'
DECISIONS = 'docs/decisions.md'
CORPUS_RECORD = 'experiments/preregistration/moves_zones_2.json'

ROLE_CLASSES = ood.ROLE_CLASSES
PASSING_MARKS = ood.PASSING_MARKS
CERTAINTY = 'epistemic_certainty'
READERS = {'A': 'gemma-26b', 'B': 'qwen3.8-27b-hq'}
LABEL_STAGES = tuple((stage, reader) for reader in READERS for stage in ('label', 'relabel', 'certainty'))
MAX_PASSES = 2  # one full pass and one retry of chunks without a full answer, as OOD-01 ran them; a pass in which the
# gateway failed does not count, so an outage costs no pass

STRETCH_SEED, RELABEL_SEED, BOOTSTRAP_SEED, BOOTSTRAP_DRAWS = 123000, 123050, 123100, 2000
EXPECTED_TEST_DOCS, MIN_AGREED_ROLES = 29, 1000
# OOD-01's 45,000 bytes described its own public pool. Private v3 prompts reached 50,571 bytes (10,953 tokens, MV-67);
# 90,000 bytes are about 20,000 tokens, which with a reply of 4,096 fits the smaller reader's 32,768.
MAX_ROLE_PROMPT_BYTES = 90_000
ROLE_ERROR_BAR, MARK_ERROR_BAR = 0.30, 0.10
POPULATIONS = ('primary', 'all_planned', 'primary_without_mv33_documents', 'all_planned_without_mv33_documents')

UPSTREAM = {
    'mv122_bundle': ('bundle_manifest.json', 'calibration.json', 'config.json', 'model.safetensors',
                     'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json'),
    'mv122': ('results.json', 'checkpoint/train_summary.json', 'inputs/table.jsonl'),
    'mv84': ('sections_compat.jsonl', 'table_compat.jsonl'),
    'mv40': ('freeze.json',), 'mv42': ('freeze.json',), 'mv33': ('freeze.json',),
    'corpus': ('epistemic-corpus-v3/frame.jsonl', 'moves/paragraphs-r313-v2/membership.jsonl'),
    'tracked': (CORPUS_RECORD,),
}
EXPECTED_SHA256 = {
    'mv122_bundle': {
        'bundle_manifest.json': 'd9ea2b21b7c9f8baddb74f6fe9187b196536f29405bb7fbb6b62b7afc2a56dc8',
        'calibration.json': 'b78976d6084585558837301b5eddb620ad590ee756802cba53a5bb190eb5f164',
        'config.json': '55dca68059e98f0debf8eb63ab355c451c65b1f5d90fdca4754113fdaadd2cca',
        'model.safetensors': '7f9705491e03e2b442f0ae899c4fda7906b2a601aee5218ada525c3feb1a7a03',
        'special_tokens_map.json': 'ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049',
        'tokenizer.json': '9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1',
        'tokenizer_config.json': '3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2',
    },
    'mv122': {
        'results.json': '6071118ee28747724ffd9f1bfa1b636158086fd353589f4fb6d435942c4462c1',
        'checkpoint/train_summary.json': 'c81ffcfe641ec3cd7cd02e79133db90f098877cebe7f614dc02b7f026c441c73',
        'inputs/table.jsonl': '56935b75a645570ce91076eab217b0ed2800d95a59f1d57d10d230008d7667bb',
    },
    'mv84': {n: mv122.EXPECTED_SHA256['mv84'][n] for n in ('sections_compat.jsonl', 'table_compat.jsonl')},
    'mv40': dict(mv122.EXPECTED_SHA256['mv40']),
    'mv42': {'freeze.json': '2648cf1ca7919e86d5b9011dbf86cfff70d62f6b75c227604262a59ed580dc92'},
    'mv33': {'freeze.json': mv122.MV33_FREEZE_SHA256},
    'corpus': {  # the digests of the tracked record moves_zones_2
        'epistemic-corpus-v3/frame.jsonl': 'cf6037973a91f4adf1f5ab1fbc6da49c93dc721cd9971fa1d5c9a60a84c9a9ab',
        'moves/paragraphs-r313-v2/membership.jsonl':
            'defcdbd94530f4bf121ae66277e4d2784cab92701143e16f51260c9de13b4b01',
    },
    'tracked': {CORPUS_RECORD: 'dd7d5c1abbe716a2e8b579cff1b65e40718beed798b7c1dc974e7d11da239767'},
}
BUNDLE_SHA256 = '7a13a7f93dd7f521a163e0b1df681467817397575d4bb382607f842e3a81c93f'

# Every repository module the run loads, in either interpreter (a test compares this list with a fresh process).
CODE_FILES = (
    'analysis/__init__.py',
    'analysis/signal_gates.py',
    'analysis/signals.py',
    'experiments/__init__.py',
    'experiments/annotate.py',
    'experiments/annotation_sample.py',
    'experiments/candidate_test.py',
    'experiments/card_rule.py',
    'experiments/closed_labelling.py',
    'experiments/corpus.py',
    'experiments/d112_confidence_triage_discovery.py',
    'experiments/d112_mark_threshold_calibration.py',
    'experiments/d112_pooled_3x_rehearsal.py',
    'experiments/d112_pooled_scaling_rehearsal.py',
    'experiments/d112_v2_balanced_loss_rehearsal.py',
    'experiments/d112_v2_multihead_rehearsal.py',
    'experiments/d112_v3_multihead_rehearsal.py',
    'experiments/d112_v3_runner.py',
    'experiments/d112_v3_scheme.py',
    'experiments/d112_v4_hybrid_scheme.py',
    'experiments/d114_atomic_scheme.py',
    'experiments/d116_public_ood_eval.py',
    'experiments/d119_mv122_production_checkpoint.py',
    'experiments/d119_mv123_test_half_one_shot_eval.py',
    'experiments/epistemic_anchor.py',
    'experiments/epistemic_corpus.py',
    'experiments/epistemic_critic.py',
    'experiments/epistemic_directions.py',
    'experiments/epistemic_frame.py',
    'experiments/epistemic_markers.py',
    'experiments/epistemic_probe_vs_direction.py',
    'experiments/epistemic_stats.py',
    'experiments/epistemic_support.py',
    'experiments/epistemic_units.py',
    'experiments/membership.py',
    'experiments/move_categories.py',
    'experiments/move_discovery.py',
    'experiments/move_line.py',
    'experiments/move_order.py',
    'experiments/move_paragraphs.py',
    'experiments/move_reports.py',
    'experiments/move_segments.py',
    'experiments/move_tagger_multi.py',
    'experiments/move_tagger_serve.py',
    'experiments/move_windows.py',
    'experiments/moves_inventory.py',
    'experiments/moves_paragraphs.py',
    'experiments/moves_reader_budget.py',
    'experiments/moves_reader_local.py',
    'experiments/moves_targets.py',
    'experiments/moves_zones.py',
    'experiments/open_codebook.py',
    'experiments/open_labels.py',
    'experiments/placement_recovery.py',
    'experiments/prelabel.py',
    'experiments/preregistration.py',
    'experiments/splits.py',
    'experiments/trial_provider.py',
    'experiments/zone_probe.py',
    'experiments/zone_reader_local.py',
    'experiments/zone_sequences.py',
    'service/__init__.py',
    'service/annotation_store.py',
    'service/candidates.py',
    'service/embedder.py',
    'service/genre.py',
    'service/genre_scaffold.py',
    'service/network_guard.py',
    'service/normalize.py',
    'service/review_calibration.py',
    'service/review_import.py',
    'service/review_moves.py',
    'service/review_moves_gold.py',
    'service/review_pages.py',
    'service/review_placement.py',
    'service/segment.py',
    'service/sentence_keys.py',
    'service/vectors.py',
)

DISCLAIMER = (
    'Strictly LLM-built and provisional (D-110, D-112, D-119): the reference is the agreement of two local language '
    'models, no expert or operator judged a label, and nothing here is a gate pass or decides anything for MV-33, '
    'MV-43, MV-44 or MV-46. test_half was never used to train or calibrate MV-122, but it is not an unread half: '
    'MV-42 had two cloud models read 2,502 of its sentences, and MV-63 diagnosed those readings when the D-112 schemes '
    'were written. Step 2 needs the operator (D-119, D-121 item 2).'
)
POPULATIONS_DIFFER = (
    "The three populations differ: MV-84's figures are cross-validated on 24 private discovery documents, as means of "
    "three seeds; OOD-01's are from 40 public documents and a 15-model mean; these are from one checkpoint on the "
    'private test_half. A difference between them is not a measured gain or loss.')
REFERENCE_FIGURES = {
    'role': {'mv84_kappa': 0.7257, 'mv84_error': 0.2145, 'ood01_kappa': 0.7337, 'ood01_error': 0.2262},
    'hedged': {'mv84_kappa': 0.8725, 'mv84_error': 0.0170, 'ood01_kappa': 0.8699},
    'cites_source': {'mv84_kappa': 0.7647, 'mv84_error': 0.0340, 'ood01_kappa': 0.8951},
    'quantified': {'mv84_kappa': 0.9328, 'mv84_error': 0.0183, 'ood01_kappa': 0.8629},
    'evaluative': {'mv84_kappa': 0.7984, 'mv84_error': 0.0600, 'ood01_kappa': 0.7838},
    'comparative_or_contrastive': {'mv84_kappa': 0.7891, 'mv84_error': 0.0163, 'ood01_kappa': 0.8078},
    'causal_or_explanatory': {'mv84_kappa': 0.8344, 'mv84_error': 0.0502, 'ood01_kappa': 0.7756},
    'signposting_or_metadiscourse': {'mv84_kappa': 0.7788, 'mv84_error': 0.0200, 'ood01_kappa': 0.8461},
    CERTAINTY: {'mv84_kappa': 0.4589, 'mv84_error': 0.0086, 'ood01_kappa': 0.2181,
                'definition': 'D-112 v3 boosted in both'},
    'readers': {'ood01_role_kappa': 0.5991, 'ood01_role_kappa_ci_lo': 0.5626, 'ood01_outside_rate': 0.0266},
    'sources': ['docs/discovery/d112-pooled-5x-large-rehearsal-results-r313.md',
                'docs/discovery/d112-5x-g04-operational-discovery-results-r313.md',
                'docs/discovery/d116-public-ood-eval-results-r313.md'],
    'caution': POPULATIONS_DIFFER,
}
KEPT_RULES = ('ood_teacher_agreement_verdict', 'ood_role_generalization_verdict', 'ood_marks_generalization_verdict')
SPEC = {
    'protocol': "OOD-01's (experiments/d116_public_ood_eval.py), on test_half, with MV-122's bundle in MV-84's place",
    'differs_from_ood01': {
        'label': "called unchanged in a private instance of the module; only its check of OOD-01's own freeze is "
                 'replaced, by this freeze, lock and marker. Prompts, parser, retries and agreement rule are the same',
        'input': 'sections come from the private corpus store; domain is the subject area, super_domain is constant',
        'reader_card': 'a reader may run on either card; alias and served file are stored with the labels',
        'prompt_budget': f'a section whose longest role prompt could pass {MAX_ROLE_PROMPT_BYTES} bytes is left out '
                         "before the plan is drawn and counted; OOD-01's 45,000 bytes fitted its own public pool",
        'encoder_limit': "a section the bundle cannot tokenize (a paragraph over the encoder's token limit) is also "
                         'left out before the plan and counted, since predict would otherwise stop after the opening',
        'verdicts': 'the STEM against prose verdict has no counterpart here and is left out',
        'scoring': 'one checkpoint instead of the mean of 15; marks beside 0.50 at the thresholds of the bundle',
        'coverage': 'under 0.95 OOD-01 stops; here the figures are still written and each verdict reads '
                    'reference_incomplete',
    },
    'reference': {
        'readers': READERS, 'scheme': 'D-112 v3, experiments/d112_v3_scheme.py',
        'agreement': 'both readers give the same role, or the same yes or no; anything else is no reference label',
        'asked_not_read': 'scope_or_limitation is asked, because the label path is unchanged, and read by nothing',
        'not_the_training_prompts': "MV-122's training table pools labels read under D-112 v2 (1,220 of 6,037 "
                                    'sentences, 20.2 %), v3 (3,616, 59.9 %) and v4 rolled up to v3 (1,201, 19.9 %); '
                                    'source: docs/discovery/d112-pooled-5x-large-rehearsal-r313.md',
        'reader_identity': 'by alias and by what the gateway reports at run time; no earlier row recorded a weight '
                           'hash of the readers, so it cannot be shown that the served files are the same',
        'passes': f'{MAX_PASSES} a stage, or one if every chunk was answered: the second asks only chunks without a '
                  'full answer; a pass with a failed connection does not count; evaluate waits for both',
    },
    'text_source': {
        'documents': "MV-40's frozen test order (mv40-r313/freeze.json, test.order) names the documents and sections",
        'text': f'the store of the tracked record {CORPUS_RECORD}: frame.jsonl, membership.jsonl and the converted '
                'sources, read by moves_zones and open_labels as MV-40 and MV-42 read them',
        'converted_sources': 'a folder; its manifest digest stands in the tracked record and is checked in Step 2 '
                             'before the marker. Step 1 did not walk it, since its file names are document names',
    },
    'plan': {
        'planner': 'd116_public_ood_eval.select_eval_stretches and select_relabel_chunks',
        'sentences_per_document': ood.TARGET_SENTS_PER_DOC, 'stretch_seed': STRETCH_SEED,
        'relabel_seed': RELABEL_SEED, 'relabel_sentences': ood.RELABEL_TARGET_SENTS,
        'short_documents': "the planner's own rule: it takes all it can and goes on. OOD-01 admitted only documents of "
                           '100 sentences or more; here a short document stays in with what it has and is counted',
    },
    'populations': {
        'primary': 'planned sentences that MV-42 did not label',
        'all_planned': 'sensitivity reading: every planned sentence',
        'primary_without_mv33_documents': "sensitivity reading: primary without the documents that are also MV-33's",
        'all_planned_without_mv33_documents': "sensitivity reading: all planned without MV-33's documents",
        'mv42_sentences': "candidate_test.sets_of over MV-40's pinned order, the function that drew MV-42's sets "
                          '(1,501 and 1,001 sentences, 2,502 together). MV-42 itself stored counts and job numbers, '
                          'no sentence ids',
        'limit': "MV-42's readers were shown whole sections, so a primary sentence may have stood before them as "
                 'context; the share in such sections is counted',
        'verdicts_from': 'primary only',
    },
    'metrics': {
        'bootstrap': {'unit': 'document', 'draws': BOOTSTRAP_DRAWS, 'seed': BOOTSTRAP_SEED},
        'mark_verdict_at': "0.50, as OOD-01's rule says; the figures at the bundle's thresholds stand beside it",
        'mv90_error_bars': {'role': ROLE_ERROR_BAR, 'marks': MARK_ERROR_BAR, 'read_by_a_verdict': False},
        'role_cutoff': "coverage and accepted error at the bundle's role_accept_tau (published as 0.7166), with "
                       'document intervals; expected is the nested 10.14 % (7.6 to 14.1 % by fold), not 10 %',
        'calibration': "NLL and ECE with and without the bundle's temperatures, which were fitted on other models",
        CERTAINTY: 'apart, in no verdict, against two references: D-112 v3 boosted and D-112 v4 epistemic_certainty; '
                   'only 5 of its 53 agreed training positives were read under the newer definition',
    },
    'verdict_rules': {
        **{k: ood.VERDICT_RULES[k] for k in KEPT_RULES},
        'before_them': [
            'isolation_violated: unless 29 documents and 0 overlap in documents, sections and units, 0 I9 violations',
            'reference_incomplete: unless both readers answered at least 0.95 of the planned sentences',
            f'underpowered: unless the primary population has at least {MIN_AGREED_ROLES} sentences with an agreed '
            'role'],
        'fail_closed': 'None, NaN, infinity, a boolean or text in place of a number gives the lowest branch',
        'names': "the values are OOD-01's own words; test_half is the same private corpus, not another domain",
    },
    'one_shot': {
        'marker': 'opened.json is written before the first read; a crash after it is a spent shot',
        'after_a_crash_in_open': 'nothing can be finished: run/open.json is missing and the corpus is not read again',
        'after_a_crash_later': 'predict, label, label-certainty and evaluate can be finished from run/sections.jsonl, '
                               'run/eval_plan.json and run/population.json without the corpus',
    },
    'reference_figures': REFERENCE_FIGURES,
}
STEP1_COUNTERS = {
    'step2_run': False, 'test_half_read': False, 'upstream_json_parsed': False, 'np_load_called': False,
    'model_weights_loaded': False, 'gpu_runs': 0, 'requests_sent': 0, 'cloud_spend_usd': 0.0,
}


@dataclass(frozen=True)
class Inputs:
    dirs: dict = field(default_factory=lambda: {
        'mv122_bundle': MOVES / 'mv122-r313/bundle', 'mv122': MOVES / 'mv122-r313', 'mv84': MOVES / 'mv84-r313',
        'mv40': MOVES / 'mv40-r313', 'mv42': MOVES / 'mv42-r313', 'mv33': MOVES / 'mv33-r313', 'corpus': OUTPUT,
        'tracked': REPO})
    repo: Path = REPO  # where the authorization is looked up
    expected_sha256: dict | None = None
    bundle_sha256: str = BUNDLE_SHA256
    expected_training_docs: int = mv122.EXPECTED_DISCOVERY_DOCS


PRODUCTION = Inputs(expected_sha256=EXPECTED_SHA256)


# --- Step 1: raw-byte freeze --------------------------------------------------------------------------------------

def loaded_modules() -> set:
    """Repository files of every module loaded in this process."""
    files = (getattr(m, '__file__', None) for m in list(sys.modules.values()))
    paths = {Path(f).resolve() for f in files if f}
    return {p.relative_to(REPO).as_posix() for p in paths
            if p.is_relative_to(REPO) and p.relative_to(REPO).parts[0] in ('analysis', 'experiments', 'service')}


def _code_hashes() -> dict:
    return {name: mtm._sha256_file(REPO / name) for name in CODE_FILES}


def verify_inputs(inputs: Inputs) -> dict:
    """SHA-256 of every upstream file, as raw bytes through its real path."""
    out = {}
    for group, names in UPSTREAM.items():
        out[group] = {}
        for name in names:
            path = Path(os.path.realpath(Path(inputs.dirs[group]) / name))
            if not path.is_file():
                raise SystemExit(f'refused: {group}/{name} is missing')
            digest = mtm._sha256_file(path)
            if inputs.expected_sha256 is not None and inputs.expected_sha256[group][name] != digest:
                raise SystemExit(f'refused: {group}/{name} sha256 differs from its pin')
            out[group][name] = digest
    return out


def step2_commands() -> dict:
    """The Step 2 commands, to be run from the root of a checkout whose HEAD holds the authorization."""
    def head(claims, estimate, name):
        return (f'/work/gpuqueue/bin/gq run {" ".join(f"-c {c}" for c in claims)} -e {estimate} '
                f'-n "embed-write MV-123 Step 2 {name}" -- ')

    def env(threads, python, extra=''):
        return (f'env PYTHONPATH=. OPENBLAS_NUM_THREADS={threads} OMP_NUM_THREADS={threads} '
                f'MKL_NUM_THREADS={threads} PYTHONDONTWRITEBYTECODE=1 {extra}{python} -m experiments.{GATE}')
    gate = env(2, mv122.GATE_PYTHON)
    offline = 'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO '

    def labelling(reader, estimate):
        model = READERS[reader]
        ask = f'--reader {reader} --model "$GQ_MODEL"'
        pattern = f'llm=(c[02][.])?{model.replace(".", "[.]")}( |$)'
        return head([f'llm={model}', 'cpu:2'], estimate, f'label {reader}') + (
            f"bash -c 'rc=0; {gate} label {ask} || rc=1; {gate} label --relabel {ask} || rc=1; "
            f"{gate} label-certainty {ask} || rc=1; "
            f'n=$(/work/gpuqueue/bin/gq status | grep -cE "{pattern}"); '
            'if [ "$n" = 1 ]; then . /work/gpuqueue/.env; '
            'printf "header = \\"Authorization: Bearer %s\\"\\n" "$LLAMASWAP_API_KEY" | '
            'curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$GQ_MODEL" || echo "unload failed"; '
            'else echo "left loaded: $n leases name the model"; fi; exit $rc\'')
    return {
        'verify_freeze': head(['cpu:2'], '3m', 'verify-freeze') + f'{gate} verify-freeze',
        'open': head(['cpu:2'], '10m', 'open') + f'{gate} open',
        'predict': head(['gpu.3090:1', 'cpu:4'], '10m', 'predict')
        + f'{env(4, mv122.TRAIN_PYTHON, offline)} predict',
        'label_A': labelling('A', '50m'),
        'label_B': labelling('B', '2h'),
        'evaluate': head(['cpu:2'], '10m', 'evaluate') + f'{gate} evaluate',
    }


def _freeze_body(inputs: Inputs) -> dict:
    return {
        'gate': GATE, 'row': ROW, 'decision': 'D-119', 'provisional': True, 'not_a_gate_pass': True,
        'disclaimer': DISCLAIMER, **STEP1_COUNTERS, 'spec': SPEC, 'bundle_sha256': inputs.bundle_sha256,
        'step2_precondition': f'the operator authorizes it: {AUTHORIZATION} at HEAD, with this freeze hash and the '
                              'decision that carries the operator\'s words',
        'step2_commands': step2_commands(), 'code_sha256': _code_hashes(), 'upstream_sha256': verify_inputs(inputs),
    }


def freeze(inputs: Inputs = PRODUCTION, *, out: Path = OUT, record_path: Path = RECORD) -> dict:
    out = mts._check_private_out(out)
    if out.exists() and {p.name for p in out.iterdir()} - {'freeze.json'}:
        raise SystemExit('refused: the output folder already holds files other than freeze.json')
    body = _freeze_body(inputs)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    mtm._atomic_json(out / 'freeze.json', body)
    digest = mtm._sha256_file(out / 'freeze.json')
    mtm._atomic_json(Path(record_path), {'status': 'frozen', 'freeze_sha256': digest, **body})
    return {'ok': True, 'freeze_sha256': digest, 'files': sorted(p.name for p in out.iterdir())}


def verify_freeze(inputs: Inputs = PRODUCTION, *, out: Path = OUT, record_path: Path = RECORD,
                  allow_step2: bool = False) -> dict:
    out = Path(out)
    held = mtm._load_json(out / 'freeze.json', 'freeze.json')
    present = sorted(p.name for p in out.iterdir())
    if not allow_step2 and present != ['freeze.json']:
        raise SystemExit(f'refused: the Step 1 folder must hold strictly freeze.json, found {present}')
    now = json.loads(json.dumps(_freeze_body(inputs), allow_nan=False))
    for group, names in now['upstream_sha256'].items():
        for name, digest in names.items():
            if held.get('upstream_sha256', {}).get(group, {}).get(name) != digest:
                raise SystemExit(f'refused: {group}/{name} has changed since freeze.json')
    changed = sorted(k for k in {*held, *now} if k not in held or k not in now
                     or mv122._canonical(held[k]) != mv122._canonical(now[k]))
    if changed:
        raise SystemExit(f'refused: {changed} differ from freeze.json')
    digest = mtm._sha256_file(out / 'freeze.json')
    record = mtm._load_json(Path(record_path), 'preregistration record')
    if mv122._canonical(record) != mv122._canonical({'status': 'frozen', 'freeze_sha256': digest, **held}):
        raise SystemExit('refused: the preregistration record does not match freeze.json')
    return {'ok': True, **STEP1_COUNTERS, 'files': present, 'freeze_sha256': digest,
            'record_sha256': mtm._sha256_file(record_path)}


# --- the lock, the marker and the bundle ---------------------------------------------------------------------------

def _git(repo: Path, *args) -> str | None:
    got = subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, check=False)
    return got.stdout if got.returncode == 0 else None


def authorization(repo: Path, freeze_sha256: str) -> dict:
    """The operator's authorization as it stands at HEAD, or a refusal. The working copy does not count."""
    raw = _git(repo, 'show', f'HEAD:{AUTHORIZATION}')
    if raw is None:
        raise SystemExit(f'refused: Step 2 is the operator\'s alone and {AUTHORIZATION} is not at HEAD')
    try:
        held = json.loads(raw)
    except ValueError:
        held = None
    if not isinstance(held, dict) or held.get('row') != ROW or held.get('authorizes') != 'step2':
        raise SystemExit('refused: the authorization does not say that it authorizes step2 of MV-123')
    if held.get('freeze_sha256') != freeze_sha256:
        raise SystemExit('refused: the authorization names another freeze')
    decision = held.get('decision')
    text = _git(repo, 'show', f'HEAD:{DECISIONS}') or ''
    section = re.search(rf'^## {decision} .*?(?=^## |\Z)', text, re.M | re.S) \
        if isinstance(decision, str) and re.fullmatch(r'D-\d+', decision) else None
    if section is None or ROW not in section[0]:
        raise SystemExit(f'refused: the decision it names does not stand in {DECISIONS} at HEAD with {ROW} in it')
    return {'decision': decision, 'authorization_sha256': ood._sha256_bytes(raw.encode('utf-8'))}


def _bundle(inputs: Inputs) -> tuple:
    folder = Path(inputs.dirs['mv122_bundle'])
    manifest, calibration = mv122.load_bundle(folder)
    if manifest['bundle_sha256'] != inputs.bundle_sha256:
        raise SystemExit('refused: this is not the bundle that the freeze names')
    if calibration['role_accept_tau'] is None:
        raise SystemExit("refused: the bundle's role cutoff is null")
    return folder, manifest, calibration


def _start(inputs: Inputs, out: Path, record_path: Path, *, first: bool = False) -> SimpleNamespace:
    """Every Step 2 stage begins here: the lock, the marker, the freeze and the bundle, in this order."""
    out = Path(out)
    if not (out / 'freeze.json').is_file():
        raise SystemExit('refused: freeze.json is missing')
    digest = mtm._sha256_file(out / 'freeze.json')
    allowed = authorization(inputs.repo, digest)
    marker, run = out / 'opened.json', out / 'run'
    if _git(inputs.repo, 'status', '--porcelain', '--untracked-files=no') != '':
        raise SystemExit('refused: tracked files differ from HEAD')
    tree = (_git(inputs.repo, 'rev-parse', 'HEAD^{tree}') or '').strip()
    if first:
        if marker.exists() or run.exists():
            raise SystemExit('refused: the one shot is spent, test_half was opened before')
    else:
        if not marker.is_file():
            raise SystemExit('refused: test_half has not been opened')
        held = mtm._load_json(marker, 'opened.json')
        if held.get('freeze_sha256') != digest or held.get('tree') != tree:
            raise SystemExit('refused: the marker belongs to another attempt (freeze or tree differs)')
        if not (run / 'open.json').is_file():
            raise SystemExit('refused: the shot is spent and `open` stored nothing to go on from')
    verify_freeze(inputs, out=out, record_path=record_path, allow_step2=True)
    folder, manifest, calibration = _bundle(inputs)
    return SimpleNamespace(out=out, run=run, marker=marker, digest=digest, tree=tree, allowed=allowed, bundle=folder,
                           manifest=manifest, calibration=calibration)


def _write_marker(at: SimpleNamespace) -> None:
    text = json.dumps({'row': ROW, 'opened_at': _now(), 'freeze_sha256': at.digest, 'tree': at.tree, **at.allowed,
                       'lease': mts._gq_lease()}, indent=2) + '\n'
    with at.marker.open('x', encoding='utf-8') as fh:  # fails if another process was first
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def _log(run: Path, **entry) -> None:
    entry = {**entry, 'at': _now(), 'lease': mts._gq_lease(), 'unpinned_modules': sorted(loaded_modules()
                                                                                        - set(CODE_FILES))}
    with (run / 'stages.jsonl').open('a', encoding='utf-8') as fh:
        fh.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + '\n')


def _logged(run: Path) -> list:
    path = run / 'stages.jsonl'
    return ood._read_jsonl(path, 'stages.jsonl') if path.is_file() else []


# --- open: the only stage that reads the corpus ----------------------------------------------------------------------

class CorpusText:
    """The private text as MV-40 and MV-42 read it, through the tracked record ``moves_zones_2``."""
    NAMES = ('frame.jsonl', 'membership', 'converted_sources')

    def __init__(self, root: Path = OUTPUT):
        self.root = Path(root)

    def check(self) -> None:
        """Raw bytes only, so that a changed store is found before the marker is written."""
        self.record = mz.load_record(None, mz.GATE_2)
        self.paths = mz.check_inputs(self.record, self.root, self.NAMES)

    def sections(self, keys: list) -> list:
        table = mz.sections_of(mz.read_membership(self.paths['membership']))
        area_of = mz.areas_of(self.paths['frame.jsonl'])
        missing = [k for k in keys if k not in table]
        if missing:
            raise SystemExit(f'refused: {len(missing)} section(s) of the test order are not in the store')
        views = ol._checked_views(self.root, self.record, table, keys)
        return [{'doc': k[0], 'section': k[1], 'area': area_of[k[0]], 'use': 'main', 'heading': views[k]['heading'],
                 'domain': area_of[k[0]], 'super_domain': 'private_test_half', 'source': 'private',
                 'n_sentences': len(table[k]['sentences']),
                 'paragraphs': [{'paragraph': i, **p} for i, p in enumerate(views[k]['paragraphs'])]} for k in keys]


def _training_keys(inputs: Inputs) -> set:
    with (Path(inputs.dirs['mv122']) / 'inputs/table.jsonl').open(encoding='utf-8') as fh:
        keys = {(row['doc'], row['section']) for row in (json.loads(raw) for raw in fh if raw.strip())}
    if len({doc for doc, _ in keys}) != inputs.expected_training_docs:
        raise SystemExit("refused: MV-122's training table holds another number of documents than expected")
    return keys


def _tokenizer(at: SimpleNamespace):
    if at.manifest['encoder']['kind'] != 'hf':
        return None
    import tokenizers
    return tokenizers.Tokenizer.from_file(str(at.bundle / 'tokenizer.json'))


def _fits_encoder(section: dict, at: SimpleNamespace, tokenizer) -> bool:
    try:
        mts._tokenize_checked(section, at.manifest['encoder'], at.manifest['input'], tokenizer)
    except SystemExit:  # how move_tagger_multi refuses a paragraph over max_tokens
        return False
    return True


def _longest_role_prompt(section: dict, scheme: dict) -> int:
    """An upper bound in bytes for any role request of at most 10 sentences of this section."""
    lengths = sorted((len(s.encode('utf-8')) for p in section['paragraphs'] for s in p['frame']), reverse=True)
    return len(v3.build_role_prompt(section, (0, 1), scheme).encode('utf-8')) \
        + sum(lengths[:ood.LABEL_CHUNK_SIZE]) + 20 * ood.LABEL_CHUNK_SIZE


def open_test_half(inputs: Inputs = PRODUCTION, *, out: Path = OUT, record_path: Path = RECORD,
                   text_source=None) -> dict:
    """Read the 29 documents once, draw the plan with OOD-01's planner and store what the later stages need."""
    at = _start(inputs, out, record_path, first=True)
    text = CorpusText() if text_source is None else text_source
    text.check()
    training = _training_keys(inputs)
    scheme, tokenizer = v3.build_v3_scheme(), _tokenizer(at)
    _write_marker(at)

    order_path = Path(inputs.dirs['mv40']) / 'freeze.json'
    order = mtm._load_json(order_path, 'mv40/freeze.json')
    keys = sorted({tuple(s['section']) for s in order['test']['order']})
    docs = {doc for doc, _ in keys}
    if docs & {doc for doc, _ in training}:
        raise SystemExit("refused: test_half documents overlap MV-122's training documents")
    if len(docs) != EXPECTED_TEST_DOCS:
        raise SystemExit(f'refused: the test order names {len(docs)} documents, not {EXPECTED_TEST_DOCS}')
    mv42 = mtm._load_json(Path(inputs.dirs['mv42']) / 'freeze.json', 'mv42/freeze.json')
    if mv42['inputs_sha256']['mv40_freeze'] != mtm._sha256_file(order_path):
        raise SystemExit("refused: MV-42 drew its sets from another MV-40 freeze")
    read = [stretch for its in ct.sets_of(order).values() for stretch in its]
    read_sentences = {(tuple(key), i) for key, start, end in read for i in range(start, end)}
    shown_sections = {tuple(key) for key, _, _ in read}
    mv33 = mtm._load_json(Path(inputs.dirs['mv33']) / 'freeze.json', 'mv33/freeze.json')
    mv33_docs = {s['key'][0] for s in mv33['sections']} & docs

    every = text.sections(keys)
    short = [s for s in every if _longest_role_prompt(s, scheme) <= MAX_ROLE_PROMPT_BYTES]
    sections = [s for s in short if _fits_encoder(s, at, tokenizer)]
    stretches = ood.select_eval_stretches(sections, seed=STRETCH_SEED)
    chunks, _ = ood.select_relabel_chunks(stretches, seed=RELABEL_SEED)
    population = [{'doc': st['doc'], 'section': st['section'], 'index': i,
                   'read_by_mv42': ((st['doc'], st['section']), i) in read_sentences,
                   'section_shown_to_mv42': (st['doc'], st['section']) in shown_sections,
                   'mv33_document': st['doc'] in mv33_docs}
                  for st in stretches for i in range(st['start'], st['end'])]
    per_doc = {doc: 0 for doc in docs}
    for row in population:
        per_doc[row['doc']] += 1
    used = {(st['doc'], st['section']) for st in stretches}
    at.run.mkdir(mode=0o700)
    mv122._write_jsonl(at.run / 'sections.jsonl', [s for s in sections if (s['doc'], s['section']) in used])
    mtm._atomic_json(at.run / 'eval_plan.json', {'stretches': stretches, 'relabel_chunks': chunks})
    mtm._atomic_json(at.run / 'population.json', population)
    primary = [r for r in population if not r['read_by_mv42']]
    summary = {
        'row': ROW, 'freeze_sha256': at.digest, 'lease': mts._gq_lease(),
        'files': {n: mtm._sha256_file(at.run / n) for n in ('sections.jsonl', 'eval_plan.json', 'population.json')},
        'counts': {
            'documents': len(docs), 'sections': len(every), 'sections_left_out_for_length': len(every) - len(short),
            'sections_left_out_for_encoder': len(short) - len(sections),
            'stretches': len(stretches), 'planned_sentences': len(population),
            'relabel_sentences': sum(c['n_sentences'] for c in chunks),
            'planned_read_by_mv42': len(population) - len(primary), 'primary_sentences': len(primary),
            'primary_in_sections_shown_to_mv42': sum(r['section_shown_to_mv42'] for r in primary),
            'documents_short_of_84': sum(n < ood.TARGET_SENTS_PER_DOC for n in per_doc.values()),
            'documents_without_a_sentence': sum(n == 0 for n in per_doc.values()),
            'mv33_documents': len(mv33_docs)},
        'isolation': {'document_overlap': 0, 'section_overlap': len(set(keys) & training)},
    }
    mtm._atomic_json(at.run / 'open.json', summary)  # last: without it nothing can go on
    return summary


def _stored(run: Path) -> tuple:
    """(sections, plan, population) as ``open`` stored them."""
    held = mtm._load_json(run / 'open.json', 'open.json')
    for name, digest in held['files'].items():
        if not (run / name).is_file() or mtm._sha256_file(run / name) != digest:
            raise SystemExit(f'refused: run/{name} is missing or differs from what `open` stored')
    return (ood._read_jsonl(run / 'sections.jsonl', 'sections.jsonl'),
            json.loads((run / 'eval_plan.json').read_bytes()), json.loads((run / 'population.json').read_bytes()))


# --- predict ------------------------------------------------------------------------------------------------------

def _label_files(run: Path) -> list:
    return sorted(p.name for p in run.iterdir() if p.name.startswith(('labels_', 'relabel_', 'certainty_', 'table_')))


def predict(inputs: Inputs = PRODUCTION, *, out: Path = OUT, record_path: Path = RECORD,
            engine_factory=mv122.BundleEngine, device=None) -> dict:
    """Score the planned sentences with the bundle, each in its whole section, before any reference label exists."""
    at = _start(inputs, out, record_path)
    folder = at.run / 'predictions'
    if folder.exists():
        raise SystemExit('refused: predictions exist, and no stage will overwrite its output')
    if _label_files(at.run):
        raise SystemExit('refused: a reference label of test_half exists, so predictions can no longer come first')
    sections, plan, _ = _stored(at.run)
    by_key = {(s['doc'], s['section']): s for s in sections}
    tokenizer = _tokenizer(at)
    training = [u for its in mv122._discovery_units(mv122.Inputs(mv84_dir=Path(inputs.dirs['mv84'])), at.manifest,
                                                    at.bundle) for u in its]
    summary = mtm._load_json(Path(inputs.dirs['mv122']) / 'checkpoint/train_summary.json', 'train_summary.json')
    if mv122._units_digest(training) != summary['reference_units_sha256']:
        raise SystemExit("refused: the rebuilt training units differ from MV-122's stored digest")
    seen = {mtm._sha256_obj(u['ids']) for u in training}
    units = [mts._tokenize_checked(by_key[(st['doc'], st['section'])], at.manifest['encoder'], at.manifest['input'],
                                   tokenizer) for st in plan['stretches']]
    shared = sum(mtm._sha256_obj(u['ids']) in seen for its in units for u in its)
    if shared:
        raise SystemExit(f'refused: {shared} unit(s) of test_half equal a training unit of MV-122')

    shim = SimpleNamespace(
        config={'encoder': at.manifest['encoder'], 'input': at.manifest['input'],
                'training': {'dropout': at.manifest['dropout']}},
        active_heads=list(mv122.HEADS),
        head_classes={h: list(ROLE_CLASSES) if h == 'role' else list(mtm.MARK_CLASSES) for h in mv122.HEADS})
    engine = engine_factory(shim, at.bundle, device=device)
    net = engine.load(at.bundle / 'model.safetensors')
    kept = {h: [] for h in mv122.HEADS}
    for st, its in zip(plan['stretches'], units, strict=True):
        probs = engine.probabilities(net, its)
        for h in mv122.HEADS:
            kept[h].append(np.concatenate(probs[h], axis=0)[st['start']:st['end']])
    arrays = {h: np.concatenate(kept[h], axis=0) for h in mv122.HEADS}
    n = sum(st['n_sentences'] for st in plan['stretches'])
    if any(len(a) != n or not np.isfinite(a).all() for a in arrays.values()):
        raise SystemExit('refused: a prediction is missing or not finite')
    part = at.run / 'predictions.part'
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir()
    np.savez(part / 'predictions.npz', **arrays)
    opened = mtm._load_json(at.run / 'open.json', 'open.json')
    meta = {
        'row': ROW, 'freeze_sha256': at.digest, 'bundle_sha256': at.manifest['bundle_sha256'], 'n_sentences': n,
        'predictions_sha256': mtm._sha256_file(part / 'predictions.npz'),
        'isolation': {**opened['isolation'], 'unit_overlap': shared, 'training_units': len(training),
                      'test_half_documents': opened['counts']['documents'], 'i9_violations': 0},
        'precision': engine.precision, 'card': engine.card, 'lease': mts._gq_lease(), 'written_at': _now()}
    mtm._atomic_json(part / 'predictions.json', meta)
    os.rename(part, folder)  # both files appear together
    _log(at.run, stage='predict')
    print(f"predictions_sha256 {meta['predictions_sha256']}")
    return meta


def _predictions(run: Path) -> dict:
    folder = run / 'predictions'
    if not (folder / 'predictions.json').is_file():
        raise SystemExit('refused: the predictions come first, and there are none')
    meta = mtm._load_json(folder / 'predictions.json', 'predictions.json')
    if mtm._sha256_file(folder / 'predictions.npz') != meta['predictions_sha256']:
        raise SystemExit('refused: the predictions differ from their recorded sha256')
    return meta


# --- the reference labels --------------------------------------------------------------------------------------------

def _passes(log: list, stage: str, reader: str) -> tuple:
    """(passes that count, whether the stage is done: everything answered, or the retry used as well)."""
    its = [e for e in log if (e['stage'], e.get('reader')) == (stage, reader) and e['transport_failures'] == 0]
    return its, bool(its) and (its[-1]['non_ok_chunks'] == 0 or len(its) >= MAX_PASSES)


def _journal(path: Path) -> list:
    return ood._read_jsonl(path, path.name) if path.is_file() else []


def _transport_failures(rows: list) -> int:
    return sum(r['status'] != 'ok' and str(r.get('error')).startswith('transport') for r in rows)


def _start_labels(inputs, out, record_path, stage, reader, model) -> SimpleNamespace:
    if reader not in READERS:
        raise SystemExit('refused: reader must be A or B')
    if not isinstance(model, str) or not re.fullmatch(rf'c[02]\.{re.escape(READERS[reader])}', model):
        raise SystemExit(f'refused: reader {reader} is {READERS[reader]} on card c0 or c2')
    at = _start(inputs, out, record_path)
    _predictions(at.run)
    _stored(at.run)
    if (at.run / 'results.json').exists():
        raise SystemExit('refused: the evaluation has been read, no label is added after it')
    passes, done = _passes(_logged(at.run), stage, reader)
    if done:
        raise SystemExit(f'refused: {stage} {reader} is complete' if passes[-1]['non_ok_chunks'] == 0 else
                         f'refused: {stage} {reader} has had its {MAX_PASSES} passes')
    return at


def _served(client, alias: str) -> dict:
    """What the gateway says about the model it serves under this alias, asked after it has loaded."""
    out = {}
    for name, url in (('gateway', f"{client.ep['v1']}/models"),
                      ('upstream', f"{client.ep['root']}/upstream/{alias}/v1/models")):
        try:
            data = json.loads(client._request(url, None, 60.0)[1]).get('data', [])
            out[name] = [m for m in data if isinstance(m, dict) and (name == 'upstream' or m.get('id') == alias)]
        except (v3run._TransientError, ValueError, AttributeError) as exc:
            out[name] = f'not reported: {type(exc).__name__}'
    return out


def label(inputs: Inputs = PRODUCTION, *, reader: str, model: str, relabel: bool = False, out: Path = OUT,
          record_path: Path = RECORD, backoff_base: float = 1.0) -> dict:
    """OOD-01's ``label``, unchanged, over the stored plan. Answered chunks are never asked again."""
    stage = 'relabel' if relabel else 'label'
    at = _start_labels(inputs, out, record_path, stage, reader, model)
    path = at.run / f"{'relabel' if relabel else 'labels'}_{reader}.jsonl"
    before = len(_journal(path))
    own = budget._private_module(ood)
    own.verify_freeze = lambda **_: None  # it checks OOD-01's public folder; `_start` has checked this freeze
    got = own.label(at.run, reader=reader, model=model, relabel=relabel, backoff_base=backoff_base)
    entry = {'stage': stage, 'reader': reader, 'model': model, 'ok_chunks': got['ok_chunks'],
             'non_ok_chunks': got['non_ok_chunks'],
             'transport_failures': _transport_failures(_journal(path)[before:]),
             'served': _served(v3run.LocalClient(), model)}
    _log(at.run, **entry)
    return entry


def label_certainty(inputs: Inputs = PRODUCTION, *, reader: str, model: str, out: Path = OUT,
                    record_path: Path = RECORD, backoff_base: float = 1.0) -> dict:
    """The one mark read under a second definition: D-112 v4 ``epistemic_certainty``, same chunks and retries."""
    at = _start_labels(inputs, out, record_path, 'certainty', reader, model)
    sections, plan, _ = _stored(at.run)
    by_key = {(s['doc'], s['section']): s for s in sections}
    mark = next(m for m in v4.build_hybrid_scheme()['marks'] if m['name'] == CERTAINTY)
    path = at.run / f'certainty_{reader}.jsonl'
    before = _journal(path)
    done = {r['chunk_id'] for r in before if r['status'] == 'ok'}
    client, ok, failed = v3run.LocalClient(), len(done), 0
    with path.open('a', encoding='utf-8') as fh:
        for chunk in (c for st in plan['stretches'] for c in ood._stretch_to_subchunks(st)):
            if chunk['chunk_id'] in done:
                continue
            span = (chunk['start'], chunk['end'])
            prompt = v4.build_mark_prompt(by_key[(chunk['doc'], chunk['section'])], span, mark)
            answers = error = None
            for _ in range(v3run.MAX_PARSE_ATTEMPTS):
                reply, failure = ood._chat_with_retry(
                    client, model, prompt, max_tokens=ood.LABEL_MAX_TOKENS, timeout=ood.LABEL_TIMEOUT,
                    transient_exc=v3run._TransientError, max_retries=v3run.MAX_HTTP_RETRIES,
                    backoff_base=backoff_base)
                error = f'transport:{failure}' if reply is None else None
                got = v4.parse_marks((reply or {}).get('text') or '', span[1] - span[0])
                if None not in got:
                    answers = got
                    break
            ok, failed = ok + (answers is not None), failed + (answers is None)
            fh.write(json.dumps({'chunk_id': chunk['chunk_id'], 'doc': chunk['doc'], 'section': chunk['section'],
                                 'start': span[0], 'reader': reader, 'model': model, 'lease': mts._gq_lease(),
                                 'status': 'partial' if answers is None else 'ok', 'error': error,
                                 'answers': answers or []},
                                ensure_ascii=False) + '\n')
            fh.flush()
    entry = {'stage': 'certainty', 'reader': reader, 'model': model, 'ok_chunks': ok, 'non_ok_chunks': failed,
             'transport_failures': _transport_failures(_journal(path)[len(before):]),
             'served': _served(client, model)}
    _log(at.run, **entry)
    return entry


# --- evaluate -----------------------------------------------------------------------------------------------------

def _num(x) -> float:
    """A finite number, or NaN, which no rule accepts."""
    return float(x) if mv122._num(x) else math.nan


def _clean(x):
    """JSON without NaN: a figure that could not be computed is null."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    return None if isinstance(x, float) and not math.isfinite(x) else x


def evaluate_verdicts(m: dict) -> dict:
    """Three verdicts by OOD-01's own rules, behind three conditions that replace all of them when they fail."""
    names = ('reader_agreement_verdict', 'role_verdict', 'marks_verdict')

    def exactly(key, want):
        return mv122._int(m.get(key)) and m[key] == want
    if not (exactly('test_half_documents', EXPECTED_TEST_DOCS) and all(
            exactly(k, 0) for k in ('document_overlap', 'section_overlap', 'unit_overlap', 'i9_violations'))):
        return dict.fromkeys(names, 'isolation_violated')
    if not _num(m.get('reader_coverage')) >= ood.MIN_TEACHER_COVERAGE:
        return dict.fromkeys(names, 'reference_incomplete')
    if not (mv122._int(m.get('n_agreed_roles')) and m['n_agreed_roles'] >= MIN_AGREED_ROLES):
        return dict.fromkeys(names, 'underpowered')

    def together(*keys):  # one value that is no number takes its verdict down
        values = [_num(m.get(k)) for k in keys]
        return values if all(map(math.isfinite, values)) else [math.nan] * len(keys)
    kappa, low, outside = together('reader_role_kappa', 'reader_role_kappa_ci_lo', 'outside_rate')
    role, role_low = together('role_kappa', 'role_kappa_ci_lo')
    marks = m.get('mark_kappas_050')
    got = ood.evaluate_verdicts(
        teacher_role_kappa=kappa, teacher_role_kappa_ci_lo=low, outside_rate=outside, mv84_role_kappa=role,
        mv84_role_kappa_ci_lo=role_low,
        passing_mark_kappas={k: _num(marks.get(k)) for k in PASSING_MARKS} if isinstance(marks, dict) else {},
        gutenberg_role_kappa=math.nan, stem_minus_prose_ci_lo=math.nan, stem_minus_prose_ci_hi=math.nan)
    return dict(zip(names, (got[k] for k in KEPT_RULES), strict=True))


def _certainty_answers(run: Path, reader: str) -> dict:
    return {(r['doc'], r['section'], r['start'] + i): answer
            for r in ood._read_jsonl(run / f'certainty_{reader}.jsonl') if r['status'] == 'ok'
            for i, answer in enumerate(r['answers'])}


def _reading(rows: list, raw: dict, calibration: dict) -> dict:
    """Every figure for one population. ``rows`` and the arrays of ``raw`` are aligned."""
    n = len(rows)
    docs = [r['doc'] for r in rows]
    out = {'n_sentences': n, 'n_documents': len(set(docs))}
    if not n:
        return out
    place = {r: i for i, r in enumerate(ROLE_CLASSES)}
    at = np.arange(n)
    scaled = {h: mv89.apply_temperature(raw[h], calibration['temperatures'][h]) for h in mv122.HEADS}

    def interval(fn, offset):
        return ood._cluster_bootstrap_ci(docs, fn, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED + offset)

    def figure(fn, offset):
        return fn(at), interval(fn, offset)

    def kappa_on(mask, truth, said, classes):
        def fn(idx):
            idx = idx[mask[idx]]
            return ood._cohen_kappa(truth[idx], said[idx], classes)
        return fn

    def mean_on(mask, values):
        def fn(idx):
            idx = idx[mask[idx]]
            return float(values[idx].mean()) if len(idx) else math.nan
        return fn

    def fit(head, mask, truth):
        return {name: {k: v for k, v in mv89.calibration_metrics(p[head][mask], truth[mask]).items() if k != 'brier'}
                for name, p in (('raw', raw), ('with_temperature', scaled))}

    both = np.array([r['teacher_complete'] for r in rows], dtype=bool)
    a, b = (np.array([place.get(r['role'][x], -1) for r in rows]) for x in READERS)
    other = place['other']
    reader_kappa, reader_ci = figure(kappa_on(both, a, b, len(place)), 0)
    out['readers'] = {
        'coverage': float(both.mean()), 'role_kappa': reader_kappa, 'role_kappa_ci': reader_ci,
        'outside_rate': mean_on(both, ((a == other).astype(float) + (b == other)) / 2)(at), 'marks': {}}

    agreed = np.array([r['agreed_role'] is not None for r in rows], dtype=bool)
    truth = np.array([place.get(r['agreed_role'], -1) for r in rows])
    said = raw['role'].argmax(1)
    wrong = (said != truth).astype(float)
    kappa, kappa_ci = figure(kappa_on(agreed, truth, said, len(place)), 1)
    error, error_ci = figure(mean_on(agreed, wrong), 2)
    out['role'] = {
        'n_agreed': int(agreed.sum()), 'kappa': kappa, 'kappa_ci': kappa_ci, 'error': error, 'error_ci': error_ci,
        'error_within_mv90_bar': bool(error <= ROLE_ERROR_BAR), 'beside': REFERENCE_FIGURES['role']}
    tau = calibration['role_accept_tau']
    accepted = scaled['role'].max(1) >= tau
    coverage, coverage_ci = figure(mean_on(agreed, accepted.astype(float)), 3)
    accepted_error, accepted_ci = figure(mean_on(agreed & accepted, wrong), 4)
    out['role_cutoff'] = {
        'tau': tau, 'basis': 'sentences with an agreed role', 'coverage': coverage, 'coverage_ci': coverage_ci,
        'error_accepted': accepted_error, 'error_accepted_ci': accepted_ci,
        'coverage_of_all_sentences': float(accepted.mean()),
        'expected_nested_out_of_fold': calibration['heads']['role']['nested_triage'],
        'expected_note': SPEC['metrics']['role_cutoff']}
    out['calibration'] = {'role': fit('role', agreed, truth)}

    def mark(head, answers, offset):
        """``answers``: the two readers' answers to the question that is the reference for this head."""
        pairs = [(x, y) for x, y in answers]
        decisive = np.array([x in ('yes', 'no') and y in ('yes', 'no') for x, y in pairs], dtype=bool)
        first, second = (np.array([p[i] == 'yes' for p in pairs]).astype(int) for i in (0, 1))
        use = decisive & (first == second)
        bar, p = calibration['mark_thresholds'][head], raw[head][:, 1]
        at_half, at_bar = (p >= 0.5).astype(int), (scaled[head][:, 1] >= bar).astype(int)
        got = {'n_agreed': int(use.sum()), 'n_positive': int(first[use].sum()),
               'reader_kappa': ood._cohen_kappa(first[decisive], second[decisive], 2), 'threshold': bar}
        for name, values, more in (('050', at_half, 0), ('threshold', at_bar, 2)):
            got[f'kappa_{name}'], got[f'kappa_{name}_ci'] = figure(kappa_on(use, first, values, 2), offset + more)
            got[f'error_{name}'], got[f'error_{name}_ci'] = figure(
                mean_on(use, (values != first).astype(float)), offset + more + 1)
            got[f'error_{name}_within_mv90_bar'] = bool(got[f'error_{name}'] <= MARK_ERROR_BAR)
        got['pr_auc'], got['roc_auc'] = ood._binary_pr_auc(first[use], p[use]), ood._binary_roc_auc(first[use], p[use])
        return got, fit(head, use, first)

    out['marks'] = {}
    for i, m in enumerate(PASSING_MARKS):
        got, out['calibration'][m] = mark(m, [(r['marks'][m]['A'], r['marks'][m]['B']) for r in rows], 10 + 4 * i)
        out['readers']['marks'][m] = got.pop('reader_kappa')
        out['marks'][m] = {**got, 'beside': REFERENCE_FIGURES[m]}
    references = {}
    for name, answers, offset in (
            ('D-112 v3 boosted', [(r['marks']['boosted']['A'], r['marks']['boosted']['B']) for r in rows], 50),
            ('D-112 v4 epistemic_certainty', [(r['certainty']['A'], r['certainty']['B']) for r in rows], 60)):
        got, fitted = mark(CERTAINTY, answers, offset)
        references[name] = {**got, 'calibration': fitted}
    out[CERTAINTY] = {'in_a_verdict': False, 'references': references, 'beside': REFERENCE_FIGURES[CERTAINTY],
                      'note': SPEC['metrics'][CERTAINTY]}
    return out


def evaluate(inputs: Inputs = PRODUCTION, *, out: Path = OUT, record_path: Path = RECORD) -> dict:
    """Join predictions and reference once, and read the pre-registered figures and verdicts."""
    at = _start(inputs, out, record_path)
    if (at.run / 'results.json').exists():
        raise SystemExit('refused: results.json exists, and no stage will overwrite its output')
    meta = _predictions(at.run)
    _, plan, population = _stored(at.run)
    log = _logged(at.run)
    missing = [s for s in LABEL_STAGES if not _passes(log, *s)[1]]
    if missing:
        raise SystemExit(f'refused: labelling has not finished: {missing}')
    table = ood._build_table_compat(at.run, plan['stretches'], min_coverage=0.0)  # coverage is judged in the verdicts
    rows = ood._read_jsonl(table, 'table_compat.jsonl')
    certainty = {x: _certainty_answers(at.run, x) for x in READERS}
    for row in rows:
        key = row['doc'], row['section'], row['index']
        row['certainty'] = {x: certainty[x].get(key) for x in READERS}
    if [(r['doc'], r['section'], r['index']) for r in rows] != [
            (p['doc'], p['section'], p['index']) for p in population] or len(rows) != meta['n_sentences']:
        raise SystemExit('refused: labels, plan and predictions are not aligned')
    with np.load(at.run / 'predictions/predictions.npz', allow_pickle=False) as held:
        raw = {h: held[h] for h in mv122.HEADS}

    unread = np.array([not p['read_by_mv42'] for p in population], dtype=bool)
    not_mv33 = np.array([not p['mv33_document'] for p in population], dtype=bool)
    masks = dict(zip(POPULATIONS, (unread, np.ones(len(rows), dtype=bool), unread & not_mv33, not_mv33), strict=True))
    readings = {name: _reading([rows[i] for i in np.flatnonzero(mask)], {h: p[mask] for h, p in raw.items()},
                               at.calibration) for name, mask in masks.items()}
    primary = readings['primary']
    readers, role = primary.get('readers', {}), primary.get('role', {})
    metrics = {
        **meta['isolation'], 'reader_coverage': float(np.mean([r['teacher_complete'] for r in rows])),
        'n_agreed_roles': role.get('n_agreed', 0), 'reader_role_kappa': readers.get('role_kappa'),
        'reader_role_kappa_ci_lo': readers.get('role_kappa_ci', {}).get('lo'),
        'outside_rate': readers.get('outside_rate'), 'role_kappa': role.get('kappa'),
        'role_kappa_ci_lo': role.get('kappa_ci', {}).get('lo'),
        'mark_kappas_050': {m: x['kappa_050'] for m, x in primary.get('marks', {}).items()}}
    again = {}
    for x in READERS:
        again[x] = ood._evaluate_relabel(at.run, x, rows)
        again[x].get('marks', {}).pop(mv122.DROPPED_MARK, None)
    result = _clean({
        'row': ROW, 'disclaimer': DISCLAIMER, 'freeze_sha256': at.digest, 'bundle_sha256': at.manifest['bundle_sha256'],
        **at.allowed, 'predictions_sha256': meta['predictions_sha256'], 'table_sha256': mtm._sha256_file(table),
        'label_files_sha256': {n: mtm._sha256_file(at.run / n) for n in _label_files(at.run)},
        'counts': mtm._load_json(at.run / 'open.json', 'open.json')['counts'], 'verdicts': evaluate_verdicts(metrics),
        'verdict_metrics': metrics, 'verdicts_from': 'primary', 'readings': readings,
        'sensitivity_readings': list(POPULATIONS[1:]), 'intra_reader_relabel': again,
        'caution': POPULATIONS_DIFFER, 'lease': mts._gq_lease(), 'cloud_spend_usd': 0.0})
    mtm._atomic_json(at.run / 'results.json', result)
    _log(at.run, stage='evaluate')
    return result


# --- command line ---------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog=f'python -m experiments.{GATE}', allow_abbrev=False)
    sub = parser.add_subparsers(dest='command', required=True)
    commands = {'freeze': freeze, 'verify-freeze': verify_freeze, 'open': open_test_half, 'predict': predict,
                'label': label, 'label-certainty': label_certainty, 'evaluate': evaluate}
    for name in commands:
        p = sub.add_parser(name, allow_abbrev=False)
        if name.startswith('label'):
            p.add_argument('--reader', choices=tuple(READERS), required=True)
            p.add_argument('--model', required=True, help='the exact id in $GQ_MODEL')
        if name == 'label':
            p.add_argument('--relabel', action='store_true')
    args = vars(parser.parse_args(argv))
    print(json.dumps(commands[args.pop('command')](PRODUCTION, **args), indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
