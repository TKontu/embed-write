"""MV-123 (D-119, D-172): the one-shot evaluation of MV-135's MV-141-cleared production serve bundle on the 29 locked
``test_half`` documents under the D-161 frozen scheme.

Step 1 (this freeze, version 4) runs nothing on ``test_half``. ``freeze`` and ``verify-freeze`` hash the pinned files
as raw bytes and parse none of them. Step 2 is the operator's alone: every other stage refuses unless the tracked file
``experiments/preregistration/d119_mv123_operator_authorization.json`` stands at ``HEAD`` and, with the same bytes, at
the local ``origin/main``, names this freeze's hash and names an operator ruling in ``docs/decisions.md`` there that
says so in a fixed sentence. No flag or variable opens the lock. Two commands need no lock and read nothing of
``test_half``: ``probe-bundle`` and the part of ``preflight`` that comes before it.

The evaluation is OOD-01's protocol with MV-135's production serve bundle in the place of MV-84 and the frozen D-161
scheme (MV-127 arm M roles, 7 kept D-112 v3 marks, and MV-128 ``states_own_conclusion``; no ``label-certainty`` stage
and no ``scope_or_limitation``) in the place of D-112 v3/v4. Its sentence planner, agreement rule, completeness mask,
relabel subset, statistics and verdict rules are called from ``experiments/d116_public_ood_eval.py``, not copied. What
differs is the input adapter and D-161 scheme, listed in ``SPEC``.

Caller: its own command line, unwired in product code by design; MV-123 Step 2 is the only user::

    python -m experiments.d119_mv123_test_half_one_shot_eval COMMAND

with COMMAND one of ``freeze``, ``verify-freeze``, ``preflight``, ``probe-bundle``, ``open``, ``predict``, ``label``,
``evaluate``.

``open`` is the only stage that reads the corpus. It writes ``opened.json`` before its first read, and that marker makes
the shot spent. All later stages work from the files ``open`` stored under ``run/``.

Memory: the sections of 29 documents and at most 2,436 planned sentences are held; corpus files are streamed, one
document's text at a time; prediction takes one section at a time and labelling at most 10 sentences a request.
Everything is LLM-built and provisional: no expert or operator judgment, not a gate pass.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field, replace
import datetime
import json
import math
import os
from pathlib import Path
import re
import secrets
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
from experiments import d116_public_ood_eval as ood
from experiments import d119_mv122_production_checkpoint as mv122
from experiments import d132_definition_round as d132
from experiments import d135_own_conclusion as d135
from experiments import d159_mv135_production as prod
from experiments import d159_relabel as d159
from experiments import move_tagger_multi as mtm
from experiments import move_tagger_serve as mts
from experiments import moves_reader_budget as budget
from experiments import moves_zones as mz

ROW, GATE = 'MV-123', 'd119_mv123_test_half_one_shot_eval'
REPO = Path(__file__).resolve().parents[1]
OUTPUT = Path('/work/embed-write/output')
MOVES = OUTPUT / 'moves'
OUT = MOVES / 'mv123b-r313'
VERSION, SUPERSEDES = 4, '59f99a4abb9af0cbe31a8c9e6af4c898e9a598f819cacde6f623dd42f05dfa6b'  # v3 (PR #1655, unused)
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'
AUTHORIZATION = 'experiments/preregistration/d119_mv123_operator_authorization.json'
DECISIONS = 'docs/decisions.md'
AUTHORIZING_SENTENCE = 'MV-123 Step 2 is authorized for freeze {}.'  # a bullet of its own at the left margin
RULING_WORDS = 'operator ruling via'  # in the heading of that decision
CORPUS_RECORD = 'experiments/preregistration/moves_zones_2.json'
D132_RECORD = 'experiments/preregistration/d132_definition_round.json'
D135_RECORD = 'experiments/preregistration/d135_own_conclusion.json'

ROLE_CLASSES = ood.ROLE_CLASSES
PASSING_MARKS = ood.PASSING_MARKS
OWN_CONCLUSION = d135.CANDIDATE
MARKS = (*PASSING_MARKS, OWN_CONCLUSION)  # all 8 D-161 trained marks (7 kept + states_own_conclusion)
HEADS = ('role', *MARKS)  # all 9 trained heads of the MV-135 production serve bundle
READERS = {'A': 'gemma-26b', 'B': 'qwen3.8-27b-hq'}
LABEL_STAGES = tuple((stage, reader) for reader in READERS for stage in ('label', 'relabel'))
# Counted failures a chunk may have. OOD-01 made one retry by hand; a third covers a gateway that fails in mid-pass.
MAX_ATTEMPTS = 3
CONTROL_PROMPT = 'Is a kettle used to boil water? Answer with one word, yes or no.'  # invented; no text of any document
ANSWERED, SILENT = 'control question answered', 'control question not answered'  # how the error of a failure ends
JOURNALS = {'label': 'labels', 'relabel': 'relabel'}

STRETCH_SEED, RELABEL_SEED, BOOTSTRAP_SEED, BOOTSTRAP_DRAWS = 123000, 123050, 123100, 2000
CONTRAST_SEEDS = (123170, 123171)  # the model's role kappa, the readers' role kappa
EXPECTED_TEST_DOCS, MIN_AGREED_ROLES = 29, 1000
# OOD-01's 45,000 bytes described its own public pool. Private v3 prompts reached 50,571 bytes (10,953 tokens, MV-67);
# 90,000 bytes are about 20,000 tokens, which with a reply of 4,096 fits the smaller reader's 32,768.
MAX_ROLE_PROMPT_BYTES = 90_000
# The only refusals of move_tagger_multi that mean "too long"; sections refused for another reason are counted apart.
LENGTH_REFUSALS = ('refused: a paragraph exceeds max_tokens', 'refused: a section cannot be cut within max_tokens',
                   'refused: heading alone exceeds max_tokens')
LEFT_OUT_CAUTION = 0.10  # share of sections left out, for any reason, over which the result carries a caution
MIN_FREE_BYTES = 2 ** 30
INVENTED = ('The kettle stands on the shelf.', 'It boils water in about four minutes.')
ROLE_ERROR_BAR, MARK_ERROR_BAR = 0.30, 0.10
POPULATIONS = ('primary', 'unread_by_mv42', 'read_by_mv42', 'primary_without_mv33_documents',
               'unread_by_mv42_without_mv33_documents')

UPSTREAM = {
    'mv135_bundle': ('bundle_manifest.json', 'calibration.json', 'config.json', 'model.safetensors',
                     'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json'),
    'mv135p': ('results.json', 'checkpoint/train_summary.json', 'inputs/table.jsonl'),
    'mv84': ('sections_compat.jsonl', 'table_compat.jsonl'),
    'mv40': ('freeze.json',), 'mv42': ('freeze.json',), 'mv33': ('freeze.json',),
    'corpus': ('epistemic-corpus-v3/frame.jsonl', 'moves/paragraphs-r313-v2/membership.jsonl'),
    'tracked': (CORPUS_RECORD, D132_RECORD, D135_RECORD),
}
EXPECTED_SHA256 = {
    'mv135_bundle': {
        'bundle_manifest.json': 'c7718bf3a187082e15417c498b87af9fc15f96290b88b728f5179cb6430462c1',
        'calibration.json': '47d251a0aafb7cf2e52a636ba741aeff086e8c65fecb1c263b7697e763550f29',
        'config.json': '55dca68059e98f0debf8eb63ab355c451c65b1f5d90fdca4754113fdaadd2cca',
        'model.safetensors': 'a1f8ed8bbac8c7df78dae467bf71709feecd909e5c40cd1a5f27556131845e4c',
        'special_tokens_map.json': 'ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049',
        'tokenizer.json': '9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1',
        'tokenizer_config.json': '3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2',
    },
    'mv135p': {
        'results.json': '536e684d67500b22d5ce9b06e3a717e366443d90d7d401134ee734d7f02b9531',
        'checkpoint/train_summary.json': '0971ca1d480e2753358600ba3a7620506097ebc31e4a2e689ed78ae57fb95bb2',
        'inputs/table.jsonl': '1c7eb69cb35ba4326d9809c795f2402a856661ad3163880ecc25afb64b1f3c9e',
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
    'tracked': {
        CORPUS_RECORD: 'dd7d5c1abbe716a2e8b579cff1b65e40718beed798b7c1dc974e7d11da239767',
        D132_RECORD: 'c1a63c2930742fe3afa0a8d969a8b8034071a212e56b80bd6e73548bb7e82f66',
        D135_RECORD: 'dae06608d1fdef936c763ec7a4f8733993b9cd3cd9808912173996c9618061e6',
    },
}
BUNDLE_SHA256 = '0ac18493de0589100b3ffea8b30e9424ccc74eea4a8e65e337c671c47910454c'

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
    'experiments/d114_atomic_scheme.py',
    'experiments/d116_public_ood_eval.py',
    'experiments/d119_mv122_production_checkpoint.py',
    'experiments/d119_mv123_test_half_one_shot_eval.py',
    'experiments/d119_mv126_topup_effect.py',
    'experiments/d132_definition_round.py',
    'experiments/d135_own_conclusion.py',
    'experiments/d159_mv135_production.py',
    'experiments/d159_mv135_retrain.py',
    'experiments/d159_relabel.py',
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
    'Strictly LLM-built and provisional (D-110, D-112, D-119, D-159, D-161, D-172): the reference is the agreement of '
    'two local language models, no expert or operator judged a label, and nothing here is a gate pass or decides '
    'anything for MV-33, MV-43, MV-44 or MV-46. test_half was never used to train or calibrate MV-135, but it is not '
    'an unread half: MV-42 had two cloud models read 2,502 of its sentences, and MV-63 diagnosed those readings when '
    'the D-112 schemes were written. Step 2 needs the operator (D-119, D-121 item 2, D-172).'
)
POPULATIONS_DIFFER = (
    "The three populations differ: MV-135 step 2's figures are cross-validated on 24 private discovery documents, as "
    "means of three seeds; MV-141's are from this single production checkpoint on 40 public OOD-01 documents; these "
    'are from the same checkpoint on the private test_half. A difference between them is not a measured gain or loss.')
REFERENCE_FIGURES = {
    'role': {'mv141_public_kappa': 0.7233, 'mv141_public_error': 0.2339, 'mv141_public_error_accepted': 0.0781,
             'mv141_public_coverage_agreed': 0.5050, 'mv135_nested_error_accepted': 0.1032,
             'mv135_role_accept_tau': 0.7301686230853879, 'mv135_role_temperature': 1.7187544612595582},
    'hedged': {'mv135_private_kappa': 0.8769, 'mv141_public_kappa': 0.9217, 'mv141_public_f1': 0.9263},
    'cites_source': {'mv135_private_kappa': 0.7691, 'mv141_public_kappa': 0.9063, 'mv141_public_f1': 0.9182},
    'quantified': {'mv135_private_kappa': 0.9256, 'mv141_public_kappa': 0.8559, 'mv141_public_f1': 0.8691},
    'evaluative': {'mv135_private_kappa': 0.8021, 'mv141_public_kappa': 0.8114, 'mv141_public_f1': 0.8367},
    'comparative_or_contrastive': {'mv135_private_kappa': 0.7919, 'mv141_public_kappa': 0.8080,
                                   'mv141_public_f1': 0.8242},
    'causal_or_explanatory': {'mv135_private_kappa': 0.8394, 'mv141_public_kappa': 0.7575, 'mv141_public_f1': 0.8077},
    'signposting_or_metadiscourse': {'mv135_private_kappa': 0.7696, 'mv141_public_kappa': 0.8443,
                                     'mv141_public_f1': 0.8669},
    OWN_CONCLUSION: {'mv135_private_kappa': 0.8162, 'mv141_public_kappa': 0.8291, 'mv141_public_f1': 0.8817},
    'readers': {'ood01_role_kappa': 0.5991, 'ood01_role_kappa_ci_lo': 0.5626, 'ood01_outside_rate': 0.0266},
    'mv141_clearance': {'pr': 1735, 'verdict': 'no_collapse_detected', 'role_kappa': 0.7233,
                        'states_own_conclusion_f1': 0.8817, 'error_accepted': 0.0781},
    'sources': ['docs/discovery/mv135-production-results-r313.md',
                'docs/discovery/mv135-retrain-results-r313.md',
                'docs/discovery/mv141-prod-ood-check-results-r313.md',
                'docs/discovery/d116-public-ood-eval-results-r313.md'],
    'caution': POPULATIONS_DIFFER,
}
KEPT_RULES = ('ood_teacher_agreement_verdict', 'ood_role_generalization_verdict', 'ood_marks_generalization_verdict')
SPEC = {
    'protocol': "OOD-01's (experiments/d116_public_ood_eval.py), on test_half, with MV-135's MV-141-cleared "
                'production serve bundle (output/moves/mv135p-r313/bundle/) and the D-161 frozen scheme (D-172)',
    'target_bundle': {
        'path': 'output/moves/mv135p-r313/bundle/',
        'bundle_sha256': BUNDLE_SHA256,
        'heads': list(HEADS),
        'heads_shown': '9/9 (1 role + 8 trained marks, all shown: true)',
        'role_accept_tau': 0.7301686230853879,
        'role_temperature': 1.7187544612595582,
        'nested_error_accepted': 0.1032,
        'mv141_clearance': 'PR #1735, verdict no_collapse_detected, E = 0.0781 on 40 public OOD-01 documents',
    },
    'differs_from_ood01': {
        'label': 'uses the frozen D-161 scheme from MV-134 (MV-127 arm M roles, 7 kept D-112 v3 marks, and MV-128 '
                 'states_own_conclusion), verified against MV-127/MV-128 prompt hashes; drops boosted / '
                 'epistemic_certainty (fixed word list under D-161) and scope_or_limitation (dropped under D-161); '
                 'asks the invented control question after every failed request',
        'input': 'sections come from the private corpus store; domain is the subject area, super_domain is constant',
        'reader_card': 'a reader may run on either card; alias and served file are stored with the labels',
        'prompt_budget': f'a section whose longest role prompt could pass {MAX_ROLE_PROMPT_BYTES} bytes is left out '
                         "before the plan is drawn and counted; OOD-01's 45,000 bytes fitted its own public pool",
        'mark_prompt_budget': "OOD-01's second bound, 20,000 bytes for a mark prompt, is dropped. Reason: it described "
                              'its public pool, where it left nothing out, and here it would remove sections for a '
                              'prompt that holds 10 sentences with their neighbours and not the section. Effect: a '
                              'longer mark prompt is sent; if the reader cannot take it, that chunk fails by the '
                              'attempts rule and stays out. `open` stores the longest of both kinds of prompt',
        'encoder_limit': "a section the bundle refuses for length (a paragraph over the encoder's token limit) is also "
                         'left out before the plan and counted, since predict would otherwise stop after the opening. '
                         'A section the tokenizer refuses for another reason is left out too and counted apart',
        'not_finite': 'a section for which the bundle gives a probability that is not finite is left out of every '
                      'reading by predict, and counted with its planned sentences',
        'training_text': 'a section with a unit equal to a training unit of MV-135 is left out before the plan and '
                         'counted, so that predict never meets one',
        'unreadable': 'a section of the test order that the store lacks, or gives with another number of sentences, is '
                      'left out and counted',
        'verdicts': 'the STEM against prose verdict has no counterpart here and is left out',
        'scoring': 'one production checkpoint (9 heads: role + 8 trained marks) instead of the mean of 15; marks '
                   'beside 0.50 at the thresholds of the bundle',
        'coverage': 'under 0.95 OOD-01 stops; here the figures are still written and each verdict reads '
                    'reference_incomplete',
    },
    'reference': {
        'readers': READERS,
        'scheme': 'D-161 frozen scheme via MV-134 (experiments/d159_relabel.py): 8 roles in wording M (MV-127) + '
                  '7 kept D-112 v3 marks + states_own_conclusion (MV-128)',
        'agreement': 'both readers give the same role, or the same yes or no; anything else is no reference label',
        'dropped_from_v3': 'epistemic_certainty (settled as fixed word list certainty_hit under D-161, no trained '
                           'head and no label-certainty stage) and scope_or_limitation (dropped under D-161)',
        'training_label_provenance': 'In MV-135 (MV-134 table-discovery.jsonl), role (wording M) and '
                                     'states_own_conclusion were read under the exact D-161 frozen prompts; the 7 '
                                     'kept marks were copied from MV-84 (D-112 v2/v3/v4).',
        'reader_identity': 'by alias and by what the gateway reports at run time; no earlier row recorded a weight '
                           'hash of the readers, so it cannot be shown that the served files are the same',
        'attempts': f'a pass asks every chunk that has no full answer and fewer than {MAX_ATTEMPTS} counted failures. '
                    'An HTTP error, a timeout, a reply without a full answer, and any exception of the request or the '
                    'parser are all failures of the chunk. A request that brings no text is followed at once by an '
                    'invented control question; the failure counts only if that is answered. So an outage uses up '
                    'nothing, also one that ends inside a pass. One limit: if it ends between the last failed request '
                    'of a chunk and the control question, that chunk loses one attempt. OOD-01 made one retry',
        'after_the_attempts': 'the chunk stays failed with its reason, its sentences have no reference label, and the '
                              'completeness mask and the 0.95 coverage rule judge the rest; evaluate runs',
    },
    'text_source': {
        'documents': "MV-40's frozen test order (mv40-r313/freeze.json, test.order) names the documents and sections",
        'text': f'the store of the tracked record {CORPUS_RECORD}: frame.jsonl, membership.jsonl and the converted '
                'sources, read by the functions of moves_zones that MV-40 and MV-42 read them with',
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
        'primary': 'every planned sentence. The floor and the three verdicts read it',
        'unread_by_mv42': 'planned sentences that MV-42 did not label; the three rules are reported on it as well, as '
                          'unread_verdicts',
        'read_by_mv42': 'planned sentences that MV-42 labelled',
        'primary_without_mv33_documents': "primary without the documents that are also MV-33's",
        'unread_by_mv42_without_mv33_documents': 'unread_by_mv42 without the same documents',
        'mv42_sentences': "candidate_test.sets_of over MV-40's pinned order, the function that drew MV-42's sets "
                          '(1,501 and 1,001 sentences, 2,502 together). MV-42 itself stored counts and job numbers, '
                          'no sentence ids',
        'verdicts_from': 'primary',
        'unread_verdicts': 'the same conditions and rules without the floor. No summary reads them',
        'size': "underpowered needs fewer than 1,000 agreed roles. At OOD-01's role agreement of 65.35 % that is about "
                '1,530 planned sentences; about 2,065 are expected, from counts in tracked records. See the runbook',
        'decision': 'D-129 (amending D-126 item 2; D-126 items 1, 3 and 4 stand) and D-172 (D-161 scheme & MV-135 '
                    'bundle)',
    },
    'contrast': {
        'what': "read minus unread, for the model's role kappa and for the reader-to-reader role kappa",
        'intervals': '95 %, both sides in the same 2,000 whole-document draws of primary, seeds 123170 (model) and '
                     '123171 (readers). A draw in which one side has no sentence is undefined; such draws are skipped '
                     'and counted',
        'caution': "read_sentences_score_higher is true if the lower end of either contrast's interval is above 0, and "
                   'null if it is not true and an interval could not be computed. It changes no verdict, stands in '
                   'both verdict blocks, and is quoted wherever a verdict is quoted',
        'limits': 'differences under about 0.06 cannot be seen, so false does not show that there is none. "Unread" is '
                  "not clean either: MV-42's readers were shown whole sections, so an unread sentence may have stood "
                  'before them as context; those are counted',
    },
    'metrics': {
        'bootstrap': {'unit': 'document', 'draws': BOOTSTRAP_DRAWS, 'seed': BOOTSTRAP_SEED},
        'mark_verdict_at': "0.50 on the 7 kept PASSING_MARKS, as OOD-01's rule says; states_own_conclusion and all "
                           "8 trained marks stand beside it at 0.50 and at the bundle's own thresholds",
        'mv90_error_bars': {'role': ROLE_ERROR_BAR, 'marks': MARK_ERROR_BAR, 'read_by_a_verdict': False},
        'role_cutoff': "coverage and accepted error at the bundle's frozen role_accept_tau = 0.7301686230853879 "
                       '(T = 1.7187544612595582), with document intervals; nested error_accepted = 10.32 % (0.1032) '
                       'in MV-135 calibration, and E = 0.0781 on 40 public OOD-01 documents in MV-141 (PR #1735)',
        'calibration': "NLL and ECE with and without the bundle's temperatures, which were fitted on MV-135's "
                       'out-of-fold models',
    },
    'verdict_rules': {
        **{k: ood.VERDICT_RULES[k] for k in KEPT_RULES},
        'before_them': [
            'isolation_violated: unless 29 documents and 0 overlap in documents, sections and units, 0 I9 violations',
            'reference_incomplete: unless both readers answered at least 0.95 of the planned sentences',
            f'underpowered: unless primary, that is every planned sentence, has at least {MIN_AGREED_ROLES} sentences '
            'with an agreed role'],
        'fail_closed': 'None, NaN, infinity, a boolean or text in place of a number gives the lowest branch',
        'names': "the values are OOD-01's own words; test_half is the same private corpus, not another domain",
    },
    'one_shot': {
        'marker': 'opened.json is written before the first read; a crash after it is a spent shot',
        'before_the_marker': 'preflight and open make the same checks: the freeze, the bundle and its cutoff, free '
                             'disk space, the gateway key and both readers offered, the training venv loading the '
                             'bundle and scoring an invented sentence, the training-unit digest in both '
                             'interpreters, the number of documents, the overlap with the training documents, the '
                             'MV-42 pin and sets, and the raw bytes of the text store',
        'reader': 'the text is read once, by the process that wrote the marker, and the reader checks lock, folder and '
                  'marker itself',
        'left_out_caution': f'more than {LEFT_OUT_CAUTION:.0%} of the sections left out, for any reason, or a document '
                            'without a section, cannot be known before the marker, since it depends on the text. Both '
                            'are counted and stand in the result as cautions; no verdict reads them',
        'after_a_crash_in_open': 'nothing can be finished: run/open.json is missing and the corpus is not read again',
        'after_a_crash_later': 'predict, label and evaluate can be finished from the files in run/ without the corpus',
        'refusals_still_possible_after_the_marker': [
            {'stage': 'open', 'refusal': 'the store cannot be parsed, or lacks the text of a sentence it lists',
             'why_not_earlier': 'finding out means reading test_half. The bytes are pinned, and MV-40 read every '
                                'section of this order through the same function'},
            {'stage': 'open', 'refusal': 'no section is left to plan from',
             'why_not_earlier': 'it depends on the text. There is then nothing to evaluate. The same tokenizer has '
                                'just read every training section'},
            {'stage': 'open', 'refusal': 'the machine, the process or the disk fails',
             'why_not_earlier': 'free space is checked before; the rest cannot be'},
            {'stage': 'predict', 'refusal': 'no section has finite probabilities, or a unit equals a training unit',
             'why_not_earlier': 'the first depends on the text; an invented sentence is scored before. The second '
                                'cannot happen, since open has left such sections out, and stays as the assertion the '
                                'row asks for'},
            {'stage': 'label', 'refusal': 'labelling stays unfinished while the gateway is away',
             'why_not_earlier': 'an outage can come at any time. Nothing is lost: the stage is run again'},
            {'stage': 'evaluate', 'refusal': 'labelling has not finished',
             'why_not_earlier': 'only an outage or a stopped pass leaves a chunk open; every chunk is answered or '
                                f'failed after {MAX_ATTEMPTS} counted attempts'},
            {'stage': 'all later stages', 'refusal': 'the authorization, the tree, a pinned file or a stored file has '
                                                     'changed',
             'why_not_earlier': 'it happens afterwards. Nothing is lost: the stage runs again once that is undone'}],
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
        'mv135_bundle': MOVES / 'mv135p-r313/bundle', 'mv135p': MOVES / 'mv135p-r313', 'mv84': MOVES / 'mv84-r313',
        'mv40': MOVES / 'mv40-r313', 'mv42': MOVES / 'mv42-r313', 'mv33': MOVES / 'mv33-r313', 'corpus': OUTPUT,
        'tracked': REPO})
    expected_sha256: dict | None = None
    bundle_sha256: str = BUNDLE_SHA256
    expected_training_docs: int = mv122.EXPECTED_DISCOVERY_DOCS


PRODUCTION = Inputs(expected_sha256=EXPECTED_SHA256)


def build_d161_scheme() -> dict:
    """Frozen D-161 scheme: 8 roles in wording M (MV-127) + 7 kept D-112 v3 marks + states_own_conclusion (MV-128)."""
    d159.wording_hashes()
    arm_m = d159.arms()['M']
    return {'other': arm_m['other'], 'roles': arm_m['roles'], 'marks': [*d132.seven_marks(), d135.OWN_CONCLUSION]}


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
            f'n=$(/work/gpuqueue/bin/gq status | grep -cE "{pattern}"); '
            'if [ "$n" = 1 ]; then . /work/gpuqueue/.env; '
            'printf "header = \\"Authorization: Bearer %s\\"\\n" "$LLAMASWAP_API_KEY" | '
            'curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$GQ_MODEL" || echo "unload failed"; '
            'else echo "left loaded: $n leases name the model"; fi; exit $rc\'')
    return {
        'verify_freeze': head(['cpu:2'], '3m', 'verify-freeze') + f'{gate} verify-freeze',
        'preflight': head(['cpu:2'], '10m', 'preflight') + f'{gate} preflight',
        'open': head(['cpu:2'], '15m', 'open') + f'{gate} open',
        'predict': head(['gpu.3090:1', 'cpu:4'], '10m', 'predict')
        + f'{env(4, mv122.TRAIN_PYTHON, offline)} predict',
        'label_A': labelling('A', '50m'),
        'label_B': labelling('B', '2h'),
        'evaluate': head(['cpu:2'], '10m', 'evaluate') + f'{gate} evaluate',
    }


def _freeze_body(inputs: Inputs, out: Path) -> dict:
    return {
        'gate': GATE, 'row': ROW, 'decision': 'D-172', 'provisional': True, 'not_a_gate_pass': True,
        'version': VERSION, 'supersedes_freeze_sha256': SUPERSEDES, 'output_folder': str(Path(out).resolve()),
        'disclaimer': DISCLAIMER, **STEP1_COUNTERS, 'spec': SPEC, 'bundle_sha256': inputs.bundle_sha256,
        'step2_precondition': f'the operator authorizes it: {AUTHORIZATION} at HEAD and at origin/main, with this '
                              f'freeze hash and the decision; its heading at origin/main holds "{RULING_WORDS}" '
                              f'and a line reads "- {AUTHORIZING_SENTENCE.format("<sha256>")}", outside code, '
                              'comments and quotes. Deleting the file on origin/main withdraws the authorization',
        'step2_commands': step2_commands(), 'code_sha256': _code_hashes(), 'upstream_sha256': verify_inputs(inputs),
    }


def freeze(inputs: Inputs = PRODUCTION, *, out: Path = OUT, record_path: Path = RECORD) -> dict:
    out = mts._check_private_out(out)
    if out.exists() and {p.name for p in out.iterdir()} - {'freeze.json'}:
        raise SystemExit('refused: the output folder already holds files other than freeze.json')
    body = _freeze_body(inputs, out)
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
    now = json.loads(json.dumps(_freeze_body(inputs, out), allow_nan=False))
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

def _lock_root() -> Path:
    """The lock is looked up in the repository this module stands in, and nowhere else."""
    return REPO


def _git(*args) -> bytes | None:
    """Output of a git command in that repository, whatever GIT_DIR and its like say; None if it fails."""
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    got = subprocess.run(['git', '--no-replace-objects', '-C', str(_lock_root()), *args], capture_output=True,
                         env=env, check=False)
    return got.stdout if got.returncode == 0 else None


_FENCE = re.compile(r'((?:[ \t>]|[-*+][ \t]|\d+[.)][ \t])*)(`{3,}|~{3,})(.*)')


def _plain_lines(text: str) -> list:
    """The lines of a Markdown file outside code fences and HTML comments. In doubt a line counts as inside."""
    out, fence, comment = [], None, False
    for line in re.split(r'\r\n?|\n', text):
        got = _FENCE.fullmatch(line.expandtabs(4))
        if fence:
            # it closes with the same sign, at least as many, nothing after them, and where the opening line had them
            if got and got[2][0] == fence[2][0] and len(got[2]) >= len(fence[2]) and not got[3].strip() \
                    and not got[1].strip(' \t>') and ('>' in got[1]) == ('>' in fence[1]) \
                    and 0 <= len(got[1]) - len(fence[1]) <= 3:
                fence = None
        elif comment or '<!--' in line:
            comment = '-->' not in line.rpartition('<!--')[2]
        elif got and not (got[2][0] == '`' and '`' in got[3]):
            fence = got
        else:
            out.append(line)
    return out


def authorization(freeze_sha256: str) -> dict:
    """The operator's authorization, or a refusal. It counts as it stands at HEAD and at the local origin/main; the
    working copy does not, and the decision it names is read at origin/main. The sentence must be a bullet at the left
    margin, which no block quote and no indented code can hold."""
    raw = _git('show', f'HEAD:{AUTHORIZATION}')
    if raw is None:
        raise SystemExit(f'refused: Step 2 is the operator\'s alone and {AUTHORIZATION} is not at HEAD')
    if _git('show', f'refs/remotes/origin/main:{AUTHORIZATION}') != raw:
        raise SystemExit(f'refused: {AUTHORIZATION} does not stand at origin/main as it does at HEAD')
    try:
        held = json.loads(raw)
    except ValueError:
        held = None
    if not isinstance(held, dict) or held.get('row') != ROW or held.get('authorizes') != 'step2':
        raise SystemExit('refused: the authorization does not say that it authorizes step2 of MV-123')
    if held.get('freeze_sha256') != freeze_sha256:
        raise SystemExit('refused: the authorization names another freeze')
    decision = held.get('decision')
    text = (_git('show', f'refs/remotes/origin/main:{DECISIONS}') or b'').decode('utf-8', 'replace')
    named, sections = isinstance(decision, str) and re.fullmatch(r'D-\d+', decision), []
    for line in _plain_lines(text):
        if re.match(r' {0,3}##?\s', line):
            sections.append([])
        if sections:
            sections[-1].append(line)
    sections = [its for its in sections if named and its[0].startswith(f'## {decision} ')]
    sentence = f'- {AUTHORIZING_SENTENCE.format(freeze_sha256)}'
    if len(sections) != 1 or RULING_WORDS not in sections[0][0] or sentence not in map(str.rstrip, sections[0]):
        raise SystemExit(f'refused: the decision it names does not stand once in {DECISIONS} at origin/main with '
                         f'"{RULING_WORDS}" in its heading and the line "{sentence}" outside code, comments and quotes')
    return {'decision': decision, 'authorization_sha256': ood._sha256_bytes(raw)}


def _own_folder(out: Path) -> str:
    """SHA-256 of the freeze in ``out``, if that is the folder the freeze names."""
    path = Path(out) / 'freeze.json'
    if not path.is_file():
        raise SystemExit('refused: freeze.json is missing')
    if mtm._load_json(path, 'freeze.json').get('output_folder') != str(Path(out).resolve()):
        raise SystemExit('refused: this is not the output folder that the freeze names')
    return mtm._sha256_file(path)


def _bundle(inputs: Inputs) -> tuple:
    folder = Path(inputs.dirs['mv135_bundle'])
    bundle = prod.load_bundle(folder)
    manifest, calibration = bundle.manifest, bundle.calibration
    if manifest['bundle_sha256'] != inputs.bundle_sha256:
        raise SystemExit('refused: this is not the bundle that the freeze names')
    if tuple(manifest.get('heads') or ()) != HEADS:
        raise SystemExit('refused: the bundle heads do not match the 9 D-161 heads')
    if not all(bundle.heads[h]['shown'] for h in HEADS):
        raise SystemExit('refused: not all 9 bundle heads are marked shown')
    if calibration['role_accept_tau'] is None:
        raise SystemExit("refused: the bundle's role cutoff is null")
    return folder, manifest, calibration


def _frozen(inputs: Inputs, out: Path, record_path: Path) -> SimpleNamespace:
    """The freeze checked and the bundle loaded. No lock: neither touches test_half."""
    out, digest = Path(out), _own_folder(out)
    verify_freeze(inputs, out=out, record_path=record_path, allow_step2=True)
    folder, manifest, calibration = _bundle(inputs)
    return SimpleNamespace(out=out, run=out / 'run', marker=out / 'opened.json', digest=digest, bundle=folder,
                           manifest=manifest, calibration=calibration)


def _start(inputs: Inputs, out: Path, record_path: Path, *, first: bool = False) -> SimpleNamespace:
    """Every Step 2 stage begins here: the folder, the lock, the marker, the freeze and the bundle, in this order."""
    out, digest = Path(out), _own_folder(out)
    allowed = authorization(digest)
    marker, run = out / 'opened.json', out / 'run'
    if _git('status', '--porcelain', '--untracked-files=no') != b'':
        raise SystemExit('refused: tracked files differ from HEAD')
    tree = (_git('rev-parse', 'HEAD^{tree}') or b'').decode().strip()
    if first:
        if os.path.lexists(marker) or os.path.lexists(run):
            raise SystemExit('refused: the one shot is spent, test_half was opened before')
    else:
        if not marker.is_file():
            raise SystemExit('refused: test_half has not been opened')
        held = mtm._load_json(marker, 'opened.json')
        if held.get('freeze_sha256') != digest or held.get('tree') != tree:
            raise SystemExit('refused: the marker belongs to another attempt (freeze or tree differs)')
        if not (run / 'open.json').is_file():
            raise SystemExit('refused: the shot is spent and `open` stored nothing to go on from')
    at = _frozen(inputs, out, record_path)
    at.allowed, at.tree = allowed, tree
    return at


_ATTEMPT = None  # what this process wrote into the marker, until the text has been read


def _write_marker(at: SimpleNamespace) -> None:
    global _ATTEMPT
    attempt = secrets.token_hex(16)
    text = json.dumps({'row': ROW, 'opened_at': _now(), 'freeze_sha256': at.digest, 'tree': at.tree, **at.allowed,
                       'attempt': attempt, 'lease': mts._gq_lease()}, indent=2) + '\n'
    with at.marker.open('x', encoding='utf-8') as fh:  # fails if another process was first
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    _ATTEMPT = attempt


def _allow_one_read(out: Path) -> None:
    """Called by the reader of the text itself: lock, folder, and a marker that this process wrote and has not used."""
    global _ATTEMPT
    digest = _own_folder(out)
    authorization(digest)
    marker, mine = Path(out) / 'opened.json', _ATTEMPT
    held = mtm._load_json(marker, 'opened.json') if marker.is_file() else {}
    if mine is None or held.get('attempt') != mine or held.get('freeze_sha256') != digest \
            or os.path.lexists(Path(out) / 'run'):
        raise SystemExit('refused: the text is read once, by `open`, in the process that has just written the marker')
    _ATTEMPT = None


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def _log(run: Path, **entry) -> None:
    entry = {**entry, 'at': _now(), 'lease': mts._gq_lease(), 'unpinned_modules': sorted(loaded_modules()
                                                                                        - set(CODE_FILES))}
    with (run / 'stages.jsonl').open('a', encoding='utf-8') as fh:
        # plain ASCII, since it may hold what the gateway said; a line of its own even after one left unfinished
        fh.write('\n' + json.dumps(entry, allow_nan=False) + '\n')


def _journal(path: Path) -> list:
    return ood._read_jsonl(path, path.name) if path.is_file() else []


def _cut_unfinished_line(path: Path) -> None:
    """Only for a stage's own journal, before it goes on: one process writes there at a time."""
    raw = path.read_bytes() if path.is_file() else b''
    if raw and not raw.endswith(b'\n'):
        with path.open('r+b') as fh:
            fh.truncate(raw.rfind(b'\n') + 1)


# --- everything that can be known before the marker ------------------------------------------------------------------

def _gateway_offers() -> dict:
    """The aliases under which the local gateway offers each reader. No model is loaded and no request is answered."""
    client = v3run.LocalClient()  # refuses without a key
    if not client.key:
        raise SystemExit('refused: no key for the local gateway')
    try:
        listed = {m['id'] for m in json.loads(client._request(f"{client.ep['v1']}/models", None, 60.0)[1])['data']}
    except Exception as exc:  # whatever it answered, it is no list
        raise SystemExit(f'refused: the gateway gave no list of models ({type(exc).__name__})') from None
    offered = {reader: [a for a in (f'c0.{name}', f'c2.{name}') if a in listed] for reader, name in READERS.items()}
    for reader, aliases in offered.items():
        if not aliases:
            raise SystemExit(f'refused: the gateway does not offer reader {reader}, {READERS[reader]}')
    return offered


def _training_units(inputs: Inputs, at: SimpleNamespace) -> list:
    """MV-135's training units, tokenized anew and equal to the digest it stored."""
    units = [u for its in mv122._discovery_units(mv122.Inputs(mv84_dir=Path(inputs.dirs['mv84'])), at.manifest,
                                                 at.bundle) for u in its]
    summary = mtm._load_json(Path(inputs.dirs['mv135p']) / 'checkpoint/train_summary.json', 'train_summary.json')
    if mv122._units_digest(units) != summary['reference_units_sha256']:
        raise SystemExit("refused: the rebuilt training units differ from MV-135's stored digest")
    return units


def _engine(at: SimpleNamespace, factory, device) -> tuple:
    """(engine, the bundle's model in it)"""
    shim = SimpleNamespace(
        config={'encoder': at.manifest['encoder'], 'input': at.manifest['input'],
                'training': {'dropout': at.manifest['dropout']}},
        active_heads=list(HEADS),
        head_classes={h: list(ROLE_CLASSES) if h == 'role' else list(mtm.MARK_CLASSES) for h in HEADS})
    engine = factory(shim, at.bundle, device=device)
    return engine, engine.load(at.bundle / 'model.safetensors')


def probe_bundle(inputs: Inputs = PRODUCTION, *, engine_factory=mv122.BundleEngine) -> dict:
    """Run in the training venv, on the CPU: the bundle loads, scores an invented sentence, and the training units come
    out as MV-135 stored them. Reads nothing of test_half."""
    folder, manifest, _ = _bundle(inputs)
    at = SimpleNamespace(bundle=folder, manifest=manifest)
    units = mts._tokenize_checked({'heading': None, 'n_sentences': len(INVENTED), 'paragraphs': [
        {'frame': list(INVENTED)}]}, manifest['encoder'], manifest['input'], _tokenizer(at))
    engine, net = _engine(at, engine_factory, 'cpu')
    probs = engine.probabilities(net, units)
    for h in HEADS:
        got = np.concatenate(probs[h], axis=0)
        if got.shape != (len(INVENTED), len(ROLE_CLASSES) if h == 'role' else 2) or not np.isfinite(got).all():
            raise SystemExit(f'refused: the bundle gives no finite probabilities for {h}')
    return {'reference_units_sha256': mv122._units_digest(_training_units(inputs, at)),
            'scored_sentences': len(INVENTED), 'finite': True}


def _ask_training_venv() -> dict:
    """``probe-bundle`` in the interpreter that ``predict`` will run in, with the cards hidden."""
    env = {**os.environ, 'PYTHONPATH': str(REPO), 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
           'USE_HUB_KERNELS': 'NO', 'CUDA_VISIBLE_DEVICES': ''}
    try:
        got = subprocess.run([mv122.TRAIN_PYTHON, '-m', f'experiments.{GATE}', 'probe-bundle'], cwd=REPO, env=env,
                             capture_output=True, text=True, timeout=1800, check=True)
        return json.loads(got.stdout[got.stdout.index('{'):])
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        last = (getattr(exc, 'stderr', None) or str(exc)).strip().splitlines()[-1:]
        raise SystemExit(f'refused: the training venv cannot use the bundle: {last}') from None


def _ready(inputs: Inputs, at: SimpleNamespace) -> SimpleNamespace:
    """What can be checked without the operator's word."""
    if shutil.disk_usage(at.out).free < MIN_FREE_BYTES:
        raise SystemExit('refused: less than 1 GiB is free for the output')
    offered, training = _gateway_offers(), _training_units(inputs, at)
    if _ask_training_venv().get('reference_units_sha256') != mv122._units_digest(training):
        raise SystemExit('refused: the training venv builds other training units')
    return SimpleNamespace(offered=offered, training_ids={mtm._sha256_obj(u['ids']) for u in training},
                           training_units=len(training))


def _training_keys(inputs: Inputs) -> set:
    with (Path(inputs.dirs['mv135p']) / 'inputs/table.jsonl').open(encoding='utf-8') as fh:
        keys = {(row['doc'], row['section']) for row in (json.loads(raw) for raw in fh if raw.strip())}
    if len({doc for doc, _ in keys}) != inputs.expected_training_docs:
        raise SystemExit("refused: MV-135's training table holds another number of documents than expected")
    return keys


def _order(inputs: Inputs) -> SimpleNamespace:
    """The test order, checked: ids from pinned files, no text. Only behind the lock."""
    training = _training_keys(inputs)
    order_path = Path(inputs.dirs['mv40']) / 'freeze.json'
    order = mtm._load_json(order_path, 'mv40/freeze.json')
    keys = sorted({tuple(s['section']) for s in order['test']['order']})
    docs = {doc for doc, _ in keys}
    if docs & {doc for doc, _ in training}:
        raise SystemExit("refused: test_half documents overlap MV-135's training documents")
    if len(docs) != EXPECTED_TEST_DOCS:
        raise SystemExit(f'refused: the test order names {len(docs)} documents, not {EXPECTED_TEST_DOCS}')
    mv42 = mtm._load_json(Path(inputs.dirs['mv42']) / 'freeze.json', 'mv42/freeze.json')
    if mv42['inputs_sha256']['mv40_freeze'] != mtm._sha256_file(order_path):
        raise SystemExit("refused: MV-42 drew its sets from another MV-40 freeze")
    read = [stretch for its in ct.sets_of(order).values() for stretch in its]
    mv33 = mtm._load_json(Path(inputs.dirs['mv33']) / 'freeze.json', 'mv33/freeze.json')
    return SimpleNamespace(
        keys=keys, docs=docs, section_overlap=len(set(keys) & training),
        read_sentences={(tuple(key), i) for key, start, end in read for i in range(start, end)},
        shown_sections={tuple(key) for key, _, _ in read},
        mv33_docs={s['key'][0] for s in mv33['sections']} & docs)


def preflight(inputs: Inputs = PRODUCTION, *, out: Path = OUT, record_path: Path = RECORD, text_source=None) -> dict:
    """Every check ``open`` makes before its marker. It writes nothing and can be run any number of times. The checks
    on the test order and the text store wait for the operator's word; without it ``ready`` is false."""
    at = _frozen(inputs, out, record_path)
    ready = _ready(inputs, at)
    got = {'freeze_sha256': at.digest, 'readers_offered': ready.offered, 'training_units': ready.training_units}
    try:
        _start(inputs, out, record_path, first=True)
    except SystemExit as exc:
        return {'ready': False, 'waits_for': str(exc), **got}
    chosen = _order(inputs)
    (CorpusText(out=out) if text_source is None else text_source).check()
    return {'ready': True, 'waits_for': None, **got, 'documents': len(chosen.docs), 'document_overlap': 0}


# --- open: the only stage that reads the corpus ----------------------------------------------------------------------

class CorpusText:
    """The private text as MV-40 and MV-42 read it, through the tracked record ``moves_zones_2``."""
    NAMES = ('frame.jsonl', 'membership', 'converted_sources')

    def __init__(self, root: Path = OUTPUT, out: Path = OUT):
        self.root, self.out = Path(root), Path(out)

    def check(self) -> None:
        """Raw bytes only, so that a changed store is found before the marker is written."""
        self.record = mz.load_record(None, mz.GATE_2)
        self.paths = mz.check_inputs(self.record, self.root, self.NAMES)

    def sections(self, keys: list) -> list:
        """The sections the store gives whole; the caller counts the rest."""
        _allow_one_read(self.out)
        table = mz.sections_of(mz.read_membership(self.paths['membership']))
        area_of = mz.areas_of(self.paths['frame.jsonl'])
        there = [k for k in keys if k in table]
        views = mz.section_views(self.root, self.record, table, there)
        return [{'doc': k[0], 'section': k[1], 'area': area_of[k[0]], 'use': 'main', 'heading': views[k]['heading'],
                 'domain': area_of[k[0]], 'super_domain': 'private_test_half', 'source': 'private',
                 'n_sentences': len(table[k]['sentences']),
                 'paragraphs': [{'paragraph': i, **p} for i, p in enumerate(views[k]['paragraphs'])]}
                for k in there
                if sum(len(p['frame']) for p in views[k]['paragraphs']) == len(table[k]['sentences'])]


def _tokenizer(at: SimpleNamespace):
    if at.manifest['encoder']['kind'] != 'hf':
        return None
    import tokenizers
    return tokenizers.Tokenizer.from_file(str(at.bundle / 'tokenizer.json'))


def _units(section: dict, at: SimpleNamespace, tokenizer) -> tuple:
    """(the section as the encoder takes it, None), or (None, why it is left out)."""
    try:
        return mts._tokenize_checked(section, at.manifest['encoder'], at.manifest['input'], tokenizer), None
    except (Exception, SystemExit) as exc:
        return None, 'encoder' if str(exc) in LENGTH_REFUSALS else 'tokenizer'


def _left_out_caution(n: int, sections: int) -> dict:
    return {'share_of_sections_left_out': n / sections,
            'over_10_percent_of_sections_left_out': n / sections > LEFT_OUT_CAUTION}


def _longest_role_prompt(section: dict, scheme: dict) -> int:
    """An upper bound in bytes for any role request of at most 10 sentences of this section."""
    lengths = sorted((len(s.encode('utf-8')) for p in section['paragraphs'] for s in p['frame']), reverse=True)
    return len(v3.build_role_prompt(section, (0, 1), scheme).encode('utf-8')) \
        + sum(lengths[:ood.LABEL_CHUNK_SIZE]) + 20 * ood.LABEL_CHUNK_SIZE


def _measure_prompt_budgets(sections: list, stretches: list, scheme: dict) -> dict:
    """Measure the longest D-161 role and mark prompts across all <=10-sentence sub-chunks."""
    sec_map = {(s['doc'], s['section']): s for s in sections}
    max_role_b, max_mark_b = 0, 0
    for st in stretches:
        sec = sec_map[(st['doc'], st['section'])]
        paras = [{'paragraph': p.get('paragraph', i), 'text': p.get('text') or ' '.join(p['frame']), 'frame': p['frame']}
                 for i, p in enumerate(sec['paragraphs'])]
        view = {'doc': st['doc'], 'section': st['section'], 'heading': sec.get('heading', ''),
                'paragraphs': paras, 'sentences': [s for p in paras for s in p['frame']]}
        for ch in ood._stretch_to_subchunks(st, chunk_size=ood.LABEL_CHUNK_SIZE):
            chunk = (ch['start'], ch['end'])
            max_role_b = max(max_role_b, len(v3.build_role_prompt(view, chunk, scheme).encode('utf-8')))
            for mark in scheme['marks']:
                max_mark_b = max(max_mark_b, len(v3.build_mark_prompt(view, chunk, mark).encode('utf-8')))
    return {'max_role_prompt_bytes': max_role_b, 'max_mark_prompt_bytes': max_mark_b}


def open_test_half(inputs: Inputs = PRODUCTION, *, out: Path = OUT, record_path: Path = RECORD,
                   text_source=None) -> dict:
    """Read the 29 documents once, draw the plan with OOD-01's planner and store what the later stages need."""
    at = _start(inputs, out, record_path, first=True)
    ready, chosen = _ready(inputs, at), _order(inputs)
    text = CorpusText(out=out) if text_source is None else text_source
    text.check()
    scheme, tokenizer = build_d161_scheme(), _tokenizer(at)
    _write_marker(at)

    found = text.sections(chosen.keys)
    sections, units, left_out = [], {}, Counter(unreadable=len(chosen.keys) - len(found))
    for s in found:
        its, why = _units(s, at, tokenizer) if _longest_role_prompt(s, scheme) <= MAX_ROLE_PROMPT_BYTES \
            else (None, 'length')
        if why:
            left_out[why] += 1
        elif any(mtm._sha256_obj(u['ids']) in ready.training_ids for u in its):
            left_out['training_text'] += 1
        else:
            sections.append(s)
            units[s['doc'], s['section']] = its
    if not sections:
        raise SystemExit(f'refused: no section is left to plan from, left out: {dict(left_out)}')
    stretches = ood.select_eval_stretches(sections, seed=STRETCH_SEED)
    chunks, _ = ood.select_relabel_chunks(stretches, seed=RELABEL_SEED)
    population = [{'doc': st['doc'], 'section': st['section'], 'index': i,
                   'read_by_mv42': ((st['doc'], st['section']), i) in chosen.read_sentences,
                   'section_shown_to_mv42': (st['doc'], st['section']) in chosen.shown_sections,
                   'mv33_document': st['doc'] in chosen.mv33_docs}
                  for st in stretches for i in range(st['start'], st['end'])]
    per_doc = dict.fromkeys(chosen.docs, 0)
    for row in population:
        per_doc[row['doc']] += 1
    used = {(st['doc'], st['section']) for st in stretches}
    prompts = _measure_prompt_budgets(sections, stretches, scheme)
    at.run.mkdir(mode=0o700)
    mv122._write_jsonl(at.run / 'sections.jsonl', [s for s in sections if (s['doc'], s['section']) in used])
    mv122._write_jsonl(at.run / 'units.jsonl', [units[st['doc'], st['section']] for st in stretches])
    mtm._atomic_json(at.run / 'eval_plan.json', {'stretches': stretches, 'relabel_chunks': chunks})
    mtm._atomic_json(at.run / 'population.json', population)
    unread = [r for r in population if not r['read_by_mv42']]
    summary = {
        'row': ROW, 'freeze_sha256': at.digest, 'lease': mts._gq_lease(), 'readers_offered': ready.offered,
        'files': {n: mtm._sha256_file(at.run / n)
                  for n in ('sections.jsonl', 'units.jsonl', 'eval_plan.json', 'population.json')},
        'counts': {
            'documents': len(chosen.docs), 'sections': len(chosen.keys), 'sections_left_out': left_out.total(),
            **{f'sections_left_out_for_{k}': left_out[k] for k in ('length', 'encoder', 'tokenizer',
                                                                              'training_text')},
            'sections_unreadable': left_out['unreadable'],
            'stretches': len(stretches), 'planned_sentences': len(population),
            'relabel_sentences': sum(c['n_sentences'] for c in chunks),
            'read_by_mv42_sentences': len(population) - len(unread), 'unread_by_mv42_sentences': len(unread),
            'unread_in_sections_shown_to_mv42': sum(r['section_shown_to_mv42'] for r in unread),
            'documents_short_of_84': sum(n < ood.TARGET_SENTS_PER_DOC for n in per_doc.values()),
            'documents_without_a_sentence': sum(n == 0 for n in per_doc.values()),
            'mv33_documents': len(chosen.mv33_docs),
            'longest_role_prompt_bytes': prompts['max_role_prompt_bytes'],
            'longest_mark_prompt_bytes': prompts['max_mark_prompt_bytes']},
        'cautions': {**_left_out_caution(left_out.total(), len(chosen.keys)),
                     'documents_without_a_section': len(chosen.docs - {s['doc'] for s in sections})},
        'isolation': {'document_overlap': 0, 'section_overlap': chosen.section_overlap},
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
    return sorted(p.name for p in run.iterdir() if p.name.startswith(('labels_', 'relabel_', 'table_')))


def predict(inputs: Inputs = PRODUCTION, *, out: Path = OUT, record_path: Path = RECORD,
            engine_factory=mv122.BundleEngine, device=None) -> dict:
    """Score the planned sentences with the bundle, each in its whole section, before any reference label exists."""
    at = _start(inputs, out, record_path)
    folder = at.run / 'predictions'
    if folder.exists():
        raise SystemExit('refused: predictions exist, and no stage will overwrite its output')
    if _label_files(at.run):
        raise SystemExit('refused: a reference label of test_half exists, so predictions can no longer come first')
    plan = _stored(at.run)[1]
    units = ood._read_jsonl(at.run / 'units.jsonl', 'units.jsonl')  # one list of units for each planned stretch
    training = _training_units(inputs, at)
    seen = {mtm._sha256_obj(u['ids']) for u in training}
    shared = sum(mtm._sha256_obj(u['ids']) in seen for its in units for u in its)
    if shared:  # `open` has left such sections out
        raise SystemExit(f'refused: {shared} unit(s) of test_half equal a training unit of MV-135')
    engine, net = _engine(at, engine_factory, device)
    kept, not_finite = {h: [] for h in HEADS}, set()
    for st, its in zip(plan['stretches'], units, strict=True):
        probs = engine.probabilities(net, its)
        for h in HEADS:
            whole = np.concatenate(probs[h], axis=0)
            if not np.isfinite(whole).all():
                not_finite.add((st['doc'], st['section']))
            kept[h].append(whole[st['start']:st['end']])
    arrays = {h: np.concatenate(kept[h], axis=0) for h in HEADS}
    left_out = np.array([(st['doc'], st['section']) in not_finite for st in plan['stretches']
                         for _ in range(st['start'], st['end'])], dtype=bool)
    n = sum(st['n_sentences'] for st in plan['stretches'])
    if any(len(a) != n for a in (left_out, *arrays.values())):
        raise SystemExit('refused: a prediction is missing')
    if left_out.all():
        raise SystemExit('refused: no section is left that has finite probabilities')
    part = at.run / 'predictions.part'
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir()
    np.savez(part / 'predictions.npz', **arrays, left_out=left_out)
    opened = mtm._load_json(at.run / 'open.json', 'open.json')
    meta = {
        'row': ROW, 'freeze_sha256': at.digest, 'bundle_sha256': at.manifest['bundle_sha256'], 'n_sentences': n,
        'sections_left_out': len(not_finite), 'sentences_left_out': int(left_out.sum()),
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

def _chunks(plan: dict, stage: str) -> list:
    return plan['relabel_chunks'] if stage == 'relabel' else \
        [c for st in plan['stretches'] for c in ood._stretch_to_subchunks(st)]


def _standing(run: Path, stage: str, reader: str, plan: dict) -> dict:
    """{chunk id: (state, reason)}: ``answered``, ``failed`` for good, or ``open``, that is still to be asked.

    The journal alone decides, so a pass that was killed loses nothing. A failure counts unless its error says that the
    control question after it was not answered."""
    answered, failures, reason = set(), Counter(), {}
    for r in _journal(run / f'{JOURNALS[stage]}_{reader}.jsonl'):
        if r['status'] == 'ok':
            answered.add(r['chunk_id'])
        else:
            reason[r['chunk_id']] = r.get('error') or 'no full answer in the reply'
            failures[r['chunk_id']] += _counts(r)
    out = {}
    for c in _chunks(plan, stage):
        c = c['chunk_id']
        out[c] = ('answered', None) if c in answered else \
            ('failed' if failures[c] >= MAX_ATTEMPTS else 'open', reason.get(c))
    return out


def _counts(row: dict) -> bool:
    return not (row.get('error') or '').endswith(SILENT)


def _count(standing: dict, state: str) -> int:
    return sum(s == state for s, _ in standing.values())


def _start_labels(inputs, out, record_path, stage, reader, model) -> SimpleNamespace:
    if reader not in READERS:
        raise SystemExit('refused: reader must be A or B')
    if not isinstance(model, str) or not re.fullmatch(rf'c[02]\.{re.escape(READERS[reader])}', model):
        raise SystemExit(f'refused: reader {reader} is {READERS[reader]} on card c0 or c2')
    at = _start(inputs, out, record_path)
    _predictions(at.run)
    at.sections, at.plan, _ = _stored(at.run)
    if (at.run / 'results.json').exists():
        raise SystemExit('refused: the evaluation has been read, no label is added after it')
    at.journal = at.run / f'{JOURNALS[stage]}_{reader}.jsonl'
    _cut_unfinished_line(at.journal)
    at.standing = _standing(at.run, stage, reader, at.plan)
    if not _count(at.standing, 'open'):
        raise SystemExit(f"refused: {stage} {reader} is complete, {_count(at.standing, 'failed')} chunk(s) failed "
                         f'{MAX_ATTEMPTS} times and stay out')
    at.before = len(_journal(at.journal))
    return at


def _failure(chunk: dict, reader: str, model: str, error: str | None) -> dict:
    return {**{k: chunk[k] for k in ('chunk_id', 'doc', 'section', 'start')}, 'reader': reader, 'model': model,
            'lease': mts._gq_lease(), 'status': 'partial', 'error': error, 'sentences': [], 'answers': []}


def _append(path: Path, row: dict) -> None:
    with path.open('a', encoding='utf-8') as fh:
        fh.write(json.dumps(row) + '\n')


def _ask(client, alias: str, prompt: str, **settings) -> tuple:
    """OOD-01's request with its retries: (reply, None) or (None, error). A request that brings no text is followed at
    once by the control question, with the same settings, and the error ends with whether that was answered."""
    def ask(words):
        try:
            reply, error = ood._chat_with_retry(client, alias, words, **settings)
            return (reply, None) if reply and reply.get('text') else (None, error or 'no text in the reply')
        except Exception as exc:  # whatever breaks a request is a failure of that request
            return None, f'crash:{type(exc).__name__}'
    reply, error = ask(prompt)
    if reply is None:
        error = f'{error}; {SILENT if ask(CONTROL_PROMPT)[0] is None else ANSWERED}'
    return reply, error


def _served(client, alias: str) -> dict:
    """What the gateway says about the model it serves under this alias, asked after it has loaded. Never raises."""
    out = {}
    for name, path in (('gateway', 'v1'), ('upstream', 'root')):
        raw = None
        try:
            url = client.ep[path] + ('/models' if name == 'gateway' else f'/upstream/{alias}/v1/models')
            raw = client._request(url, None, 60.0)[1]
            out[name] = _clean([m for m in json.loads(raw)['data']
                                if isinstance(m, dict) and (name == 'upstream' or m.get('id') == alias)])
        except Exception as exc:
            out[name] = {'not_reported': type(exc).__name__,
                         'reply': raw[:2000].decode('utf-8', 'replace') if isinstance(raw, bytes) else None}
    return out


def _end_pass(at: SimpleNamespace, stage: str, reader: str, model: str) -> dict:
    """Log the pass first, then ask what was served and log that by itself."""
    rows, standing = _journal(at.journal)[at.before:], _standing(at.run, stage, reader, at.plan)
    entry = {'stage': stage, 'reader': reader, 'model': model,
             'failures_not_counted': sum(r['status'] != 'ok' and not _counts(r) for r in rows),
             **{f'{state}_chunks': _count(standing, state) for state in ('answered', 'failed', 'open')}}
    _log(at.run, event='pass', **entry)
    _log(at.run, event='served', stage=stage, reader=reader, model=model, served=_served(v3run.LocalClient(), model))
    return entry


def _ask_parse(client, alias: str, prompt: str, parse_fn, backoff_base: float) -> tuple:
    """Ask one prompt with OOD-01's parse retries and control-question check; return (parsed, resp, error)."""
    last_resp, last_err = None, None
    for _ in range(v3run.MAX_PARSE_ATTEMPTS):
        resp, failure = _ask(
            client, alias, prompt, max_tokens=ood.LABEL_MAX_TOKENS, timeout=ood.LABEL_TIMEOUT,
            transient_exc=v3run._TransientError, max_retries=v3run.MAX_HTTP_RETRIES, backoff_base=backoff_base)
        if resp is None:
            last_err = f'transport:{failure}'
            continue
        last_resp = resp
        last_err = None
        try:
            got = parse_fn(resp['text'])
        except Exception as exc:  # a reply that breaks the pinned parser is a failure of its chunk
            last_err = f'crash:{type(exc).__name__}'
            continue
        if got is not None and all(x is not None for x in got):
            return got, last_resp, None
    return None, last_resp, last_err


def label(inputs: Inputs = PRODUCTION, *, reader: str, model: str, relabel: bool = False, out: Path = OUT,
          record_path: Path = RECORD, backoff_base: float = 1.0) -> dict:
    """One pass of frozen D-161 dual-reader labelling (arm M roles + 8 trained marks) over chunks still open."""
    stage = 'relabel' if relabel else 'label'
    at = _start_labels(inputs, out, record_path, stage, reader, model)
    scheme = build_d161_scheme()
    role_names = [r['name'] for r in scheme['roles']]
    sec_map = {(s['doc'], s['section']): s for s in at.sections}
    client = v3run.LocalClient()
    for ch in _chunks(at.plan, stage):
        if at.standing[ch['chunk_id']][0] != 'open':
            continue
        sec = sec_map[(ch['doc'], ch['section'])]
        paras = [{'paragraph': p.get('paragraph', i), 'text': p.get('text') or ' '.join(p['frame']), 'frame': p['frame']}
                 for i, p in enumerate(sec['paragraphs'])]
        view = {'doc': ch['doc'], 'section': ch['section'], 'heading': sec.get('heading', ''),
                'paragraphs': paras, 'sentences': [s for p in paras for s in p['frame']]}
        chunk = (ch['start'], ch['end'])
        n_sent = chunk[1] - chunk[0]
        if n_sent > ood.LABEL_CHUNK_SIZE:
            raise SystemExit(f"refused: sub-chunk {ch['chunk_id']} has {n_sent} sentences (> {ood.LABEL_CHUNK_SIZE})")
        role_prompt = v3.build_role_prompt(view, chunk, scheme)
        pr, last_resp, last_err = _ask_parse(
            client, model, role_prompt, lambda text: v3.parse_roles(text, n_sent, role_names), backoff_base)
        parsed_roles = [role_names[x - 1] if x > 0 else 'other' for x in pr] if pr is not None else None
        parsed_marks: dict[str, list[str]] = {}
        all_marks_ok = parsed_roles is not None
        if all_marks_ok:
            for mark in scheme['marks']:
                m_prompt = v3.build_mark_prompt(view, chunk, mark)
                pm, resp, err = _ask_parse(
                    client, model, m_prompt, lambda text: v3.parse_marks(text, n_sent), backoff_base)
                if resp is not None:
                    last_resp = resp
                last_err = err
                if pm is None:
                    all_marks_ok = False
                    break
                parsed_marks[mark['name']] = pm
        parsed_items = (
            [{'index': ch['start'] + i, 'role': parsed_roles[i],
              'marks': {m['name']: parsed_marks[m['name']][i] for m in scheme['marks']}} for i in range(n_sent)]
            if parsed_roles is not None and all_marks_ok else None)
        entry = {
            'chunk_id': ch['chunk_id'], 'stretch_id': ch['stretch_id'], 'doc': ch['doc'], 'domain': ch['domain'],
            'super_domain': ch['super_domain'], 'section': ch['section'], 'start': ch['start'], 'end': ch['end'],
            'reader': reader, 'model': model, 'lease_id': ood._active_lease_id(),
            'status': 'ok' if parsed_items is not None else 'partial', 'error': last_err,
            'finish_reason': last_resp.get('finish_reason') if last_resp else None,
            'cut': bool(last_resp.get('cut')) if last_resp else False,
            'sentences': parsed_items or [],
        }
        _append(at.journal, entry)
    return _end_pass(at, stage, reader, model)


# --- evaluate -----------------------------------------------------------------------------------------------------

def _num(x) -> float:
    """A finite number, or NaN, which no rule accepts."""
    return float(x) if mv122._num(x) else math.nan


def _clean(x):
    """JSON without NaN: a number that is not finite is null."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    return None if isinstance(x, float) and not math.isfinite(x) else x


def evaluate_verdicts(m: dict, *, floor: bool = True) -> dict:
    """Three verdicts by OOD-01's own rules, behind three conditions that replace all of them when they fail. Only
    ``unread_verdicts`` drop the floor."""
    names = ('reader_agreement_verdict', 'role_verdict', 'marks_verdict')

    def exactly(key, want):
        return mv122._int(m.get(key)) and m[key] == want
    if not (exactly('test_half_documents', EXPECTED_TEST_DOCS) and all(
            exactly(k, 0) for k in ('document_overlap', 'section_overlap', 'unit_overlap', 'i9_violations'))):
        return dict.fromkeys(names, 'isolation_violated')
    if not _num(m.get('reader_coverage')) >= ood.MIN_TEACHER_COVERAGE:
        return dict.fromkeys(names, 'reference_incomplete')
    if floor and not (mv122._int(m.get('n_agreed_roles')) and m['n_agreed_roles'] >= MIN_AGREED_ROLES):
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


def _kappa_on(mask, truth, said, classes):
    """Kappa as a function of row numbers, over those of them that ``mask`` holds."""
    def fn(idx):
        idx = idx[mask[idx]]
        return ood._cohen_kappa(truth[idx], said[idx], classes)
    return fn


def _roles(rows: list, raw: dict) -> SimpleNamespace:
    """The readers' roles ``a`` and ``b`` where ``both`` answered, and the model's against the ``agreed`` ones."""
    place = {r: i for i, r in enumerate(ROLE_CLASSES)}
    a, b = (np.array([place.get(r['role'][x], -1) for r in rows]) for x in READERS)
    return SimpleNamespace(
        a=a, b=b, both=np.array([r['teacher_complete'] for r in rows], dtype=bool), other=place['other'],
        agreed=np.array([r['agreed_role'] is not None for r in rows], dtype=bool),
        truth=np.array([place.get(r['agreed_role'], -1) for r in rows]), said=raw['role'].argmax(1), n=len(place))


def _contrast(rows: list, raw: dict, read) -> tuple:
    """(sentences MV-42 read minus those it did not, the caution). Both sides of a difference come from the same draws
    of whole documents; a draw that leaves one side empty is undefined, skipped and counted."""
    docs, at, r, out = [row['doc'] for row in rows], np.arange(len(rows)), _roles(rows, raw), {}
    for seed, name, mask, truth, said in zip(
            CONTRAST_SEEDS, ('role_kappa', 'reader_role_kappa'), (r.agreed, r.both), (r.truth, r.a), (r.said, r.b),
            strict=True):
        on_read, on_unread = (_kappa_on(mask & side, truth, said, r.n) for side in (read, ~read))
        ci = ood._cluster_bootstrap_ci(docs, lambda idx: on_read(idx) - on_unread(idx), draws=BOOTSTRAP_DRAWS,
                                       seed=seed)
        out[name] = {'read': on_read(at), 'unread': on_unread(at), 'difference': on_read(at) - on_unread(at), 'ci': ci,
                     'skipped_draws': BOOTSTRAP_DRAWS - ci['n_valid_draws'], 'seed': seed}
    lows = [_num(one['ci']['lo']) for one in out.values()]
    return out, True if any(lo > 0 for lo in lows) else None if any(map(math.isnan, lows)) else False


def _reading(rows: list, raw: dict, calibration: dict) -> dict:
    """Every figure for one population. ``rows`` and the arrays of ``raw`` are aligned."""
    n = len(rows)
    docs = [r['doc'] for r in rows]
    out = {'n_sentences': n, 'n_documents': len(set(docs))}
    if not n:
        return out
    at, roles = np.arange(n), _roles(rows, raw)
    scaled = {h: mv89.apply_temperature(raw[h], calibration['temperatures'][h]) for h in HEADS}

    def interval(fn, offset):
        return ood._cluster_bootstrap_ci(docs, fn, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED + offset)

    def figure(fn, offset):
        return fn(at), interval(fn, offset)

    def mean_on(mask, values):
        def fn(idx):
            idx = idx[mask[idx]]
            return float(values[idx].mean()) if len(idx) else math.nan
        return fn

    def fit(head, mask, truth):
        return {name: {k: v for k, v in mv89.calibration_metrics(p[head][mask], truth[mask]).items() if k != 'brier'}
                for name, p in (('raw', raw), ('with_temperature', scaled))}

    both, a, b = roles.both, roles.a, roles.b
    reader_kappa, reader_ci = figure(_kappa_on(both, a, b, roles.n), 0)
    out['readers'] = {
        'coverage': float(both.mean()), 'role_kappa': reader_kappa, 'role_kappa_ci': reader_ci,
        'outside_rate': mean_on(both, ((a == roles.other).astype(float) + (b == roles.other)) / 2)(at), 'marks': {}}

    agreed, truth = roles.agreed, roles.truth
    wrong = (roles.said != truth).astype(float)
    kappa, kappa_ci = figure(_kappa_on(agreed, truth, roles.said, roles.n), 1)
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
            got[f'kappa_{name}'], got[f'kappa_{name}_ci'] = figure(_kappa_on(use, first, values, 2), offset + more)
            got[f'error_{name}'], got[f'error_{name}_ci'] = figure(
                mean_on(use, (values != first).astype(float)), offset + more + 1)
            got[f'error_{name}_within_mv90_bar'] = bool(got[f'error_{name}'] <= MARK_ERROR_BAR)
        got['pr_auc'], got['roc_auc'] = ood._binary_pr_auc(first[use], p[use]), ood._binary_roc_auc(first[use], p[use])
        return got, fit(head, use, first)

    out['marks'] = {}
    for i, m in enumerate(MARKS):
        got, out['calibration'][m] = mark(m, [(r['marks'][m]['A'], r['marks'][m]['B']) for r in rows], 10 + 4 * i)
        out['readers']['marks'][m] = got.pop('reader_kappa')
        out['marks'][m] = {**got, 'beside': REFERENCE_FIGURES[m]}
    return out


def evaluate(inputs: Inputs = PRODUCTION, *, out: Path = OUT, record_path: Path = RECORD) -> dict:
    """Join predictions and reference once, and read the pre-registered figures and verdicts."""
    at = _start(inputs, out, record_path)
    if (at.run / 'results.json').exists():
        raise SystemExit('refused: results.json exists, and no stage will overwrite its output')
    meta = _predictions(at.run)
    _, plan, population = _stored(at.run)
    opened = mtm._load_json(at.run / 'open.json', 'open.json')
    standing = {' '.join(s): _standing(at.run, *s, plan) for s in LABEL_STAGES}
    missing = {name: _count(its, 'open') for name, its in standing.items() if _count(its, 'open')}
    if missing:
        raise SystemExit(f'refused: labelling has not finished, chunks still to be asked: {missing}')
    own = budget._private_module(ood)
    own.D112_V3_MARKS = MARKS
    table = own._build_table_compat(at.run, plan['stretches'], min_coverage=0.0)  # coverage is judged in the verdicts
    rows = ood._read_jsonl(table, 'table_compat.jsonl')
    if [(r['doc'], r['section'], r['index']) for r in rows] != [
            (p['doc'], p['section'], p['index']) for p in population] or len(rows) != meta['n_sentences']:
        raise SystemExit('refused: labels, plan and predictions are not aligned')
    with np.load(at.run / 'predictions/predictions.npz', allow_pickle=False) as held:
        raw, scored = {h: held[h] for h in HEADS}, ~held['left_out']

    read = np.array([p['read_by_mv42'] for p in population], dtype=bool)
    not_mv33 = np.array([not p['mv33_document'] for p in population], dtype=bool)
    masks = dict(zip(POPULATIONS, (scored, scored & ~read, scored & read, scored & not_mv33,
                                   scored & ~read & not_mv33), strict=True))

    def of(mask):
        return [rows[i] for i in np.flatnonzero(mask)], {h: p[mask] for h, p in raw.items()}
    readings = {name: _reading(*of(mask), at.calibration) for name, mask in masks.items()}
    contrast, higher = _contrast(*of(scored), read[scored])
    coverage = float(np.mean([r['teacher_complete'] for r in rows]))

    def metrics_of(reading):
        readers, role = reading.get('readers', {}), reading.get('role', {})
        return {
            **meta['isolation'], 'reader_coverage': coverage,
            'n_agreed_roles': role.get('n_agreed', 0), 'reader_role_kappa': readers.get('role_kappa'),
            'reader_role_kappa_ci_lo': readers.get('role_kappa_ci', {}).get('lo'),
            'outside_rate': readers.get('outside_rate'), 'role_kappa': role.get('kappa'),
            'role_kappa_ci_lo': role.get('kappa_ci', {}).get('lo'),
            'mark_kappas_050': {m: x['kappa_050'] for m, x in reading.get('marks', {}).items()}}
    metrics, unread_metrics = metrics_of(readings['primary']), metrics_of(readings['unread_by_mv42'])
    caution = {'read_sentences_score_higher': higher}  # beside each verdict, in no rule
    n_left_out = opened['counts']['sections_left_out'] + meta['sections_left_out']
    again = {x: own._evaluate_relabel(at.run, x, rows) for x in READERS}
    result = _clean({
        'row': ROW, 'disclaimer': DISCLAIMER, 'freeze_sha256': at.digest, 'bundle_sha256': at.manifest['bundle_sha256'],
        **at.allowed, 'predictions_sha256': meta['predictions_sha256'], 'table_sha256': mtm._sha256_file(table),
        'label_files_sha256': {n: mtm._sha256_file(at.run / n) for n in _label_files(at.run)},
        'failed_chunks': {name: {'chunks': _count(its, 'failed'), 'attempts_allowed': MAX_ATTEMPTS, 'reasons': dict(
            Counter(why for state, why in its.values() if state == 'failed'))} for name, its in standing.items()},
        'counts': {**opened['counts'], 'sections_left_out_for_probabilities': meta['sections_left_out'],
                   'sentences_left_out_for_probabilities': meta['sentences_left_out']},
        'cautions': {**opened['cautions'], **_left_out_caution(n_left_out, opened['counts']['sections']), **caution},
        'verdicts': {**evaluate_verdicts(metrics), **caution}, 'verdict_metrics': metrics, 'verdicts_from': 'primary',
        'unread_verdicts': {**evaluate_verdicts(unread_metrics, floor=False), **caution},
        'unread_verdict_metrics': unread_metrics, 'unread_verdicts_from': 'unread_by_mv42',
        'contrast': contrast, 'contrast_note': SPEC['contrast'], 'readings': readings,
        'populations': SPEC['populations'], 'intra_reader_relabel': again,
        'caution': POPULATIONS_DIFFER, 'lease': mts._gq_lease(), 'cloud_spend_usd': 0.0})
    mtm._atomic_json(at.run / 'results.json', result)
    _log(at.run, stage='evaluate')
    return result


# --- command line ---------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog=f'python -m experiments.{GATE}', allow_abbrev=False)
    sub = parser.add_subparsers(dest='command', required=True)
    commands = {'freeze': freeze, 'verify-freeze': verify_freeze, 'preflight': preflight,
                'probe-bundle': probe_bundle, 'open': open_test_half, 'predict': predict, 'label': label,
                'evaluate': evaluate}
    for name in commands:
        p = sub.add_parser(name, allow_abbrev=False)
        if name.startswith('label'):
            p.add_argument('--reader', choices=tuple(READERS), required=True)
            p.add_argument('--model', required=True, help='the exact id in $GQ_MODEL')
        if name == 'label':
            p.add_argument('--relabel', action='store_true')
    args = vars(parser.parse_args(argv))
    got = commands[args.pop('command')](PRODUCTION, **args)
    print(json.dumps(got, indent=2, ensure_ascii=False))
    return 0 if got.get('ready', True) else 1


if __name__ == '__main__':
    raise SystemExit(main())
