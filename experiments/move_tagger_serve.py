"""MV-60: multi-head encoder live-inference bundle, scoring/signal adapter, and hardware benchmark tool.

Caller: its own command line, unwired by design until MV-46 trains real weights and G-01/G-04 pass per I6::

    python -m experiments.move_tagger_serve export --run-dir RUN --arm ARM --fold FOLD --out BUNDLE [--mark-thresholds PATH]
    python -m experiments.move_tagger_serve score --bundle BUNDLE --sections INPUT.jsonl --out OUTPUT.jsonl [--device DEV] [--precision PREC]
    python -m experiments.move_tagger_serve bench --bundle BUNDLE --config BENCH_CONFIG.json --out OUT [--device DEV]

``export`` and ``to_signals`` run in the gate's Python (stdlib + numpy; no PyTorch required).
``score`` and ``bench`` run in the training environment (PyTorch + transformers + safetensors) under a ``gq`` lease.
No hidden defaults: every bundle field and benchmark parameter is explicit and hash-pinned.
Memory: ``score`` loads one unique checkpoint at a time and streams output JSONL atomically; ``bench`` keeps
up to ``max(ensemble_sizes)`` models warm in VRAM on the claimed device to measure live-inference latency.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
from typing import Iterable

import numpy as np

from analysis.signal_gates import SignalFlag, default_flags
from analysis.signals import Signal
from experiments import move_tagger_multi as mtm

REPO = Path(__file__).resolve().parents[1]
BUNDLE_SCHEMA = 'move-tagger-bundle/1'
BENCH_SCHEMA = 'move-tagger-bench/1'

_PRECISION_NORMALIZE = {
    'auto': 'auto',
    'bf16': 'bf16',
    'fp32': 'fp32',
    'bfloat16 autocast': 'bf16',
    '32-bit': 'fp32',
}

_BENCH_KEYS = frozenset({
    'warmup_rounds',
    'timed_rounds',
    'ensemble_sizes',
    'length_bins_tokens',
    'report_sections',
    'report_sentences',
    'reference_section_s',
    'reference_report_s',
    'precision',
    'seed',
})

_SYNTH_WORDS = (
    'kettle', 'timber', 'lantern', 'pebble', 'meadow', 'harbor', 'cedar', 'ribbon',
    'copper', 'willow', 'granite', 'canvas', 'orchard', 'compass', 'quartz', 'velvet',
    'brook', 'anvil', 'clover', 'marble', 'thistle', 'saddle', 'burlap', 'shingle',
    'sparrow', 'flannel', 'walnut', 'mortar', 'cinder', 'fennel', 'barley', 'trestle',
    'linden', 'pewter', 'garnet', 'cobalt', 'sorrel', 'wicker', 'jasper', 'tallow',
    'alder', 'brazier', 'citron', 'damask', 'ermine', 'flagon', 'gimble', 'heather',
)


# --- helpers & guards ---------------------------------------------------------------------------------------------

def _check_private_out(path: Path | str) -> Path:
    p = Path(path)
    resolved = p.resolve()
    if resolved.is_relative_to(REPO) and not resolved.is_relative_to(REPO / 'output'):
        raise SystemExit('refused: output path must lie outside tracked repository files (use output/...)')
    return p


def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(mtm.__file__).name: mtm._sha256_file(mtm.__file__),
    }


def _normalize_precision(prec: str) -> str:
    if not isinstance(prec, str) or prec not in _PRECISION_NORMALIZE:
        raise SystemExit(f'refused: unsupported precision {prec!r}')
    return _PRECISION_NORMALIZE[prec]


def _verify_hf_encoder(enc_cfg: dict) -> None:
    model_dir = Path(mtm._req(enc_cfg, 'model_dir', mtm._is_str, 'bundle.encoder'))
    if not model_dir.is_dir():
        raise SystemExit('refused: bundle.encoder.model_dir does not exist')
    fsha = mtm._req(enc_cfg, 'files_sha256', lambda x: isinstance(x, dict) and bool(x), 'bundle.encoder')
    for req_name in mtm.REQUIRED_HF_FILES:
        if req_name not in fsha:
            raise SystemExit(f'refused: bundle.encoder.files_sha256 missing {req_name}')
    for fname, digest in fsha.items():
        if not mtm._is_str(fname) or not mtm._is_str(digest):
            raise SystemExit('refused: bundle.encoder.files_sha256 has malformed entry')
        fpath = model_dir / fname
        if not fpath.is_file():
            raise SystemExit(f'refused: model file {fname} is missing')
        if mtm._sha256_file(fpath) != digest:
            raise SystemExit(f'refused: model file {fname} sha256 mismatch')
    mtm._req(enc_cfg, 'attention', mtm._is_str, 'bundle.encoder')


def _copy_atomic(src: Path, dst: Path, expected_sha256: str) -> None:
    dst.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    part = dst.with_name(dst.name + '.part')
    shutil.copyfile(src, part)
    if mtm._sha256_file(part) != expected_sha256:
        part.unlink(missing_ok=True)
        raise SystemExit(f'refused: copied weights {dst.name} sha256 mismatch')
    os.replace(part, dst)


def _plan_shim(manifest: dict, *, precision_override: str | None = None) -> SimpleNamespace:
    enc = copy.deepcopy(manifest['encoder'])
    if precision_override is not None:
        enc['precision'] = _normalize_precision(precision_override)
    else:
        enc['precision'] = _normalize_precision(enc['precision'])
    head_classes = {
        h: (list(manifest['roles']) if h == 'role' else list(mtm.MARK_CLASSES))
        for h in manifest['active_heads']
    }
    return SimpleNamespace(
        config={
            'encoder': enc,
            'input': copy.deepcopy(manifest['input']),
            'training': {'dropout': float(manifest['dropout'])},
        },
        active_heads=list(manifest['active_heads']),
        head_classes=head_classes,
    )


def _load_hf_tokenizer(enc_cfg: dict):
    if enc_cfg['kind'] != 'hf':
        return None
    import tokenizers
    return tokenizers.Tokenizer.from_file(str(Path(enc_cfg['model_dir']) / 'tokenizer.json'))


def _gq_lease() -> str | None:
    return os.environ.get('GQ_LEASE_ID') or os.environ.get('GQ_LEASE')


def _validate_threshold_value(val: object, name: str, where: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise SystemExit(f'refused: {where} threshold for {name!r} must be a finite number in (0, 1)')
    fval = float(val)
    if not math.isfinite(fval) or not (0.0 < fval < 1.0):
        raise SystemExit(f'refused: {where} threshold for {name!r} must be strictly in (0, 1) (got {val!r})')
    return fval


def _validate_mark_thresholds(raw: object, arm_heads: list[str], where: str) -> dict[str, float]:
    if not isinstance(raw, dict):
        raise SystemExit(f'refused: {where} mark_thresholds must be a JSON object mapping mark head to float')
    active_mark_heads = [h for h in arm_heads if h != 'role']
    if not active_mark_heads:
        raise SystemExit(f'refused: {where} arm has no mark heads; mark_thresholds is not applicable')
    if 'role' in raw:
        raise SystemExit(f"refused: {where} mark_thresholds must not include 'role'")
    for k in raw:
        if not mtm._is_str(k):
            raise SystemExit(f'refused: {where} mark_thresholds keys must be non-empty strings')
    missing = [h for h in active_mark_heads if h not in raw]
    extra = sorted(k for k in raw if k not in active_mark_heads)
    if missing:
        raise SystemExit(f'refused: {where} mark_thresholds missing active mark heads: {missing}')
    if extra:
        raise SystemExit(f'refused: {where} mark_thresholds has unknown mark heads: {extra}')
    return {h: _validate_threshold_value(raw[h], h, where) for h in active_mark_heads}


def extract_fold_mark_thresholds(
    calibration_results_path: Path | str,
    *,
    run_name: str,
    arm: str = 'shared',
    fold: int,
    keep_default_marks: Iterable[str] = (),
) -> dict[str, float]:
    """Extract per-mark calibrated thresholds for one fold from an MV-79 calibration_results.json.

    Caller: CLI / offline export scripts (unwired by design in product code).
    Supports both MV-79's ``runs[run_name]['marks']`` (implicitly ``arm == 'shared'``) and
    multi-arm ``runs[run_name]['arms'][arm]['marks']`` layouts.
    """
    if not mtm._is_str(run_name):
        raise SystemExit('refused: run_name must be a non-empty string')
    if not mtm._is_str(arm):
        raise SystemExit('refused: arm must be a non-empty string')
    if not mtm._is_int(fold) or fold < 0:
        raise SystemExit(f'refused: fold must be a non-negative integer (got {fold!r})')
    if isinstance(keep_default_marks, (str, bytes)):
        raise SystemExit('refused: keep_default_marks must be an iterable of mark names, not a string')
    keep_set: set[str] = set()
    for m in keep_default_marks:
        if not mtm._is_str(m):
            raise SystemExit(f'refused: keep_default_marks contains invalid mark name {m!r}')
        keep_set.add(m)

    doc = mtm._load_json(Path(calibration_results_path), 'calibration_results.json')
    if not isinstance(doc, dict):
        raise SystemExit('refused: calibration_results.json is malformed')
    runs = doc.get('runs')
    if not isinstance(runs, dict) or run_name not in runs or not isinstance(runs[run_name], dict):
        raise SystemExit(f'refused: calibration_results.json missing run {run_name!r}')
    run_obj = runs[run_name]
    if 'arms' in run_obj:
        arms_map = run_obj['arms']
        if not isinstance(arms_map, dict) or arm not in arms_map or not isinstance(arms_map[arm], dict):
            raise SystemExit(f'refused: calibration_results.json run {run_name!r} missing arm {arm!r}')
        marks = arms_map[arm].get('marks')
    else:
        if arm != 'shared':
            raise SystemExit(
                f"refused: calibration_results.json run {run_name!r} has no 'arms' mapping "
                f"and only calibrates 'shared' (got arm={arm!r})"
            )
        marks = run_obj.get('marks')

    if not isinstance(marks, dict) or not marks:
        raise SystemExit(f'refused: calibration_results.json run {run_name!r} arm {arm!r} has empty or missing marks')

    unknown_keep = sorted(m for m in keep_set if m not in marks)
    if unknown_keep:
        raise SystemExit(f'refused: keep_default_marks references unknown marks: {unknown_keep}')

    out: dict[str, float] = {}
    for mark_name, entry in marks.items():
        if not mtm._is_str(mark_name) or not isinstance(entry, dict):
            raise SystemExit(f'refused: calibration_results.json mark entry {mark_name!r} is malformed')
        ft = entry.get('fold_thresholds')
        if not isinstance(ft, dict):
            raise SystemExit(f'refused: calibration_results.json mark {mark_name!r} missing fold_thresholds')
        vals = ft.get('values')
        if not isinstance(vals, list) or not vals:
            raise SystemExit(f'refused: calibration_results.json mark {mark_name!r} missing fold_thresholds.values')
        if fold >= len(vals):
            raise SystemExit(
                f'refused: fold {fold} out of range for mark {mark_name!r} (available: 0..{len(vals) - 1})'
            )
        t_val = _validate_threshold_value(vals[fold], f'{mark_name}[fold={fold}]', 'calibration_results.json')
        out[mark_name] = 0.5 if mark_name in keep_set else t_val
    return out


# --- export & bundle verification ---------------------------------------------------------------------------------

def export(
    run_dir: Path | str,
    *,
    arm: str,
    fold: int,
    out: Path | str,
    mark_thresholds: dict[str, float] | Path | str | None = None,
) -> dict:
    """Export one verified (arm, fold) K-model ensemble from an MV-58 run directory into a private bundle."""
    run_path = Path(run_dir)
    out_path = _check_private_out(out)
    if (out_path / 'bundle.json').exists():
        raise SystemExit('refused: bundle.json already exists in output directory')

    plan_obj, plan_sha256 = mtm._planned(run_path)
    if arm not in plan_obj.arms:
        raise SystemExit(f'refused: unknown arm {arm!r} (available: {plan_obj.arms})')
    if not mtm._is_int(fold) or not (0 <= fold < plan_obj.folds):
        raise SystemExit(f'refused: fold must be within 0..{plan_obj.folds - 1}')

    a_heads = mtm.arm_heads(arm, plan_obj.active_heads)
    calibrated_thresholds: dict[str, float] | None = None
    if mark_thresholds is not None:
        raw_thr = (
            mtm._load_json(Path(mark_thresholds), 'mark_thresholds')
            if isinstance(mark_thresholds, (Path, str))
            else mark_thresholds
        )
        calibrated_thresholds = _validate_mark_thresholds(raw_thr, a_heads, 'export')

    if plan_obj.config['encoder']['kind'] == 'hf':
        _verify_hf_encoder(plan_obj.config['encoder'])

    trained_metas, per_head_records = mtm._resolve_arm_fold(
        plan_obj, run_path, plan_sha256, fold, arm, engine=None, verify_weights=True,
    )
    for meta in trained_metas:
        if not meta.get('finite'):
            raise SystemExit(
                f"refused: non-finite model in arm={arm} fold={fold} seed={meta.get('seed')}"
            )

    k_need = len(plan_obj.config['training']['seeds'])
    head_models: dict[str, list[int]] = {}
    unique_models: dict[int, dict] = {}
    unique_order: list[int] = []

    for h in a_heads:
        usable = [r for r in per_head_records[h] if mtm._is_usable(r)]
        if len(usable) < k_need:
            raise SystemExit(
                f'refused: arm={arm} fold={fold} head={h} has only {len(usable)}/{k_need} non-stalled finite seeds'
            )
        kept = usable[:k_need]
        head_models[h] = [int(r['seed']) for r in kept]
        for r in kept:
            seed = int(r['seed'])
            if seed not in unique_models:
                unique_models[seed] = {
                    'seed': seed,
                    'stem': r['stem'],
                    'weights_sha256': r['weights_sha256'],
                }
                unique_order.append(seed)

    out_path.mkdir(mode=0o700, parents=True, exist_ok=True)
    models_manifest = []
    fold_dir = run_path / f'fold-{fold}'
    for seed in unique_order:
        rec = unique_models[seed]
        rel_file = f"models/{rec['stem']}.safetensors"
        src = fold_dir / f"{rec['stem']}.safetensors"
        dst = out_path / rel_file
        _copy_atomic(src, dst, rec['weights_sha256'])
        models_manifest.append({
            'seed': seed,
            'file': rel_file,
            'weights_sha256': rec['weights_sha256'],
        })

    manifest = {
        'schema': BUNDLE_SCHEMA,
        'source_plan_sha256': plan_sha256,
        'encoder': copy.deepcopy(plan_obj.config['encoder']),
        'input': copy.deepcopy(plan_obj.config['input']),
        'dropout': float(plan_obj.config['training']['dropout']),
        'roles': list(plan_obj.roles),
        'active_heads': list(plan_obj.active_heads),
        'arm_heads': list(a_heads),
        'skip_marks': list(plan_obj.skip_marks),
        'arm': arm,
        'fold': int(fold),
        'models': models_manifest,
        'head_models': head_models,
        'code_sha256': _code_hashes(),
    }
    if calibrated_thresholds is not None:
        manifest['mark_thresholds'] = calibrated_thresholds
        manifest['mark_threshold_op'] = '>='
    manifest['bundle_sha256'] = mtm._sha256_obj(manifest)
    mtm._atomic_json(out_path / 'bundle.json', manifest)
    summary = {
        'bundle_sha256': manifest['bundle_sha256'],
        'bundle_dir': str(out_path.resolve()),
        'arm': arm,
        'fold': int(fold),
        'arm_heads': list(a_heads),
        'n_models': len(models_manifest),
        'head_models': head_models,
    }
    if calibrated_thresholds is not None:
        summary['mark_thresholds'] = calibrated_thresholds
    return summary


def load_bundle(bundle_dir: Path | str) -> dict:
    """Load and cryptographically verify a pinned MV-60 bundle directory."""
    bdir = Path(bundle_dir).resolve()
    manifest = mtm._load_json(bdir / 'bundle.json', 'bundle.json')
    if not isinstance(manifest, dict):
        raise SystemExit('refused: bundle.json is malformed')
    if manifest.get('schema') != BUNDLE_SCHEMA:
        raise SystemExit(f"refused: unsupported bundle schema {manifest.get('schema')!r}")

    claimed_sha = mtm._req(manifest, 'bundle_sha256', mtm._is_str, 'bundle.json')
    body = {k: v for k, v in manifest.items() if k != 'bundle_sha256'}
    if mtm._sha256_obj(body) != claimed_sha:
        raise SystemExit('refused: bundle.json bundle_sha256 mismatch')

    enc = mtm._req(manifest, 'encoder', lambda x: isinstance(x, dict), 'bundle.json')
    kind = mtm._req(enc, 'kind', lambda x: x in ('hf', 'tiny'), 'bundle.encoder')
    _normalize_precision(mtm._req(enc, 'precision', mtm._is_str, 'bundle.encoder'))
    if kind == 'hf':
        _verify_hf_encoder(enc)
    else:
        mtm._req(enc, 'vocab_size', lambda x: mtm._is_int(x) and x > 4, 'bundle.encoder')
        hs = mtm._req(enc, 'hidden_size', lambda x: mtm._is_int(x) and x > 0, 'bundle.encoder')
        mtm._req(enc, 'num_layers', lambda x: mtm._is_int(x) and x >= 1, 'bundle.encoder')
        nh = mtm._req(enc, 'num_heads', lambda x: mtm._is_int(x) and x >= 1, 'bundle.encoder')
        if hs % nh != 0:
            raise SystemExit('refused: bundle.encoder.hidden_size must be divisible by num_heads')

    inp = mtm._req(manifest, 'input', lambda x: isinstance(x, dict), 'bundle.json')
    mtm._req(inp, 'max_tokens', lambda x: mtm._is_int(x) and x > 4, 'bundle.input')
    mtm._req(inp, 'include_heading_and_para_marks', mtm._is_bool, 'bundle.input')
    mtm._req(manifest, 'dropout', lambda x: mtm._is_num(x) and 0 <= x < 1, 'bundle.json')

    roles = mtm._req(manifest, 'roles', lambda x: isinstance(x, list) and len(x) >= 2 and all(mtm._is_str(r) for r in x),
                     'bundle.json')
    if 'other' not in roles or len(set(roles)) != len(roles):
        raise SystemExit('refused: bundle.json roles malformed')
    active_heads = mtm._req(
        manifest, 'active_heads', lambda x: isinstance(x, list) and bool(x) and all(mtm._is_str(h) for h in x),
        'bundle.json',
    )
    arm = mtm._req(manifest, 'arm', mtm._is_str, 'bundle.json')
    expected_arm_heads = mtm.arm_heads(arm, active_heads)
    arm_heads = mtm._req(manifest, 'arm_heads', lambda x: isinstance(x, list) and x == expected_arm_heads,
                         'bundle.json')
    mtm._req(manifest, 'skip_marks', lambda x: isinstance(x, list) and all(mtm._is_str(m) for m in x), 'bundle.json')
    mtm._req(manifest, 'fold', lambda x: mtm._is_int(x) and x >= 0, 'bundle.json')

    models = mtm._req(manifest, 'models', lambda x: isinstance(x, list) and bool(x), 'bundle.json')
    seed_set = set()
    for m in models:
        seed = mtm._req(m, 'seed', lambda x: mtm._is_int(x) and x >= 0, 'bundle.models')
        rel = mtm._req(m, 'file', mtm._is_str, 'bundle.models')
        wsha = mtm._req(m, 'weights_sha256', mtm._is_str, 'bundle.models')
        if seed in seed_set:
            raise SystemExit(f'refused: duplicate model seed {seed} in bundle.json')
        seed_set.add(seed)
        mpath = (bdir / rel).resolve()
        if not mpath.is_relative_to(bdir):
            raise SystemExit(f'refused: model file {rel!r} escapes bundle directory')
        if not mpath.is_file():
            raise SystemExit(f'refused: bundle model file {rel} is missing')
        if mtm._sha256_file(mpath) != wsha:
            raise SystemExit(f'refused: bundle model file {rel} sha256 mismatch')

    head_models = mtm._req(manifest, 'head_models', lambda x: isinstance(x, dict), 'bundle.json')
    if set(head_models) != set(arm_heads):
        raise SystemExit('refused: bundle.json head_models keys must match arm_heads')
    for h, seeds in head_models.items():
        if not isinstance(seeds, list) or not seeds or not all(mtm._is_int(s) for s in seeds):
            raise SystemExit(f'refused: bundle.json head_models[{h!r}] is malformed')
        if len(set(seeds)) != len(seeds) or not set(seeds) <= seed_set:
            raise SystemExit(f'refused: bundle.json head_models[{h!r}] references unknown or duplicate seeds')

    has_thr = 'mark_thresholds' in manifest
    has_op = 'mark_threshold_op' in manifest
    if has_thr != has_op:
        raise SystemExit('refused: bundle.json must include both mark_thresholds and mark_threshold_op or neither')
    if has_thr:
        if manifest['mark_threshold_op'] != '>=':
            raise SystemExit(f"refused: unsupported bundle.json mark_threshold_op {manifest['mark_threshold_op']!r}")
        _validate_mark_thresholds(manifest['mark_thresholds'], arm_heads, 'bundle.json')

    return manifest


# --- scoring ------------------------------------------------------------------------------------------------------

def _read_input_sections(path: Path | str) -> list[dict]:
    p = Path(path)
    if not p.is_file():
        raise SystemExit('refused: input sections.jsonl is missing')
    by_key: dict[tuple[str, str], dict] = {}
    order: list[tuple[str, str]] = []
    with p.open('r', encoding='utf-8') as fh:
        for i, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            obj = json.loads(raw, object_pairs_hook=mtm._once(f'sections.jsonl line {i}'))
            doc = mtm._req(obj, 'doc', mtm._is_str, f'sections line {i}')
            sec = mtm._req(obj, 'section', mtm._is_str, f'sections line {i}')
            paras = mtm._req(obj, 'paragraphs', lambda x: isinstance(x, list) and bool(x), f'sections line {i}')
            for para in paras:
                if not isinstance(para, dict):
                    raise SystemExit(f'refused: sections line {i} paragraph is malformed')
                mtm._req(para, 'frame', lambda f: isinstance(f, list) and all(mtm._is_str(s) for s in f),
                         f'sections line {i} paragraph')
            heading = obj.get('heading')
            if heading is not None and not isinstance(heading, str):
                raise SystemExit(f'refused: sections line {i} heading must be string or null')
            key = (doc, sec)
            canon = mtm._sha256_obj([heading, [p['frame'] for p in paras]])
            if key in by_key:
                if by_key[key]['_canon'] != canon:
                    raise SystemExit('refused: duplicate section in input differs in heading or paragraphs')
                continue
            by_key[key] = {
                'doc': doc,
                'section': sec,
                'heading': heading,
                'paragraphs': paras,
                'n_sentences': sum(len(para['frame']) for para in paras),
                '_canon': canon,
            }
            order.append(key)
    if not order:
        raise SystemExit('refused: input sections.jsonl is empty')
    return [by_key[k] for k in order]


def _tokenize_checked(sec: dict, enc_cfg: dict, inp_cfg: dict, hf_tokenizer=None) -> list[dict]:
    units = mtm.tokenize_section(sec, enc_cfg, inp_cfg, hf_tokenizer)
    expected = sec['n_sentences']
    cursor = 0
    for u in units:
        la, lb = u['local_span']
        if la != cursor or lb - la != len(u['marks']):
            raise SystemExit('refused: tokenized chunk spans are misaligned')
        cursor = lb
    if cursor != expected:
        raise SystemExit(f'refused: tokenized sentence count {cursor} != expected {expected}')
    return units


def score(
    bundle_dir: Path | str,
    sections_path: Path | str,
    out_path: Path | str,
    *,
    device: str | None = None,
    precision: str | None = None,
    engine=None,
) -> dict:
    """Score arbitrary sections with a pinned MV-60 bundle and stream per-sentence JSONL atomically."""
    out_file = _check_private_out(out_path)
    bdir = Path(bundle_dir).resolve()
    manifest = load_bundle(bdir)
    sections = _read_input_sections(sections_path)
    hf_tokenizer = _load_hf_tokenizer(manifest['encoder'])

    began = time.perf_counter()
    all_units: list[dict] = []
    sec_meta: list[dict] = []
    total_sents = 0
    for sec in sections:
        units = _tokenize_checked(sec, manifest['encoder'], manifest['input'], hf_tokenizer)
        start = total_sents
        total_sents += sec['n_sentences']
        sec_meta.append({
            'doc': sec['doc'],
            'section': sec['section'],
            'start': start,
            'n_sentences': sec['n_sentences'],
            'n_chunks': len(units),
        })
        for u in units:
            la, lb = u['local_span']
            all_units.append({
                'ids': u['ids'],
                'marks': u['marks'],
                'span': (start + la, start + lb),
            })

    plan_shim = _plan_shim(manifest, precision_override=precision)
    eng = engine if engine is not None else mtm.TorchEngine(plan_shim, device=device)

    arm_heads = list(manifest['arm_heads'])
    head_models = manifest['head_models']
    roles = list(manifest['roles'])
    mark_heads = [h for h in arm_heads if h != 'role']

    sums = {
        h: np.zeros((total_sents, len(plan_shim.head_classes[h])), dtype=np.float64)
        for h in arm_heads
    }

    # Stream one unique checkpoint at a time so each file is loaded once and VRAM stays bounded to 1 model
    for m in manifest['models']:
        seed = m['seed']
        heads_using = [h for h in arm_heads if seed in head_models[h]]
        if not heads_using:
            continue
        net = eng.load(bdir / m['file'])
        try:
            probs_map = eng.probabilities(net, all_units)
        finally:
            del net
            mtm._release_memory(eng)
        for h in heads_using:
            if h not in probs_map or len(probs_map[h]) != len(all_units):
                raise SystemExit(f'refused: engine returned malformed probabilities for head {h!r}')
            for u, p in zip(all_units, probs_map[h], strict=True):
                arr = np.asarray(p, dtype=np.float64)
                if not np.all(np.isfinite(arr)):
                    raise SystemExit(f'refused: non-finite probabilities for head {h!r} seed {seed}')
                a, b = u['span']
                sums[h][a:b] += arr

    avg_probs = {}
    for h in arm_heads:
        avg = sums[h] / float(len(head_models[h]))
        if not np.all(np.isfinite(avg)):
            raise SystemExit(f'refused: non-finite averaged probabilities for head {h!r}')
        avg_probs[h] = avg

    out_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    part_file = out_file.with_name(out_file.name + '.part')
    n_models = len(manifest['models'])
    mark_thresholds = manifest.get('mark_thresholds')
    with part_file.open('w', encoding='utf-8') as fh:
        for sm in sec_meta:
            doc = sm['doc']
            sec_name = sm['section']
            n_chunks = sm['n_chunks']
            start = sm['start']
            for local_i in range(sm['n_sentences']):
                g = start + local_i
                if 'role' in avg_probs:
                    r_row = avg_probs['role'][g]
                    best_i = int(r_row.argmax())
                    role_out = {
                        'label': roles[best_i],
                        'confidence': float(r_row[best_i]),
                        'probs': {cname: float(r_row[ci]) for ci, cname in enumerate(roles)},
                    }
                else:
                    role_out = None
                marks_out = {}
                for mh in mark_heads:
                    p_yes = float(avg_probs[mh][g, 1])
                    if mark_thresholds is not None:
                        thr = float(mark_thresholds[mh])
                        marks_out[mh] = {
                            'p': p_yes,
                            'positive': bool(p_yes >= thr),
                            'threshold': thr,
                        }
                    else:
                        marks_out[mh] = {
                            'p': p_yes,
                            'positive': bool(p_yes > 0.5),
                        }
                rec = {
                    'doc': doc,
                    'section': sec_name,
                    'sentence': local_i,
                    'role': role_out,
                    'marks': marks_out,
                    'n_chunks': n_chunks,
                    'n_models': n_models,
                }
                fh.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + '\n')
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(part_file, out_file)

    return {
        'bundle_sha256': manifest['bundle_sha256'],
        'out': str(out_file.resolve()),
        'out_sha256': mtm._sha256_file(out_file),
        'sections': len(sec_meta),
        'sentences': total_sents,
        'chunks': len(all_units),
        'n_models': n_models,
        'arm_heads': arm_heads,
        'precision': getattr(eng, 'precision', None),
        'device': str(getattr(eng, 'device', device or '')),
        'card': getattr(eng, 'card', None),
        'seconds': round(time.perf_counter() - began, 4),
    }


# --- gated signal adapter (pure Python, I4/I6) --------------------------------------------------------------------

def to_signals(
    predictions: Iterable[dict],
    *,
    method_ref: str,
    layer: str = 'provisional',
    computed_at: str,
    flags: dict[str, SignalFlag] | None = None,
) -> list[Signal]:
    """Convert scored predictions with non-null role into I4-compliant Signal objects, gated by I6."""
    effective_flags = default_flags() if flags is None else flags
    if not isinstance(effective_flags, dict) or 'move' not in effective_flags:
        raise ValueError("flags must be a dict containing a SignalFlag for 'move'")
    move_flag = effective_flags['move']
    if not isinstance(move_flag, SignalFlag) or move_flag.kind != 'move' or not isinstance(move_flag.enabled, bool):
        raise TypeError("flags['move'] must be a SignalFlag for kind 'move'")

    if not move_flag.enabled:
        return []

    signals: list[Signal] = []
    for pred in predictions:
        role = pred.get('role')
        if role is None:
            continue
        signals.append(
            Signal(
                node_id=f"{pred['doc']}:{pred['section']}:{pred['sentence']}",
                level='sentence',
                kind='move',
                value=role['label'],
                confidence=float(role['confidence']),
                method_ref=method_ref,
                layer=layer,
                computed_at=computed_at,
            )
        )
    return signals


# --- hardware benchmark -------------------------------------------------------------------------------------------

def _validate_bench_config(cfg: dict, max_k: int) -> dict:
    if not isinstance(cfg, dict):
        raise SystemExit('refused: bench_config.json is malformed')
    keys = set(cfg.keys())
    missing = sorted(_BENCH_KEYS - keys)
    unknown = sorted(keys - _BENCH_KEYS)
    if missing:
        raise SystemExit(f'refused: bench_config.json missing keys: {missing}')
    if unknown:
        raise SystemExit(f'refused: bench_config.json has unknown keys: {unknown}')

    mtm._req(cfg, 'warmup_rounds', lambda x: mtm._is_int(x) and x >= 1, 'bench_config')
    mtm._req(cfg, 'timed_rounds', lambda x: mtm._is_int(x) and x >= 1, 'bench_config')
    es = mtm._req(
        cfg, 'ensemble_sizes',
        lambda x: isinstance(x, list) and bool(x) and all(mtm._is_int(k) and 1 <= k <= max_k for k in x),
        'bench_config',
    )
    if len(set(es)) != len(es):
        raise SystemExit('refused: bench_config.ensemble_sizes has duplicates')
    lb = mtm._req(
        cfg, 'length_bins_tokens',
        lambda x: isinstance(x, list) and bool(x) and all(mtm._is_int(t) and t >= 8 for t in x),
        'bench_config',
    )
    if len(set(lb)) != len(lb):
        raise SystemExit('refused: bench_config.length_bins_tokens has duplicates')
    r_sec = mtm._req(cfg, 'report_sections', lambda x: mtm._is_int(x) and x >= 1, 'bench_config')
    mtm._req(cfg, 'report_sentences', lambda x: mtm._is_int(x) and x >= r_sec, 'bench_config')
    mtm._req(cfg, 'reference_section_s', lambda x: mtm._is_num(x) and x > 0, 'bench_config')
    mtm._req(cfg, 'reference_report_s', lambda x: mtm._is_num(x) and x > 0, 'bench_config')
    _normalize_precision(mtm._req(cfg, 'precision', mtm._is_str, 'bench_config'))
    mtm._req(cfg, 'seed', lambda x: mtm._is_int(x) and x >= 0, 'bench_config')
    return cfg


def _make_synth_sentence(rng: np.random.Generator, n_words: int) -> str:
    idx = rng.integers(0, len(_SYNTH_WORDS), size=n_words)
    return ' '.join(_SYNTH_WORDS[int(i)] for i in idx)


def _synth_section_for_tokens(
    doc: str,
    section: str,
    target_tokens: int,
    rng: np.random.Generator,
    enc_cfg: dict,
    inp_cfg: dict,
    hf_tokenizer=None,
) -> dict:
    """Build a deterministic multi-paragraph invented section close to target_tokens without exceeding max_tokens per paragraph."""
    max_tokens = inp_cfg['max_tokens']
    # Keep each paragraph comfortably below max_tokens so multi-chunk sections split cleanly across paragraphs
    para_budget = max(12, min(max_tokens // 3, 320))
    sent_words = max(4, min(18, para_budget // 3))

    def _tok_len(sec_obj):
        units = mtm.tokenize_section(sec_obj, enc_cfg, inp_cfg, hf_tokenizer)
        return sum(len(u['ids']) for u in units)

    paragraphs = []
    cur_frame: list[str] = []
    cur_para_est = 0
    sec_obj = {
        'doc': doc, 'section': section, 'heading': f'Section {section}',
        'paragraphs': paragraphs,
    }

    # Grow paragraph by paragraph until we reach target_tokens
    while True:
        s = _make_synth_sentence(rng, sent_words)
        probe_sec = {
            'doc': doc, 'section': section, 'heading': None,
            'paragraphs': [{'text': s, 'frame': [s]}],
        }
        s_toks = max(2, _tok_len(probe_sec) - 1)
        if cur_frame and cur_para_est + s_toks > para_budget:
            paragraphs.append({'text': ' '.join(cur_frame), 'frame': cur_frame})
            cur_frame = []
            cur_para_est = 0
            if _tok_len(sec_obj) >= target_tokens:
                break
        cur_frame.append(s)
        cur_para_est += s_toks
        trial_paras = [*paragraphs, {'text': ' '.join(cur_frame), 'frame': cur_frame}]
        trial_sec = {
            'doc': doc, 'section': section, 'heading': sec_obj['heading'],
            'paragraphs': trial_paras,
        }
        if _tok_len(trial_sec) >= target_tokens:
            paragraphs.append({'text': ' '.join(cur_frame), 'frame': cur_frame})
            break

    sec_obj['n_sentences'] = sum(len(p['frame']) for p in paragraphs)
    return sec_obj


def _synth_report(
    n_sections: int,
    n_sentences: int,
    rng: np.random.Generator,
    inp_cfg: dict,
) -> list[dict]:
    """Build a deterministic synthetic report of n_sections sections totaling n_sentences sentences."""
    max_tokens = inp_cfg['max_tokens']
    sent_words = 22 if max_tokens >= 512 else max(4, min(10, max_tokens // 8))
    base_per_sec = n_sentences // n_sections
    rem = n_sentences % n_sections
    out = []
    for si in range(n_sections):
        k_sents = base_per_sec + (1 if si < rem else 0)
        paras = []
        # 4 sentences per paragraph keeps every paragraph well below max_tokens
        step = 4 if max_tokens >= 128 else 2
        for start in range(0, k_sents, step):
            frame = [_make_synth_sentence(rng, sent_words) for _ in range(min(step, k_sents - start))]
            paras.append({'text': ' '.join(frame), 'frame': frame})
        out.append({
            'doc': 'synth-report',
            'section': f'r{si:02d}',
            'heading': f'Report Section {si}',
            'paragraphs': paras,
            'n_sentences': k_sents,
        })
    return out


def _sync_cuda(device_str: str) -> None:
    if device_str.startswith('cuda'):
        import torch
        torch.cuda.synchronize(device_str)


def bench(
    bundle_dir: Path | str,
    config_path: Path | str,
    out_dir: Path | str,
    *,
    device: str | None = None,
    engine=None,
) -> dict:
    """Benchmark warm multi-head ensemble inference latency and peak VRAM on synthetic sections and report."""
    out_path = _check_private_out(out_dir)
    bdir = Path(bundle_dir).resolve()
    manifest = load_bundle(bdir)

    cfg_path = Path(config_path)
    cfg = mtm._load_json(cfg_path, 'bench_config.json')
    max_k = min(len(v) for v in manifest['head_models'].values())
    _validate_bench_config(cfg, max_k)

    hf_tokenizer = _load_hf_tokenizer(manifest['encoder'])
    rng = np.random.default_rng(cfg['seed'])

    bin_sections = [
        _synth_section_for_tokens(
            'synth-bins', f'bin-{target}', target, rng,
            manifest['encoder'], manifest['input'], hf_tokenizer,
        )
        for target in cfg['length_bins_tokens']
    ]
    report_secs = _synth_report(cfg['report_sections'], cfg['report_sentences'], rng, manifest['input'])

    # Pre-check tokenization of all synthetic sections and compute deterministic synthetic digest
    bin_info = []
    for target, sec in zip(cfg['length_bins_tokens'], bin_sections, strict=True):
        units = _tokenize_checked(sec, manifest['encoder'], manifest['input'], hf_tokenizer)
        bin_info.append({
            'target_tokens': target,
            'actual_tokens': sum(len(u['ids']) for u in units),
            'n_sentences': sec['n_sentences'],
            'n_chunks': len(units),
        })
    report_total_tokens = 0
    report_total_chunks = 0
    for sec in report_secs:
        units = _tokenize_checked(sec, manifest['encoder'], manifest['input'], hf_tokenizer)
        report_total_tokens += sum(len(u['ids']) for u in units)
        report_total_chunks += len(units)

    synthetic_sha256 = mtm._sha256_obj({
        'bins': [{'doc': s['doc'], 'section': s['section'], 'paragraphs': s['paragraphs']} for s in bin_sections],
        'report': [{'doc': s['doc'], 'section': s['section'], 'paragraphs': s['paragraphs']} for s in report_secs],
    })

    plan_shim = _plan_shim(manifest, precision_override=cfg['precision'])
    eng = engine if engine is not None else mtm.TorchEngine(plan_shim, device=device)
    dev_str = str(getattr(eng, 'device', device or 'cpu'))
    arm_heads = list(manifest['arm_heads'])
    head_models = manifest['head_models']
    model_file_by_seed = {m['seed']: bdir / m['file'] for m in manifest['models']}

    # Load all unique models needed for max(ensemble_sizes) once onto the device (warm live-inference VRAM)
    max_req_k = max(cfg['ensemble_sizes'])
    needed_seeds = sorted({s for h in arm_heads for s in head_models[h][:max_req_k]})

    if dev_str.startswith('cuda'):
        import torch
        torch.cuda.reset_peak_memory_stats(dev_str)

    loaded_models = {}
    try:
        for seed in needed_seeds:
            loaded_models[seed] = eng.load(model_file_by_seed[seed])

        def _score_one_section(sec: dict, k_size: int) -> None:
            units = mtm.tokenize_section(sec, manifest['encoder'], manifest['input'], hf_tokenizer)
            active_seeds = sorted({s for h in arm_heads for s in head_models[h][:k_size]})
            per_seed_probs = {s: eng.probabilities(loaded_models[s], units) for s in active_seeds}
            for h in arm_heads:
                seeds_h = head_models[h][:k_size]
                acc = None
                for s in seeds_h:
                    cat = np.concatenate(per_seed_probs[s][h], axis=0)
                    acc = cat if acc is None else (acc + cat)
                avg = acc / float(len(seeds_h))
                if not np.all(np.isfinite(avg)):
                    raise SystemExit(f'refused: non-finite probabilities during bench for head {h!r} k={k_size}')

        ensembles_out = {}
        order_rng = np.random.default_rng(cfg['seed'] + 1000)

        for k_size in cfg['ensemble_sizes']:
            # Warmup bins
            for _ in range(cfg['warmup_rounds']):
                for sec in bin_sections:
                    _score_one_section(sec, k_size)
            _sync_cuda(dev_str)

            # Timed bins
            per_bin_times = [[] for _ in bin_sections]
            for _ in range(cfg['timed_rounds']):
                perm = order_rng.permutation(len(bin_sections))
                for idx in perm:
                    i = int(idx)
                    _sync_cuda(dev_str)
                    t0 = time.perf_counter()
                    _score_one_section(bin_sections[i], k_size)
                    _sync_cuda(dev_str)
                    per_bin_times[i].append(time.perf_counter() - t0)

            bins_res = []
            for info, times in zip(bin_info, per_bin_times, strict=True):
                med = float(np.percentile(times, 50, method='linear'))
                p95 = float(np.percentile(times, 95, method='linear'))
                bins_res.append({
                    **info,
                    'rounds': len(times),
                    'median_s': round(med, 6),
                    'p95_s': round(p95, 6),
                    'min_s': round(float(min(times)), 6),
                    'max_s': round(float(max(times)), 6),
                })

            # Warmup report
            for _ in range(cfg['warmup_rounds']):
                for sec in report_secs:
                    _score_one_section(sec, k_size)
            _sync_cuda(dev_str)

            # Timed report
            report_times = []
            for _ in range(cfg['timed_rounds']):
                _sync_cuda(dev_str)
                t0 = time.perf_counter()
                for sec in report_secs:
                    _score_one_section(sec, k_size)
                _sync_cuda(dev_str)
                report_times.append(time.perf_counter() - t0)

            rep_med = float(np.percentile(report_times, 50, method='linear'))
            rep_p95 = float(np.percentile(report_times, 95, method='linear'))
            s_val = max(b['p95_s'] for b in bins_res)
            w_val = round(rep_p95, 6)
            sec_ok = bool(s_val <= cfg['reference_section_s'])
            rep_ok = bool(w_val <= cfg['reference_report_s'])

            ensembles_out[str(k_size)] = {
                'k': k_size,
                'unique_models_used': len({s for h in arm_heads for s in head_models[h][:k_size]}),
                'bins': bins_res,
                'report': {
                    'sections': len(report_secs),
                    'sentences': cfg['report_sentences'],
                    'tokens': report_total_tokens,
                    'chunks': report_total_chunks,
                    'rounds': len(report_times),
                    'median_s': round(rep_med, 6),
                    'p95_s': w_val,
                    'min_s': round(float(min(report_times)), 6),
                    'max_s': round(float(max(report_times)), 6),
                },
                'S': s_val,
                'W': w_val,
                'reference_section_s': cfg['reference_section_s'],
                'reference_report_s': cfg['reference_report_s'],
                'section_within_reference': sec_ok,
                'report_within_reference': rep_ok,
                'within_reference': bool(sec_ok and rep_ok),
            }

        if dev_str.startswith('cuda'):
            import torch
            peak_vram_mb = round(torch.cuda.max_memory_allocated(dev_str) / (1024 * 1024), 2)
        else:
            peak_vram_mb = 0.0
    finally:
        loaded_models.clear()
        mtm._release_memory(eng)

    try:
        loadavg = [round(x, 2) for x in os.getloadavg()]
    except OSError:
        loadavg = None

    results = {
        'schema': BENCH_SCHEMA,
        'row': 'MV-60',
        'bundle_sha256': manifest['bundle_sha256'],
        'config_sha256': mtm._sha256_file(cfg_path),
        'synthetic_sha256': synthetic_sha256,
        'code_sha256': _code_hashes(),
        'arm': manifest['arm'],
        'arm_heads': arm_heads,
        'roles': manifest['roles'],
        'device': dev_str,
        'card': getattr(eng, 'card', None),
        'precision': getattr(eng, 'precision', None),
        'peak_vram_mb': peak_vram_mb,
        'gq_lease': _gq_lease(),
        'loadavg': loadavg,
        'config': cfg,
        'ensembles': ensembles_out,
    }
    out_path.mkdir(mode=0o700, parents=True, exist_ok=True)
    mtm._atomic_json(out_path / 'bench_results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='MV-60: multi-head encoder live-inference bundle, score, and bench.')
    sub = parser.add_subparsers(dest='stage', required=True)

    p_exp = sub.add_parser('export')
    p_exp.add_argument('--run-dir', type=Path, required=True)
    p_exp.add_argument('--arm', type=str, required=True)
    p_exp.add_argument('--fold', type=int, required=True)
    p_exp.add_argument('--out', type=Path, required=True)
    p_exp.add_argument('--mark-thresholds', type=Path, default=None)

    p_score = sub.add_parser('score')
    p_score.add_argument('--bundle', type=Path, required=True)
    p_score.add_argument('--sections', type=Path, required=True)
    p_score.add_argument('--out', type=Path, required=True)
    p_score.add_argument('--device', type=str, default=None)
    p_score.add_argument('--precision', type=str, default=None)

    p_bench = sub.add_parser('bench')
    p_bench.add_argument('--bundle', type=Path, required=True)
    p_bench.add_argument('--config', type=Path, required=True)
    p_bench.add_argument('--out', type=Path, required=True)
    p_bench.add_argument('--device', type=str, default=None)

    args = parser.parse_args(argv)
    if args.stage == 'export':
        res = export(
            args.run_dir, arm=args.arm, fold=args.fold, out=args.out,
            mark_thresholds=args.mark_thresholds,
        )
    elif args.stage == 'score':
        res = score(args.bundle, args.sections, args.out, device=args.device, precision=args.precision)
    else:
        res = bench(args.bundle, args.config, args.out, device=args.device)
    print(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
