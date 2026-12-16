"""MV-58: multi-head encoder tool for MV-46 consuming MV-57's table.jsonl, sections.jsonl, report.json, and config.json.

Caller: its own command line, unwired by design until MV-46's freeze runs it::

    python -m experiments.move_tagger_multi plan --table FILE --sections FILE --report FILE --config FILE --out DIR
    python -m experiments.move_tagger_multi fit --out DIR [--folds 0 1 ...] [--arms shared only:role ...]
    python -m experiments.move_tagger_multi predict --out DIR
    python -m experiments.move_tagger_multi read --out DIR

``plan`` and ``read`` run in the gate's Python (stdlib + numpy + tokenizers for HF models; no torch required).
``fit`` and ``predict`` run in the training environment (PyTorch + transformers + safetensors) under a ``gq`` lease.
No hidden defaults: every hyperparameter, head list, skipped mark, loss weight, stall rule, seed list, bar, margin,
and bootstrap seed is explicit in ``config.json`` and pinned with input and code sha256s in ``plan.json``.
Memory: streams one model at a time in ``fit`` and ``predict``; section length is capped by explicit ``max_tokens``.
"""
import argparse
import contextlib
from dataclasses import dataclass
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from experiments import moves_inventory as mi

REPO = Path(__file__).resolve().parents[1]
USES = ('main', 'top-up')
MARK_CLASSES = ('no', 'yes')
MARK_ANSWERS = ('yes', 'no', 'unsure', None)
PRECISIONS = ('auto', 'bf16', 'fp32')
REQUIRED_HF_FILES = ('config.json', 'model.safetensors', 'tokenizer.json')


# --- helpers & strict validation ----------------------------------------------------------------------------------

def _sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _sha256_obj(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def _once(name):
    def hook(pairs):
        if len({k for k, _ in pairs}) < len(pairs):
            raise SystemExit(f'refused: {name} has a duplicate field in one object')
        return dict(pairs)
    return hook


def _load_json(path, name):
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f'refused: {name} is missing')
    return json.loads(p.read_bytes(), object_pairs_hook=_once(name))


def _atomic_json(path, obj):
    path = Path(path)
    part = path.with_name(path.name + '.part')
    text = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    with part.open('w', encoding='utf-8') as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(part, path)


@contextlib.contextmanager
def _fold_lock(folder):
    folder = Path(folder)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock_path = folder / '.lock'
    with lock_path.open('a+', encoding='utf-8') as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _is_str(x):
    return isinstance(x, str) and bool(x.strip())


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _is_bool(x):
    return isinstance(x, bool)


def _req(obj, key, pred, where):
    if not isinstance(obj, dict) or key not in obj or not pred(obj[key]):
        raise SystemExit(f'refused: {where}: {key} is missing or malformed')
    return obj[key]


def check_report(report):
    if not isinstance(report, dict):
        raise SystemExit('refused: report.json is malformed')
    roles = _req(report, 'roles', lambda x: isinstance(x, list) and bool(x) and all(_is_str(r) for r in x), 'report')
    marks = _req(report, 'marks', lambda x: isinstance(x, list) and all(_is_str(m) for m in x), 'report')
    if len(set(roles)) != len(roles):
        raise SystemExit('refused: report.json has duplicate roles')
    if 'other' not in roles or len(roles) < 2:
        raise SystemExit('refused: report.json roles must contain at least one named role and "other"')
    if len(set(marks)) != len(marks):
        raise SystemExit('refused: report.json has duplicate marks')
    if 'role' in marks:
        raise SystemExit('refused: report.json marks cannot be named "role"')
    if set(roles) & set(marks):
        raise SystemExit('refused: report.json roles and marks overlap')
    return roles, marks


def check_config(config, report_marks):
    if not isinstance(config, dict):
        raise SystemExit('refused: config.json is malformed')
    enc = _req(config, 'encoder', lambda x: isinstance(x, dict), 'config')
    kind = _req(enc, 'kind', lambda x: x in ('hf', 'tiny'), 'config.encoder')
    _req(enc, 'precision', lambda x: x in PRECISIONS, 'config.encoder')
    if kind == 'hf':
        model_dir = Path(_req(enc, 'model_dir', _is_str, 'config.encoder'))
        if not model_dir.is_dir():
            raise SystemExit('refused: config.encoder.model_dir does not exist')
        fsha = _req(enc, 'files_sha256', lambda x: isinstance(x, dict) and bool(x), 'config.encoder')
        for req_name in REQUIRED_HF_FILES:
            if req_name not in fsha:
                raise SystemExit(f'refused: config.encoder.files_sha256 missing {req_name}')
        for fname, digest in fsha.items():
            if not _is_str(fname) or not _is_str(digest):
                raise SystemExit('refused: config.encoder.files_sha256 has malformed entry')
            fpath = model_dir / fname
            if not fpath.is_file():
                raise SystemExit(f'refused: model file {fname} is missing')
            if _sha256_file(fpath) != digest:
                raise SystemExit(f'refused: model file {fname} sha256 mismatch')
        _req(enc, 'attention', _is_str, 'config.encoder')
    else:
        vs = _req(enc, 'vocab_size', lambda x: _is_int(x) and x > 4, 'config.encoder')
        hs = _req(enc, 'hidden_size', lambda x: _is_int(x) and x > 0, 'config.encoder')
        _req(enc, 'num_layers', lambda x: _is_int(x) and x >= 1, 'config.encoder')
        nh = _req(enc, 'num_heads', lambda x: _is_int(x) and x >= 1, 'config.encoder')
        if hs % nh != 0:
            raise SystemExit('refused: config.encoder.hidden_size must be divisible by num_heads')
        _ = vs

    inp = _req(config, 'input', lambda x: isinstance(x, dict), 'config')
    _req(inp, 'max_tokens', lambda x: _is_int(x) and x > 4, 'config.input')
    _req(inp, 'include_heading_and_para_marks', _is_bool, 'config.input')

    heads = _req(config, 'heads', lambda x: isinstance(x, dict), 'config')
    active = _req(heads, 'active', lambda x: isinstance(x, list) and bool(x) and all(_is_str(h) for h in x),
                  'config.heads')
    skip_marks = _req(heads, 'skip_marks', lambda x: isinstance(x, list) and all(_is_str(m) for m in x),
                      'config.heads')
    if len(set(active)) != len(active):
        raise SystemExit('refused: config.heads.active has duplicates')
    if len(set(skip_marks)) != len(skip_marks):
        raise SystemExit('refused: config.heads.skip_marks has duplicates')
    mark_set = set(report_marks)
    allowed = {'role'} | mark_set
    if not set(active) <= allowed:
        raise SystemExit('refused: config.heads.active names an unknown head')
    if not set(skip_marks) <= mark_set:
        raise SystemExit('refused: config.heads.skip_marks names an unknown mark')
    if set(active) & set(skip_marks):
        raise SystemExit('refused: config.heads.skip_marks overlaps with active heads')
    active_marks = set(active) - {'role'}
    if (active_marks | set(skip_marks)) != mark_set:
        raise SystemExit('refused: every mark in report.json must be in heads.active or heads.skip_marks')
    lw = _req(heads, 'loss_weights', lambda x: isinstance(x, dict), 'config.heads')
    if set(lw) != set(active) or not all(_is_num(v) and v > 0 for v in lw.values()):
        raise SystemExit('refused: config.heads.loss_weights must give a positive weight for every active head')
    mpw = heads.get('mark_pos_weights')
    if mpw is not None:
        if not isinstance(mpw, dict):
            raise SystemExit('refused: config.heads.mark_pos_weights must be a dict')
        if not set(mpw) <= active_marks:
            raise SystemExit('refused: config.heads.mark_pos_weights keys must be active binary marks')
        if not all(_is_num(v) and v > 0 for v in mpw.values()):
            raise SystemExit('refused: config.heads.mark_pos_weights values must be finite positive numbers')

    _req(config, 'top_up_in_train', _is_bool, 'config')

    arms = _req(config, 'arms', lambda x: isinstance(x, list) and bool(x) and all(_is_str(a) for a in x), 'config')
    if len(set(arms)) != len(arms):
        raise SystemExit('refused: config.arms has duplicates')
    valid_arms = {'shared', *(f'only:{h}' for h in active)}
    if not set(arms) <= valid_arms:
        raise SystemExit('refused: config.arms names an unknown arm')

    tr = _req(config, 'training', lambda x: isinstance(x, dict), 'config')
    lr = tr.get('learning_rate')
    if _is_num(lr):
        if lr <= 0:
            raise SystemExit('refused: config.training.learning_rate must be > 0')
    elif isinstance(lr, dict):
        if set(lr) != set(arms) or not all(_is_num(v) and v > 0 for v in lr.values()):
            raise SystemExit('refused: config.training.learning_rate dict must map every arm to float > 0')
    else:
        raise SystemExit('refused: config.training.learning_rate is missing or malformed')
    _req(tr, 'epochs', lambda x: _is_int(x) and x >= 1, 'config.training')
    _req(tr, 'warmup_share', lambda x: _is_num(x) and 0 <= x < 1, 'config.training')
    _req(tr, 'sections_per_update', lambda x: _is_int(x) and x >= 1, 'config.training')
    _req(tr, 'weight_decay', lambda x: _is_num(x) and x >= 0, 'config.training')
    betas = _req(tr, 'betas', lambda x: isinstance(x, list) and len(x) == 2 and all(_is_num(b) and 0 < b < 1 for b in x),
                 'config.training')
    _ = betas
    _req(tr, 'epsilon', lambda x: _is_num(x) and x > 0, 'config.training')
    _req(tr, 'clip_grad_norm', lambda x: _is_num(x) and x > 0, 'config.training')
    _req(tr, 'dropout', lambda x: _is_num(x) and 0 <= x < 1, 'config.training')
    seeds = _req(tr, 'seeds', lambda x: isinstance(x, list) and bool(x) and all(_is_int(s) and s >= 0 for s in x),
                 'config.training')
    rseeds = _req(tr, 'replacement_seeds', lambda x: isinstance(x, list) and all(_is_int(s) and s >= 0 for s in x),
                  'config.training')
    if len(set(seeds)) != len(seeds) or len(set(rseeds)) != len(rseeds) or (set(seeds) & set(rseeds)):
        raise SystemExit('refused: config.training seeds and replacement_seeds must be unique and disjoint')

    stall = _req(config, 'stall', lambda x: isinstance(x, dict), 'config')
    if set(stall) != set(active):
        raise SystemExit('refused: config.stall must have an entry for every active head')
    for h in active:
        sc = _req(stall, h, lambda x: isinstance(x, dict), f'config.stall.{h}')
        _req(sc, 'epoch_share', lambda x: _is_num(x) and 0 < x <= 1, f'config.stall.{h}')
        _req(sc, 'threshold', lambda x: _is_num(x) and 0 < x <= 1, f'config.stall.{h}')
        _req(sc, 'max_replacements', lambda x: _is_int(x) and 0 <= x <= len(rseeds), f'config.stall.{h}')

    ev = _req(config, 'evaluation', lambda x: isinstance(x, dict), 'config')
    _req(ev, 'role_other_is_miss', _is_bool, 'config.evaluation')
    bars = _req(ev, 'bars', lambda x: isinstance(x, dict), 'config.evaluation')
    margins = _req(ev, 'margins', lambda x: isinstance(x, dict), 'config.evaluation')
    if set(bars) != set(active) or not all(_is_num(v) and 0 <= v <= 1 for v in bars.values()):
        raise SystemExit('refused: config.evaluation.bars must map every active head to [0, 1]')
    if set(margins) != set(active) or not all(_is_num(v) and v >= 0 for v in margins.values()):
        raise SystemExit('refused: config.evaluation.margins must map every active head to >= 0')
    _req(ev, 'min_train_floor', lambda x: _is_num(x) and 0 <= x <= 1, 'config.evaluation')
    _req(ev, 'bootstrap_draws', lambda x: _is_int(x) and x >= 1, 'config.evaluation')
    _req(ev, 'bootstrap_seed', lambda x: _is_int(x) and x >= 0, 'config.evaluation')
    return config


def arm_heads(arm, active_heads):
    return list(active_heads) if arm == 'shared' else [arm.split(':', 1)[1]]


def arm_lr(config, arm):
    lr = config['training']['learning_rate']
    return float(lr[arm]) if isinstance(lr, dict) else float(lr)


# --- tokenization & section chunking ------------------------------------------------------------------------------

def _tiny_word_id(word, vocab_size):
    digest = hashlib.blake2b(word.encode('utf-8'), digest_size=8).digest()
    return 4 + (int.from_bytes(digest, 'little') % (vocab_size - 4))


def _parts(sizes, limit):
    """Paragraph ranges of the fewest parts within limit, as equal in sentences as paragraph ends allow."""
    if any(1 + tokens > limit for _, tokens in sizes):
        raise SystemExit('refused: a paragraph exceeds max_tokens')
    best = [(0, 0, ())]
    for b in range(1, len(sizes) + 1):
        cands = [
            (best[a][0] + 1, best[a][1] + sum(n for n, _ in sizes[a:b]) ** 2, (*best[a][2], b))
            for a in range(b) if 1 + sum(tokens for _, tokens in sizes[a:b]) <= limit
        ]
        if not cands:
            raise SystemExit('refused: a section cannot be cut within max_tokens')
        best.append(min(cands))
    cuts = (0, *best[-1][2])
    return list(zip(cuts, cuts[1:]))


def _hf_special_tokens(tokenizer):
    ids = tokenizer.encode('').ids
    if len(ids) != 2 or ids[0] == ids[1]:
        raise SystemExit('refused: tokenizer does not provide distinct start and separator tokens')
    return tuple(ids)


def tokenize_section(sec, enc_cfg, inp_cfg, hf_tokenizer=None):
    """Return list of unit dicts: {ids, marks, local_span} for one section."""
    limit = inp_cfg['max_tokens']
    include_marks = inp_cfg['include_heading_and_para_marks']
    paragraphs = [p['frame'] for p in sec['paragraphs'] if p['frame']]
    if not paragraphs:
        raise SystemExit('refused: section has no frame sentences')

    if enc_cfg['kind'] == 'tiny':
        vocab_size = enc_cfg['vocab_size']
        start, sep, head_tok, para_tok = 0, 1, 2, 3
        encode_fn = lambda text: [_tiny_word_id(w, vocab_size) for w in text.split()]
        heading_ids = ([head_tok, *encode_fn(sec.get('heading') or ''), sep]
                       if include_marks and _is_str(sec.get('heading')) else [])
    else:
        start, sep = _hf_special_tokens(hf_tokenizer)
        hf_tokenizer.encode_special_tokens = True
        encode_fn = lambda text: hf_tokenizer.encode(text, add_special_tokens=False).ids
        para_tok = sep
        heading_ids = ([*encode_fn(f"Heading: {sec['heading']}"), sep]
                       if include_marks and _is_str(sec.get('heading')) else [])

    tok_paras = [[encode_fn(s) for s in p] for p in paragraphs]
    # Account for optional heading prefix and optional paragraph separator token
    extra_per_para = 1 if include_marks else 0
    sizes = [(len(p), sum(len(s) + 1 for s in p) + extra_per_para) for p in tok_paras]
    eff_limit = limit - len(heading_ids)
    if eff_limit <= 4:
        raise SystemExit('refused: heading alone exceeds max_tokens')

    out, at = [], 0
    for a, b in _parts(sizes, eff_limit):
        ids = [start, *heading_ids]
        marks = []
        for p_idx, para in enumerate(tok_paras[a:b]):
            if include_marks and p_idx > 0:
                ids.append(para_tok)
            for s_ids in para:
                ids.extend(s_ids)
                ids.append(sep)
                marks.append(len(ids) - 1)
        out.append({'ids': ids, 'marks': marks, 'local_span': (at, at + len(marks))})
        at += len(marks)
    return out


# --- plan building ------------------------------------------------------------------------------------------------

@dataclass
class Plan:
    files: dict
    config: dict
    roles: list
    marks: list
    active_heads: list
    skip_marks: list
    head_classes: dict
    arms: list
    folds: int
    sections: list
    units: list
    rows: list
    truth: dict         # {head: [label_or_None for every sentence across all units]}
    train_truth: dict   # {head: [label_or_None for every sentence across all units]}
    eval_mask: list     # [bool for every sentence: use=='main' and counts==True]
    doc_of_sent: list   # [doc for every sentence]
    fold_of_doc: dict   # {doc: fold}
    class_share_loss: list  # [ {head: float} for fold in range(folds) ]
    snapshot: dict


def _read_sections(path):
    p = Path(path)
    if not p.is_file():
        raise SystemExit('refused: sections.jsonl is missing')
    sections_by_key = {}
    order = []
    with p.open('r', encoding='utf-8') as fh:
        for i, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            obj = json.loads(raw, object_pairs_hook=_once(f'sections.jsonl line {i}'))
            doc = _req(obj, 'doc', _is_str, f'sections line {i}')
            sec = _req(obj, 'section', _is_str, f'sections line {i}')
            area = _req(obj, 'area', _is_str, f'sections line {i}')
            use = _req(obj, 'use', lambda u: u in USES, f'sections line {i}')
            paras = _req(obj, 'paragraphs', lambda x: isinstance(x, list) and bool(x), f'sections line {i}')
            for para in paras:
                _req(para, 'text', _is_str, f'sections line {i} paragraph')
                _req(para, 'frame', lambda f: isinstance(f, list) and all(_is_str(s) for s in f),
                     f'sections line {i} paragraph')
            key = (doc, sec)
            canon = _sha256_obj([area, obj.get('heading'), paras])
            if key in sections_by_key:
                if sections_by_key[key]['_canon'] != canon:
                    raise SystemExit('refused: duplicate section in sections.jsonl differs in area, heading, or paragraphs')
                continue
            sections_by_key[key] = {
                'doc': doc, 'section': sec, 'area': area, 'use': use,
                'heading': obj.get('heading'), 'paragraphs': paras, '_canon': canon,
                'n_sentences': sum(len(para['frame']) for para in paras),
            }
            order.append(key)
    if not order:
        raise SystemExit('refused: sections.jsonl is empty')
    return sections_by_key, order


def _read_table(path, sections_by_key, roles, marks):
    p = Path(path)
    if not p.is_file():
        raise SystemExit('refused: table.jsonl is missing')
    role_set = set(roles)
    mark_set = set(marks)
    seen_keys = set()
    fold_of_doc = {}
    rows = []
    with p.open('r', encoding='utf-8') as fh:
        for i, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            obj = json.loads(raw, object_pairs_hook=_once(f'table.jsonl line {i}'))
            doc = _req(obj, 'doc', _is_str, f'table line {i}')
            sec = _req(obj, 'section', _is_str, f'table line {i}')
            sent = _req(obj, 'sentence', lambda x: _is_int(x) and x >= 0, f'table line {i}')
            _req(obj, 'area', _is_str, f'table line {i}')
            use = _req(obj, 'use', lambda u: u in USES, f'table line {i}')
            counts = _req(obj, 'counts', _is_bool, f'table line {i}')
            top_up = _req(obj, 'top_up', lambda x: isinstance(x, list) and all(_is_str(t) for t in x),
                          f'table line {i}')
            fold = _req(obj, 'fold', lambda x: _is_int(x) and x >= 0, f'table line {i}')
            role_obj = _req(obj, 'role', lambda x: isinstance(x, dict), f'table line {i}')
            marks_obj = _req(obj, 'marks', lambda x: isinstance(x, dict), f'table line {i}')

            sec_key = (doc, sec)
            if sec_key not in sections_by_key:
                raise SystemExit(f'refused: table line {i} references unknown section')
            if sent >= sections_by_key[sec_key]['n_sentences']:
                raise SystemExit(f'refused: table line {i} sentence index out of range')
            row_key = (doc, sec, sent)
            if row_key in seen_keys:
                raise SystemExit(f'refused: table line {i} duplicate sentence key')
            seen_keys.add(row_key)

            if doc in fold_of_doc and fold_of_doc[doc] != fold:
                raise SystemExit('refused: a document appears in two folds')
            fold_of_doc[doc] = fold

            # Validate role cell
            for rk in ('A', 'B'):
                if rk not in role_obj or (role_obj[rk] is not None and role_obj[rk] not in role_set):
                    raise SystemExit(f'refused: table line {i} malformed role.{rk}')
            rsoft = role_obj.get('soft')
            if 'soft' not in role_obj:
                raise SystemExit(f'refused: table line {i} missing role.soft')
            if rsoft is not None:
                if not isinstance(rsoft, dict) or not rsoft or not set(rsoft) <= role_set:
                    raise SystemExit(f'refused: table line {i} malformed role.soft')
                if not all(_is_num(v) and v >= 0 for v in rsoft.values()) or abs(sum(rsoft.values()) - 1.0) > 1e-4:
                    raise SystemExit(f'refused: table line {i} role.soft probabilities must sum to 1')

            # Validate marks cells
            if not mark_set <= set(marks_obj):
                raise SystemExit(f'refused: table line {i} missing mark columns')
            for m in marks:
                mc = marks_obj[m]
                if not isinstance(mc, dict) or 'A' not in mc or 'B' not in mc or 'soft' not in mc:
                    raise SystemExit(f'refused: table line {i} malformed mark {m}')
                if mc['A'] not in MARK_ANSWERS or mc['B'] not in MARK_ANSWERS:
                    raise SystemExit(f'refused: table line {i} invalid mark answer')
                ms = mc['soft']
                if ms is not None and (not _is_num(ms) or not (0.0 <= ms <= 1.0)):
                    raise SystemExit(f'refused: table line {i} invalid mark soft value')

            # Validate top_up categories
            for cat in top_up:
                if cat != 'role' and cat not in role_set and cat not in mark_set:
                    raise SystemExit(f'refused: table line {i} unknown top_up category')

            rows.append(obj)

    if not rows:
        raise SystemExit('refused: table.jsonl is empty')
    fold_ids = sorted(set(fold_of_doc.values()))
    if len(fold_ids) < 2 or fold_ids != list(range(len(fold_ids))):
        raise SystemExit('refused: folds must be contiguous 0..F-1 with at least 2 folds')
    main_by_fold = {f: 0 for f in fold_ids}
    for r in rows:
        if r['use'] == 'main' and r['counts']:
            main_by_fold[r['fold']] += 1
    if any(n == 0 for n in main_by_fold.values()):
        raise SystemExit('refused: every fold must have at least one main counting sentence')
    return rows, fold_of_doc, len(fold_ids)


def class_share_loss_of(units, head, pos_weight=None):
    """MV-47/MV-54 class-share loss for one head over training units."""
    pooled = np.concatenate([u['targets']['shared'][head] for u in units], axis=0).sum(axis=0)
    if pos_weight is not None:
        if not _is_num(pos_weight) or pos_weight <= 0:
            raise ValueError('pos_weight must be a finite positive number')
    if pos_weight is None or float(pos_weight) == 1.0:
        total = float(pooled.sum())
        if total <= 0.0:
            return 0.0
        share = pooled / total
        log_share = np.log(np.where(share > 0, share, 1.0))
        unit_losses = []
        for u in units:
            t = u['targets']['shared'][head]
            has = t.sum(axis=1) > 0
            if has.any():
                unit_losses.append(float(-(t[has] @ log_share).mean()))
            else:
                unit_losses.append(0.0)
        return float(np.mean(unit_losses))
    if pooled.shape != (2,):
        raise ValueError('pos_weight is only valid for binary mark heads with 2 classes')
    class_w = np.array([1.0, float(pos_weight)], dtype=np.float64)
    w_pooled = pooled * class_w
    w_total = float(w_pooled.sum())
    if w_total <= 0.0:
        return 0.0
    share = w_pooled / w_total
    log_share = np.log(np.where(share > 0, share, 1.0))
    unit_losses = []
    for u in units:
        t = u['targets']['shared'][head]
        has = t.sum(axis=1) > 0
        if has.any():
            tw = t[has] * class_w
            denom = float(tw.sum())
            unit_losses.append(float(-(tw @ log_share).sum() / denom) if denom > 0.0 else 0.0)
        else:
            unit_losses.append(0.0)
    return float(np.mean(unit_losses))


def _code_hashes():
    return {
        Path(__file__).name: _sha256_file(__file__),
        Path(mi.__file__).name: _sha256_file(mi.__file__),
    }


def build_plan(files):
    resolved = {k: str(Path(files[k]).resolve()) for k in ('table', 'sections', 'report', 'config')}
    report = _load_json(resolved['report'], 'report.json')
    roles, marks = check_report(report)
    config = check_config(_load_json(resolved['config'], 'config.json'), marks)
    sections_by_key, sec_order = _read_sections(resolved['sections'])
    rows, fold_of_doc, n_folds = _read_table(resolved['table'], sections_by_key, roles, marks)

    active_heads = list(config['heads']['active'])
    skip_marks = list(config['heads']['skip_marks'])
    arms = list(config['arms'])
    head_classes = {h: (list(roles) if h == 'role' else list(MARK_CLASSES)) for h in active_heads}

    # Include only sections with at least one non-dropped, active row (O(|rows| + |sections|))
    top_up_in_train = config['top_up_in_train']
    active_sec_keys = set()
    for r in rows:
        is_main_eval = (r['use'] == 'main' and r['counts'] is True)
        is_dropped = (r['counts'] is False and len(r['top_up']) == 0)
        if is_dropped:
            continue
        if is_main_eval or (top_up_in_train and r['top_up']):
            active_sec_keys.add((r['doc'], r['section']))
    used_sec_keys = [k for k in sec_order if k in active_sec_keys]
    row_by_key = {(r['doc'], r['section'], r['sentence']): r for r in rows}

    hf_tokenizer = None
    if config['encoder']['kind'] == 'hf':
        import tokenizers
        hf_tokenizer = tokenizers.Tokenizer.from_file(str(Path(config['encoder']['model_dir']) / 'tokenizer.json'))

    sections = []
    units = []
    total_sents = 0
    for sec_idx, sec_key in enumerate(used_sec_keys):
        sec = sections_by_key[sec_key]
        doc = sec['doc']
        fold = fold_of_doc[doc]
        n_s = sec['n_sentences']
        start = total_sents
        total_sents += n_s
        made = tokenize_section(sec, config['encoder'], config['input'], hf_tokenizer)
        sections.append({
            'index': sec_idx, 'doc': doc, 'section': sec['section'], 'fold': fold,
            'start': start, 'sentences': n_s, 'units': len(made),
            'tokens': sum(len(u['ids']) for u in made),
        })
        for u in made:
            la, lb = u['local_span']
            units.append({
                'section': sec_idx, 'doc': doc, 'fold': fold,
                'ids': u['ids'], 'marks': u['marks'],
                'span': (start + la, start + lb), 'local_span': (la, lb),
            })

    # Build per-sentence targets, eval_mask, truth, train_truth
    role_set = set(roles)
    role_other_is_miss = config['evaluation']['role_other_is_miss']

    shared_targets = {h: np.zeros((total_sents, len(head_classes[h])), dtype=np.float64) for h in active_heads}
    truth = {h: [None] * total_sents for h in active_heads}
    train_truth = {h: [None] * total_sents for h in active_heads}
    eval_mask = [False] * total_sents
    doc_of_sent = [''] * total_sents

    for sec_info in sections:
        doc, sec_name, start = sec_info['doc'], sec_info['section'], sec_info['start']
        for local_i in range(sec_info['sentences']):
            g = start + local_i
            doc_of_sent[g] = doc
            r = row_by_key.get((doc, sec_name, local_i))
            if r is None:
                continue
            is_main_eval = (r['use'] == 'main' and r['counts'] is True)
            is_dropped = (r['counts'] is False and len(r['top_up']) == 0)
            if is_dropped:
                continue

            if is_main_eval:
                eval_mask[g] = True
                allowed_train_heads = set(active_heads)
            else:
                # use == 'top-up' or counts == False with non-empty top_up: NEVER in eval!
                if top_up_in_train and r['top_up']:
                    mapped = set()
                    for cat in r['top_up']:
                        if cat == 'role' or cat in role_set:
                            mapped.add('role')
                        else:
                            mapped.add(cat)
                    allowed_train_heads = mapped & set(active_heads)
                else:
                    allowed_train_heads = set()

            for h in active_heads:
                if h == 'role':
                    cell = r['role']
                    soft = cell['soft']
                    if h in allowed_train_heads and soft is not None:
                        for cls_name, prob in soft.items():
                            shared_targets[h][g, head_classes[h].index(cls_name)] = float(prob)
                    agreed = (cell['A'] == cell['B'] and cell['A'] is not None
                              and (not role_other_is_miss or cell['A'] != 'other'))
                    if agreed:
                        if is_main_eval:
                            truth[h][g] = cell['A']
                        if h in allowed_train_heads and soft is not None:
                            train_truth[h][g] = cell['A']
                else:
                    cell = r['marks'][h]
                    soft = cell['soft']
                    if h in allowed_train_heads and soft is not None:
                        p_yes = float(soft)
                        shared_targets[h][g, 0] = 1.0 - p_yes
                        shared_targets[h][g, 1] = p_yes
                    agreed = (cell['A'] == cell['B'] and cell['A'] in ('yes', 'no'))
                    if agreed:
                        if is_main_eval:
                            truth[h][g] = cell['A']
                        if h in allowed_train_heads and soft is not None:
                            train_truth[h][g] = cell['A']

    # Attach per-arm targets to each unit
    for u in units:
        a, b = u['span']
        u['targets'] = {}
        for arm in arms:
            a_heads = set(arm_heads(arm, active_heads))
            u['targets'][arm] = {
                h: (shared_targets[h][a:b].copy() if h in a_heads else np.zeros((b - a, len(head_classes[h])), dtype=np.float64))
                for h in active_heads
            }
        # Always keep 'shared' target view for class_share_loss even if 'shared' is not in arms
        if 'shared' not in u['targets']:
            u['targets']['shared'] = {h: shared_targets[h][a:b].copy() for h in active_heads}

    mpw = config['heads'].get('mark_pos_weights') or {}
    csl = []
    for f in range(n_folds):
        train_units = [u for u in units if u['fold'] != f]
        csl.append({h: class_share_loss_of(train_units, h, pos_weight=mpw.get(h)) for h in active_heads})

    snapshot = {
        'row': 'MV-58',
        'files': resolved,
        'files_sha256': {k: _sha256_file(v) for k, v in resolved.items()},
        'code_sha256': _code_hashes(),
        'roles': roles,
        'marks': marks,
        'active_heads': active_heads,
        'skip_marks': skip_marks,
        'arms': arms,
        'folds': n_folds,
        'counts': {
            'documents': len(fold_of_doc),
            'sections': len(sections),
            'units': len(units),
            'table_rows': len(rows),
            'eval_sentences': sum(eval_mask),
            'agreed_by_head': {h: sum(x is not None for x in truth[h]) for h in active_heads},
            'train_targets_by_head': {h: int((shared_targets[h].sum(axis=1) > 0).sum()) for h in active_heads},
        },
        'token_ids_sha256': _sha256_obj([[u['section'], u['ids'], u['marks']] for u in units]),
        'targets_sha256': _sha256_obj({h: shared_targets[h].tolist() for h in active_heads}),
        'class_share_loss': [{h: round(v, 6) for h, v in f_map.items()} for f_map in csl],
    }
    return Plan(
        files=resolved, config=config, roles=roles, marks=marks,
        active_heads=active_heads, skip_marks=skip_marks, head_classes=head_classes,
        arms=arms, folds=n_folds, sections=sections, units=units, rows=rows,
        truth=truth, train_truth=train_truth, eval_mask=eval_mask,
        doc_of_sent=doc_of_sent, fold_of_doc=fold_of_doc,
        class_share_loss=csl, snapshot=snapshot,
    )


def plan(files, out):
    out = Path(out)
    if (out / 'plan.json').exists():
        raise SystemExit('refused: plan.json exists')
    if out.resolve().is_relative_to(REPO) and not out.resolve().is_relative_to(REPO / 'output'):
        raise SystemExit('refused: output folder must lie outside tracked repository files (use output/...)')
    built = build_plan(files)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    _atomic_json(out / 'plan.json', built.snapshot)
    digest = _sha256_file(out / 'plan.json')
    return {
        'plan_sha256': digest,
        'active_heads': built.active_heads,
        'skip_marks': built.skip_marks,
        'arms': built.arms,
        'folds': built.folds,
        'counts': built.snapshot['counts'],
    }


def _planned(out):
    out = Path(out)
    held = _load_json(out / 'plan.json', 'plan.json')
    for name, fpath in held['files'].items():
        if not Path(fpath).is_file() or _sha256_file(fpath) != held['files_sha256'][name]:
            raise SystemExit(f'refused: input file {name} has changed since plan')
    if held.get('code_sha256') != _code_hashes():
        raise SystemExit('refused: code has changed since plan')
    rebuilt = build_plan(held['files'])
    if json.loads(json.dumps(rebuilt.snapshot)) != held:
        raise SystemExit('refused: rebuilt plan differs from plan.json')
    return rebuilt, _sha256_file(out / 'plan.json')


# --- PyTorch engine (lazy import so plan/read work in .venv without torch) ----------------------------------------

def _resolve_precision(pref, device_str):
    import torch
    if pref == 'fp32':
        return '32-bit'
    if pref == 'bf16':
        return 'bfloat16 autocast' if device_str.startswith('cuda') else '32-bit'
    use_bf16 = device_str.startswith('cuda') and torch.cuda.is_bf16_supported(including_emulation=False)
    return 'bfloat16 autocast' if use_bf16 else '32-bit'


def _release_memory(engine=None):
    gc.collect()
    dev = str(getattr(engine, 'device', '') or '')
    if dev.startswith('cuda'):
        import torch
        torch.cuda.empty_cache()


class TorchEngine:
    """Multi-head encoder engine supporting both local HuggingFace ModernBERT-base and tiny random Transformer."""

    def __init__(self, plan_obj, device=None):
        import torch
        self.plan = plan_obj
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.precision = _resolve_precision(plan_obj.config['encoder']['precision'], str(self.device))
        self.card = torch.cuda.get_device_name() if str(self.device).startswith('cuda') else None

    def _make_encoder(self, seed):
        import torch
        enc_cfg = self.plan.config['encoder']
        if enc_cfg['kind'] == 'tiny':
            torch.manual_seed(seed)
            max_len = self.plan.config['input']['max_tokens'] + 8
            tr_dropout = self.plan.config['training']['dropout']

            class TinyEncoder(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    h = enc_cfg['hidden_size']
                    self.tok = torch.nn.Embedding(enc_cfg['vocab_size'], h)
                    self.pos = torch.nn.Embedding(max_len, h)
                    layer = torch.nn.TransformerEncoderLayer(
                        d_model=h, nhead=enc_cfg['num_heads'], dim_feedforward=h * 2,
                        dropout=tr_dropout, batch_first=True,
                    )
                    self.tr = torch.nn.TransformerEncoder(layer, num_layers=enc_cfg['num_layers'])
                    self.norm = torch.nn.LayerNorm(h)
                    self.config = type('Cfg', (), {'hidden_size': h})()

                def forward(self, input_ids):
                    b, t = input_ids.shape
                    pos_ids = torch.arange(t, device=input_ids.device).unsqueeze(0).expand(b, t)
                    x = self.tok(input_ids) + self.pos(pos_ids)
                    x = self.norm(self.tr(x))
                    return type('Out', (), {'last_hidden_state': x})()

            return TinyEncoder()

        os.environ.update(HF_HUB_OFFLINE='1', USE_HUB_KERNELS='NO')
        from transformers import AutoModel
        encoder, info = AutoModel.from_pretrained(
            enc_cfg['model_dir'], local_files_only=True, dtype=torch.float32,
            attn_implementation=enc_cfg['attention'], use_kernels=False, output_loading_info=True,
        )
        if info['missing_keys'] or info['mismatched_keys']:
            raise SystemExit('refused: local HF weights do not fill the encoder')
        if getattr(encoder, 'use_kernels', False):
            raise SystemExit('refused: HF transformers attempted to use external kernels')
        return encoder

    def _make_net(self, seed):
        import torch
        encoder = self._make_encoder(seed)
        torch.manual_seed(seed)
        head_classes = self.plan.head_classes
        dropout = self.plan.config['training']['dropout']

        class MultiHeadTagger(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = encoder
                self.drop = torch.nn.Dropout(dropout)
                self.heads = torch.nn.ModuleDict({
                    h: torch.nn.Linear(encoder.config.hidden_size, len(classes))
                    for h, classes in head_classes.items()
                })

            def forward(self, ids, marks, precision):
                cast = (torch.autocast(ids.device.type, dtype=torch.bfloat16)
                        if precision == 'bfloat16 autocast' else contextlib.nullcontext())
                with cast:
                    states = self.encoder(input_ids=ids[None]).last_hidden_state[0]
                pooled = self.drop(states[marks].float())
                return {h: layer(pooled) for h, layer in self.heads.items()}

        return MultiHeadTagger()

    @staticmethod
    def _loss_of(logits, target, pos_weight=None):
        import torch
        if pos_weight is not None and (not _is_num(pos_weight) or pos_weight <= 0):
            raise ValueError('pos_weight must be a finite positive number')
        has = target.sum(dim=1) > 0
        if not has.any():
            return logits.sum() * 0.0
        if pos_weight is None or float(pos_weight) == 1.0:
            return -(target * torch.log_softmax(logits, dim=1)).sum(dim=1)[has].mean()
        if logits.ndim != 2 or target.ndim != 2 or logits.shape[1] != 2 or target.shape[1] != 2:
            raise ValueError('pos_weight is only valid for binary mark heads with shape (N, 2)')
        class_w = torch.tensor([1.0, float(pos_weight)], dtype=target.dtype, device=target.device)
        wt = target * class_w
        denom = wt.sum(dim=1)[has].sum()
        if denom <= 0:
            return logits.sum() * 0.0
        return -(wt * torch.log_softmax(logits, dim=1)).sum(dim=1)[has].sum() / denom

    def fit(self, units, arm, active_heads, fold, seed, config):
        import torch
        tr = config['training']
        lr = arm_lr(config, arm)
        epochs = tr['epochs']
        step = tr['sections_per_update']
        lw = config['heads']['loss_weights']
        mpw = config['heads'].get('mark_pos_weights') or {}
        use_weights = (arm == 'shared')
        total_updates = max(1, math.ceil(len(units) / step) * epochs)
        warm = math.ceil(total_updates * tr['warmup_share'])

        def lr_factor(i):
            if warm > 0 and i < warm:
                return (i + 1) / warm
            return max(0.0, (total_updates - i) / max(1, total_updates - warm))

        if str(self.device).startswith('cuda'):
            torch.cuda.reset_peak_memory_stats(self.device)

        net = self._make_net(seed).to(self.device)
        opt = torch.optim.AdamW(
            net.parameters(), lr=lr, betas=tuple(tr['betas']),
            eps=tr['epsilon'], weight_decay=tr['weight_decay'],
        )
        rng = np.random.default_rng(seed)
        done = 0
        losses_by_head = {h: [] for h in active_heads}

        for _ in range(epochs):
            net.train()
            perm = rng.permutation(len(units))
            ep_seen = {h: [] for h in active_heads}
            for first in range(0, len(units), step):
                opt.zero_grad(set_to_none=True)
                for j in perm[first:first + step]:
                    u = units[int(j)]
                    ids = torch.tensor(u['ids'], dtype=torch.long, device=self.device)
                    marks = torch.tensor(u['marks'], dtype=torch.long, device=self.device)
                    logits_map = net(ids, marks, self.precision)
                    total_loss = None
                    for h in active_heads:
                        target = torch.tensor(u['targets'][arm][h], dtype=torch.float32, device=self.device)
                        hl = self._loss_of(logits_map[h], target, pos_weight=mpw.get(h))
                        val = float(hl.item())
                        ep_seen[h].append(val)
                        if not math.isfinite(val):
                            net.eval()
                            del opt
                            _release_memory(self)
                            peak = (torch.cuda.max_memory_allocated(self.device) / (1024 * 1024)
                                    if str(self.device).startswith('cuda') else 0.0)
                            return net, {'finite': False, 'losses': losses_by_head, 'updates': done,
                                         'peak_vram_mb': round(peak, 2)}
                        weight = float(lw[h]) if use_weights else 1.0
                        weighted = hl * weight
                        total_loss = weighted if total_loss is None else (total_loss + weighted)
                    total_loss.backward()
                for g in opt.param_groups:
                    g['lr'] = lr * lr_factor(done)
                torch.nn.utils.clip_grad_norm_(net.parameters(), tr['clip_grad_norm'])
                opt.step()
                done += 1
            for h in active_heads:
                losses_by_head[h].append(float(np.mean(ep_seen[h])) if ep_seen[h] else 0.0)

        net.eval()
        peak = (torch.cuda.max_memory_allocated(self.device) / (1024 * 1024)
                if str(self.device).startswith('cuda') else 0.0)
        del opt
        _release_memory(self)
        return net, {'finite': True, 'losses': losses_by_head, 'updates': done, 'peak_vram_mb': round(peak, 2)}

    def probabilities(self, net, units):
        import torch
        net.eval()
        out = {h: [] for h in self.plan.active_heads}
        with torch.inference_mode():
            for u in units:
                ids = torch.tensor(u['ids'], dtype=torch.long, device=self.device)
                marks = torch.tensor(u['marks'], dtype=torch.long, device=self.device)
                logits_map = net(ids, marks, self.precision)
                for h in self.plan.active_heads:
                    probs = torch.softmax(logits_map[h], dim=1).cpu().numpy().astype(np.float64)
                    out[h].append(probs)
        return out

    def save(self, net, path):
        from safetensors.torch import save_file
        state = {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}
        save_file(state, str(path))

    def load(self, path):
        from safetensors.torch import load_file
        net = self._make_net(0)
        state = load_file(str(path), device='cpu')
        net.load_state_dict(state, strict=True)
        del state
        net = net.to(self.device)
        net.eval()
        return net


# --- stall logic, fit, predict, read ------------------------------------------------------------------------------

def is_stalled(losses, finite, base_loss, epochs, stall_cfg):
    if not math.isfinite(base_loss) or base_loss <= 0.0:
        return False
    if not finite:
        return False
    judge_ep = max(1, min(epochs, math.ceil(epochs * stall_cfg['epoch_share'])))
    if not losses:
        return False
    val = losses[min(judge_ep, len(losses)) - 1]
    if not math.isfinite(val):
        return False
    return val >= stall_cfg['threshold'] * base_loss


def _is_usable(rec):
    return bool(rec['finite']) and not bool(rec['stalled'])


def _encode_arm_name(arm):
    parts = []
    for ch in arm:
        if ch.isascii() and (ch.isalnum() or ch == '-'):
            parts.append(ch)
        else:
            parts.append(f'_{ch.encode("utf-8").hex()}_')
    return ''.join(parts)


def _model_stem(arm, seed):
    return f'{_encode_arm_name(arm)}-s{seed}'


def _load_model_meta(folder, arm, seed, digest, verify_weights=False):
    stem = _model_stem(arm, seed)
    meta_path = folder / f'{stem}.json'
    weights_path = folder / f'{stem}.safetensors'
    if not meta_path.is_file():
        return None
    meta = _load_json(meta_path, meta_path.name)
    if meta.get('plan_sha256') != digest:
        raise SystemExit(f'refused: {folder.name}/{stem} belongs to another plan')
    if not weights_path.is_file():
        raise SystemExit(f'refused: {folder.name}/{stem}.safetensors is missing')
    if verify_weights and _sha256_file(weights_path) != meta.get('weights_sha256'):
        raise SystemExit(f'refused: {folder.name}/{stem}.safetensors sha256 mismatch')
    return meta


def _predicted_classes(probs, classes):
    return [classes[int(row.argmax())] if np.isfinite(row).all() else None for row in probs]


def _train_agreement(plan_obj, engine, model, units, active_heads):
    probs_map = engine.probabilities(model, units)
    out = {}
    for h in active_heads:
        probs = np.concatenate(probs_map[h], axis=0)
        given = _predicted_classes(probs, plan_obj.head_classes[h])
        truth = [x for u in units for x in plan_obj.train_truth[h][slice(*u['span'])]]
        pairs = [(g, t) for g, t in zip(given, truth, strict=True) if t is not None]
        out[h] = float(np.mean([g == t for g, t in pairs])) if pairs else None
    return out


def _resolve_arm_fold(plan_obj, out, digest, fold, arm, engine=None, verify_weights=False):
    """Run or verify the per-head seed-replacement schedule for one (arm, fold)."""
    folder = Path(out) / f'fold-{fold}'
    a_heads = arm_heads(arm, plan_obj.active_heads)
    tr = plan_obj.config['training']
    k_need = len(tr['seeds'])
    all_seeds = [*tr['seeds'], *tr['replacement_seeds']]
    epochs = tr['epochs']
    train_units = [u for u in plan_obj.units if u['fold'] != fold]

    per_head_records = {h: [] for h in a_heads}
    trained_metas = []

    for idx, seed in enumerate(all_seeds):
        # Determine if any active head still needs this seed
        if idx >= k_need:
            still_needed = False
            for h in a_heads:
                usable = sum(_is_usable(r) for r in per_head_records[h])
                max_att = k_need + plan_obj.config['stall'][h]['max_replacements']
                if usable < k_need and len(per_head_records[h]) < max_att:
                    still_needed = True
                    break
            if not still_needed:
                break

        meta = _load_model_meta(folder, arm, seed, digest, verify_weights=verify_weights)
        if meta is None:
            if engine is None:
                raise SystemExit(f'refused: model {folder.name}/{_model_stem(arm, seed)} is absent')
            began = time.time()
            model, info = engine.fit(train_units, arm, a_heads, fold, seed, plan_obj.config)
            agreement = _train_agreement(plan_obj, engine, model, train_units, a_heads)
            stem = _model_stem(arm, seed)
            weights_path = folder / f'{stem}.safetensors'
            part_path = folder / f'{stem}.part'
            engine.save(model, part_path)
            os.replace(part_path, weights_path)
            meta = {
                'plan_sha256': digest,
                'arm': arm, 'fold': fold, 'seed': seed, 'active_heads': a_heads,
                'learning_rate': arm_lr(plan_obj.config, arm), 'epochs': epochs,
                'finite': info['finite'], 'losses': info['losses'], 'updates': info['updates'],
                'agreement': agreement, 'peak_vram_mb': info.get('peak_vram_mb', 0.0),
                'precision': engine.precision, 'card': engine.card,
                'lease': os.environ.get('GQ_LEASE'),
                'seconds': round(time.time() - began, 3),
                'weights_sha256': _sha256_file(weights_path),
            }
            _atomic_json(folder / f'{stem}.json', meta)
            del model
            _release_memory(engine)

        trained_metas.append(meta)
        for h in a_heads:
            usable = sum(_is_usable(r) for r in per_head_records[h])
            max_att = k_need + plan_obj.config['stall'][h]['max_replacements']
            if usable < k_need and len(per_head_records[h]) < max_att:
                st = is_stalled(
                    meta['losses'][h], meta['finite'],
                    plan_obj.class_share_loss[fold][h], epochs, plan_obj.config['stall'][h],
                )
                per_head_records[h].append({
                    'seed': seed, 'stem': _model_stem(arm, seed), 'stalled': st,
                    'finite': bool(meta['finite']), 'agreement': meta['agreement'][h],
                    'weights_sha256': meta['weights_sha256'],
                })

    return trained_metas, per_head_records


def _inspect_models(plan_obj, out, digest, verify_weights=False):
    """Resolve all (arm, fold) models on disk and collect short, nonfinite, stalled, floor, and selected_models."""
    k_need = len(plan_obj.config['training']['seeds'])
    ev = plan_obj.config['evaluation']
    resolved = {}
    short = []
    nonfinite = []
    stalled_counts = {arm: {h: 0 for h in arm_heads(arm, plan_obj.active_heads)} for arm in plan_obj.arms}
    models_trained = {arm: 0 for arm in plan_obj.arms}
    floor_failures = []
    selected_models = {
        f'{arm}__{h}': {}
        for arm in plan_obj.arms for h in arm_heads(arm, plan_obj.active_heads)
    }

    for arm in plan_obj.arms:
        for f in range(plan_obj.folds):
            metas, per_head = _resolve_arm_fold(plan_obj, out, digest, f, arm, engine=None,
                                                verify_weights=verify_weights)
            resolved[(arm, f)] = (metas, per_head)
            models_trained[arm] += len(metas)
            for m in metas:
                if not m['finite']:
                    nonfinite.append({
                        'arm': arm, 'fold': f, 'seed': m['seed'], 'stem': _model_stem(arm, m['seed']),
                    })
            for h, recs in per_head.items():
                stalled_counts[arm][h] += sum(r['stalled'] for r in recs)
                usable = [r for r in recs if _is_usable(r)]
                if len(usable) < k_need:
                    short.append(f'arm={arm} fold={f} head={h}: {len(usable)}/{k_need} non-stalled finite')
                kept = usable[:k_need]
                selected_models[f'{arm}__{h}'][str(f)] = [
                    {'seed': r['seed'], 'stem': r['stem'], 'weights_sha256': r['weights_sha256']} for r in kept
                ]
                if arm.startswith('only:'):
                    for r in kept:
                        if r['agreement'] is None or r['agreement'] < ev['min_train_floor']:
                            floor_failures.append({
                                'arm': arm, 'head': h, 'fold': f, 'seed': r['seed'],
                                'finite': r['finite'], 'agreement': r['agreement'],
                            })

    return {
        'resolved': resolved,
        'short': short,
        'nonfinite': nonfinite,
        'stalled': stalled_counts,
        'models_trained': models_trained,
        'floor_failures': floor_failures,
        'selected_models': selected_models,
    }


def fit(out, folds=None, arms=None, engine=None, device=None):
    out = Path(out)
    plan_obj, digest = _planned(out)
    target_folds = list(range(plan_obj.folds)) if folds is None else list(folds)
    if not target_folds or not set(target_folds) <= set(range(plan_obj.folds)):
        raise SystemExit(f'refused: folds must be within 0..{plan_obj.folds - 1}')
    target_arms = list(plan_obj.arms) if arms is None else list(arms)
    if not target_arms or not set(target_arms) <= set(plan_obj.arms):
        raise SystemExit('refused: unknown arm requested')

    eng = engine if engine is not None else TorchEngine(plan_obj, device=device)
    summary_models = 0
    for f in target_folds:
        folder = out / f'fold-{f}'
        with _fold_lock(folder):
            for arm in target_arms:
                metas, _ = _resolve_arm_fold(plan_obj, out, digest, f, arm, engine=eng, verify_weights=False)
                summary_models += len(metas)
    return {'complete': True, 'folds': target_folds, 'arms': target_arms, 'models_checked': summary_models}


def predict(out, engine=None, device=None):
    out = Path(out)
    plan_obj, digest = _planned(out)
    k_need = len(plan_obj.config['training']['seeds'])

    with _fold_lock(out):
        # Verify all required models exist across all arms and folds before loading any weights
        status = _inspect_models(plan_obj, out, digest, verify_weights=True)
        short = status['short']
        nonfinite = status['nonfinite']
        if short or nonfinite:
            npz_path = out / 'predictions.npz'
            if npz_path.exists():
                npz_path.unlink()
            meta = {
                'plan_sha256': digest,
                'predictions_sha256': None,
                'complete': False,
                'short': short,
                'nonfinite': nonfinite,
                'selected_models': {},
                'seconds': 0.0,
                'precision': None,
                'card': None,
                'lease': os.environ.get('GQ_LEASE'),
            }
            _atomic_json(out / 'predictions.json', meta)
            return {
                'complete': False,
                'short': short,
                'nonfinite': nonfinite,
                'predictions_sha256': None,
            }

        eng = engine if engine is not None else TorchEngine(plan_obj, device=device)
        began = time.time()
        n_sents = len(plan_obj.doc_of_sent)

        # Allocate probability arrays: key f"{arm}__{head}" -> shape (K, n_sents, n_classes)
        arrays = {}
        for arm in plan_obj.arms:
            for h in arm_heads(arm, plan_obj.active_heads):
                arrays[f'{arm}__{h}'] = np.full(
                    (k_need, n_sents, len(plan_obj.head_classes[h])), np.nan, dtype=np.float64,
                )

        # Stream ONE model at a time per (arm, fold, seed)
        for arm in plan_obj.arms:
            a_heads = arm_heads(arm, plan_obj.active_heads)
            for f in range(plan_obj.folds):
                test_units = [u for u in plan_obj.units if u['fold'] == f]
                seed_slots = {}
                for h in a_heads:
                    kept = status['selected_models'][f'{arm}__{h}'][str(f)]
                    for place_idx, rec in enumerate(kept):
                        seed_slots.setdefault(rec['stem'], []).append((h, place_idx))

                for stem, slots in seed_slots.items():
                    weights_path = out / f'fold-{f}' / f'{stem}.safetensors'
                    model = eng.load(weights_path)
                    probs_map = eng.probabilities(model, test_units)
                    for h, place_idx in slots:
                        arr = arrays[f'{arm}__{h}']
                        for u, p in zip(test_units, probs_map[h], strict=True):
                            a, b = u['span']
                            arr[place_idx, a:b] = p
                    del model
                    _release_memory(eng)

        for key, arr in arrays.items():
            if not np.all(np.isfinite(arr)):
                raise SystemExit(f'refused: non-finite predicted probabilities for {key}')

        npz_path = out / 'predictions.npz'
        with tempfile.NamedTemporaryFile(dir=out, suffix='.npz', delete=False) as tmp:
            np.savez(tmp, **arrays)
        os.replace(tmp.name, npz_path)

        meta = {
            'plan_sha256': digest,
            'predictions_sha256': _sha256_file(npz_path),
            'complete': True,
            'short': [],
            'nonfinite': [],
            'selected_models': status['selected_models'],
            'seconds': round(time.time() - began, 3),
            'precision': eng.precision,
            'card': eng.card,
            'lease': os.environ.get('GQ_LEASE'),
        }
        _atomic_json(out / 'predictions.json', meta)
        return {
            'complete': True,
            'short': [],
            'nonfinite': [],
            'predictions_sha256': meta['predictions_sha256'],
        }


def _bootstrap_ci(docs, draws, seed, fn):
    unique_docs = sorted(set(docs))
    doc_idx = {d: i for i, d in enumerate(unique_docs)}
    col = np.array([doc_idx[d] for d in docs], dtype=np.int64)
    point = fn(np.ones(len(docs), dtype=np.float64))
    rng = np.random.default_rng(seed)
    n_docs = len(unique_docs)
    counts = np.zeros((draws, n_docs), dtype=np.float64)
    drawn = rng.integers(0, n_docs, size=(draws, n_docs))
    for i in range(draws):
        counts[i] = np.bincount(drawn[i], minlength=n_docs)
    samples = [fn(counts[i, col]) for i in range(draws)]
    out = {}
    for key, val in point.items():
        arr = np.array([s[key] for s in samples], dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        if len(finite):
            lo, hi = np.percentile(finite, [2.5, 97.5], method='linear').tolist()
            interval = [float(lo), float(hi)]
        else:
            interval = [None, None]
        out[key] = {
            'figure': float(val) if math.isfinite(val) else None,
            'interval': interval,
            'sentences': len(docs),
            'documents': n_docs,
        }
    return out


def read(out):
    out = Path(out)
    plan_obj, digest = _planned(out)

    with _fold_lock(out):
        pred_meta = _load_json(out / 'predictions.json', 'predictions.json')
        if pred_meta.get('plan_sha256') != digest:
            raise SystemExit('refused: predictions.json belongs to another plan')

        k_need = len(plan_obj.config['training']['seeds'])
        ev = plan_obj.config['evaluation']
        draws = ev['bootstrap_draws']
        b_seed = ev['bootstrap_seed']

        status = _inspect_models(plan_obj, out, digest, verify_weights=False)
        short = status['short']
        nonfinite = status['nonfinite']
        if short or nonfinite:
            results = {
                'row': 'MV-58',
                'plan_sha256': digest,
                'predictions_sha256': None,
                'complete': False,
                'short': short,
                'nonfinite': nonfinite,
                'models_trained': status['models_trained'],
                'stalled': status['stalled'],
                'train_floor': {
                    'bar': ev['min_train_floor'],
                    'ok': len(status['floor_failures']) == 0,
                    'failures': status['floor_failures'],
                },
                'heads': None,
            }
            _atomic_json(out / 'results.json', results)
            return results

        if pred_meta.get('complete') is not True:
            raise SystemExit('refused: predictions.json is not complete')
        if pred_meta.get('selected_models') != status['selected_models']:
            raise SystemExit('refused: predictions.json selected_models does not match resolved fold models')
        npz_path = out / 'predictions.npz'
        if not npz_path.is_file() or _sha256_file(npz_path) != pred_meta.get('predictions_sha256'):
            raise SystemExit('refused: predictions.npz is missing or modified')

        heads_out = {}
        with np.load(npz_path) as npz:
            for h_idx, h in enumerate(plan_obj.active_heads):
                classes = plan_obj.head_classes[h]
                # Strictly main + counts == True sentences with agreed truth
                eval_idx = [i for i, (em, t) in enumerate(zip(plan_obj.eval_mask, plan_obj.truth[h], strict=True))
                            if em and t is not None]
                truth_h = [plan_obj.truth[h][i] for i in eval_idx]
                docs_h = [plan_obj.doc_of_sent[i] for i in eval_idx]

                arm_names = [a for a in plan_obj.arms if h in arm_heads(a, plan_obj.active_heads)]
                arm_probs = {}
                for a in arm_names:
                    key = f'{a}__{h}'
                    if key not in npz:
                        raise SystemExit(f'refused: predictions.npz missing {key}')
                    full_arr = npz[key]
                    if not np.all(np.isfinite(full_arr)):
                        raise SystemExit(f'refused: predictions.npz contains non-finite values for {key}')
                    arm_probs[a] = full_arr[:, eval_idx, :]

                # Precompute predicted classes for full K-seed average and leave-one-place-out
                full_preds = {a: _predicted_classes(arm_probs[a].mean(axis=0), classes) for a in arm_names}
                has_both = ('shared' in arm_names and f'only:{h}' in arm_names)
                lopo_preds = {}
                if has_both and k_need >= 2:
                    for left in range(k_need):
                        places = [j for j in range(k_need) if j != left]
                        lopo_preds[f'D_without_{left + 1}'] = (
                            _predicted_classes(arm_probs[f'only:{h}'][places].mean(axis=0), classes),
                            _predicted_classes(arm_probs['shared'][places].mean(axis=0), classes),
                        )

                def _metric_fn(weights):
                    res = {}
                    for a in arm_names:
                        res[a] = mi.kappa(full_preds[a], truth_h, weights)
                    if has_both:
                        res['D'] = res['shared'] - res[f'only:{h}']
                        for name, (pred_alone, pred_shared) in lopo_preds.items():
                            res[name] = mi.kappa(pred_shared, truth_h, weights) - mi.kappa(pred_alone, truth_h, weights)
                    return res

                boot = _bootstrap_ci(docs_h, draws, b_seed + h_idx, _metric_fn)
                arm_summary = {}
                for a in arm_names:
                    fig = boot[a]
                    arm_summary[a] = fig | {
                        'bar': ev['bars'][h],
                        'meets_bar': fig['figure'] is not None and fig['figure'] >= ev['bars'][h],
                        'ci_meets_bar': fig['interval'][0] is not None and fig['interval'][0] >= ev['bars'][h],
                    }
                interference = {}
                if has_both:
                    interference['D'] = boot['D']
                    for name in lopo_preds:
                        interference[name] = boot[name]
                    d_hi = boot['D']['interval'][1]
                    interference['margin'] = ev['margins'][h]
                    interference['costs_more_than_margin'] = (d_hi is not None and d_hi < -ev['margins'][h])

                heads_out[h] = {
                    'arms': arm_summary,
                    'interference': interference,
                }

        results = {
            'row': 'MV-58',
            'plan_sha256': digest,
            'predictions_sha256': pred_meta['predictions_sha256'],
            'complete': True,
            'short': [],
            'nonfinite': [],
            'models_trained': status['models_trained'],
            'stalled': status['stalled'],
            'train_floor': {
                'bar': ev['min_train_floor'],
                'ok': len(status['floor_failures']) == 0,
                'failures': status['floor_failures'],
            },
            'heads': heads_out,
        }
        _atomic_json(out / 'results.json', results)
        return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description='MV-58: multi-head encoder tool for MV-46.')
    sub = parser.add_subparsers(dest='stage', required=True)

    p_plan = sub.add_parser('plan')
    for name in ('table', 'sections', 'report', 'config'):
        p_plan.add_argument(f'--{name}', type=Path, required=True)
    p_plan.add_argument('--out', type=Path, required=True)

    p_fit = sub.add_parser('fit')
    p_fit.add_argument('--out', type=Path, required=True)
    p_fit.add_argument('--folds', type=int, nargs='*', default=None)
    p_fit.add_argument('--arms', type=str, nargs='*', default=None)
    p_fit.add_argument('--device', type=str, default=None)

    p_pred = sub.add_parser('predict')
    p_pred.add_argument('--out', type=Path, required=True)
    p_pred.add_argument('--device', type=str, default=None)

    p_read = sub.add_parser('read')
    p_read.add_argument('--out', type=Path, required=True)

    args = parser.parse_args(argv)
    if args.stage == 'plan':
        res = plan(vars(args), args.out)
    elif args.stage == 'fit':
        res = fit(args.out, folds=args.folds, arms=args.arms, device=args.device)
    elif args.stage == 'predict':
        res = predict(args.out, device=args.device)
    else:
        res = read(args.out)
    print(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
