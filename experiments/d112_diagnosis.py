"""MV-63 Part A (D-112): Failure-mode diagnosis on stored MV-42 journals.

Caller: its own command line (unwired by design; read-only towards MV-42 outputs)::

    python -m experiments.d112_diagnosis diagnose [--mv42-dir DIR] [--out FILE]

Verifies pinned MV-42 hashes from ``docs/discovery/candidate-test-r313.md`` before reading
any file, streams ``requests-{M,D}.jsonl`` line-by-line, and writes aggregate failure-mode
diagnostics to ``/work/embed-write/output/moves/mv63-r313/diagnosis.json``.

Privacy & blindness invariants:
- ZERO private corpus text, ZERO document IDs, ZERO MV-42 candidate names in stdout or JSON output.
- All MV-42 candidates are identified strictly by opaque slot (``role-1``..``role-14``,
  ``mark-1``..``mark-5``, ``other``).
- Never modifies ``candidate_test.py``, ``closed_labelling.py``, or any MV-42 artifact.
- Sends ZERO model requests.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAIN_OUTPUT = Path('/work/embed-write/output')
DEFAULT_OUTPUT = REPO / 'output' if (REPO / 'output' / 'moves' / 'mv42-r313').is_dir() else MAIN_OUTPUT
DEFAULT_MV42_DIR = DEFAULT_OUTPUT / 'moves' / 'mv42-r313'
DEFAULT_OUT = DEFAULT_OUTPUT / 'moves' / 'mv63-r313' / 'diagnosis.json'

PINNED_MV42_HASHES: dict[str, str] = {
    'list.json': '86b2cc08313d73f6c6fe23c77c18837975d3d060cc971abefbc408af86b0c99f',
    'freeze.json': '2648cf1ca7919e86d5b9011dbf86cfff70d62f6b75c227604262a59ed580dc92',
    'revisions.json': 'f1e6d7df26fe54fa3571d05bfd41b45816c8d9bb69cb9d60a2ca6544c25ac986',
    'results.json': '70d6a89ee8fca2e4fb73af06d0ad4555268af20f2fe0425957b3d882128855f8',
}

KAPPA_BAR = 0.60
SHARE_BAR = 0.03
ASYMMETRY_RATIO_BAR = 1.45
ASYMMETRY_ABS_BAR = 0.03
UNANSWERED_LOSS_BAR = 0.02


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def _verify_pinned(mv42_dir: Path, pinned_hashes: dict[str, str]) -> dict[str, str]:
    actual: dict[str, str] = {}
    for name, expected in pinned_hashes.items():
        path = mv42_dir / name
        if not path.is_file():
            raise SystemExit(f'refused: missing pinned MV-42 file {name}')
        digest = _sha256_file(path)
        if digest != expected:
            raise SystemExit(f'refused: pinned hash mismatch for {name}: expected {expected}, got {digest}')
        actual[name] = digest
    for journal in ('requests-M.jsonl', 'requests-D.jsonl'):
        jpath = mv42_dir / journal
        if not jpath.is_file():
            raise SystemExit(f'refused: missing MV-42 journal {journal}')
        actual[journal] = _sha256_file(jpath)
    return actual


def _stream_journal(path: Path) -> tuple[dict[str, list], dict]:
    """Stream one MV-42 reader journal line-by-line and return (arm -> flattened labels, health stats)."""
    by_arm_job: dict[str, dict[int, list]] = defaultdict(dict)
    events = Counter()
    retries = Counter()
    cuts = Counter()
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ev = row.get('event')
            arm = row.get('arm') or ''
            events[ev] += 1
            if ev == 'sent' and (row.get('attempt') or 1) > 1:
                retries[arm] += 1
            elif ev == 'reply' and row.get('cut'):
                cuts[arm] += 1
            elif ev == 'outcome':
                job = int(row['job'])
                by_arm_job[arm][job] = list(row.get('labels') or [])
    flattened: dict[str, list] = {}
    unanswered_by_arm: dict[str, int] = {}
    total_by_arm: dict[str, int] = {}
    for arm, jobs in by_arm_job.items():
        seq: list = []
        for job_id in sorted(jobs):
            seq.extend(jobs[job_id])
        flattened[arm] = seq
        total_by_arm[arm] = len(seq)
        unanswered_by_arm[arm] = sum(x is None for x in seq)
    health = {
        'events': dict(sorted(events.items())),
        'retries_by_arm': dict(sorted(retries.items())),
        'total_retries': sum(retries.values()),
        'cuts_by_arm': dict(sorted(cuts.items())),
        'total_by_arm': dict(sorted(total_by_arm.items())),
        'unanswered_by_arm': dict(sorted(unanswered_by_arm.items())),
    }
    return flattened, health


def _rate_ratio(m_share: float | None, d_share: float | None) -> float | None:
    if m_share is None or d_share is None:
        return None
    if d_share == 0.0:
        return None if m_share == 0.0 else float('inf')
    return round(m_share / d_share, 4)


def _symmetric_ratio(a: float | None, b: float | None) -> float:
    if a is None or b is None or (a == 0.0 and b == 0.0):
        return 1.0
    hi, lo = max(a, b), min(a, b)
    if lo <= 0.0:
        return 999.0
    return hi / lo


def _build_confusion(conf_raw: dict, name_to_slot: dict[str, str]) -> dict:
    slots = [name_to_slot.get(n, n) for n in conf_raw['order']]
    mat = conf_raw['m_by_d']
    total = sum(sum(row) for row in mat)
    sym_pairs = []
    for i in range(len(slots)):
        for j in range(i + 1, len(slots)):
            ab = mat[i][j]
            ba = mat[j][i]
            tot = ab + ba
            if tot > 0:
                sym_pairs.append({
                    'slot_a': slots[i],
                    'slot_b': slots[j],
                    'total': tot,
                    'share_of_answered': round(tot / total, 4) if total else 0.0,
                    'm_a_d_b': ab,
                    'm_b_d_a': ba,
                    'directional_asymmetry': round(abs(ab - ba) / tot, 4),
                })
    sym_pairs.sort(key=lambda x: (-x['total'], x['slot_a'], x['slot_b']))

    per_role_confusers: dict[str, list[dict]] = {}
    for i, slot in enumerate(slots):
        if slot == 'other':
            continue
        confusers = []
        for j, other_slot in enumerate(slots):
            if i == j:
                continue
            tot = mat[i][j] + mat[j][i]
            if tot > 0:
                confusers.append({
                    'with_slot': other_slot,
                    'total': tot,
                    'm_self_d_other': mat[i][j],
                    'm_other_d_self': mat[j][i],
                })
        confusers.sort(key=lambda x: (-x['total'], x['with_slot']))
        per_role_confusers[slot] = confusers[:3]

    return {
        'n_answered_both': total,
        'slots': slots,
        'm_by_d': mat,
        'top_pairs': sym_pairs[:15],
        'per_role_top_confusers': per_role_confusers,
    }


def _outside_breakdown(
    roles_m: list,
    roles_d: list,
    passing_role_nums: set[int],
    marks_by_num: dict[int, tuple[list, list]],
    area_numbers: list[str] | None = None,
) -> dict:
    n_total = min(len(roles_m), len(roles_d))
    answered_idx = [i for i in range(n_total) if roles_m[i] is not None and roles_d[i] is not None]
    n = len(answered_idx)

    both_passing = 0
    sym_both_other = 0
    sym_both_dropped = 0
    sym_one_other_one_dropped = 0
    asym_m_pass_d_other = 0
    asym_m_pass_d_dropped = 0
    asym_m_other_d_pass = 0
    asym_m_dropped_d_pass = 0
    m_outside_total = 0
    d_outside_total = 0

    sym_outside_indices: list[int] = []
    both_other_indices: list[int] = []
    area_totals: Counter[str] = Counter()
    area_sym_out: Counter[str] = Counter()
    area_m_out: Counter[str] = Counter()
    area_d_out: Counter[str] = Counter()

    for i in answered_idx:
        rm, rd = roles_m[i], roles_d[i]
        mp = rm in passing_role_nums
        dp = rd in passing_role_nums
        if not mp:
            m_outside_total += 1
        if not dp:
            d_outside_total += 1

        if area_numbers is not None and i < len(area_numbers):
            a = area_numbers[i]
            area_totals[a] += 1
            if not mp:
                area_m_out[a] += 1
            if not dp:
                area_d_out[a] += 1

        if mp and dp:
            both_passing += 1
        elif not mp and not dp:
            sym_outside_indices.append(i)
            if area_numbers is not None and i < len(area_numbers):
                area_sym_out[area_numbers[i]] += 1
            if rm == 0 and rd == 0:
                sym_both_other += 1
                both_other_indices.append(i)
            elif rm != 0 and rd != 0:
                sym_both_dropped += 1
            else:
                sym_one_other_one_dropped += 1
        elif mp and not dp:
            if rd == 0:
                asym_m_pass_d_other += 1
            else:
                asym_m_pass_d_dropped += 1
        else:
            if rm == 0:
                asym_m_other_d_pass += 1
            else:
                asym_m_dropped_d_pass += 1

    def _entry(count: int) -> dict:
        return {'count': count, 'share': round(count / n, 4) if n else 0.0}

    sym_total = sym_both_other + sym_both_dropped + sym_one_other_one_dropped
    asym_m_pass = asym_m_pass_d_other + asym_m_pass_d_dropped
    asym_d_pass = asym_m_other_d_pass + asym_m_dropped_d_pass
    asym_total = asym_m_pass + asym_d_pass

    mark_overlap: dict[str, dict] = {}
    for mnum in sorted(marks_by_num):
        mm, md = marks_by_num[mnum]
        if len(mm) < n_total or len(md) < n_total:
            continue
        sym_m_yes = sum(mm[i] == 'yes' for i in sym_outside_indices)
        sym_d_yes = sum(md[i] == 'yes' for i in sym_outside_indices)
        sym_both_yes = sum(mm[i] == 'yes' and md[i] == 'yes' for i in sym_outside_indices)
        bo_both_yes = sum(mm[i] == 'yes' and md[i] == 'yes' for i in both_other_indices)
        mark_overlap[f'mark-{mnum}'] = {
            'on_symmetric_outside': {
                'M_yes': sym_m_yes,
                'D_yes': sym_d_yes,
                'both_yes': sym_both_yes,
                'both_yes_share': round(sym_both_yes / sym_total, 4) if sym_total else 0.0,
            },
            'on_both_other': {
                'both_yes': bo_both_yes,
                'both_yes_share': round(bo_both_yes / len(both_other_indices), 4) if both_other_indices else 0.0,
            },
        }

    area_dist = {}
    for a in sorted(area_totals):
        tot = area_totals[a]
        area_dist[a] = {
            'sentences': tot,
            'outside_share_M': round(area_m_out[a] / tot, 4) if tot else 0.0,
            'outside_share_D': round(area_d_out[a] / tot, 4) if tot else 0.0,
            'symmetric_outside_share': round(area_sym_out[a] / tot, 4) if tot else 0.0,
        }

    return {
        'n_total': n_total,
        'n_answered_both': n,
        'outside_share_M': round(m_outside_total / n, 4) if n else 0.0,
        'outside_share_D': round(d_outside_total / n, 4) if n else 0.0,
        'both_passing': _entry(both_passing),
        'symmetric_outside': {
            **_entry(sym_total),
            'both_other': _entry(sym_both_other),
            'both_dropped_role': _entry(sym_both_dropped),
            'one_other_one_dropped': _entry(sym_one_other_one_dropped),
        },
        'asymmetric_outside': {
            **_entry(asym_total),
            'm_passing_d_outside': {
                **_entry(asym_m_pass),
                'd_other': asym_m_pass_d_other,
                'd_dropped_role': asym_m_pass_d_dropped,
            },
            'm_outside_d_passing': {
                **_entry(asym_d_pass),
                'm_other': asym_m_other_d_pass,
                'm_dropped_role': asym_m_dropped_d_pass,
            },
        },
        'mark_overlap_on_outside': mark_overlap,
        'area_distribution': area_dist,
    }


def _mark_contingency(seq_m: list, seq_d: list) -> dict:
    n = min(len(seq_m), len(seq_d))
    both_yes = m_yes_d_no = m_no_d_yes = both_no = 0
    unsure_m = unsure_d = unans_m = unans_d = 0
    for i in range(n):
        a, b = seq_m[i], seq_d[i]
        if a is None:
            unans_m += 1
        elif a == 'unsure':
            unsure_m += 1
        if b is None:
            unans_d += 1
        elif b == 'unsure':
            unsure_d += 1
        if a in ('yes', 'no') and b in ('yes', 'no'):
            if a == 'yes' and b == 'yes':
                both_yes += 1
            elif a == 'yes' and b == 'no':
                m_yes_d_no += 1
            elif a == 'no' and b == 'yes':
                m_no_d_yes += 1
            else:
                both_no += 1
    compared = both_yes + m_yes_d_no + m_no_d_yes + both_no
    m_pos = both_yes + m_yes_d_no
    d_pos = both_yes + m_no_d_yes
    m_rate = m_pos / compared if compared else 0.0
    d_rate = d_pos / compared if compared else 0.0
    return {
        'compared': compared,
        'contingency': {
            'both_yes': both_yes,
            'm_yes_d_no': m_yes_d_no,
            'm_no_d_yes': m_no_d_yes,
            'both_no': both_no,
        },
        'positive_counts': {'M': m_pos, 'D': d_pos},
        'positive_rates': {'M': round(m_rate, 4), 'D': round(d_rate, 4)},
        'rate_ratio_M_over_D': _rate_ratio(m_rate, d_rate),
        'unsure': {'M': unsure_m, 'D': unsure_d},
        'unanswered': {'M': unans_m, 'D': unans_d},
    }


def _classify_failure_modes(
    cand: dict,
    per_role_confusers: dict[str, list[dict]],
    unanswered_rate: float,
) -> tuple[list[str], str | None]:
    if cand['outcome'].startswith('passed'):
        return [], None
    modes: list[str] = []
    dec_set = f"set {cand['decided_on_set']}"
    fig = cand['figures'].get(dec_set) or {}
    mean_share = fig.get('mean_share')
    share = fig.get('share') or {}
    m_share = share.get('M')
    d_share = share.get('D')
    reason = (cand.get('reason') or '').lower()

    if 'rare' in reason or (mean_share is not None and mean_share < SHARE_BAR):
        modes.append('low_prevalence')
    if _symmetric_ratio(m_share, d_share) >= ASYMMETRY_RATIO_BAR or (
        m_share is not None and d_share is not None and abs(m_share - d_share) >= ASYMMETRY_ABS_BAR
    ):
        modes.append('asymmetric_threshold')
    slot = f"{cand['kind']}-{cand['number']}"
    if cand['kind'] == 'role':
        top_c = per_role_confusers.get(slot) or []
        if top_c and sum(x['total'] for x in top_c[:2]) >= 2:
            modes.append('boundary_confusion')
    if cand['decided_on_set'] == 2:
        k1 = (cand['figures'].get('set 1') or {}).get('kappa')
        k2 = fig.get('kappa')
        if k1 is not None and k2 is not None and (k2 - k1) <= 0.05 and k2 < KAPPA_BAR:
            modes.append('ambiguous_definition')
    if unanswered_rate >= UNANSWERED_LOSS_BAR:
        modes.append('prompt_or_format_loss')
    if not modes:
        modes.append('ambiguous_definition')
    return modes, modes[0]


def _load_area_numbers(mv42_dir: Path) -> dict[str, list[str]]:
    """Optional opaque area-number mapping (area-1..area-K) for set 1 & set 2 if MV-40 freeze + frame exist."""
    moves_dir = mv42_dir.parent
    mv40_path = moves_dir / 'mv40-r313' / 'freeze.json'
    if not mv40_path.is_file():
        return {}
    try:
        from experiments import candidate_test as ct
        from experiments import moves_zones as mz
        root = moves_dir.parent
        pinned, _, _, paths = mz._stage_setup(root, moves_dir / 'zones2-r313', None, mz.GATE_2)
        area_of = mz.areas_of(paths['frame.jsonl'])
        mv40 = json.loads(mv40_path.read_bytes())
        sets = ct.sets_of(mv40)
        distinct_areas = sorted(set(area_of.values()))
        area_to_num = {a: f'area-{idx}' for idx, a in enumerate(distinct_areas, 1)}
        out = {}
        for s_num in (1, 2):
            rows = ct.rows_of(sets[s_num])
            out[f'set {s_num}'] = [area_to_num.get(area_of.get(sec[0], ''), 'area-0') for sec, _ in rows]
        return out
    except Exception:
        return {}


def _atomic_write_json(path: Path, payload: dict) -> str:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    raw = (json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')
    with part.open('wb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.chmod(part, 0o600)
    os.replace(part, path)
    return hashlib.sha256(raw).hexdigest()


def diagnose(
    mv42_dir: Path = DEFAULT_MV42_DIR,
    out_path: Path = DEFAULT_OUT,
    *,
    pinned_hashes: dict[str, str] = PINNED_MV42_HASHES,
) -> dict:
    """Run MV-42 failure-mode diagnosis on stored files (zero model requests)."""
    inputs_sha = _verify_pinned(mv42_dir, pinned_hashes)
    mv42_list = json.loads((mv42_dir / 'list.json').read_bytes())
    mv42_rev = json.loads((mv42_dir / 'revisions.json').read_bytes())
    mv42_res = json.loads((mv42_dir / 'results.json').read_bytes())

    arms_m, health_m = _stream_journal(mv42_dir / 'requests-M.jsonl')
    arms_d, health_d = _stream_journal(mv42_dir / 'requests-D.jsonl')

    name_to_slot: dict[str, str] = {'other': 'other'}
    for r in mv42_list['roles']:
        name_to_slot[r['name']] = f"role-{r['number']}"
    for m in mv42_list['marks']:
        name_to_slot[m['name']] = f"mark-{m['number']}"

    revised_slots = {f"{x['kind']}-{x['number']}" for x in mv42_rev.get('stand', [])}

    role_confusion = {
        sname: _build_confusion(mv42_res['beside']['confusion'][sname], name_to_slot)
        for sname in ('set 1', 'set 2')
        if sname in mv42_res['beside']['confusion']
    }

    passing_role_nums = {
        int(c['number'])
        for c in mv42_res['candidates']
        if c['kind'] == 'role' and c['outcome'].startswith('passed')
    }

    candidates_out: list[dict] = []
    failure_mode_counts: Counter[str] = Counter()
    for c in mv42_res['candidates']:
        slot = f"{c['kind']}-{c['number']}"
        dec_set = f"set {c['decided_on_set']}"
        per_conf = role_confusion.get(dec_set, {}).get('per_role_top_confusers', {})

        arm_key = f"set{c['decided_on_set']}:roles" if c['kind'] == 'role' else f"set{c['decided_on_set']}:mark {c['number']}"
        tot_m = health_m['total_by_arm'].get(arm_key, 0)
        tot_d = health_d['total_by_arm'].get(arm_key, 0)
        un_m = health_m['unanswered_by_arm'].get(arm_key, 0)
        un_d = health_d['unanswered_by_arm'].get(arm_key, 0)
        unans_rate = max(un_m / tot_m if tot_m else 0.0, un_d / tot_d if tot_d else 0.0)

        modes, primary = _classify_failure_modes(c, per_conf, unans_rate)
        if primary:
            failure_mode_counts[primary] += 1

        def _fmt_set(sname: str) -> dict | None:
            f = c['figures'].get(sname)
            if not f:
                return None
            sh = f.get('share') or {}
            sm, sd = sh.get('M'), sh.get('D')
            ratio = _rate_ratio(sm, sd)
            if ratio == float('inf'):
                ratio = None
            return {
                'kappa': f.get('kappa'),
                'kappa_ci': f.get('kappa_ci'),
                'share_M': sm,
                'share_D': sd,
                'mean_share': f.get('mean_share'),
                'rate_ratio_M_over_D': ratio,
                'asymmetry_abs': round(abs(sm - sd), 4) if sm is not None and sd is not None else None,
            }

        f1 = _fmt_set('set 1')
        f2 = _fmt_set('set 2')
        rev_delta = (
            round(f2['kappa'] - f1['kappa'], 4)
            if f1 and f2 and f1['kappa'] is not None and f2['kappa'] is not None
            else None
        )
        candidates_out.append({
            'slot': slot,
            'kind': c['kind'],
            'number': c['number'],
            'decided_on_set': c['decided_on_set'],
            'outcome': c['outcome'],
            'reason': c.get('reason'),
            'revised': slot in revised_slots,
            'set 1': f1,
            'set 2': f2,
            'revision_delta_kappa': rev_delta,
            'unanswered_rate_max': round(unans_rate, 4),
            'failure_modes': modes,
            'primary_failure_mode': primary,
        })

    area_numbers_by_set = _load_area_numbers(mv42_dir)
    marks_set1 = {
        m['number']: (arms_m.get(f"set1:mark {m['number']}", []), arms_d.get(f"set1:mark {m['number']}", []))
        for m in mv42_list['marks']
    }
    marks_set2 = {
        m['number']: (arms_m.get(f"set2:mark {m['number']}", []), arms_d.get(f"set2:mark {m['number']}", []))
        for m in mv42_list['marks']
        if f"set2:mark {m['number']}" in arms_m and f"set2:mark {m['number']}" in arms_d
    }

    outside_breakdown = {}
    for s_num, marks_map in ((1, marks_set1), (2, marks_set2)):
        sname = f'set {s_num}'
        rm = arms_m.get(f'set{s_num}:roles', [])
        rd = arms_d.get(f'set{s_num}:roles', [])
        if rm and rd:
            outside_breakdown[sname] = _outside_breakdown(
                rm, rd, passing_role_nums, marks_map, area_numbers_by_set.get(sname)
            )

    # Mark-2 (boosted) diagnosis
    mark2_cand = next((c for c in candidates_out if c['slot'] == 'mark-2'), None)
    mark2_diag: dict = {
        'slot': 'mark-2',
        'kappa_set1': mark2_cand['set 1']['kappa'] if mark2_cand and mark2_cand['set 1'] else None,
        'kappa_set2': mark2_cand['set 2']['kappa'] if mark2_cand and mark2_cand['set 2'] else None,
        'revision_delta_kappa': mark2_cand['revision_delta_kappa'] if mark2_cand else None,
        'set 1': _mark_contingency(arms_m.get('set1:mark 2', []), arms_d.get('set1:mark 2', [])),
        'set 2': _mark_contingency(arms_m.get('set2:mark 2', []), arms_d.get('set2:mark 2', [])),
        'overlap_with_other_marks_set1': {},
    }
    m2_m1, m2_d1 = arms_m.get('set1:mark 2', []), arms_d.get('set1:mark 2', [])
    for m in mv42_list['marks']:
        mnum = m['number']
        if mnum == 2:
            continue
        om_m = arms_m.get(f'set1:mark {mnum}', [])
        om_d = arms_d.get(f'set1:mark {mnum}', [])
        n_m = min(len(m2_m1), len(om_m))
        n_d = min(len(m2_d1), len(om_d))
        m_m2_yes = sum(m2_m1[i] == 'yes' for i in range(n_m))
        d_m2_yes = sum(m2_d1[i] == 'yes' for i in range(n_d))
        m_both = sum(m2_m1[i] == 'yes' and om_m[i] == 'yes' for i in range(n_m))
        d_both = sum(m2_d1[i] == 'yes' and om_d[i] == 'yes' for i in range(n_d))
        mark2_diag['overlap_with_other_marks_set1'][f'mark-{mnum}'] = {
            'M_co_yes': m_both,
            'M_share_of_mark2_yes': round(m_both / m_m2_yes, 4) if m_m2_yes else 0.0,
            'D_co_yes': d_both,
            'D_share_of_mark2_yes': round(d_both / d_m2_yes, 4) if d_m2_yes else 0.0,
        }

    payload = {
        'row': 'MV-63-part-a',
        'basis': 'LLM-built diagnostic over audited MV-42 journals (MiniMax-M3 vs deepseek-flash); no person confirmed it',
        'model_requests_sent': 0,
        'mv42_examples_in_prompt': bool(mv42_list.get('examples', False)),
        'inputs_sha256': inputs_sha,
        'summary_counts': {
            'roles_total': sum(c['kind'] == 'role' for c in candidates_out),
            'roles_passed': sum(c['kind'] == 'role' and c['outcome'].startswith('passed') for c in candidates_out),
            'roles_dropped': sum(c['kind'] == 'role' and not c['outcome'].startswith('passed') for c in candidates_out),
            'marks_total': sum(c['kind'] == 'mark' for c in candidates_out),
            'marks_passed': sum(c['kind'] == 'mark' and c['outcome'].startswith('passed') for c in candidates_out),
            'marks_dropped': sum(c['kind'] == 'mark' and not c['outcome'].startswith('passed') for c in candidates_out),
            'primary_failure_modes': dict(sorted(failure_mode_counts.items())),
        },
        'candidates': candidates_out,
        'role_confusion': role_confusion,
        'outside_breakdown': outside_breakdown,
        'mark2_diagnosis': mark2_diag,
        'journal_health': {'M': health_m, 'D': health_d},
    }

    out_sha = _atomic_write_json(out_path, payload)
    return {
        'row': 'MV-63-part-a',
        'stage': 'diagnose',
        'model_requests_sent': 0,
        'diagnosis_sha256': out_sha,
        'inputs_sha256': inputs_sha,
        'summary_counts': payload['summary_counts'],
        'outside_set2': {
            'n_answered_both': outside_breakdown.get('set 2', {}).get('n_answered_both'),
            'outside_share_M': outside_breakdown.get('set 2', {}).get('outside_share_M'),
            'outside_share_D': outside_breakdown.get('set 2', {}).get('outside_share_D'),
            'symmetric_outside_share': outside_breakdown.get('set 2', {}).get('symmetric_outside', {}).get('share'),
            'asymmetric_outside_share': outside_breakdown.get('set 2', {}).get('asymmetric_outside', {}).get('share'),
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='MV-63 Part A: diagnose MV-42 failure modes (zero model requests).')
    sub = parser.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('diagnose')
    p.add_argument('--mv42-dir', type=Path, default=DEFAULT_MV42_DIR)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    result = diagnose(mv42_dir=args.mv42_dir, out_path=args.out)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
