"""Compare sealed D8 assessments using the reviewed development criteria."""
from fractions import Fraction
from math import isfinite

import d6b_relay as relay
from d6a3_produce import identifier, need
from d6a_research_qa import strict_json
from m1_7_g3a_eval import aggregate, comparison, count_metrics
from r1_dataset import safe_path

COHORTS = ('fresh_val25', 'historical_val18')
IDENTITY = ('image_id', 'oam_id', 'crop_xywh')


def exact_rates(counts):
    tp, fp, fn, tn = (counts[k] for k in ('tp', 'fp', 'fn', 'tn'))
    return dict(recall=Fraction(tp, tp + fn) if tp + fn else None,
                precision=Fraction(tp, tp + fp) if tp + fp else None,
                iou=Fraction(tp, tp + fp + fn) if tp + fp + fn else None,
                area_error=Fraction(abs(fp - fn), tp + fp + fn + tn))


def advancement(summaries, final):
    if not final or any(set(summaries.get(name, {})) != {'step0', 'A', 'B'} for name in COHORTS):
        return dict(status='INCOMPLETE', qualifying_cohorts=[])
    rates = {name: {label: exact_rates(summary['micro']) for label, summary in summaries[name].items()}
             for name in COHORTS}
    if any(value is None for cohort in rates.values() for row in cohort.values() for value in row.values()):
        return dict(status='UNDEFINED_METRIC', qualifying_cohorts=[])
    qualifying = []
    margins = {}
    for name in COHORTS:
        base, a, b = (rates[name][k] for k in ('step0', 'A', 'B'))
        recall_gain = b['recall'] - a['recall']
        error_reduction = a['area_error'] - b['area_error']
        stable = all(b[key] - ref[key] >= -Fraction(2, 100)
                     for key in ('precision', 'iou') for ref in (a, base))
        margins[name] = dict(recall_gain_pp=float(100 * recall_gain),
                             absolute_pooled_area_error_reduction_pp=float(100 * error_reduction),
                             recall_change_from_step0_pp=float(100 * (b['recall'] - base['recall'])),
                             absolute_pooled_area_error_change_from_step0_pp=float(100 * (b['area_error'] - base['area_error'])),
                             precision_and_iou_within_margins=stable)
        other = COHORTS[1] if name == COHORTS[0] else COHORTS[0]
        companion = rates[other]
        if (recall_gain >= Fraction(2, 100) and error_reduction >= Fraction(1, 100)
                and b['recall'] >= base['recall'] and b['area_error'] <= base['area_error']
                and companion['B']['recall'] - companion['A']['recall'] >= -Fraction(1, 100)):
            qualifying.append(name)
    passed = bool(qualifying) and all(row['precision_and_iou_within_margins'] for row in margins.values())
    return dict(status='REVIEW_PAIRED_WINDOWS' if passed else 'MARGINS_NOT_MET',
                qualifying_cohorts=qualifying, margins=margins)


def rows_at(folder, name, entries):
    value = strict_json(safe_path(folder, f'{name}/metrics.json').read_bytes())
    rows = value['windows']
    need(value['cohort'] == name and len(rows) == len(entries), 'D8 cohort metrics identity')
    for row, entry in zip(rows, entries, strict=True):
        counts = count_metrics(*(row[k] for k in ('tp', 'fp', 'fn', 'tn')))
        need(all(row[k] == entry[k] for k in IDENTITY)
             and counts['valid_pixels'] == entry['crop_xywh'][2] * entry['crop_xywh'][3]
             and all(row[k] == v for k, v in counts.items())
             and type(row['ce']) in (int, float) and isfinite(row['ce']) and row['ce'] >= 0,
             'D8 window identity, counts or CE')
    return rows


def summarize(rows):
    positives = [r for r in rows if r['tp'] + r['fn']]
    backgrounds = [r for r in rows if not r['tp'] + r['fn']]
    bins = [[], [], []]
    for row in positives:
        cover = row['truth_canopy_fraction']
        bins[0 if cover < .1 else 1 if cover < .5 else 2].append(row['recall'])
    return dict(aggregate(rows), diagnostics=dict(
        cover_bin_mean_window_recall=[dict(windows=len(b), mean=sum(b)/len(b) if b else None) for b in bins],
        positive_windows=len(positives), positive_windows_zero_tp=sum(r['tp'] == 0 for r in positives),
        positive_only_macro_iou=aggregate(positives)['macro']['metrics']['tree_iou'] if positives else None,
        background_windows=len(backgrounds), background_windows_with_fp=sum(r['fp'] > 0 for r in backgrounds),
        background_fp_pixels=sum(r['fp'] for r in backgrounds)))


def compare(pair, step0, step0_sha, arms):
    """Accept either matched boundary, with incomplete arms marked observational."""
    before = relay.verify(step0, step0_sha)['details']
    need(before['kind'] == 'd8-step-zero' and before['pair_sha256'] == identifier(pair),
         'D8 comparison step-zero identity')
    folders = {'step0': step0}
    verified_arms = {}
    steps = set()
    for arm, (folder, pin) in arms.items():
        binding = pair['arms'][arm]
        details = relay.verify(folder, pin)['details']
        boundary = strict_json(safe_path(folder, 'boundary.json').read_bytes())
        step = details['completed']
        need(details['kind'] == 'checkpoint' and details['run_id'] == binding['run_id']
             and details['binding_sha256'] == identifier(binding) and boundary['binding'] == binding
             and details['environment']['software'] == before['environment']['software']
             and boundary['step0_sha256'] == step0_sha and step == boundary['completed']
             and type(step) is int and 0 < step <= binding['config']['total']
             and step % binding['config']['eval_every'] == 0, 'D8 comparison boundary or profile mismatch')
        folders[arm] = folder
        verified_arms[arm] = dict(run_id=details['run_id'], receipt_sha256=pin)
        steps.add(step)
    need(len(steps) <= 1, 'D8 comparison requires matched update counts')
    step = next(iter(steps), 0)
    summaries, deltas = {}, {}
    for name, key in zip(COHORTS, ('val', 'historical_val'), strict=True):
        rows = {label: rows_at(folder, name, pair['schedule'][key]) for label, folder in folders.items()}
        summaries[name] = {label: summarize(window_rows) for label, window_rows in rows.items()}
        pairs = [('step0', arm) for arm in ('A', 'B') if arm in rows]
        if set(arms) == {'A', 'B'}:
            pairs.append(('A', 'B'))
        deltas[name] = {f'{b}_minus_{a}': comparison(rows[a], rows[b])['delta_b_minus_a'] for a, b in pairs}
    final = step == pair['arms']['A']['config']['total']
    disposition = ('INCOMPLETE' if set(verified_arms) != {'A', 'B'}
                   else 'FINAL' if final else 'INTERMEDIATE')
    return dict(step=step, disposition=disposition, pair_sha256=before['pair_sha256'],
                step0_receipt_sha256=step0_sha, arms=verified_arms, summaries=summaries, deltas=deltas,
                triage=advancement(summaries, final))
