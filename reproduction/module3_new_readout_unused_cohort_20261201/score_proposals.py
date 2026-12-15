"""Pair frozen old and new proposals on a previously qualified evaluation cohort."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


CLASSES = ('no_amd', 'dry_amd', 'pcv', 'wet_amd')
TARGET = {'pcv': 'wet_amd', 'wet_amd': 'pcv'}
LOGITS = tuple(f'new_{label}_logit' for label in CLASSES)
PREDICTION_FIELDS = ('baseline', 'old_proposal', 'old_final', *LOGITS)
OUTCOME = ('no_proposal', 'repair', 'harm', 'wrong_to_wrong')


def load_rows(path, required):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or not {'record_id', *required} <= set(fields):
            raise ValueError(f'{path}: missing or duplicate CSV headers')
        rows = {}
        for row in reader:
            record = row['record_id']
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f'{path}: incomplete row for {record!r}')
            if not record or record != record.strip() or record in rows:
                raise ValueError(f'{path}: invalid or duplicate ID {record!r}')
            rows[record] = row
    if not rows:
        raise ValueError(f'{path}: no records')
    return rows


def classify_change(before, proposal, truth):
    if not proposal or proposal == before:
        return 'no_proposal'
    if proposal == truth:
        return 'repair'
    if before == truth:
        return 'harm'
    return 'wrong_to_wrong'


def evaluate(roster, predictions):
    if roster.keys() != predictions.keys():
        raise ValueError('Prediction IDs and the frozen roster do not match exactly')

    counts = Counter()
    by_direction = defaultdict(Counter)
    detail = []
    for record, label in roster.items():
        truth = label['truth']
        row = predictions[record]
        baseline, old_proposal, old_final = (row[key] for key in PREDICTION_FIELDS[:3])
        if any(value not in CLASSES for value in (truth, baseline, old_final)):
            raise ValueError(f'{record}: invalid truth, baseline or old final label')
        alternate = TARGET.get(baseline)
        if (old_proposal and old_proposal != alternate) or old_final not in (baseline, old_proposal):
            raise ValueError(f'{record}: old proposal or writeback violates the fixed two-class interface')
        logits = {label: float(row[key]) for label, key in zip(CLASSES, LOGITS)}
        if not all(math.isfinite(value) for value in logits.values()):
            raise ValueError(f'{record}: non-finite new logit')
        top = [label for label, score in logits.items() if score == max(logits.values())]
        new_proposal = alternate if alternate and top == [alternate] else ''
        old_outcome = classify_change(baseline, old_proposal, truth)
        new_outcome = classify_change(baseline, new_proposal, truth)
        new_hits_old_miss = new_outcome == 'repair' and not old_proposal
        new_hits_old_filtered = new_outcome == 'repair' and old_outcome == 'repair' and old_final == baseline
        newly_proposed_harm = new_outcome == 'harm' and not old_proposal
        new_harm_to_old_correct = bool(new_proposal) and old_final == truth and new_proposal != truth
        direction = f'{baseline}->{alternate}' if alternate else 'outside_pair'
        tags = Counter({
            'records': 1,
            'baseline_errors': int(baseline != truth),
            'repairable_baseline_errors': int(truth == alternate),
            'originally_missed_repairs_proposed_by_new': int(new_hits_old_miss),
            'old_proposed_but_filtered_repairs_also_proposed_by_new': int(new_hits_old_filtered),
            'old_repairs_not_proposed_by_new': int(old_outcome == 'repair' and new_outcome != 'repair'),
            'harms_newly_proposed_relative_to_old_proposals': int(newly_proposed_harm),
            'new_proposals_that_would_harm_old_final_correct': int(new_harm_to_old_correct),
            'old_applied_repairs': int(baseline != truth and old_final == truth),
            'old_applied_harms': int(baseline == truth and old_final != truth),
            f'old_{old_outcome}': 1,
            f'new_{new_outcome}': 1,
        })
        counts.update(tags)
        by_direction[direction].update(tags)
        detail.append({
            'record_id': record, 'truth': truth, 'baseline': baseline,
            'old_proposal': old_proposal, 'old_final': old_final,
            'new_proposal': new_proposal, 'direction': direction,
            'old_proposal_outcome': old_outcome, 'new_proposal_outcome': new_outcome,
            'new_hits_old_miss': new_hits_old_miss,
            'new_hits_old_filtered': new_hits_old_filtered,
            'newly_proposed_harm': newly_proposed_harm,
            'new_harm_to_old_correct': new_harm_to_old_correct,
            **{key: logits[label] for label, key in zip(CLASSES, LOGITS)},
        })
    for group in (counts, *by_direction.values()):
        for variant in ('old', 'new'):
            for outcome in OUTCOME:
                group.setdefault(f'{variant}_{outcome}', 0)
    return counts, dict(by_direction), detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roster', type=Path, help='Frozen CSV with record_id and truth')
    parser.add_argument('predictions', type=Path, help='Frozen CSV with record_id, baseline, old_proposal, old_final and four new logits')
    parser.add_argument('output', type=Path, help='New directory to hold JSON and per-record CSV')
    args = parser.parse_args()
    roster = load_rows(args.roster, ('truth',))
    predictions = load_rows(args.predictions, PREDICTION_FIELDS)
    counts, directions, detail = evaluate(roster, predictions)
    inputs = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (args.roster, args.predictions)}
    args.output.mkdir(exist_ok=False)
    summary = {'mode': 'proposal_only', 'input_SHA256': inputs,
               'counts': counts, 'by_direction': directions}
    with (args.output / 'summary.json').open('x', encoding='utf-8') as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    with (args.output / 'per_record.csv').open('x', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(detail[0]))
        writer.writeheader()
        writer.writerows(detail)


if __name__ == '__main__':
    main()
