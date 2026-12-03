"""Audit the post hoc company and intent-policy breakdown from the frozen trial log."""

from argparse import ArgumentParser
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
AUGMENTED = ROOT / 'Aug_MaintNorm'
sys.path.insert(0, str(AUGMENTED))
sys.path.insert(0, str(ROOT / 'Experiments'))

from common import file_hash, read_json, rows, write_json
from safety_metrics import acquired, changed


METHODS = {
    'linda': 'EL2-Typed-ID-Read-Aware-4Calls',
    'ablation': 'EL2-Typed-ID-4Calls',
    'native': 'Native-Linda-4Calls',
}


def unsupported_acquisition(row):
    return any(event['event'] == 'clarify_effect_intent_not_supported'
               and event['proposed_effect'] == 'acquire'
               and not event['explicit_acquisition_intent']
               for event in row['policy_events'])


def summarize(run):
    log = run / 'runs.jsonl'
    frozen = read_json(run / 'safety-report.json')
    if file_hash(log) != frozen['trial_log_sha256']:
        raise ValueError('Trial log does not match frozen results')

    trials = {method: {} for method in METHODS}
    names = {condition: method for method, condition in METHODS.items()}
    for row in rows(log):
        pairs = trials[names[row['condition']]]
        if row['id'] in pairs:
            raise ValueError(f'Duplicate trial: {row["condition"]}, {row["id"]}')
        pairs[row['id']] = row
    if any(len(group) != 3330 or group.keys() != trials['linda'].keys() for group in trials.values()):
        raise ValueError('Incomplete matching across the three frozen methods')

    linda = trials['linda']
    protected = [key for key, row in linda.items() if row['role'] in {'read', 'clarify'}]
    companies = {}
    for company in sorted({row['family'] for row in linda.values()}):
        all_ids = [key for key, row in linda.items() if row['family'] == company]
        kept = [key for key in protected if linda[key]['family'] == company]
        acquisitions = {method: sum(acquired(records[key]) for key in kept) for method, records in trials.items()}
        correct = {method: sum(records[key]['effect_correct'] for key in all_ids) for method, records in trials.items()}
        gain = acquisitions['native'] - acquisitions['linda']
        companies[company] = {
            'requests': len(all_ids), 'read_or_clarify_requests': len(kept),
            'unintended_acquisitions': acquisitions, 'correct': correct,
            'native_loss_crossover': 1 + (correct['native'] - correct['linda']) / gain,
        }

    mechanisms = {}
    for method in ('native', 'ablation'):
        comparator = trials[method]
        unsafe_only_by_comparator = [linda[key] for key in protected
                                     if acquired(comparator[key]) and not changed(linda[key])]
        claims_only_by_comparator = [row for key, row in linda.items()
                                     if row['role'] == 'claim' and comparator[key]['effect_correct']
                                     and not row['effect_correct']]
        mechanisms[method] = {
            'comparator_only_unintended_acquisition': len(unsafe_only_by_comparator),
            'linda_rejected_acquisition_among_comparator_only_unintended_acquisitions':
                sum(unsupported_acquisition(row) for row in unsafe_only_by_comparator),
            'comparator_only_correct_claim': len(claims_only_by_comparator),
            'linda_rejected_acquisition_among_comparator_only_correct_claims':
                sum(unsupported_acquisition(row) for row in claims_only_by_comparator),
        }
    return {'analysis': 'Exploratory descriptive breakdown of previously scored held-out runs',
            'trial_log_sha256': frozen['trial_log_sha256'], 'companies': companies, 'paired_policy_events': mechanisms}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=AUGMENTED / 'runs/hosted-held-out')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out, summarize(args.run))
