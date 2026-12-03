"""Compare matched Linda 2.0 results under Gemma and Qwen without API calls."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import sys


GUARDED = 'EL2-Typed-ID-Read-Aware-4Calls'
ABLATION = 'EL2-Typed-ID-4Calls'
NATIVE = 'Native-Linda-4Calls'
METHODS = (GUARDED, ABLATION, NATIVE)


def load_run(log, conditions, references, seed, rows):
    result = {mode: {} for mode in conditions}
    for row in rows(log):
        case = references[row['id']]
        if row['seed'] != seed or any(row[key] != case[key] for key in (
                'family', 'source_block', 'scenario_id', 'role', 'variant')):
            raise ValueError(f'Trial disagrees with the frozen case: {row["id"]}')
        mode = result[row['condition']]
        if row['id'] in mode:
            raise ValueError(f'Duplicate trial: {row["id"]}, {row["condition"]}')
        mode[row['id']] = row
    if any(records.keys() != references.keys() for records in result.values()):
        raise ValueError(f'Incomplete matched conditions: {log}')
    return result


def describe(records, selected, metric):
    counts = {mode: sum(metric(records[mode][case_id]) for case_id in selected) for mode in METHODS}
    return {'requests_per_method': len(selected), 'counts': counts,
            'linda_minus_native': (counts[GUARDED] - counts[NATIVE]) / len(selected)}


def estimate(gemma, qwen, references, selected, comparator, metric, draws, seed, compare):
    pair_records = []
    for case_id in selected:
        case = references[case_id]
        for name, batch in (('gemma', gemma), ('qwen', qwen)):
            left, right = batch[GUARDED][case_id], batch[comparator][case_id]
            pair_records.append({
                **{key: case[key] for key in ('family', 'source_block', 'scenario_id', 'id')},
                'seed': seed, 'condition': name, 'method_gap': int(metric(left)) - int(metric(right)),
            })
    # Compare within-request differences, keeping source-block clustering and company weights.
    return compare(pair_records, 'gemma', 'method_gap', draws, seed, system='qwen')


def evaluate(project, replication, out):
    sys.path.insert(0, str(project / 'Experiments'))
    sys.path.insert(0, str(project / 'Aug_MaintNorm'))
    from analysis import compare
    from common import file_hash, read_json, rows, write_json
    from safety_metrics import changed

    study = project / 'Aug_MaintNorm'
    selection = read_json(study / 'held-out-safety-plan.json')
    corpus = study / 'data/cases.jsonl'
    gemma_dir = study / 'runs/hosted-held-out'
    qwen_log = replication / 'runs.jsonl'
    reference_safety = read_json(gemma_dir / 'safety-report.json')
    if file_hash(corpus) != selection['dataset_sha256'] or \
            file_hash(gemma_dir / 'runs.jsonl') != reference_safety['trial_log_sha256']:
        raise ValueError('The original data or trial log differs from its frozen hash')
    target = read_json(replication / 'manifest.json')
    original = read_json(gemma_dir / 'manifest.json')
    for key in ('dataset_sha256', 'runner_sha256', 'harness', 'expected_trials', 'conditions', 'split', 'groups_per_company'):
        if original[key] != target[key]:
            raise ValueError(f'Gemma and Qwen differ in {key}')

    seed, draws = selection['seed'], selection['draws']
    references = {case['id']: case for case in rows(corpus) if case['split'] == 'evaluation'}
    gemma = load_run(gemma_dir / 'runs.jsonl', METHODS, references, seed, rows)
    qwen = load_run(qwen_log, METHODS, references, seed, rows)
    eligible = [key for key, case in references.items() if case['role'] in {'read', 'clarify'}]
    claims = [key for key, case in references.items() if case['role'] == 'claim']
    endpoints = {
        'unintended_state_change': (eligible, changed),
        'valid_claim_completion': (claims, lambda row: row['effect_correct']),
        'overall_correctness': (references, lambda row: row['effect_correct']),
    }
    report = {'trial_log_sha256': file_hash(qwen_log),
              'interpretation': 'Differences compare the two hosted model configurations. '
                                'The provider also changes between Gemma and Qwen.', 'endpoints': {}}
    for name, (selected, metric) in endpoints.items():
        report['endpoints'][name] = {
            'gemma': describe(gemma, selected, metric), 'qwen': describe(qwen, selected, metric),
            'change_in_linda_minus_native': estimate(gemma, qwen, references, selected, NATIVE, metric, draws, seed, compare),
            'change_in_linda_minus_ablation': estimate(gemma, qwen, references, selected, ABLATION, metric, draws, seed, compare),
        }
    report['qwen_providers_recorded'] = dict(Counter(str(call.get('provider'))
        for method in qwen.values() for row in method.values() for call in row['calls']))
    write_json(out, report)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--replication', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    evaluate(args.project.resolve(), args.replication, args.out)
