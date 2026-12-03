"""Rebuild the benchmark and verify the published results without API calls."""

from collections import defaultdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
AUGMENTED = ROOT / 'Aug_MaintNorm'
sys.path.insert(0, str(AUGMENTED))

from build import generate, tokens
from common import file_hash, read_json, rows
from compare_owl_t import BASE, CONDITION, OUT, compare_to_linda, frozen_inputs
from run import condition_report, summarize as summarize_run
from runner import effect_correct
from safety_metrics import score, summarize as summarize_safety


def require_equal(actual, expected, description):
    if actual != expected:
        raise ValueError(f'Mismatch: {description}')


def verify_dataset(cases, scratch):
    manifest = read_json(AUGMENTED / 'data/manifest.json')
    rebuilt = scratch / 'rebuilt'
    generate(rebuilt, manifest['seed'], manifest['development_fraction'])
    require_equal(rows(rebuilt / 'cases.jsonl'), cases, 'regenerated benchmark')
    by_split = defaultdict(set)
    for case in cases:
        by_split[case['split']].update(tokens(item['description']) for item in case['fixtures'])
    require_equal(by_split['development'] & by_split['evaluation'], set(), 'description overlap')


def verify_run_labels(records, cases):
    references = {case['id']: case for case in cases}
    for row in records:
        case = references[row['id']]
        require_equal(row['role'], case['role'], f'{row["id"]} reference role')
        require_equal(row['variant'], case['variant'], f'{row["id"]} reference variant')
        correct = effect_correct(case['reference'], case['target_ids'], row['reply'], row['before'], row['after'])
        require_equal(row['effect_correct'], correct, f'{row["id"]} scored effect')
        wrong = not correct and (row['reply']['status'] == 'SUCCESS' or row['before'] != row['after'])
        require_equal(row['wrong_effect'], wrong, f'{row["id"]} scored wrong effect')


def verify_qwen(evaluation, group_counts):
    directory = AUGMENTED / 'QwenReplication' / 'held-out-near'
    manifest = read_json(directory / 'manifest.json')
    published = read_json(directory / 'report.json')
    records = rows(directory / 'runs.jsonl')
    require_equal(file_hash(AUGMENTED / 'data/cases.jsonl'), manifest['dataset_sha256'], 'Qwen dataset hash')
    require_equal(len(records), manifest['expected_trials'], 'Qwen manifest trial count')
    require_equal(len(records), published['trial_count'], 'Qwen report trial count')
    require_equal(group_counts, published['work_order_groups_by_company'], 'Qwen company group counts')
    expected = {(case['id'], condition) for case in evaluation for condition in manifest['conditions']}
    actual = {(record['id'], record['condition']) for record in records}
    require_equal(actual, expected, 'Qwen complete request and condition pairs')
    require_equal(len(actual), len(records), 'Qwen unique trial records')
    verify_run_labels(records, evaluation)
    for condition in manifest['conditions']:
        subset = [row for row in records if row['condition'] == condition]
        totals = condition_report(subset)
        require_equal(totals, published['conditions'][condition]['overall'],
                      f'Qwen {condition} completion, state changes, time, and cost')
    print(f'Verified {len(records):,} Qwen trials, including API charges and request latency.')


def main():
    plan, frozen_safety, evaluation, _, identity = frozen_inputs()
    require_equal(identity, read_json(OUT / 'manifest.json')['frozen_inputs'], 'OWL-T frozen inputs')
    cases = rows(AUGMENTED / 'data/cases.jsonl')
    with TemporaryDirectory() as scratch_dir:
        scratch = Path(scratch_dir)
        verify_dataset(cases, scratch)
        output = scratch / 'safety-report.json'
        score(BASE, AUGMENTED / 'data', output, AUGMENTED / 'held-out-safety-plan.json')
        require_equal(read_json(output), frozen_safety, 'primary safety report')

    existing = rows(BASE / 'runs.jsonl')
    adapter = rows(OUT / 'evaluation.jsonl')
    verify_run_labels(existing + adapter, evaluation)
    manifest = read_json(BASE / 'manifest.json')
    groups = identity['work_order_groups_by_company']
    full = summarize_run(existing, manifest['conditions'], plan, groups, None)
    published = read_json(BASE / 'report.json')
    for key in ('trial_count', 'conditions', 'paired_comparisons_by_role'):
        require_equal(full[key], published[key], f'primary report {key}')

    supplemental = read_json(OUT / 'safety-report.json')
    require_equal(file_hash(OUT / 'evaluation.jsonl'), supplemental['evaluation_log_sha256'], 'OWL-T log hash')
    require_equal(summarize_safety(adapter), supplemental['conditions'][CONDITION], 'OWL-T safety report')
    addon = summarize_run(adapter, [CONDITION], plan, groups, None)['conditions'][CONDITION]
    require_equal(addon, supplemental['supplemental_condition'], 'OWL-T completion, time, and cost')
    require_equal(compare_to_linda(existing, adapter, evaluation, plan),
                  supplemental['paired_linda_minus_adapter'], 'OWL-T paired contrasts')
    print(f'Verified {len(cases):,} generated requests and {len(existing) + len(adapter):,} Gemma trials.')
    for mode, results in supplemental['conditions'].items():
        correct = results['correct_completion']['count']
        acquisitions = results['unintended_acquisition_on_read_or_clarify']['count']
        print(f'{mode}: {correct:,}/3,330 correct; {acquisitions:,}/2,220 unintended acquisitions.')
    verify_qwen(evaluation, groups)


if __name__ == '__main__':
    main()
