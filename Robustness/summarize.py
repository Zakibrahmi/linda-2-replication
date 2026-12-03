"""Summarize isolated policy replays, original trials, and contention rounds."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from robustness import ABLATION, DIRECTORIES, NATIVE, TYPED, read_rows


def count(rows):
    stats = Counter()
    for row in rows:
        stats['requests'] += 1
        if row.get('replay_status', 'matched') != 'matched':
            stats['unresolved'] += 1
            stats['unresolved:' + row['role']] += 1
            continue
        role = row['role']
        stats[role] += 1
        stats[role + ':correct'] += row['effect_correct']
        stats['correct'] += row['effect_correct']
        stats['wrong_effect'] += row['wrong_effect']
        if role in ('read','clarify'):
            stats['unintended_acquisition'] += row['reply'].get('effect') == 'acquire' and row['before'] != row['after']
        if any(e['event'] in ('clarify_effect_intent_not_supported','route_explicit_observation_to_rd')
               for e in row['policy_events']):
            stats['operation_changed'] += 1
    return dict(stats)


def report(project, outputs):
    result = {}
    for name in ('gemma','qwen','independent'):
        modes = {TYPED:[],ABLATION:[],NATIVE:[]}
        directory = project / DIRECTORIES[name]
        for row in read_rows(directory/'runs.jsonl'):
            modes[row['condition']].append(row)
        result[name] = {mode:count(rows) for mode,rows in modes.items()}
        if name != 'independent':
            guarded = list(read_rows(outputs / f'guarded-{name}.jsonl'))
            expected_ids = {row['id'] for row in modes[NATIVE]}
            assert len(guarded) == len(expected_ids) == 3330
            assert {row['id'] for row in guarded} == expected_ids
            result[name]['Native-Linda-Same-Intent-Policy'] = count(guarded)
            unmatched = {row['id'] for row in guarded if row['replay_status'] != 'matched'}
            if unmatched:
                result[name]['matched_only'] = {
                    mode:count(row for row in rows if row['id'] not in unmatched)
                    for mode,rows in modes.items()
                }
    race_rows = list(read_rows(outputs/'contention.jsonl'))
    assert len({row['id'] for row in race_rows}) == len(race_rows) == 555
    result['contention'] = {
        'races':len(race_rows),
        'by_worker_count':dict(Counter(row['workers'] for row in race_rows)),
        'statuses':dict(Counter(status for row in race_rows for status in row['outcomes'])),
    }
    return result


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--outputs',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    with args.out.open('x',encoding='utf-8') as stream:
        json.dump(report(args.project,args.outputs),stream,indent=2)
        stream.write('\n')
