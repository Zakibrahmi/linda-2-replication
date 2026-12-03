"""Replay recorded calls at an exact request match, plus local contention checks."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
import sqlite3
from tempfile import TemporaryDirectory
from threading import Barrier

HERE = Path(__file__).resolve().parent
FROZEN = HERE.parent / 'Experiments'
sys.path[:0] = [str(HERE), str(FROZEN)]
from common import canonical, file_hash, read_json, spec
from models import ModelFailure
import runner
from runner import request_run
from runtime import Store

NATIVE = "Native-Linda-4Calls"
TYPED = "EL2-Typed-ID-Read-Aware-4Calls"
ABLATION = "EL2-Typed-ID-4Calls"
DIRECTORIES = {
    'gemma': 'Aug_MaintNorm/runs/hosted-held-out',
    'qwen': 'Aug_MaintNorm/QwenReplication/held-out-near',
    'independent': 'MaintNorm/runs/held-out-nextbit/evaluation',
}


def read_rows(path):
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            yield json.loads(line)


class ReplayMismatch(RuntimeError):
    """The modified pipeline requested a response absent from the archive."""


class Replay:
    def __init__(self, calls):
        self.calls = calls
        self.used = 0

    def ask(self, system, payload, schema, seed, *, greedy=False, remaining=None, records, tools=None):
        if self.used == len(self.calls):
            raise ReplayMismatch('unrecorded model call')
        call = self.calls[self.used]
        request = (system, payload, schema, seed, tools)
        old = tuple(call.get(key) for key in ('system','input','schema','seed','native_tools'))
        if canonical(request) != canonical(old):
            raise ReplayMismatch('changed model input')
        self.used += 1
        records.append(call)
        if call.get('error'):
            raise ModelFailure(call['error'])
        if tools is not None:
            selected = call['raw_tool_calls'][0]['function']
            return {'tool':selected['name'],'arguments':json.loads(selected['arguments'])}
        result = json.loads(call.get('recovered_raw',call['raw']))
        return result.get('result',result)


class ReplayStore(Store):
    """Use the same state-transition SQL in a fresh in-memory fixture."""
    def __init__(self, path, representation="linda"):
        self.db = sqlite3.connect(":memory:", isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        super().__init__(path, representation)

    @contextmanager
    def connection(self, write=False):
        if write:
            self.db.execute("BEGIN IMMEDIATE")
        try:
            yield self.db
            if write:
                self.db.commit()
        except BaseException:
            if write:
                self.db.rollback()
            raise

def metrics(row):
    return (
        row['reply']['status'],
        row['reply'].get('effect'),
        row['reply'].get('task'),
        row['effect_correct'],
        row['wrong_effect'],
        row['before'] != row['after'],
    )


def replay(project, configuration, out, limit):
    assert configuration in ('gemma','qwen')
    runner.Store = ReplayStore
    cases={row['id']:row for row in read_rows(project/'Aug_MaintNorm/data/cases.jsonl') if row['split']=='evaluation'}
    directory=project/DIRECTORIES[configuration]
    manifest=read_json(directory/'manifest.json')
    assert manifest['dataset_sha256']==file_hash(project/'Aug_MaintNorm/data/cases.jsonl')
    assert manifest['harness']['runner.py'] == file_hash(FROZEN/'runner.py')
    for filename in ('common.py','models.py','runtime.py','protocol.json','effect_policy.json'):
        assert manifest['harness'][filename]==file_hash(FROZEN/filename),filename
    encountered=set()
    issues=Counter()
    checked_plain=0
    with TemporaryDirectory() as temp, out.open('x',encoding='utf-8') as stream:
        db=Path(temp)/'trial.sqlite'
        for row in read_rows(directory/'runs.jsonl'):
            if row['condition']!=NATIVE:
                continue
            if limit is not None and len(encountered)>=limit:
                break
            cid=row['id']
            assert cid not in encountered
            encountered.add(cid)
            case=cases[cid]
            assert not case.get('delayed')
            options={'top_k':None,'threshold':0.0}
            record={k:row[k] for k in ('id','family','role','scenario_id','source_block','variant','seed')}
            record['condition']='Native-Linda-Same-Intent-Policy'
            try:
                if len(encountered)<=30:
                    old_endpoint=Replay(row['calls'])
                    baseline=request_run(db,case,NATIVE,old_endpoint,None,options,row['seed'],True)
                    assert metrics(baseline)==metrics(row),cid
                    assert old_endpoint.used==len(old_endpoint.calls),cid
                    checked_plain+=1
                    if db.exists():
                        db.unlink()
                endpoint=Replay(row['calls'])
                guarded=request_run(db,case,NATIVE,endpoint,None,options,row['seed'],True,native_intent_policy=True)
                record.update(guarded)
                record['archived_model_calls_used']=endpoint.used
                record['replay_status']='matched'
            except ReplayMismatch as error:
                issues[str(error)]+=1
                record['replay_status']=str(error)
            finally:
                if db.exists():
                    db.unlink()
            stream.write(json.dumps(record)+'\n')
    if limit is None:
        assert encountered==cases.keys()
    print(json.dumps({'trials':len(encountered),'plain_replay_checks':checked_plain,'unresolved':issues}))


def contention(project,out):
    cases={}
    for row in read_rows(project/'Aug_MaintNorm/data/cases.jsonl'):
        if row['split']=='evaluation' and row['variant']=='distinguishing_claim':
            cases[row['scenario_id']]=row
    assert len(cases)==555
    rounds=Counter()
    contenders=Counter()
    statuses=Counter()
    with TemporaryDirectory() as temp, out.open('x',encoding='utf-8') as stream:
        db=Path(temp)/'race.sqlite'
        for i,case in enumerate(sorted(cases.values(),key=lambda r:sha256(r['id'].encode()).digest())):
            # Rotate limits within each company after deterministic order selection.
            company=case['family']
            width=(2,4,8)[contenders[company]%3]
            contenders[company]+=1
            store=Store(db,'linda')
            store.seed(case['fixtures'])
            specification=case['reference']
            before=store.snapshot()
            found=store.discover(specification)
            assert len(found)==1 and found[0][0] in case['target_ids']
            candidate=found[0]
            barrier=Barrier(width,timeout=30)
            def claim(index):
                caller=f'worker-{index}'
                envelope={'utterance':case['utterance'],'policy_version':1}
                barrier.wait()
                return store.execute(caller,'claim',envelope,specification,candidate=candidate)
            with ThreadPoolExecutor(max_workers=width) as workers:
                outcomes=list(workers.map(claim,range(width)))
            after=store.snapshot()
            winners=[j for j,result in enumerate(outcomes) if result['status']=='SUCCESS']
            assert len(winners)==1 and all(r['status']=='CONFLICT' for j,r in enumerate(outcomes) if j not in winners)
            first={r['id']:r for r in before}
            final={r['id']:r for r in after}
            tid=candidate[0]
            assert all(first[k]==final[k] for k in first if k!=tid)
            assert final[tid]['owner']==f'worker-{winners[0]}' and final[tid]['status']=='claimed'
            row={'id':case['id'],'company':company,'workers':width,'outcomes':[r['status'] for r in outcomes],'owner':final[tid]['owner'],'tuple_id':tid}
            stream.write(json.dumps(row)+'\n')
            rounds[width]+=1
            statuses.update(row['outcomes'])
            db.unlink()
    print(json.dumps({'races':sum(rounds.values()),'by_worker_count':rounds,'statuses':statuses}))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('gemma','qwen','contention'))
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    if args.mode=='contention':
        contention(args.project,args.out)
    else:
        replay(args.project,args.mode,args.out,args.limit)
