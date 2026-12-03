from pathlib import Path
from collections import Counter
from hashlib import sha256
import json,sys
root = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/'Experiments'))
from common import read_json, file_hash
from runner import effect_correct
from claim_study import cases_for
from analysis import compare
p=root/'MaintNorm/runs/held-out-nextbit'
plan=read_json(p/'plan.json')
manifest=read_json(p/'evaluation/manifest.json')
freeze=read_json(p/'corpus/freeze.json')
audit=read_json(p/'audit/report.json')
cards=read_json(p/'corpus/scenarios.json')
assert set(audit['accepted_ids'])=={c['id'] for c in cards}
assert len(cards)==696 and freeze['corpus_hash']==manifest['corpus_sha256']==file_hash(p/'corpus/scenarios.json')
assert freeze['audit_report_hash']==file_hash(p/'audit/report.json')
gemma=read_json(root/'Aug_MaintNorm/runs/hosted-held-out/manifest.json')
assert manifest['code']==gemma['harness'] and manifest['prices']==gemma['prices']
cases={r['id']:r for card in cards for r in cases_for(card,plan['identifier_pattern'])}
counts=Counter()
request_counts=Counter()
seen=set()
rows=[]
with (p/'evaluation/runs.jsonl').open(encoding='utf-8') as handle:
    for line in handle:
        r=json.loads(line)
        case=cases[r['id']]
        key=(r['id'],r['condition'])
        assert key not in seen
        seen.add(key)
        assert r['role']==case['role'] and r['family']==case['family']
        assert effect_correct(case['reference'],case['target_ids'],r['reply'],r['before'],r['after']) == r['effect_correct']
        request_counts[r['condition'],r['role']]+=1
        counts[r['condition'],r['role'],'correct']+=r['effect_correct']
        counts[r['condition'],r['role'],'acquisition']+=r['reply'].get('effect')=='acquire' and r['before']!=r['after']
        counts[r['condition'],r['role'],'wrong']+=r['wrong_effect']
        rows.append({k:r[k] for k in ('id','condition','role','family','scenario_id','source_block','seed','effect_correct')})
assert len(seen)==4176
print(json.dumps({m:{role:{k:counts[m,role,k] for k in ['correct','acquisition','wrong']}|{'n':request_counts[m,role]} for role in ['read','claim']} for m in plan['evaluation_conditions']},indent=2),flush=True)
prior=read_json(p/'evaluation/report.json')
for role,key in [('read','primary_comparison'),('claim','claim_comparison_vs_baseline')]:
    rebuilt=compare([r for r in rows if r['role']==role],plan['baseline_condition'],'effect_correct',plan['draws'],plan['seed'],plan['proposed_condition'])
    assert rebuilt==prior[key],(rebuilt,prior[key])
    print(key,rebuilt['difference'],rebuilt['ci95'],rebuilt['p'],flush=True)

