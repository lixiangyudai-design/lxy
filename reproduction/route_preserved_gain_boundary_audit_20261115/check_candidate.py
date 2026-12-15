"""Offline acceptance only. No training, fitting, parameter changes or deployment."""
from pathlib import Path
import json,csv,hashlib,argparse
import numpy as np
from single_label_metrics import evaluate
P=Path(__file__).resolve().parent;H=P.parent/'route_module3_closeout_validation_20261114'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(ids,logits,subset):
    c=json.loads((P/'protected_reference_contract.json').read_text(encoding='utf-8'));floor=c['per_subset'][subset]
    config=json.loads((P/'protocol.json').read_text(encoding='utf-8'));source=H/'completion'/f'{subset}_terminal_predictions.npz'
    assert sha(source)==config['source_SHA256'][str(source)],'Reference source changed'
    with np.load(source,allow_pickle=False) as z:
        assert np.array_equal(ids,z['record_ids']),'IDs/order do not match locked non-Test subset'
        y=z['labels'].copy()
    assert logits.shape==(len(ids),4) and np.isfinite(logits).all()
    met=evaluate(logits,y)['metrics']['softmax'];pred=logits.argmax(1);v=[]
    for key,value in floor['overall_floors'].items():
        if met[key]<value:v.append(dict(kind='METRIC_DECREASE',metric=key,floor=value,actual=met[key]))
    for j,(actual,required) in enumerate(zip(met['recall'],floor['class_recall_floors'])):
        if actual<required:v.append(dict(kind='CLASS_RECALL_DECREASE',class_index=j,floor=required,actual=actual))
    path=P/'results/protected_correct_records.csv';assert sha(path)==c['protected_records_SHA256']
    with path.open(encoding='utf-8-sig') as f:rr=[r for r in csv.DictReader(f) if r['subset']==subset]
    lookup={str(s):j for j,s in enumerate(ids)};lost=[]
    for r in rr:
        j=lookup[r['record_id']];assert int(r['true_label'])==y[j]
        if pred[j]!=y[j]:lost.append(r['record_id'])
    if lost:v.append(dict(kind='LOST_PROTECTED_CORRECT_RECORDS',count=len(lost),records=lost))
    correct=int((pred==y).sum());preserved=not v;benefit=subset=='internal122' and correct>=112
    return dict(subset=subset,preservation_passed=preserved,additional_classification_benefit=benefit,eligible_for_replacement=False,note='Replacement is never automatic. Both fit/internal preservation, fixed terminal provenance and independent evidence require separate review.',correct_count=correct,metrics={k:met[k] for k in floor['overall_floors']},violations=v)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--predictions',type=Path,required=True);ap.add_argument('--subset',choices=['fit488','internal122'],required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    with np.load(a.predictions,allow_pickle=False) as z:result=check(z['record_ids'],z['logits'],a.subset)
    with a.out.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(dict(preservation_passed=result['preservation_passed'],correct_count=result['correct_count']),ensure_ascii=False))
