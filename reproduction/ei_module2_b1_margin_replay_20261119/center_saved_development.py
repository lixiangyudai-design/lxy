"""Evaluate the single locked, training-only CFP margin offset on saved dev scores."""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np
from scipy.special import softmax
from inspect_saved_development_scores import FIRST, STAGE2, TRIAL, HASHES, LABELS
HERE=Path(__file__).resolve().parent
SERVER=HERE/'server_results'
sys.path.insert(0,str(HERE.parent/'ei_oct_cross_layer_cls_20261119'))
from compare import metrics, save_csv

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

receipt=json.loads((SERVER/'source_SHA256.json').read_text())
for name,h in receipt.items(): assert sha(SERVER/name)==h
summary=json.loads((SERVER/'b1_fit390_summary.json').read_text())
assert summary['status']=='PASS' and summary['frozen_unchanged'] and summary['optimizer_steps']==0
assert all(summary[k]==0 for k in ('dev_forward','holdout_forward','formal_test_reads'))
fit=rows(SERVER/'b1_fit390_per_record.csv')
assert sha(SERVER/'b1_fit390_per_record.csv')==summary['records_sha256']
assert len({r['record_id'] for r in fit})==len(fit)==390
key='cfp_logits_wet_minus_pcv_change'
d=np.array([float(r[key]) for r in fit]); label=np.array([r['truth'] for r in fit]); assert np.isfinite(d).all()
for r,v in zip(fit,d):
    assert v==((float(r['cfp_logits_B1_wet_amd'])-float(r['cfp_logits_B1_pcv']))-
               (float(r['cfp_logits_B0_wet_amd'])-float(r['cfp_logits_B0_pcv'])))
med=float(np.median(d)); assert med==summary['summaries']['all']['stages']['cfp_logits']['median']
assert med>0 and all(((d>0)&(label==k)).sum() > (label==k).sum()/2 for k in ('pcv','wet_amd')), 'Training gate failed; no dev evaluation allowed'
for p,h in HASHES.items(): assert sha(p)==h
r=rows(TRIAL); ids=[i['record_id'] for i in r]; y=np.array([LABELS.index(i['label']) for i in r]); assert len(set(ids))==len(ids)==97
assert not (set(ids) & {s['record_id'] for s in fit})
with np.load(FIRST,allow_pickle=False) as f, np.load(STAGE2,allow_pickle=False) as e:
    assert f['ids'].tolist()==e['ids'].tolist()==ids and np.array_equal(f['labels'],y) and np.array_equal(e['labels'],y)
    first=softmax(f['OCT_first'].astype(np.float64),axis=1)
    base_logits=e['mean'].astype(np.float64)
    route=e['route'][:,0].astype(np.float64)
p0,p1=(np.array([json.loads(i[f'{arm}_probabilities']) for i in r]) for arm in ('B0','B1'))
assert np.max(np.abs(p0-(first+softmax(base_logits,axis=1))*.5))<=1e-15
stage1=2*p1-first
assert np.isfinite(stage1).all() and stage1.min()>0 and np.allclose(stage1.sum(1),1,atol=1e-14,rtol=0)
l=np.log(stage1); assert np.max(np.abs(p1-(softmax(l,axis=1)+first)*.5))<=1e-15
l[:,2]+=med*.5*route; l[:,3]-=med*.5*route
p2=(softmax(l,axis=1)+first)*.5
P={'B0':p0,'B1':p1,'B1_centered':p2}; pred={k:p.argmax(1) for k,p in P.items()}
assert all([LABELS[j] for j in pred[k]]==[i[f'{k}_pred'] for i in r] for k in ('B0','B1'))
M={}; C={}; detail=[]
for k,p in P.items(): M[k],C[k]=metrics(p,y,pred['B0'])
wet=(y==3)&(pred['B0']!=y)&(pred['B1']==y)
pcv=(y==2)&(pred['B0']==y)&(pred['B1']!=y)
assert wet.sum()==2 and pcv.sum()==1
accept={
    'both_B1_wet_repairs_preserved':bool((pred['B1_centered'][wet]==y[wet]).all()),
    'B1_new_PCV_error_repaired':bool((pred['B1_centered'][pcv]==y[pcv]).all()),
    'PCV_correct_ge_B0':bool(C['B1_centered'][2]['pred_pcv']>=C['B0'][2]['pred_pcv']),
    **{f'{LABELS[j]}_{m}_ge_B0':bool(C['B1_centered'][j][m]>=C['B0'][j][m]) for j in (2,3) for m in ('AP','AUC')},
}
for i,id in enumerate(ids):
    row=dict(record_id=id,truth=LABELS[y[i]],cfp_route=route[i],applied_EI_wet_minus_pcv_offset=-route[i]*med,
             B1_wet_repair=bool(wet[i]),B1_new_PCV_error=bool(pcv[i]))
    for k,p in P.items():
        row[f'{k}_prediction']=LABELS[pred[k][i]]
        row.update({f'{k}_{name}_probability':p[i,j] for j,name in enumerate(LABELS)})
        row[f'{k}_correct']=bool(pred[k][i]==y[i])
    detail.append(row)
save_csv(HERE/'dev97_centered_metrics.csv',[dict(arm=k,**m) for k,m in M.items()])
save_csv(HERE/'dev97_centered_per_class.csv',[dict(arm=k,**v) for k,cs in C.items() for v in cs])
save_csv(HERE/'dev97_centered_records.csv',detail)
result=dict(status='PASS' if all(accept.values()) else 'NO_GO',diagnostic_only=True,train_median_offset=med,
    train_fit_file_sha256=summary['records_sha256'],protocol_sha256=sha(HERE/'center_protocol.json'),
    acceptance=accept,focus=[row for row in detail if row['B1_wet_repair'] or row['B1_new_PCV_error']],
    B1_to_centered_changes=int((pred['B1']!=pred['B1_centered']).sum()),
    input_SHA256={str(p):h for p,h in HASHES.items()})
with (HERE/'dev97_centered_decision.json').open('x',encoding='utf-8') as f:
    json.dump(result,f,ensure_ascii=False,allow_nan=False,indent=2)
print(json.dumps(dict(summary=M,decision=accept,offset=med,focus=[{k:v for k,v in a.items() if k.endswith('prediction') or k=='record_id'} for a in result['focus']]),ensure_ascii=False))