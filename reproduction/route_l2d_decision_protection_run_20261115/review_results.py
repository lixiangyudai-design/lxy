"""Read-only independent reconstruction of the one sealed terminal; no retraining."""
from pathlib import Path
from datetime import datetime,timezone
import sys,csv,json,hashlib,time
sys.dont_write_bytecode=True
import numpy as np
import torch
from single_label_metrics import evaluate
from decision_projection import affine32
O=Path(__file__).resolve().parent;START=time.perf_counter();READS={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def reg(p):
    p=Path(p);s=sha(p)
    if p in READS:assert READS[p]==s
    READS[p]=s;return p
def rj(p):return json.loads(reg(p).read_text(encoding='utf-8-sig'))
def rc(p):
    with reg(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def load(p,keys=None):
    with np.load(reg(p),allow_pickle=False) as z:return {k:z[k].copy() for k in (keys or z.files)}
def wj(name,x):
    with (O/name).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def wc(name,rr):
    assert rr
    with (O/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
p=rj(O/'protocol.json');done=rj(O/'run/completed.json');sealed=rj(O/'run/terminal_sealed.json')
assert done['updates']==200 and done['new_fits']==1
for path,s in p['source_SHA256'].items():assert sha(reg(path))==s,path
for name,s in p['script_SHA256'].items():assert sha(reg(O/name))==s,name
cp=reg(O/'run/terminal0200.pt');assert sha(cp)==done['checkpoint_SHA256']==sealed['checkpoint_SHA256']
state=torch.load(cp,map_location='cpu',weights_only=True)
theta=np.r_[state['state_dict']['decision.weight'].numpy().reshape(-1),state['state_dict']['decision.bias'].numpy()]
theta_csv=np.array([float(r['value']) for r in rc(O/'run/parameters.csv')],dtype=np.float32)
assert np.array_equal(theta,theta_csv) and theta.shape==(9,)
tr=rc(O/'run/training_trace.csv');assert len(tr)==200
assert [int(r['step']) for r in tr]==list(range(1,201))
assert all(r['pass_all']=='True' and r['old_preserved']=='True' and r['scheduled']=='True' for r in tr)
assert tr[-1]['terminal_required_choices_correct']=='True' and int(tr[-1]['unrecovered'])==0
P=O.parent/'route_l2d_candidate_conditioned_screen_20261115'
sources=rj(P/'execution_protocol.json')['sources']
v=load(sources['prepared_views'],['record_ids','fit_indices','internal_indices','R1_R2_candidate_conditioned'])
metrics=rc(O/'run/comparison_metrics.csv');case=[];recompute=[];review={}
names=['no_amd','dry_amd','pcv','wet_amd']
for subset,key in [('fit488','fit_indices'),('internal122','internal_indices')]:
    z=load(O/f'run/{subset}_predictions.npz')
    old=load(P/f'run/{subset}_predictions.npz',['record_ids','labels','R2_logits','anchor_logits','candidate_logits'])
    for field in ['record_ids','labels','R2_logits','anchor_logits','candidate_logits']:assert np.array_equal(z[field],old[field]),field
    ix=v[key];assert np.array_equal(v['record_ids'][ix],z['record_ids'])
    s=affine32(v['R1_R2_candidate_conditioned'][ix],theta)
    out=np.where((s>0)[:,None],z['candidate_logits'],z['anchor_logits'])
    assert np.array_equal(s,z['constrained_score']) and np.array_equal(out,z['constrained_logits'])
    y=z['labels'];oldpred=z['R2_logits'].argmax(1);newpred=out.argmax(1)
    good=oldpred==y;newgood=newpred==y
    review[subset]=dict(terminal_logits_bitwise_reconstructed=True,
        corrected_vs_R2=int((~good&newgood).sum()),lost_R2_correct=int((good&~newgood).sum()),
        correct=int(newgood.sum()))
    for model,a in [('ANCHOR',z['anchor_logits']),('R2',z['R2_logits']),('CONSTRAINED',out)]:
        m=evaluate(a,y)['metrics']['softmax'];r=next(q for q in metrics if q['subset']==subset and q['model']==model)
        for field in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']:
            difference=m[field]-float(r[field]);assert difference==0
            recompute.append(dict(subset=subset,model=model,metric=field,recomputed=m[field],saved=float(r[field]),difference=difference))
    for i in np.flatnonzero((~good&newgood)|(good&~newgood)):
        old_adopt=not np.array_equal(z['R2_logits'][i],z['anchor_logits'][i])
        # Source original R2 scores resolves equal-output actions without guessing.
        source_score=load(P/f'run/{subset}_predictions.npz',['R2_score'])['R2_score'][i]
        row=dict(subset=subset,record_id=str(z['record_ids'][i]),true_class=names[y[i]],
            change='CORRECTION' if newgood[i] else 'NEW_ERROR',
            anchor_pred=names[z['anchor_logits'][i].argmax()],candidate_pred=names[z['candidate_logits'][i].argmax()],
            R2_pred=names[oldpred[i]],new_pred=names[newpred[i]],R2_score=float(source_score),new_score=float(s[i]),
            R2_action='ADOPT' if source_score>0 else 'KEEP',new_action='ADOPT' if s[i]>0 else 'KEEP')
        case.append(row)
assert review['fit488']['correct']==460 and review['fit488']['lost_R2_correct']==0
assert review['internal122']['correct']==111 and review['internal122']['lost_R2_correct']==5
lost=[r for r in case if r['subset']=='internal122' and r['change']=='NEW_ERROR']
assert all(r['true_class']=='wet_amd' for r in lost)
assert sum(r['new_pred']=='pcv' for r in lost)==4 and sum(r['new_pred']=='dry_amd' for r in lost)==1
wc('review_metrics_recomputed.csv',recompute);wc('key_changes_reviewed.csv',case)
verdict=rj(O/'run/verdict.json');assert not verdict['development_screen_passed']
wj('review_receipt.json',dict(state='PASS_RECONSTRUCTION_RESULTS_FAIL_DEVELOPMENT_SCREEN',
    checkpoint_and_CSV_parameters_bitwise_equal=True,new_logits_reconstructed_bitwise=True,
    all42_overall_metrics_recomputed_exactly=True,all200_accepted_update_checks_passed=True,
    required5_fit_cases_restored=True,fit_and_internal=review,
    internal_new_errors=dict(wet_to_pcv=4,wet_to_dry=1),
    old_R2_retained=True,source_hashes_unchanged=True,
    no_training_rerun=True,no_new_model_forward=True,no_Test=True,no_DEV79=True,
    extra_budget_is_causal_confound=True,patient_generalization_not_established=True))
for path,s in READS.items():assert sha(path)==s
wc('review_source_manifest.csv',[dict(path=str(path),SHA256_before=s,SHA256_after=sha(path),unchanged=True) for path,s in READS.items()])
wj('review_execution_log.json',dict(command=f'D:/python/python.exe {__file__}',
    completed_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.perf_counter()-START,
    read_files=[str(x) for x in READS],new_updates=0,new_fits=0,parameter_modifications=0,
    arithmetic_scope='Reconstruct fixed9D head and fixed-action output from cached arrays; no original EI forward'))
print(json.dumps(dict(review='PASS_RESULT_RECONSTRUCTION',result=review,old_R2_retained=True),indent=2))
