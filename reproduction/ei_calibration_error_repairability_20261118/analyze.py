"""Read-only calibration97 score geometry and instance evidence audit.

No weight fit/grid, model inference, optimizer, new rule or development/Test input.
The two-vector test solves linear inequalities exactly; never emits chosen weights.
"""
from pathlib import Path
from fractions import Fraction
from collections import Counter
import json,csv,hashlib,time
import numpy as np
H=Path(__file__).resolve().parent;R=H.parents[1]
S=R/'reproduction/ei_correction_calibration_protocol_20261118'
NAMES=['no_amd','dry_amd','pcv','wet_amd']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(name,x):
    with (H/name).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(name,rows):
    with (H/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def prob(a):
    z=np.asarray(a,dtype=np.float64);b=np.exp(z-z.max(axis=-1,keepdims=True));return b/b.sum(axis=-1,keepdims=True)
def margin(a,y):return float(a[y]-max(a[j] for j in range(4) if j!=y))
def competitor(a,y):return max((j for j in range(4) if j!=y),key=lambda j:(a[j],-j))
def exact_mix_possible(sf,so,y):
    """Existence in convex span of the TWO frozen raw-score vectors.

    Argmax uses lowest-class-index tie breaking, matching NumPy/PyTorch.
    Fractions represent the stored finite float32 input values exactly.
    """
    f=[Fraction(float(v)) for v in sf];o=[Fraction(float(v)) for v in so]
    lo,hi=Fraction(0),Fraction(1);lo_closed=hi_closed=True
    for j in range(4):
        if j==y:continue
        a=f[y]-f[j];b=(o[y]-o[j])-a;strict=j<y
        if b==0:
            if a<0 or (a==0 and strict):return False
            continue
        bound=-a/b
        if b>0:
            if bound>lo:lo,lo_closed=bound,not strict
            elif bound==lo:lo_closed=lo_closed and not strict
        else:
            if bound<hi:hi,hi_closed=bound,not strict
            elif bound==hi:hi_closed=hi_closed and not strict
        if lo>hi or (lo==hi and not (lo_closed and hi_closed)):return False
    if lo>hi or (lo==hi and not (lo_closed and hi_closed)):return False
    witness=(lo+hi)/2 if lo<hi else lo
    vals=[(1-witness)*f[j]+witness*o[j] for j in range(4)]
    guess=max(range(4),key=lambda j:(vals[j],-j));assert guess==y
    return True

def main():
    start=time.perf_counter()
    inputs=[S/'verified_download/calibration97_outputs.npz',S/'verified_download/calibration_export_completed.json',
            S/'split_execution.json',S/'prelaunch_amendment.json',S/'execution_lock.json',
            S/'collections/calibration97/anno.txt']
    hashes={str(p):sha(p) for p in inputs};receipt=read(inputs[1]);split=read(inputs[2])
    assert hashes[str(inputs[0])]==receipt['outputs_SHA256']['calibration97_outputs.npz']
    assert receipt['N']==97 and receipt['model_parameters_and_buffers_unchanged'] and receipt['original_gradients_none']
    z=dict(np.load(inputs[0],allow_pickle=False));y=z['labels']
    assert z['ids'].tolist()==split['calibration_ids'] and len(set(z['ids']))==97
    assert not set(z['ids'])&set(split['upstream_ids']+split['development_ids']+split['quarantine_ids'])
    ann=[line.rsplit('\t',1) for line in inputs[-1].read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    assert [r for r,c in ann]==z['ids'].tolist() and [NAMES.index(c) for r,c in ann]==y.tolist()
    assert np.array_equal(np.diff(z['offsets']),z['counts']) and z['features'].shape==(152,768)
    assert all(np.isfinite(v).all() for v in z.values() if v.dtype.kind=='f')
    sf=z['CFP'];so=z['OCT_mean'];g=z['route'];base=z['mean'];pred=base.argmax(1);fp=sf.argmax(1);op=so.argmax(1)
    reconstructed=sf*g[:,0,None]+so*g[:,1,None]
    assert np.array_equal(reconstructed,base),'Original frozen fusion arithmetic mismatch'
    assert int((pred==y).sum())==77
    records=[];instances=[]
    for i,rid in enumerate(z['ids']):
        label=int(y[i]);a,b=map(int,z['offsets'][i:i+2]);views=z['per_image_scores'][a:b]
        paths=z['paths'][a:b];k=len(views)
        assert paths.tolist()==sorted(str(rid).split(',')[1].split())
        vp=views.argmax(1);view_true=vp==label
        pm=prob(views)
        # Counterfactual arithmetic only: keep the MEAN route and CFP scores fixed.
        fixed_fused=sf[i,None]*g[i,0]+views*g[i,1]
        fixed_view_correct=fixed_fused.argmax(1)==label
        pair=exact_mix_possible(sf[i],so[i],label)
        if pred[i]==label:assert pair,'Native-rounding/exact-geometry discrepancy; stop interpretation'
        if fp[i]==label or op[i]==label:assert pair
        common=[j for j in range(4) if j!=label and sf[i,label]<sf[i,j] and so[i,label]<so[i,j]]
        if common:assert not pair
        per_view_pairs=[exact_mix_possible(sf[i],row,label) for row in views]
        disagreement=len(set(vp.tolist()))>1
        if pred[i]==label:bucket='CURRENTLY_CORRECT_PROTECT'
        elif pair:bucket='TWO_BRANCH_SCORE_GEOMETRY_HAS_ORACLE_ROOM'
        elif bool(view_true.any() or fixed_view_correct.any() or any(per_view_pairs)):bucket='MEAN_PAIR_INFEASIBLE_SOME_INSTANCE_SCORE_ROOM'
        else:bucket='NO_ROOM_IN_TESTED_PAIR_OR_SINGLE_INSTANCE_SCORE_FAMILIES'
        group=('both_correct' if fp[i]==label and op[i]==label else 'CFP_only_correct' if fp[i]==label else 'OCT_only_correct' if op[i]==label else 'both_wrong')
        row=dict(record_id=rid,true_class=NAMES[label],K=k,mean_prediction=NAMES[pred[i]],single_prediction=NAMES[int(z['single'][i].argmax())],CFP_prediction=NAMES[fp[i]],OCT_mean_prediction=NAMES[op[i]],branch_group=group,mean_correct=bool(pred[i]==label),repairability_bucket=bucket,
            two_branch_mix_feasible=bool(pair),common_defeating_classes=json.dumps([NAMES[j] for j in common]),
            any_OCT_instance_true_top1=bool(view_true.any()),true_top1_instance_count=int(view_true.sum()),
            fixed_mean_route_any_instance_true_top1=bool(fixed_view_correct.any()),
            any_CFP_single_OCT_pair_feasible=bool(any(per_view_pairs)),instance_prediction_disagreement=disagreement,
            all_instances_support_same_class=bool(not disagreement),OCT_instance_predictions=json.dumps([NAMES[v] for v in vp]),
            CFP_true_margin=margin(sf[i],label),OCT_mean_true_margin=margin(so[i],label),fusion_true_margin=margin(base[i],label),
            instance_true_margin_min=min(margin(v,label) for v in views),instance_true_margin_max=max(margin(v,label) for v in views),
            instance_true_probability_min=float(pm[:,label].min()),instance_true_probability_max=float(pm[:,label].max()),
            CFP_route=float(g[i,0]),OCT_route=float(g[i,1]),CFP_logits=json.dumps(sf[i].tolist()),OCT_mean_logits=json.dumps(so[i].tolist()),fusion_logits=json.dumps(base[i].tolist()))
        records.append(row)
        for j,v in enumerate(views):
            instances.append(dict(record_id=rid,true_class=NAMES[label],K=k,sorted_slot=j,OCT_path=str(paths[j]),OCT_prediction=NAMES[vp[j]],OCT_true_top1=bool(view_true[j]),strongest_wrong_class=NAMES[competitor(v,label)],true_vs_strongest_wrong_margin=margin(v,label),
                fixed_mean_route_prediction=NAMES[int(fixed_fused[j].argmax())],fixed_route_true_top1=bool(fixed_view_correct[j]),CFP_this_instance_pair_feasible=bool(per_view_pairs[j]),
                native_OCT_logits=json.dumps(v.tolist()),OCT_probability=json.dumps(pm[j].tolist()),fixed_route_logits=json.dumps(fixed_fused[j].tolist()),output_scope='original OCT scores plus clearly labeled fixed-route arithmetic; not full-model per-view re-inference'))
    errors=[r for r in records if not r['mean_correct']];correct=[r for r in records if r['mean_correct']]
    assert len(errors)==20 and len(correct)==77
    stats=[]
    for label,selection in [('all',records),('correct',correct),('error',errors),('both_wrong_error',[r for r in errors if r['branch_group']=='both_wrong'])]:
        for scope,sel in [('all_K',selection),('multi_OCT',[r for r in selection if r['K']>1]),('single_OCT',[r for r in selection if r['K']==1])]:
            stats.append(dict(group=label,scope=scope,N=len(sel),two_branch_feasible=sum(r['two_branch_mix_feasible'] for r in sel),any_instance_true_top1=sum(r['any_OCT_instance_true_top1'] for r in sel),any_fixed_route_view_correct=sum(r['fixed_mean_route_any_instance_true_top1'] for r in sel),instance_disagreement=sum(r['instance_prediction_disagreement'] for r in sel),common_defeater=sum(bool(json.loads(r['common_defeating_classes'])) for r in sel)))
    classes=[]
    for c,name in enumerate(NAMES):
        sel=[r for r in records if r['true_class']==name];err=[r for r in sel if not r['mean_correct']]
        classes.append(dict(class_name=name,N=len(sel),errors=len(err),error_pair_feasible=sum(r['two_branch_mix_feasible'] for r in err),error_instance_true_top1=sum(r['any_OCT_instance_true_top1'] for r in err),error_instance_disagreement=sum(r['instance_prediction_disagreement'] for r in err),error_single_OCT=sum(r['K']==1 for r in err)))
    buckets=Counter(r['repairability_bucket'] for r in errors)
    summary=dict(status='COMPLETE_DESCRIPTIVE_ONLY_STOPPED',N=97,correct=77,errors=20,
        checkpoint_SHA256=receipt['checkpoint_SHA256'],same_source_fusion_bitwise_replay=True,
        error_buckets=dict(buckets),errors_two_branch_feasible=sum(r['two_branch_mix_feasible'] for r in errors),
        both_wrong_errors=15,both_wrong_pair_feasible=sum(r['two_branch_mix_feasible'] for r in errors if r['branch_group']=='both_wrong'),
        error_any_instance_true_top1=sum(r['any_OCT_instance_true_top1'] for r in errors),
        error_any_fixed_mean_route_view_correct=sum(r['fixed_mean_route_any_instance_true_top1'] for r in errors),
        error_any_CFP_view_pair_feasible=sum(r['any_CFP_single_OCT_pair_feasible'] for r in errors),
        error_single_OCT=sum(r['K']==1 for r in errors),error_multi_OCT=sum(r['K']>1 for r in errors),
        correct_multi_disagreement=sum(r['instance_prediction_disagreement'] for r in correct if r['K']>1),correct_multi_total=sum(r['K']>1 for r in correct),
        error_multi_disagreement=sum(r['instance_prediction_disagreement'] for r in errors if r['K']>1),
        calibration_not_patient_independent=True,rule_fitting=0,new_model_forward=0,optimizer_instances=0,Test=False,development=False)
    table('全部97条证据与可修正性.csv',records);table('20条错误逐例分析.csv',errors);table('全部152张OCT类别证据.csv',instances)
    table('正确错误与单多图对照.csv',stats);table('逐类错误覆盖.csv',classes)
    save('summary.json',summary)
    save('source_manifest.json',dict(input_SHA256=hashes,model_checkpoint_SHA256=receipt['checkpoint_SHA256'],source_state_SHA256=receipt['source_state_SHA256'],class_order=NAMES))
    assert all(sha(Path(path))==digest for path,digest in hashes.items())
    save('execution_log.json',dict(seconds=time.perf_counter()-start,input_files=list(hashes),input_hashes_unchanged=True,
        arithmetic='exact rational two-vector half-space intersection with argmax tie handling; no grid or fitted weights',
        fixed_route_scope='holds the cached mean route fixed; not actual original-model per-view predictions',
        not_evaluated=['general convex hull of all instances','new nonlinear feature readout','lesion localization','patient identity'],
        no_weight_vector_emitted=True,no_selected_model_predictions_emitted=True,training=False,model_forward=False,Test=False,development=False))
    print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':main()
