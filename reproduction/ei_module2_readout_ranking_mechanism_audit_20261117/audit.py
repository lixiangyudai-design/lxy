"""Native saved score rankings and fixed score/route algebra. No model forward."""
from pathlib import Path
import json,csv,hashlib,sys,time,itertools
import numpy as np
import torch
P=Path(__file__).resolve().parent;ROOT=P.parents[1];SRC=ROOT/'reproduction/ei_module2_readout_matched_training_20261116'
sys.path.insert(0,str(ROOT/'reproduction/demo_metric_audit_20261022'))
from single_label_metrics import evaluate,CLASS_NAMES
inputs=[]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def source(p,purpose,expected=None):
    h=sha(p)
    if expected:assert h==expected,str(p)
    inputs.append(dict(path=str(p),SHA256=h,purpose=purpose));return p
def jr(p,purpose):return json.loads(source(p,purpose).read_text(encoding='utf-8-sig'))
def ar(p,purpose,h=None):
    with np.load(source(p,purpose,h),allow_pickle=False) as a:return {k:a[k] for k in a.files}
def js(n,x):
    with (P/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def cs(n,rows):
    if not rows:return
    with (P/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def prob(s):
    z=s.astype(float);x=np.exp(z-z.max(1,keepdims=True));return x/x.sum(1,keepdims=True)
def ranking(score,positive):
    # Group equal probabilities; precision at the END of each threshold group.
    order=np.argsort(-score,kind='stable');end=np.r_[np.where(np.diff(score[order])!=0)[0],len(score)-1]
    cumulative=np.cumsum(positive[order]);previous=-1;ranklo=np.zeros(len(score),int);rankhi=ranklo.copy();prec=np.zeros(len(score))
    for e in end:
        ids=order[previous+1:e+1];ranklo[ids]=previous+2;rankhi[ids]=e+1;prec[ids]=cumulative[e]/(e+1);previous=e
    contribution=positive*prec/positive.sum();return ranklo,rankhi,prec,contribution
def main():
    start=time.time();p=jr(SRC/'protocol_locked.json','locked training protocol');jr(SRC/'production_replay_completed.json','prior original CUDA full-EI exact replay')
    jr(SRC/'completion_verified.json','completed fixed experiment')
    r=ar(ROOT/p['reference_relative'],'native frozen single/mean outputs',p['reference_SHA256']);y=r['labels'];ids=r['ids'];N=len(y)
    data={'A':dict(fused=r['A_single'],CFP=r['A_CFP'],OCT=r['A_OCT'],route=r['A_route']),
          'B':dict(fused=r['B_mean'],CFP=r['B_CFP'],OCT=r['B_OCT'],route=r['B_route'])}
    states={};initial_path=source(SRC/'initial_readouts.pt','initial original readout weights');initial=torch.load(initial_path,map_location='cpu',weights_only=True)
    for code,arm in [('S','S_SINGLE_READOUT'),('M','M_MEAN_READOUT')]:
        cp=SRC/arm/'readouts_step0200.pt';receipt=jr(SRC/arm/'completed.json','fixed200 endpoint receipt')
        z=ar(SRC/arm/'heldout_step0200.npz','native trained endpoint',receipt['output_SHA256'])
        assert np.array_equal(ids,z['ids']) and np.array_equal(y,z['labels'])
        data[code]=z;source(cp,'fixed200 weights',receipt['checkpoint_SHA256']);states[code]=torch.load(cp,map_location='cpu',weights_only=True)['state']
    native_metrics={k:evaluate(z['fused'],y)['metrics']['softmax'] for k,z in data.items()};pr={k:prob(z['fused']) for k,z in data.items()}
    ranking_rows=[];pairs=[];class_ledger=[]
    comparisons=[('B','M'),('S','M'),('A','B'),('A','S')]
    for before,after in comparisons:
        for c,name in enumerate(CLASS_NAMES):
            positive=y==c;npos=int(positive.sum());nneg=N-npos
            a=ranking(pr[before][:,c],positive);b=ranking(pr[after][:,c],positive)
            assert abs(a[3].sum()-native_metrics[before]['class_AP'][c])<1e-14
            assert abs(b[3].sum()-native_metrics[after]['class_AP'][c])<1e-14
            tie_groups_before=len(np.unique(pr[before][:,c]));tie_groups_after=len(np.unique(pr[after][:,c]))
            for i,rid in enumerate(ids):
                ranking_rows.append(dict(before=before,after=after,class_name=name,record_id=str(rid),true_class=CLASS_NAMES[y[i]],positive=bool(positive[i]),probability_before=float(pr[before][i,c]),probability_after=float(pr[after][i,c]),rank_start_before=int(a[0][i]),rank_end_before=int(a[1][i]),rank_start_after=int(b[0][i]),rank_end_after=int(b[1][i]),AP_contribution_before=float(a[3][i]),AP_contribution_after=float(b[3][i]),AP_contribution_change_pp=float(100*(b[3][i]-a[3][i])),pred_before=CLASS_NAMES[data[before]['fused'][i].argmax()],pred_after=CLASS_NAMES[data[after]['fused'][i].argmax()]))
            pair_change=0.;count_up=count_down=0
            for i in np.where(positive)[0]:
                for j in np.where(~positive)[0]:
                    da=pr[before][i,c]-pr[before][j,c];db=pr[after][i,c]-pr[after][j,c]
                    va=float(da>0)+.5*float(da==0);vb=float(db>0)+.5*float(db==0)
                    pair_change+=vb-va
                    if va!=vb:
                        count_up+=vb>va;count_down+=vb<va
                        pairs.append(dict(before=before,after=after,class_name=name,positive_record_id=str(ids[i]),negative_record_id=str(ids[j]),negative_true_class=CLASS_NAMES[y[j]],credit_before=va,credit_after=vb,AUC_contribution_change=(vb-va)/(npos*nneg),positive_probability_before=float(pr[before][i,c]),negative_probability_before=float(pr[before][j,c]),positive_probability_after=float(pr[after][i,c]),negative_probability_after=float(pr[after][j,c])))
            auc_delta=native_metrics[after]['class_AUC'][c]-native_metrics[before]['class_AUC'][c]
            assert abs(pair_change/(npos*nneg)-auc_delta)<1e-14
            class_ledger.append(dict(before=before,after=after,class_name=name,N_positive=npos,AP_before=native_metrics[before]['class_AP'][c],AP_after=native_metrics[after]['class_AP'][c],AP_change_pp=100*(b[3].sum()-a[3].sum()),AUC_change_pp=100*auc_delta,improved_positive_negative_pairs=count_up,worsened_positive_negative_pairs=count_down,unique_probability_groups_before=tie_groups_before,unique_probability_groups_after=tie_groups_after))
    cs('逐类AP与排序账本.csv',class_ledger);cs('逐记录排序及AP精确分解.csv',ranking_rows);cs('正负样本排序交叉.csv',pairs)
    # Fixed-feature B -> M only. Two group interventions, not fitted models.
    old=data['B'];new=data['M'];h0=np.stack([old['CFP'],old['OCT']],1).astype(float);h1=np.stack([new['CFP'],new['OCT']],1).astype(float);w0=old['route'].astype(float);w1=new['route'].astype(float)
    hybrid={f'H{h}R{w}':(hs*ws[:,:,None]).sum(1) for h,hs in [(0,h0),(1,h1)] for w,ws in [(0,w0),(1,w1)]}
    assert np.array_equal(hybrid['H0R0'].argmax(1),old['fused'].argmax(1)) and np.array_equal(hybrid['H1R1'].argmax(1),new['fused'].argmax(1))
    head_components=(h1-h0)*(w0+w1)[:,:,None]/2;route_component=((w1-w0)[:,:,None]*(h0+h1)/2).sum(1)
    algebra=head_components.sum(1)+route_component;assert np.max(abs(algebra-(hybrid['H1R1']-hybrid['H0R0'])))<1e-12
    native_roundoff=float(np.max(abs(algebra-(new['fused'].astype(float)-old['fused'].astype(float)))))
    ab=hybrid['H0R0'].argmax(1);mb=hybrid['H1R1'].argmax(1);mechanism=[];sample=[]
    for key,v in hybrid.items():
        pred=v.argmax(1);mechanism.append(dict(fixed_combination=key,interpretation='diagnostic saved-score arithmetic only, not a selected model',correct=int((pred==y).sum()),corrected_vs_frozen_mean=int(((ab!=y)&(pred==y)).sum()),new_errors_vs_frozen_mean=int(((ab==y)&(pred!=y)).sum()),prediction_changes=int((pred!=ab).sum())))
    for i,rid in enumerate(ids):
        competitor=int(mb[i]) if ab[i]==y[i] and mb[i]!=y[i] else int(np.where(np.arange(4)==y[i],-np.inf,old['fused'][i]).argmax())
        fixed=lambda v:float(v[i,y[i]]-v[i,competitor])
        sample.append(dict(record_id=str(rid),true_class=CLASS_NAMES[y[i]],OCT_count=int(r['counts'][i]),competitor=CLASS_NAMES[competitor],A_prediction=CLASS_NAMES[data['A']['fused'][i].argmax()],B_prediction=CLASS_NAMES[ab[i]],S_prediction=CLASS_NAMES[data['S']['fused'][i].argmax()],M_prediction=CLASS_NAMES[mb[i]],B_to_M_corrected=bool(ab[i]!=y[i] and mb[i]==y[i]),B_to_M_new_error=bool(ab[i]==y[i] and mb[i]!=y[i]),A_to_M_corrected=bool(data['A']['fused'][i].argmax()!=y[i] and mb[i]==y[i]),A_to_M_new_error=bool(data['A']['fused'][i].argmax()==y[i] and mb[i]!=y[i]),head_only_prediction=CLASS_NAMES[hybrid['H1R0'][i].argmax()],route_only_prediction=CLASS_NAMES[hybrid['H0R1'][i].argmax()],CFP_head_margin_contribution=float(head_components[i,0,y[i]]-head_components[i,0,competitor]),OCT_head_margin_contribution=float(head_components[i,1,y[i]]-head_components[i,1,competitor]),route_margin_contribution=fixed(route_component),native_margin_change=fixed(new['fused'].astype(float)-old['fused'].astype(float)),B_OCT_weight=float(w0[i,1]),M_OCT_weight=float(w1[i,1])))
    cs('固定分类头与路由组合诊断.csv',mechanism);cs('逐记录边际贡献与纠错.csv',sample)
    changed=[x for x in sample if x['A_prediction']!=x['M_prediction'] or x['B_prediction']!=x['M_prediction']]
    cs('纠错与新增错误案例.csv',changed)
    param=[]
    for arm,state in states.items():
        for name,v in state.items():
            delta=v-initial[name];param.append(dict(arm=arm,tensor=name,numel=v.numel(),initial_norm=float(initial[name].norm()),update_norm=float(delta.norm()),max_abs_update=float(delta.abs().max()),same_as_other_arm=bool(torch.equal(v,states['M' if arm=='S' else 'S'][name]))))
    cs('已有权重更新统计.csv',param)
    decomposition=[]
    for c,name in enumerate(CLASS_NAMES):
        ap={k:100*m['class_AP'][c] for k,m in native_metrics.items()}
        v=ap['B']-ap['A']+(ap['M']-ap['B'])-(ap['S']-ap['A']);assert abs(v-(ap['M']-ap['S']))<1e-12
        decomposition.append(dict(class_name=name,frozen_input_mean_minus_single_pp=ap['B']-ap['A'],mean_training_change_pp=ap['M']-ap['B'],single_training_change_pp=ap['S']-ap['A'],final_M_minus_S_pp=ap['M']-ap['S']))
    cs('两种差距的输入与训练分解.csv',decomposition)
    for item in inputs:assert sha(item['path'])==item['SHA256']
    cs('输入SHA256.csv',inputs)
    summary=dict(status='COMPLETE_OFFLINE_AUDIT',native_metrics=native_metrics,mechanism=mechanism,changed_cases=changed,AP_exact_tie_aware=True,AUC_exact_pairwise=True,arithmetic_decomposition_exact=True,native_FP32_roundoff_max=native_roundoff,original_inputs_unchanged=True,model_forward_calls=0,training_steps=0,backward_calls=0,Test=False,no_new_weight_or_rule_fitted=True,seconds=time.time()-start)
    js('数值核验与结果.json',summary)
    print(json.dumps(dict(mechanism=mechanism,changed_cases=changed,decomposition=decomposition,native_roundoff_max=native_roundoff),ensure_ascii=True,indent=2))
if __name__=='__main__':main()
