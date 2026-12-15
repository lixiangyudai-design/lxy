"""CPU analysis of all frozen interventions, including unfavorable outcomes."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(P))
from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate,CLASS_NAMES
from interventions import GROUPS,CONDITIONS
D=P/'verified_download'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,x):
    with p.open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def csvsave(name,rows):
    with (P/name).open('x',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def probability(z):
    z=z.astype(np.float64);e=np.exp(z-z.max(-1,keepdims=True));return e/e.sum(-1,keepdims=True)
def describe(z):
    z=np.asarray(z,dtype=float)
    return {'n':len(z),'mean':z.mean(0).tolist(),'sample_SD':z.std(0,ddof=1).tolist() if len(z)>1 else np.full(z.shape[1:],None,dtype=object).tolist(),
        'min':z.min(0).tolist(),'p10':np.quantile(z,.1,axis=0).tolist(),'median':np.median(z,axis=0).tolist(),
        'p90':np.quantile(z,.9,axis=0).tolist(),'max':z.max(0).tolist()}
def cka(x,y):
    x=x-x.mean(0);y=y-y.mean(0)
    denom=np.linalg.norm(x.T@x)*np.linalg.norm(y.T@y)
    return float(np.linalg.norm(x.T@y)**2/denom) if denom>1e-20 else None
def corr(x,y):
    return float(np.corrcoef(x,y)[0,1]) if x.std()>1e-12 and y.std()>1e-12 else None

done=read(D/'completed.json');assert done['state']=='completed'
assert (D/'diagnostic.exit').read_text().strip()=='0'
assert hashlib.sha256((D/'diagnostic_arrays.npz').read_bytes()).hexdigest()==done['diagnostic_arrays_sha256']
a=np.load(D/'diagnostic_arrays.npz',allow_pickle=False)
assert a['condition_names'].tolist()==list(CONDITIONS)
ids=a['ids'];y=a['labels'];scores=a['condition_scores'];pred=scores.argmax(2);base_scores=a['baseline_scores']
old=ROOT/'reproduction/demo_paired_screen_20261022/verified_download'
historical=np.load(old/'run/demo/validation_step0441.npz',allow_pickle=False)
base=np.load(old/'prepare/baseline_validation.npz',allow_pickle=False)
assert all(np.array_equal(a[k],historical[k]) for k in ['ids','labels','scores'])
assert all(np.array_equal(a[k],base[k]) for k in ['ids','labels']) and np.array_equal(base_scores,base['scores'])
assert np.array_equal(scores[:,0],historical['scores'])
assert np.bincount(y,minlength=4).tolist()==[20,20,20,19]
assert scores.shape==(79,16,4) and np.isfinite(scores).all()
probs=probability(scores);original_pred=pred[:,0];base_pred=base_scores.argmax(1)
focus=((y==1)|(y==2))&(original_pred==3)
assert focus.sum()==18 and [int(((y==c)&(original_pred==3)).sum()) for c in [1,2]]==[8,10]
correct=original_pred==y;wrong=~correct
gate=a['gates'].astype(float);normalized_gate=gate/gate.sum(1,keepdims=True)
gate_entropy=-(normalized_gate*np.log(np.maximum(normalized_gate,1e-30))).sum(1)/np.log(3)
scopes={'all':np.ones(79,dtype=bool),'original_correct':correct,'original_wrong':wrong,'known18_dry_PCV_to_wet':focus}
for i,name in enumerate(CLASS_NAMES):
    scopes['true_'+name]=y==i;scopes['pred_'+name]=original_pred==i
    scopes['true_'+name+'_correct']=(y==i)&correct;scopes['true_'+name+'_wrong']=(y==i)&wrong
stats={};gate_csv=[]
for name,mask in scopes.items():
    if not mask.any():continue
    g=gate[mask];top=g==g.max(1,keepdims=True);share=top/top.sum(1,keepdims=True)
    s=describe(g);s['winner_fraction_ties_shared']=share.mean(0).tolist()
    s['near_zero_lt005_fraction']=(g<.05).mean(0).tolist();s['near_one_gt09_fraction']=(g>.9).mean(0).tolist()
    s['normalized_entropy']=describe(gate_entropy[mask]);s['top_gate_tie_cases']=int((top.sum(1)>1).sum())
    stats[name]=s
    for i,group in enumerate(GROUPS):
        gate_csv.append({'scope':name,'n':int(mask.sum()),'group':group,'mean':s['mean'][i],'sample_SD':s['sample_SD'][i],
            'min':s['min'][i],'median':s['median'][i],'max':s['max'][i],'winner_fraction':s['winner_fraction_ties_shared'][i],
            'near_zero_fraction':s['near_zero_lt005_fraction'][i],'near_one_fraction':s['near_one_gt09_fraction'][i]})
metrics={};metric_rows=[];class_rows=[];all_cases=[]
all_outputs={'EI_MSRA_baseline':base_scores,**{n:scores[:,i] for i,n in enumerate(CONDITIONS)}}
for name,z in all_outputs.items():
    m=evaluate(z,y)['metrics']['softmax'];p=z.argmax(1);prob=probability(z)
    changed=p!=original_pred;fixed=wrong&(p==y);hurt=correct&(p!=y)
    facts={'corrected_vs_DeMo':int(fixed.sum()),'new_errors_vs_DeMo':int(hurt.sum()),
        'net_correct_vs_DeMo':int(fixed.sum()-hurt.sum()),'known18_corrected':int((focus&(p==y)).sum()),
        'known18_still_wet':int((focus&(p==3)).sum()),'known18_changed_but_wrong':int((focus&(p!=3)&(p!=y)).sum()),
        'labels_changed_vs_DeMo':int(changed.sum()),
        'probability_changed_only':int((~changed&(np.abs(prob-probs[:,0]).max(1)>1e-7)).sum()),
        'corrected_vs_EI':int(((base_pred!=y)&(p==y)).sum()),'new_errors_vs_EI':int(((base_pred==y)&(p!=y)).sum()),
        'labels_changed_vs_EI':int((base_pred!=p).sum())}
    metrics[name]={'metrics':m,**facts,'corrected_IDs':ids[fixed].tolist(),'new_error_IDs':ids[hurt].tolist()}
    metric_rows.append({'condition':name,**{k:m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},**facts})
    for i,c in enumerate(CLASS_NAMES):
        class_rows.append({'condition':name,'class':c,'support':m['class_support'][i],'Precision':m['class_precision'][i],
            'Recall':m['recall'][i],'F1':m['class_F1'][i],'AP':m['class_AP'][i],'AUC':m['class_AUC'][i]})
    if name=='EI_MSRA_baseline':continue
    ci=CONDITIONS.index(name)
    for i,id_ in enumerate(ids):
        all_cases.append({'ID':str(id_),'true':CLASS_NAMES[int(y[i])],'EI_pred':CLASS_NAMES[int(base_pred[i])],
            'original_DeMo_pred':CLASS_NAMES[int(original_pred[i])],'condition':name,'pred':CLASS_NAMES[int(p[i])],
            **{'prob_'+c:float(prob[i,j]) for j,c in enumerate(CLASS_NAMES)},
            **{'original_gate_'+g:float(gate[i,j]) for j,g in enumerate(GROUPS)},
            **{'applied_gate_'+g:float(a['applied_gates'][i,ci,j]) for j,g in enumerate(GROUPS)},
            'known18':bool(focus[i]),'corrected_vs_DeMo':bool(fixed[i]),'new_error_vs_DeMo':bool(hurt[i]),
            'corrected_vs_EI':bool(base_pred[i]!=y[i] and p[i]==y[i]),'new_error_vs_EI':bool(base_pred[i]==y[i] and p[i]!=y[i])})

post=a['post_BN_logit_contributions'];ref=a['linear_reference_logits']
assert np.allclose(post.sum(1),ref,atol=1e-12,rtol=0)
assert np.allclose(ref,a['effective_BF16_neck'].reshape(79,192).astype(float)@a['effective_BF16_classifier_weight'].T,atol=1e-12,rtol=0)
norms={k:np.linalg.norm(a[k].astype(float),axis=2) for k in ['groups','experts','weighted','neck']}
contribution_summary={};contribution_rows=[]
for name,mask in scopes.items():
    if not mask.any():continue
    entry={k:describe(v[mask]) for k,v in norms.items()}
    entry['mean_abs_post_BN_logit_contribution']=np.abs(post[mask]).mean((0,2)).tolist()
    entry['mean_logit_contribution_by_group_class']=post[mask].mean(0).tolist()
    contribution_summary[name]=entry
    for i,g in enumerate(GROUPS):
        contribution_rows.append({'scope':name,'n':int(mask.sum()),'group':g,'gate_mean':float(gate[mask,i].mean()),
            **{k+'_norm_mean':float(v[mask,i].mean()) for k,v in norms.items()},
            'mean_abs_post_BN_logit_contribution':float(np.abs(post[mask,i]).mean())})
cka_values={};separation={}
for stage in ['groups','experts','weighted','neck']:
    z=a[stage].astype(float);within=z.copy()
    for c in range(4):within[y==c]-=within[y==c].mean(0)
    cka_values[stage]={}
    for i,j in [(0,1),(0,2),(1,2)]:
        cka_values[stage][GROUPS[i]+'_'+GROUPS[j]]={'linear_CKA':cka(z[:,i],z[:,j]),'within_class_centered_CKA':cka(within[:,i],within[:,j])}
    separation[stage]={}
    for i,g in enumerate(GROUPS):
        x=z[:,i];overall=x.mean(0);means=np.stack([x[y==c].mean(0) for c in range(4)])
        between=sum(int((y==c).sum())*float(np.square(means[c]-overall).sum()) for c in range(4))
        within_scatter=sum(float(np.square(x[y==c]-means[c]).sum()) for c in range(4))
        unit=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-30);cos=unit@unit.T
        within_mask=(y[:,None]==y[None,:])&(~np.eye(79,dtype=bool))
        separation[stage][g]={'between_within_scatter_ratio':between/within_scatter if within_scatter>0 else None,
            'mean_within_class_cosine':float(cos[within_mask].mean()),
            'mean_dry_wet_cosine':float(cos[np.ix_(y==1,y==3)].mean()),
            'mean_PCV_wet_cosine':float(cos[np.ix_(y==2,y==3)].mean())}
focus_details=[];focus_csv=[]
for i in np.flatnonzero(focus):
    true=int(y[i]);vote=post[i,:,3]-post[i,:,true]
    interventions={n:{'pred':CLASS_NAMES[int(pred[i,j])],
        'probabilities':probs[i,j].tolist(),'correct':bool(pred[i,j]==true)} for j,n in enumerate(CONDITIONS)}
    item={'ID':str(ids[i]),'true':CLASS_NAMES[true],'EI_pred':CLASS_NAMES[int(base_pred[i])],
        'original_DeMo_pred':'wet_amd','original_softmax':probs[i,0].tolist(),'gates':gate[i].tolist(),
        'expert_norms':norms['experts'][i].tolist(),'weighted_norms':norms['weighted'][i].tolist(),
        'neck_norms':norms['neck'][i].tolist(),'post_BN_logit_contributions':post[i].tolist(),
        'group_wet_minus_true_contribution':vote.tolist(),'largest_positive_wet_vote_group':GROUPS[int(vote.argmax())],
        'actual_wet_minus_true_logit_margin':float(scores[i,0,3]-scores[i,0,true]),
        'interventions':interventions}
    focus_details.append(item)
    focus_csv.append({'ID':str(ids[i]),'true':CLASS_NAMES[true],'EI_pred':CLASS_NAMES[int(base_pred[i])],
        **{'gate_'+g:float(gate[i,j]) for j,g in enumerate(GROUPS)},
        **{'prob_'+c:float(probs[i,0,j]) for j,c in enumerate(CLASS_NAMES)},
        **{'wet_minus_true_vote_'+g:float(vote[j]) for j,g in enumerate(GROUPS)},
        **{'pred_'+n:CLASS_NAMES[int(pred[i,j])] for j,n in enumerate(CONDITIONS)}})

result={'state':'analyzed','record_count':79,'conditions':list(CONDITIONS),'known_error_count':18,
    'metrics':metrics,'gate_statistics':stats,'contribution_statistics':contribution_summary,
    'gate_contribution_norm_correlations':{g:corr(gate[:,i],np.linalg.norm(post[:,i],axis=1)) for i,g in enumerate(GROUPS)},
    'linear_CKA_descriptive':cka_values,'separation_descriptive':separation,
    'BN_affine_logit_offset_by_group':a['affine_BN_offset_by_group'].tolist(),
    'BN_affine_logit_offset_total':a['affine_BN_offset_by_group'].sum(0).tolist(),
    'joint_attention_CFP_OCT_mass':{name:describe(a['joint_modality_mass'][mask]) for name,mask in scopes.items() if mask.any()},
    'attention_normalized_entropy':describe(a['attention_entropy']),
    'focus18_mean_wet_minus_true_group_votes':np.stack([post[i,:,3]-post[i,:,int(y[i])] for i in np.flatnonzero(focus)]).mean(0).tolist(),
    'limitations':['Frozen post-training counterfactuals can shift neck BN input distributions; no unique causal identification.',
        'Biased finite-sample linear CKA is descriptive; high similarity is not proof of redundant disease information.',
        'Groups originate from post-INT streams, not guaranteed modality-private representations.',
        'The global-mean gate uses this unlabeled79case cohort for diagnosis only, not a deployable rule.',
        'Reused development79 and historicalTest-informed seed choice; no unbiased evaluation claim.']}
save(P/'analysis.json',result);save(P/'known18_details.json',focus_details)
save(P/'confusion_matrices.json',{name:v['metrics']['confusion_matrix'] for name,v in metrics.items()})
csvsave('gate_statistics.csv',gate_csv);csvsave('condition_metrics.csv',metric_rows);csvsave('per_class_metrics.csv',class_rows)
csvsave('all79_all_conditions.csv',all_cases);csvsave('known18_predictions.csv',focus_csv);csvsave('group_contribution_statistics.csv',contribution_rows)
print(json.dumps({'gates_all':stats['all'],'condition_metrics':metric_rows,'CKA':cka_values},indent=2))
