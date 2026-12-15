"""Read prior fixed-fusion CSVs only. No fitted rule, new lambda, model, or Test access."""
from pathlib import Path
from datetime import datetime
from collections import Counter
import csv,json,math,hashlib
import numpy as np
P=Path(__file__).resolve().parent
OLD=P.parent/'demo_EI_D2_offline_parallel_fusion_20261023'
READS={};C=['no_amd','dry_amd','pcv','wet_amd'];W=[0,0.10,0.25,0.50,0.75,1.00]
def sha(path):
    path=Path(path);v=hashlib.sha256(path.read_bytes()).hexdigest();READS[str(path)]=v;return v
def js(path):sha(path);return json.loads(Path(path).read_text(encoding='utf8'))
def csvread(path):
    sha(path)
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(n,x):
    with (P/n).open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def cs(n,rows):
    with (P/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
sha(__file__)
manifest=js(OLD/'交付文件SHA256.json')
expected={x['name']:x['sha256'] for x in manifest['files']}
names=['逐样本各权重概率与变化_474行.csv','六个固定权重完整指标.csv','各权重混淆矩阵.json','逐类纠错与新增错误.csv','fixed_protocol.json','端点复现及对齐核验.json','筛选结论.json']
for name in names:assert sha(OLD/name)==expected[name],name
rows=csvread(OLD/names[0]);metrics=csvread(OLD/names[1]);cmref=js(OLD/names[2]);oldclass=csvread(OLD/names[3]);protocol=js(OLD/names[4]);endpoint=js(OLD/names[5])
assert protocol['lambda_values']==W and endpoint['state']=='passed_before_fusion'
by={w:{} for w in W}
for row in rows:
    w=float(row['lambda_value']);assert w in by and row['ID'] not in by[w];by[w][row['ID']]=row
ids=list(by[0]);assert len(ids)==79 and all(list(by[w])==ids for w in W)

def prob(row,branch):return np.array([float(row[branch+'_prob_'+c]) for c in C],dtype=np.float64)
def desc(p,y):
    wrong=p.copy();wrong[y]=-np.inf;j=int(wrong.argmax());rank=np.sort(p)
    return dict(pred_index=int(p.argmax()),pred_class=C[int(p.argmax())],confidence=float(p.max()),
        top1_minus_top2=float(rank[-1]-rank[-2]),true_probability=float(p[y]),strongest_wrong_index=j,
        strongest_wrong_class=C[j],strongest_wrong_probability=float(p[j]),true_minus_strongest_wrong=float(p[y]-p[j]))
def distance(e,d):
    mid=(e+d)/2
    kl=lambda x,m:sum(float(v)*math.log(float(v)/float(u)) for v,u in zip(x,m) if v>0)
    return float(abs(e-d).sum()/2),float((kl(e,mid)+kl(d,mid))/2)
def onset(record_id,kind):
    flags=[by[w][record_id]['corrects_EI_error' if kind=='correction' else 'new_error_vs_EI']=='True' for w in W]
    first=next((i for i,v in enumerate(flags) if v),None)
    return dict(first_observed_weight=W[first] if first is not None else None,
        preceding_weight=W[first-1] if first is not None and first>0 else None,
        onset_grid_bracket=f'({W[first-1]:.2f}, {W[first]:.2f}]' if first is not None and first>0 else 'not_observed',
        remains_observed_at_all_later_fixed_points=all(flags[first:]) if first is not None else False)

for id_ in ids:
    ref=by[0][id_];e=prob(ref,'EI');d=prob(ref,'D2');y=int(ref['true_index'])
    assert C[y]==ref['true_class'] and np.allclose(e.sum(),1,atol=1e-14,rtol=0) and np.allclose(d.sum(),1,atol=1e-14,rtol=0)
    for w in W:
        r=by[w][id_];p=prob(r,'fusion')
        assert r['true_index']==ref['true_index'] and r['true_class']==ref['true_class']
        assert np.array_equal(prob(r,'EI'),e) and np.array_equal(prob(r,'D2'),d)
        assert np.allclose(p,(1-w)*e+w*d,atol=1e-15,rtol=0)
        assert C[int(p.argmax())]==r['fusion_pred']
        assert (r['corrects_EI_error']=='True')==bool(e.argmax()!=y and p.argmax()==y)
        assert (r['new_error_vs_EI']=='True')==bool(e.argmax()==y and p.argmax()!=y)

focus=[id_ for id_ in ids if by[0.5][id_]['corrects_EI_error']=='True' or by[0.5][id_]['new_error_vs_EI']=='True']
assert len(focus)==8
detail=[];trajectory=[];context=[];class_stats=[];cmchecks=[]
for id_ in ids:
    r=by[0.5][id_];y=int(r['true_index']);e=prob(r,'EI');d=prob(r,'D2');p=prob(r,'fusion')
    de=desc(e,y);dd=desc(d,y);df=desc(p,y);tv,jsd=distance(e,d)
    ec=de['pred_index']==y;dc=dd['pred_index']==y;fc=df['pred_index']==y
    group=('both_correct' if ec and dc else ('D2_only_correct_fixed_by_0.50' if not ec and dc and fc else
        ('EI_only_correct_lost_at_0.50' if ec and not dc and not fc else ('EI_only_correct_retained_at_0.50' if ec and not dc and fc else 'both_wrong'))))
    context.append(dict(ID=id_,true_class=C[y],group=group,EI_pred=de['pred_class'],D2_pred=dd['pred_class'],fusion_0p50_pred=df['pred_class'],
        EI_confidence=de['confidence'],D2_confidence=dd['confidence'],D2_minus_EI_confidence=dd['confidence']-de['confidence'],
        EI_top1_minus_top2=de['top1_minus_top2'],D2_top1_minus_top2=dd['top1_minus_top2'],total_variation=tv,JS_divergence_nats=jsd,
        endpoint_top1_disagree=de['pred_index']!=dd['pred_index']))
    if id_ not in focus:continue
    kind='correction' if r['corrects_EI_error']=='True' else 'new_error'
    start=onset(id_,kind);competitor=df['strongest_wrong_index']
    ei_pair=float(e[y]-e[competitor]);d_pair=float(d[y]-d[competitor]);f_pair=float(p[y]-p[competitor])
    assert abs(f_pair-(ei_pair+d_pair)/2)<1e-15
    row=dict(ID=id_,case_type=kind,true_index=y,true_class=C[y],EI_pred=de['pred_class'],D2_pred=dd['pred_class'],fusion_0p50_pred=df['pred_class'],
        total_variation=tv,JS_divergence_nats=jsd,D2_minus_EI_confidence=dd['confidence']-de['confidence'],
        fusion_competitor=C[competitor],EI_true_minus_fusion_competitor=ei_pair,D2_true_minus_fusion_competitor=d_pair,
        fusion_true_minus_fusion_competitor=f_pair,D2_pairwise_margin_abs_gt_EI=abs(d_pair)>abs(ei_pair),**start)
    for branch,v,st in [('EI',e,de),('D2',d,dd),('fusion_0p50',p,df)]:
        for c,cl in enumerate(C):row[branch+'_prob_'+cl]=float(v[c])
        for k in ['confidence','top1_minus_top2','true_probability','strongest_wrong_class','strongest_wrong_probability','true_minus_strongest_wrong']:
            row[branch+'_'+k]=st[k]
    detail.append(row)
    for w in W:
        wr=by[w][id_];fp=prob(wr,'fusion');fd=desc(fp,y)
        tr=dict(ID=id_,case_type_at_0p50=kind,lambda_value=w,true_class=C[y],EI_pred=de['pred_class'],D2_pred=dd['pred_class'],fusion_pred=fd['pred_class'],
            fusion_confidence=fd['confidence'],fusion_true_probability=fd['true_probability'],strongest_wrong_class=fd['strongest_wrong_class'],
            strongest_wrong_probability=fd['strongest_wrong_probability'],true_minus_strongest_wrong=fd['true_minus_strongest_wrong'],
            EI_true_minus_strongest_wrong=de['true_minus_strongest_wrong'],D2_true_minus_strongest_wrong=dd['true_minus_strongest_wrong'],
            corrects_EI_error=wr['corrects_EI_error']=='True',new_error_vs_EI=wr['new_error_vs_EI']=='True')
        for c,cl in enumerate(C):tr['fusion_prob_'+cl]=float(fp[c])
        trajectory.append(tr)

for w in W:
    cm=np.zeros((4,4),dtype=int);subset=[by[w][id_] for id_ in ids]
    for r in subset:cm[int(r['true_index']),C.index(r['fusion_pred'])]+=1
    assert cm.tolist()==cmref[f'{w:.2f}']['matrix']
    mr=next(r for r in metrics if float(r['lambda'])==w)
    fixes=sum(r['corrects_EI_error']=='True' for r in subset);harms=sum(r['new_error_vs_EI']=='True' for r in subset)
    assert fixes==int(mr['EI_errors_corrected']) and harms==int(mr['new_errors_vs_EI'])
    assert int(cm.trace())==int(mr['correct'])==67+fixes-harms
    cmchecks.append(dict(lambda_value=w,correct=int(cm.trace()),EI_errors_corrected=fixes,new_errors_vs_EI=harms,confusion_matrix=cm.tolist(),matches_prior_report=True))
    for y,cl in enumerate(C):
        current=[r for r in subset if int(r['true_index'])==y]
        stat=dict(lambda_value=w,true_class=cl,support=len(current),EI_correct=sum(r['EI_correct']=='True' for r in current),fusion_correct=int(cm[y,y]),
            EI_errors_corrected=sum(r['corrects_EI_error']=='True' for r in current),new_errors_vs_EI=sum(r['new_error_vs_EI']=='True' for r in current),
            net_correct_change=sum(r['corrects_EI_error']=='True' for r in current)-sum(r['new_error_vs_EI']=='True' for r in current),
            fusion_recall=float(cm[y,y]/cm[y].sum()),true_class_to_wet=int(cm[y,3]) if y!=3 else None)
        old=next(x for x in oldclass if float(x['lambda_value'])==w and x['true_class']==cl)
        assert stat['EI_errors_corrected']==int(old['EI_errors_corrected']) and stat['new_errors_vs_EI']==int(old['new_errors_vs_EI'])
        class_stats.append(stat)

distributions={}
for group in ['all79']+sorted({r['group'] for r in context}):
    rs=context if group=='all79' else [r for r in context if r['group']==group]
    stats={}
    for k in ['EI_confidence','D2_confidence','D2_minus_EI_confidence','EI_top1_minus_top2','D2_top1_minus_top2','total_variation','JS_divergence_nats']:
        v=np.array([r[k] for r in rs]);stats[k]=dict(mean=float(v.mean()),median=float(np.median(v)),min=float(v.min()),max=float(v.max()))
    distributions[group]=dict(n=len(rs),D2_confidence_gt_EI_count=sum(r['D2_confidence']>r['EI_confidence'] for r in rs),stats=stats)
assert Counter(r['case_type'] for r in detail)=={'correction':5,'new_error':3}
assert len(trajectory)==48 and len(context)==79 and len(class_stats)==24
cs('8例错误变化明细.csv',detail);cs('8例六个权重概率差与预测变化_48行.csv',trajectory)
cs('六个权重分类别纠错及新增错误.csv',class_stats);cs('79例端点置信度与分歧背景.csv',context)
save('置信度与分歧分组描述统计.json',distributions);save('六个权重混淆与纠错复核.json',cmchecks)
save('分析摘要.json',dict(time=datetime.now().astimezone().isoformat(),fixed_weights=W,focus_count=8,corrected=5,new_errors=3,
    correction_by_true_class=dict(Counter(r['true_class'] for r in detail if r['case_type']=='correction')),
    new_errors_by_true_class=dict(Counter(r['true_class'] for r in detail if r['case_type']=='new_error')),
    new_error_destinations=dict(Counter(r['fusion_0p50_pred'] for r in detail if r['case_type']=='new_error')),
    focus_D2_confidence_gt_EI_count=sum(r['D2_minus_EI_confidence']>0 for r in detail),
    focus_pairwise_D2_dominance_count=sum(r['D2_pairwise_margin_abs_gt_EI'] for r in detail),
    first_observed_grid_counts=dict(Counter(str(r['first_observed_weight']) for r in detail)),
    no_new_lambda_evaluation=True,no_rule_fitting=True,no_model_execution=True,no_Test=True,no_history_mutation=True))
save('输入SHA256.json',READS)
print(json.dumps({'cases':[dict(ID=r['ID'],kind=r['case_type'],true=r['true_class'],EI=r['EI_pred'],D2=r['D2_pred'],fusion=r['fusion_0p50_pred'],
    EI_conf=r['EI_confidence'],D2_conf=r['D2_confidence'],EI_margin=r['EI_true_minus_strongest_wrong'],D2_margin=r['D2_true_minus_strongest_wrong'],
    fusion_margin=r['fusion_0p50_true_minus_strongest_wrong'],onset=r['onset_grid_bracket'],TV=r['total_variation']) for r in detail],
    'context_groups':distributions},ensure_ascii=False,indent=2))
