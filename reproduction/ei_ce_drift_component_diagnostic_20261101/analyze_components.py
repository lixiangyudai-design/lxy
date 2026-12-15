"""CPU-only saved component arithmetic; no model forward or optimization."""
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1];sys.path.insert(0,str(ROOT))
from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate,CLASS_NAMES
DEST=OUT/'analysis'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def array(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(name,obj):
    with (DEST/name).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(name,rows):
    with (DEST/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def softmax(z):
    x=z.astype('float64');p=np.exp(x-x.max(1,keepdims=True));return p/p.sum(1,keepdims=True)
def changes(pred,ref,y):return dict(corrected=int(((pred==y)&(ref!=y)).sum()),new_errors=int(((pred!=y)&(ref==y)).sum()),changed=int((pred!=ref).sum()))

def main():
    done=read(OUT/'capture_completed.json');assert done['state']=='completed' and not (OUT/'capture_failed.json').exists()
    DEST.mkdir(exist_ok=False)
    a=array(OUT/'BASELINE_components.npz');b=array(OUT/'CE147_components.npz');mix=array(OUT/'fixed_mix_native.npz')
    keys=['A_old_old','B_oldroute_newscores','C_newroute_oldscores','D_new_new']
    for z in [a,b,mix]:assert all(np.array_equal(z[k],a[k]) for k in ['ids','labels','counts'])
    assert np.array_equal(mix[keys[0]],a['fused']) and np.array_equal(mix[keys[3]],b['fused'])
    assert all(a['cls_'+k].shape==b['cls_'+k].shape==(79,768) for k in ['0','1'])
    y=a['labels'];ids=a['ids'];pred={k:mix[k].argmax(1) for k in keys};m={};metric_rows=[];class_rows=[]
    scores={k:mix[k] for k in keys}
    scores.update(BASELINE_CFP=a['score_0'],BASELINE_OCT=a['score_1'],CE147_CFP=b['score_0'],CE147_OCT=b['score_1'])
    for key,z in scores.items():
        assert z.shape==(79,4) and np.isfinite(z).all()
        mm=evaluate(z,y)['metrics']['softmax'];m[key]=mm
        metric_rows.append(dict(condition=key,**{k:mm[k]*100 for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},
            correct=int((z.argmax(1)==y).sum()),N=79,wet_predictions=int((z.argmax(1)==3).sum())))
        for c,cn in enumerate(CLASS_NAMES):
            class_rows.append(dict(condition=key,class_name=cn,support=mm['class_support'][c],
                AP=mm['class_AP'][c]*100,AUC=mm['class_AUC'][c]*100,Precision=mm['class_precision'][c]*100,
                Recall=mm['recall'][c]*100,F1=mm['class_F1'][c]*100,confusion_row=json.dumps(mm['confusion_matrix'][c])))
    assert int((pred[keys[0]]==y).sum())==69 and int((pred[keys[3]]==y).sum())==64
    # Fixed old-route-first accounting; real-arithmetic differences keep rounding residual separate.
    oldg=a['route'].astype('float64');newg=b['route'].astype('float64')
    oldscore=np.stack([a['score_0'],a['score_1']],1).astype('float64')
    newscore=np.stack([b['score_0'],b['score_1']],1).astype('float64')
    old64=(oldg[:,:,None]*oldscore).sum(1);new64=(newg[:,:,None]*newscore).sum(1)
    dF=oldg[:,0,None]*(newscore[:,0]-oldscore[:,0])
    dO=oldg[:,1,None]*(newscore[:,1]-oldscore[:,1])
    dR=((newg-oldg)[:,:,None]*newscore).sum(1)
    native_delta=b['fused'].astype('float64')-a['fused'].astype('float64')
    residual=native_delta-(dF+dO+dR)
    assert np.allclose(dF+dO+dR,new64-old64,rtol=0,atol=1e-12)
    symmetric_score=((oldg+newg)[:,:,None]/2)*(newscore-oldscore)
    symmetric_route=((newg-oldg)[:,:,None]*(oldscore+newscore)/2).sum(1)
    assert np.allclose(symmetric_score.sum(1)+symmetric_route,new64-old64,rtol=0,atol=1e-12)
    probabilities={k:softmax(v) for k,v in scores.items()}
    drift={};drift_rows=[]
    for key in ['0','1']:
        h0=a['cls_'+key].astype('float64');h1=b['cls_'+key].astype('float64')
        cosine=(h0*h1).sum(1)/(np.linalg.norm(h0,axis=1)*np.linalg.norm(h1,axis=1))
        l2=np.linalg.norm(h1-h0,axis=1);rel=l2/np.linalg.norm(h0,axis=1)
        drift[key]=(cosine,l2,rel)
        drift_rows.append(dict(modality='CFP' if key=='0' else 'OCT',cosine_min=float(cosine.min()),cosine_median=float(np.median(cosine)),cosine_mean=float(cosine.mean()),
            delta_L2_mean=float(l2.mean()),delta_L2_max=float(l2.max()),relative_L2_mean=float(rel.mean()),relative_L2_max=float(rel.max())))
    cases=[];focus=[];counts={'branch_sufficient_only':0,'route_sufficient_only':0,'both_individually_sufficient':0,'joint_or_rounding':0}
    for i,rid in enumerate(ids):
        wrong=b['fused'][i].copy();wrong[y[i]]=-np.inf;competitor=int(wrong.argmax())
        def margin(z):return float(z[i,y[i]]-z[i,competitor])
        row=dict(record_id=str(rid),true_class=CLASS_NAMES[y[i]],OCT_count=int(a['counts'][i]),fixed_competitor=CLASS_NAMES[competitor],
            old_route_CFP=float(oldg[i,0]),old_route_OCT=float(oldg[i,1]),new_route_CFP=float(newg[i,0]),new_route_OCT=float(newg[i,1]),
            delta_route_OCT=float(newg[i,1]-oldg[i,1]))
        for key,z in scores.items():
            row[key+'_pred']=CLASS_NAMES[z[i].argmax()];row[key+'_true_minus_comp_logit']=margin(z)
            for c,cn in enumerate(CLASS_NAMES):row[key+'_p_'+cn]=float(probabilities[key][i,c])
        for key,z in [('delta_CFP_score',dF),('delta_OCT_score',dO),('delta_route',dR),('native_rounding_residual',residual),
                      ('symmetric_CFP_score',symmetric_score[:,0]),('symmetric_OCT_score',symmetric_score[:,1]),('symmetric_route',symmetric_route)]:
            row[key+'_margin']=margin(z)
        row['native_total_margin_change']=margin(native_delta)
        assert abs(sum(row[k+'_margin'] for k in ['delta_CFP_score','delta_OCT_score','delta_route','native_rounding_residual'])-row['native_total_margin_change'])<1e-12
        for key in ['0','1']:
            row[('CFP' if key=='0' else 'OCT')+'_CLS_cosine']=float(drift[key][0][i])
            row[('CFP' if key=='0' else 'OCT')+'_CLS_delta_L2']=float(drift[key][1][i])
        old_correct=pred[keys[0]][i]==y[i];new_correct=pred[keys[3]][i]==y[i]
        row['new_error']=bool(old_correct and not new_correct);row['corrected']=bool(not old_correct and new_correct)
        row['actual_prediction_changed']=bool(pred[keys[0]][i]!=pred[keys[3]][i])
        row['change_type']='new_error' if row['new_error'] else 'corrected' if row['corrected'] else 'wrong_class_changed' if row['actual_prediction_changed'] else 'unchanged'
        if row['new_error']:
            branch_wrong=pred[keys[1]][i]!=y[i];route_wrong=pred[keys[2]][i]!=y[i]
            status='both_individually_sufficient' if branch_wrong and route_wrong else 'branch_sufficient_only' if branch_wrong else 'route_sufficient_only' if route_wrong else 'joint_or_rounding'
            counts[status]+=1;row['new_error_diagnostic']=status
        else:row['new_error_diagnostic']='NOT_APPLICABLE'
        cases.append(row)
        if row['actual_prediction_changed']:focus.append(row)
    assert sum(r['new_error'] for r in cases)==6 and sum(r['corrected'] for r in cases)==1 and len(focus)==8
    route_stats={key:dict(mean_OCT=float(z[:,1].mean()),median_OCT=float(np.median(z[:,1])),min_OCT=float(z[:,1].min()),max_OCT=float(z[:,1].max())) for key,z in [('BASELINE',oldg),('CE147',newg)]}
    comparisons={key:changes(pred[key],pred[keys[0]],y) for key in keys}
    summary=dict(state='COMPLETED_SAVED_COMPONENT_ANALYSIS',fixed_conditions=keys,metrics=m,comparisons_vs_baseline=comparisons,
        new_error_fixed_mix_diagnostic=counts,CLS_drift=drift_rows,route_statistics=route_stats,
        native_vs_float64_reconstruction_max=dict(BASELINE=float(np.abs(a['fused']-old64).max()),CE147=float(np.abs(b['fused']-new64).max())),
        decomposition_rounding_residual_max=float(np.abs(residual).max()),
        first_stage_scores_and_original_INT_projections_unchanged=done['original_INT_projection_and_first_scores_exact_between_checkpoints'],
        exact_native_endpoints=True,source_state_unchanged=True,no_test=True,updates=0,
        limitations=['four mixes are diagnostic arithmetic, not deployable models',
            'fixed-order decomposition not unique causal attribution; symmetric terms also saved',
            'feature drift does not locate a lesion or prove a training-loss cause',
            'same79 reused exploratory records; no independent generalization'])
    table('fixed_mix_metrics.csv',metric_rows);table('per_class_metrics.csv',class_rows);table('all79_component_casebook.csv',cases)
    table('eight_changed_records.csv',focus);table('CLS_drift_summary.csv',drift_rows)
    save('summary.json',summary)
    title='分支变化可单独重现全部6例新增错误，路由变化单独未引入这些错误。' if counts['branch_sufficient_only']==6 else '分支/路由的固定干预结果需按逐样本分类，不作单一根因推断。'
    lines=['## Material Passport','类型：两个真实冻结检查点＋固定四条件算术诊断；状态：已复现69/79与64/79。单个探索性seed0，79例反复开发。','',
        '# CE微调退化：分支证据与路由定位','',title,'',
        '| 条件 | mAP | mAUC | mS2 | Precision | Recall | F1 | Accuracy | 正确数 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in metric_rows:
        lines.append('| '+row['condition']+' | '+' | '.join(f'{row[k]:.4f}' for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy'])+f" | {row['correct']}/79 |")
    lines+=['','# 核验与实际接口','',
        'BASELINE为已训练原MSRA第147步，CE147为其同起点额外147步CE-only微调端点。两个SHA、原EI基座及源文件均与清单一致；原69/79和新64/79的IDs、标签、候选数、single/mean全部logits与各自历史NPZ逐值一致。',
        '沿用未经修改的evaluate_mean：第一阶段排序首图锚定，第二阶段逐候选I=1原INT路径，post-norm CLS均值，原分类头和路由。外部临时hook只记录每批最后一次均值前向，不修改输出。模型原生分数×路由重构逐值相等。',
        '所有模块eval、全部参数requires_grad=False、inference_mode；没有优化器、反向或更新。分别在加载各检查点后比较全部原模型和MSRA参数/缓冲区hash，均不变。不同检查点的MSRA本来不同，不将加载状态误报成参数训练更新。',
        '两路是经过INT交互的分支，不是相互独立的单模态证据。第一阶段分数和原始INT投影输出跨检查点逐值相同；这不代表最后block内部演化后的所有INT token已测量或不变。','',
        '# 四个固定条件的含义','',
        'A=原路由×原分支分数；B=原路由×新分支分数；C=新路由×原分支分数；D=新路由×新分支分数。真实A/D严格复现，B/C仅为诊断性算术干预。没有调权、选温度或搜索阈值。',
        '相对A的纠错/新增错误：'+json.dumps(comparisons,ensure_ascii=False),
        '6例新增错误逐例判定：'+json.dumps(counts,ensure_ascii=False),
        '原本正确样本也全部分析，不只汇报6例。eight_changed_records.csv覆盖6新增错、1纠错和1错类改变；完整79例含四类概率、预测和固定竞争类logit边际在all79_component_casebook.csv。','',
        '# 特征、分数和路由变化','',
        '原分类头和路由参数始终相同，但在线CLS与路由输出可能变化；冻结参数不等于冻结输出。CLS差异：'+json.dumps(drift_rows,ensure_ascii=False),
        '路由统计：'+json.dumps(route_stats,ensure_ascii=False),
        '固定头的输出变化对应其输入表示发生变化；该结果能定位分支读出响应，不能判断MSRA具体哪个卷积、patch或病灶造成。高CLS余弦也不能自动排除少数判别方向的漂移。','',
        '# 分数变化的可复核分解','',
        '按先改分支、再改路由：Δz=原g_F×Δs_F＋原g_O×Δs_O＋Δg×新s＋原生精度残差。真实标签仅用于事后选择真类与固定竞争类的边际，不参与forward或任何新规则。另保存对称分解0.5(g0+g1)Δs与0.5(s0+s1)Δg，避免把一个记账顺序当唯一因果。',
        '四条件分类指标来自原生dtype固定重放，不用float64近似分数替代真实端点。FP64分解与原生输出的残差最大值：'+str(summary['decomposition_rounding_residual_max']),
        '贡献可以正负相抵，不强制归一化为百分比。分解是算术说明，不证明训练因果、临床病灶原因或独立可部署修复。','',
        '# 决策边界','',
        '若B已经重现新增错误而C没有，则原路由输出变化不是这些错误出现的必要条件，应优先研究MSRA更新后的分支证据/固定读出响应；不能因此直接认定一定要改头、删detach或调整类别权重。若B/C均有变化，需按casebook分别解释。',
        '本次没有测试随机单OCT训练与bag训练的因果差异，也没有执行第二步补救。没有证明真实标签错误、患者泄漏或某种病灶尺度机制。完成定位后停止，保留原69/79基线，服务器保持开启。']
    with (DEST/'CE微调退化_分支与路由定位报告.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    save('completion_review.json',dict(state='PASS',source_review='exact raw endpoints, frozen checkpoint/source hashes and native arithmetic',
        logic_review='all79 and8changed; fixed4 conditions; separate native metrics/FP64 decomposition; per-class harms retained',
        unverified_review='no training causal proof, deployment guarantee, lesion/identity inference or independent generalization claim',
        optimizer_instances=0,backwards=0,updates=0,no_test=True,no_followup_training=True))
    print(json.dumps(dict(state=summary['state'],rows=metric_rows,new_errors=counts,comparisons=comparisons,route_stats=route_stats,CLS_drift=drift_rows)))

if __name__=='__main__':main()
