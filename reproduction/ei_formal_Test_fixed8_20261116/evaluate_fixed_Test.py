"""One locked formal-Test evaluation of frozen8; no fitting or model selection."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import sys,json,csv,hashlib,time
sys.dont_write_bytecode=True
import numpy as np
import torch
from frozen_readout import infer,load_npz
from single_label_metrics import evaluate,CLASS_NAMES
H=Path(__file__).resolve().parent;OUT=H/'results';READ={};START=time.perf_counter()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rj(p):READ[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def wj(p,x):
    with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def wc(p,x):
    assert x
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(x[0]));w.writeheader();w.writerows(x)
def probs(z):
    z=z.astype(np.float64);p=np.exp(z-z.max(1,keepdims=True));return p/p.sum(1,keepdims=True)
def main():
    OUT.mkdir(exist_ok=False);torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.set_grad_enabled(False)
    plan=rj(H/'protocol.json');gate=rj(H/'readout_preflight_passed.json');completed=rj(H/'verified_download/Test_completed.json')
    assert gate['state']=='PASS_ALL8_EXACT_TRAIN_SOURCE_REPLAY' and completed['state']=='COMPLETE_FORMAL_TEST_UPSTREAM_FIXED8'
    for p in H.rglob('*'):
        if p.is_file() and ('bundles' in p.parts or p.suffix=='.py'):READ[str(p)]=sha(p)
    arrays={}
    for stage in ['MSRA_ON','MSRA_OFF']:
        p=H/f'verified_download/Test_{stage}.npz';READ[str(p)]=sha(p);assert READ[str(p)]==completed['outputs'][stage]['SHA256'];arrays[stage]=load_npz(p)
    on,off=arrays['MSRA_ON'],arrays['MSRA_OFF'];labels=on.pop('labels');other=off.pop('labels');assert np.array_equal(labels,other)
    output,details=infer(on,off)
    # Seal every locked output before calculating any label-dependent metric.
    with (OUT/'all8_raw_outputs_SEALED.npz').open('xb') as f:np.savez_compressed(f,record_ids=on['ids'],**{k+'_logits':v for k,v in output.items()})
    wj(OUT/'all8_outputs_fixed.json',dict(all8_fixed=True,classification_metrics_computed_before_seal=False,no_training=True))
    n=len(labels);y=labels;pred={k:z.argmax(1) for k,z in output.items()};ee=pred['M000'];two=pred['M110'];full=pred['M111'];allm={};rows=[];classes=[];records=[];matrices={}
    for arm in sorted(output):
        z=output[arm];m=evaluate(z,y)['metrics']['softmax'];allm[arm]=m;p=probs(z);q=pred[arm]
        rr=dict(arm=arm,M1=int(arm[1]),M2=int(arm[2]),M3=int(arm[3]),records=n,correct=int((q==y).sum()))
        rr.update({k:m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']})
        rr.update(corrected_vs_EI=int(((ee!=y)&(q==y)).sum()),new_errors_vs_EI=int(((ee==y)&(q!=y)).sum()),
            corrected_vs_M110=int(((two!=y)&(q==y)).sum()),new_errors_vs_M110=int(((two==y)&(q!=y)).sum()),
            dry_to_wet=int(((y==1)&(q==3)).sum()),PCV_to_wet=int(((y==2)&(q==3)).sum()))
        rows.append(rr);matrices[arm]=m['confusion_matrix']
        for k,cn in enumerate(CLASS_NAMES):classes.append(dict(arm=arm,class_name=cn,n=m['class_support'][k],AP=m['class_AP'][k],AUC=m['class_AUC'][k],Precision=m['class_precision'][k],Recall=m['recall'][k],F1=m['class_F1'][k],Specificity=m['specificity'][k],S2=m['class_S2'][k],confusion_matrix_row=json.dumps(m['confusion_matrix'][k])))
        for j,rid in enumerate(on['ids']):
            r=dict(arm=arm,record_id=str(rid),true_class=CLASS_NAMES[y[j]],prediction=CLASS_NAMES[q[j]],OCT_count=int(on['counts'][j]),
                EI_prediction=CLASS_NAMES[ee[j]],M110_prediction=CLASS_NAMES[two[j]],full_prediction=CLASS_NAMES[full[j]],correct=bool(q[j]==y[j]),
                corrected_vs_EI=bool(ee[j]!=y[j] and q[j]==y[j]),new_error_vs_EI=bool(ee[j]==y[j] and q[j]!=y[j]),
                corrected_vs_M110=bool(two[j]!=y[j] and q[j]==y[j]),new_error_vs_M110=bool(two[j]==y[j] and q[j]!=y[j]))
            for k,cn in enumerate(CLASS_NAMES):r['logit_'+cn]=float(z[j,k]);r['prob_'+cn]=float(p[j,k])
            records.append(r)
    wc(OUT/'complete_metrics.csv',rows);wc(OUT/'per_class_metrics.csv',classes);wc(OUT/'per_record_predictions.csv',records);wj(OUT/'confusion_matrices.json',matrices)
    with (OUT/'all8_predictions_with_labels.npz').open('xb') as f:np.savez_compressed(f,record_ids=on['ids'],labels=y,**{k+'_logits':v for k,v in output.items()},**{k+'_probabilities':probs(v) for k,v in output.items()})
    for arm,d in details.items():
        with (OUT/(arm+'_action_endpoints.npz')).open('xb') as f:np.savez_compressed(f,record_ids=on['ids'],**d)
    edges=[]
    for arm in sorted(output):
        for bit in range(3):
            if arm[bit+1]!='0':continue
            new=arm[:bit+1]+'1'+arm[bit+2:];p0=pred[arm];p1=pred[new]
            edges.append(dict(added_module='M'+str(bit+1),before=arm,after=new,corrected=int(((p0!=y)&(p1==y)).sum()),new_errors=int(((p0==y)&(p1!=y)).sum()),
                net_correct=int((p1==y).sum()-(p0==y).sum()),prediction_changes=int((p0!=p1).sum()),mAP_change_pp=100*(allm[new]['mAP']-allm[arm]['mAP']),mAUC_change_pp=100*(allm[new]['mAUC']-allm[arm]['mAUC']),Macro_F1_change_pp=100*(allm[new]['F1']-allm[arm]['F1'])))
    wc(OUT/'conditional_module_effects.csv',edges)
    g={arm:dict(adopt_records=int(d['adopt'].sum()),anchor_route_CFP_min=float(d['anchor_route'][:,0].min()),anchor_route_CFP_max=float(d['anchor_route'][:,0].max()),candidate_route_CFP_min=float(d['candidate_route'][:,0].min()),candidate_route_CFP_max=float(d['candidate_route'][:,0].max())) for arm,d in details.items()}
    wj(OUT/'action_summary.json',g)
    for p,h in READ.items():assert sha(p)==h,p
    wc(OUT/'source_SHA256.csv',[dict(path=p,SHA256_before=h,SHA256_after=sha(p),unchanged=True) for p,h in READ.items()])
    fullrow=next(r for r in rows if r['arm']=='M111');effect=next(r for r in edges if r['before']=='M110' and r['after']=='M111')
    table=['|组合|正确数|Accuracy|mAP|mAUC|Macro-F1|mS2|','|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:table.append('|'+r['arm']+f"|{r['correct']}/{n}|"+'|'.join(f'{100*r[k]:.4f}%' for k in ['accuracy','mAP','mAUC','F1','mS2'])+'|')
    classtable=['|类别|例数|EI召回|前两模块召回|完整方案召回|','|---|---:|---:|---:|---:|']
    for k,cn in enumerate(CLASS_NAMES):classtable.append(f"|{cn}|{allm['M111']['class_support'][k]}|"+'|'.join(f"{100*allm[a]['recall'][k]:.4f}%" for a in ['M000','M110','M111'])+'|')
    text='''# 当前三模块正式Test固定8组合评价

## Material Passport

状态：一次冻结预测比较已实际完成。正式MMC-AMD Test，未更改划分；类别no_amd、dry_amd、pcv、wet_amd。原EI此前0/1/2号运行已评价过该Test；不能称从未评价的全新确认集。本轮所有方法、检查点、输入、统计量和指标在访问Test标注前固定，Test不用于训练、选模、校准、阈值或后续调整。患者级独立性UNKNOWN。本表属于固定框架的分阶段冻结组件消融，不是8次等计算量端到端重训。

M1＝当前147步MSRA快照；M2＝多OCT CLS均值及中心化中位数修正整体；M3＝完整锚点、安全幅度、分数加CLS候选及R2动作选择路径。关闭M2真正恢复排序首张OCT，关闭M3去除完整第三模块。当前M111不根据本表选择更换。

## 完整结果

%s

## 类别召回与收益损害

%s

完整方案相对前两模块：纠正%d例，新增%d例错误，净变化%+d例；mAP变化%+.4f个百分点，mAUC变化%+.4f个百分点，Macro-F1变化%+.4f个百分点。分别报告这些变化，不能用排序指标替代新增纠错，也不能隐去某类别退化。

完整方案相对EI：纠正%d例，新增%d例错误。dry→wet为%d例，PCV→wet为%d例。全部8组逐类指标、混淆矩阵、逐记录logits和概率、动作端点均保存，所有12条模块边的收益和损害均记录，未只选有利对比。

## 核验及边界

冻结读出在现有610条训练来源记录上按原488/122布局逐值重放8组，16项比较最大logits差0。服务器先在预固定非Test批次上验证GPU接口与历史缓存逐值一致，之后才打开Test标注。Test标注与原历史完整性清单哈希一致，原图像路径与train/val无交叉；没有用文件名推断患者，也没有以多张OCT当独立病例。

服务器全部原参数与缓冲区前后哈希一致，原源码及检查点未变；原模型始终eval、inference_mode、全部梯度None。新读出只载入冻结权重和拟合集统计，没有优化器或反向传播；全部8组输出封存后才计算指标。GPU仅做冻结特征及分支分数提取，最终小读出在原CPU FP32环境执行。GPU导出耗时%.3f秒，峰值已分配显存%.3fGiB；这些不是完整部署FPS，也不包含历史训练。CPU评价耗时以execution_log.json为准。

这次结果可以说明当前固定模型在正式留出记录上的实际表现，但不能单次证明患者级泛化、统计显著性、临床有效或模块原创性。历史Test已有原EI暴露、开发集反复使用和患者映射缺失必须披露；本轮不做未经预定的统计显著性检验。无论结果高低，保留全部结果并停止，不根据Test重新选择模型或追加实验。
'''%('\n'.join(table),'\n'.join(classtable),effect['corrected'],effect['new_errors'],effect['net_correct'],effect['mAP_change_pp'],effect['mAUC_change_pp'],effect['Macro_F1_change_pp'],fullrow['corrected_vs_EI'],fullrow['new_errors_vs_EI'],fullrow['dry_to_wet'],fullrow['PCV_to_wet'],completed['elapsed_seconds'],completed['peak_allocated_bytes']/2**30)
    with (OUT/'正式Test八组合评价报告.md').open('x',encoding='utf-8') as f:f.write(text)
    wj(OUT/'execution_log.json',dict(state='COMPLETE_FIXED_FORMAL_TEST8',created_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        command='D:/python/python.exe '+str(H/'evaluate_fixed_Test.py'),records=n,source_files=list(READ),all8_outputs_sealed_before_metrics=True,
        no_optimizer=True,no_backward=True,training_updates=0,all_inputs_unchanged=True,elapsed_seconds=time.perf_counter()-START,no_auto_followup=True))
    with (OUT/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
        for p in sorted(OUT.iterdir()):
            if p.is_file() and p.name!='SHA256SUMS.txt':f.write(sha(p)+'  '+p.name+'\n')
    print(json.dumps(dict(state='COMPLETE',rows=rows,primary_M3_effect=effect),indent=2))
if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        if OUT.exists() and not (OUT/'failed.json').exists():wj(OUT/'failed.json',dict(state='STOP_NO_AUTOMATIC_RETRY',traceback=traceback.format_exc()))
        raise
