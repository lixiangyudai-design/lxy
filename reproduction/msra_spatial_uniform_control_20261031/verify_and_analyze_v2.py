"""CPU-only completion verification and saved-prediction analysis. No inference."""
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate,CLASS_NAMES
OUT=Path(__file__).resolve().parent
SCREEN=OUT/'screen'
HISTORY=ROOT/'reproduction/innovation_seed0_smsa_frozen_repair_20261019/screen'
DEST=OUT/'verification'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def save(name,z):
    with (DEST/name).open('x',encoding='utf-8') as f:json.dump(z,f,ensure_ascii=False,indent=2)
def csvsave(name,rows):
    assert rows
    with (DEST/name).open('x',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load_validation(folder):
    rows=[]
    for path in sorted(folder.glob('validation_step*.npz')):
        step=int(path.stem.replace('validation_step',''))
        z=dict(np.load(path,allow_pickle=False));r=evaluate(z['scores'],z['labels'])['metrics']
        logged=read(path.with_suffix('.json'))
        for key in ['mAP','mAUC','mS2','accuracy']:
            assert abs(r['raw'][key]-logged['metrics'][key])<1e-10,(str(path),key)
        if 'canonical_softmax_metrics' in logged:
            for key in ['mAP','mAUC','mS2','accuracy','Precision','Recall','F1']:
                assert abs(r['softmax'][key]-logged['canonical_softmax_metrics'][key])<1e-10
        rows.append(dict(step=step,path=path,data=z,metrics=r))
    assert rows and len(rows[0]['data']['ids'])==79
    for row in rows:
        assert np.array_equal(row['data']['ids'],rows[0]['data']['ids'])
        assert np.array_equal(row['data']['labels'],rows[0]['data']['labels'])
    return rows

def main():
    torch.set_num_threads(4)
    assert not (SCREEN/'failed.json').exists()
    done=read(SCREEN/'completed.json');init=read(SCREEN/'initialization.json')
    assert done['state']=='completed' and done['seed']==0 and done['iterations']<=1470
    assert all(done[k] for k in ['adapter_parameters_changed','source_inputs_unchanged','frozen_state_unchanged'])
    exitp=ROOT.parent/'logs/spatial_uniform_seed0_screen_20261031.exit'
    assert exitp.read_text().strip()=='0'
    pid=read(SCREEN/'started.json')['pid'];proc=Path('/proc')/str(pid)
    if proc.exists():
        cmd=(proc/'cmdline').read_bytes().decode().replace('\0',' ')
        assert not ('screen_control.py' in cmd and 'train' in cmd),'Training process still exists'
    assert init['new_parameters']==198016
    assert init['adapter_parameter_sha256']==read(HISTORY/'initialization.json')['adapter_parameter_sha256']==read(OUT/'historical_initialization.json')['adapter_parameter_sha256']
    pre=read(OUT/'preflight/passed.json')
    assert init['base_parameter_sha256']==pre['initial_original_parameter_sha256']=='b3c16dd016cbcefcc24ae6d3bf3916d289b28e8214afd41511903959ed6217a5'
    for name,h in init['source_input_sha256'].items():assert sha(name)==h,name
    cp=Path(done['checkpoint']);assert sha(cp)==done['checkpoint_sha256']
    reference=read(OUT/'baseline_seed0_validation_reference.json')
    basecp=Path(reference['original_checkpoint']);assert sha(basecp)==reference['original_checkpoint_sha256']
    uniform=load_validation(SCREEN);hist=load_validation(HISTORY)
    expected=list(range(0,done['iterations']+1,147))
    assert [z['step'] for z in uniform]==expected
    best=max(uniform,key=lambda z:z['metrics']['raw']['mAP'])
    histbest=max(hist,key=lambda z:z['metrics']['raw']['mAP'])
    assert best['step']==done['best_by_original_validation_mAP']['iteration']
    assert histbest['step']==147
    assert np.array_equal(uniform[0]['data']['ids'],hist[0]['data']['ids'])
    assert np.array_equal(uniform[0]['data']['labels'],hist[0]['data']['labels'])
    assert np.array_equal(uniform[0]['data']['scores'],hist[0]['data']['scores'])
    assert not DEST.exists();DEST.mkdir()
    # Read selected checkpoint and original model only on CPU; never construct a model.
    state=torch.load(cp,map_location='cpu',weights_only=True,mmap=True)
    base=torch.load(basecp,map_location='cpu',weights_only=True,mmap=True)
    assert set(base).issubset(state)
    assert all(torch.equal(state[k],v) for k,v in base.items())
    extra=sorted(set(state)-set(base))
    assert len(extra)==28 and all(k.startswith('smsa_adapters.') for k in extra)
    assert sum(state[k].numel() for k in extra)==198016
    extras={}
    for k in extra:
        v=state[k];assert torch.isfinite(v).all()
        suffix=k.split('.',2)[2]
        shapes={'down.weight':[64,768],'up.weight':[768,64],
                'smsa.local_dwc.weight':[16,1,3],'smsa.local_dwc.bias':[16],
                'smsa.global_dwc_s.weight':[16,1,5],'smsa.global_dwc_s.bias':[16],
                'smsa.global_dwc_m.weight':[16,1,7],'smsa.global_dwc_m.bias':[16],
                'smsa.global_dwc_l.weight':[16,1,9],'smsa.global_dwc_l.bias':[16],
                'smsa.norm_h.weight':[64],'smsa.norm_h.bias':[64],
                'smsa.norm_w.weight':[64],'smsa.norm_w.bias':[64]}
        assert list(v.shape)==shapes[suffix], (k,list(v.shape))
        nz=int(torch.count_nonzero(v))
        if k.endswith('up.weight') and best['step']>0:assert nz>0
        extras[k]=dict(shape=list(v.shape),nonzero=nz,dtype=str(v.dtype))
    save('checkpoint_and_freeze_verification.json',dict(checkpoint=str(cp),checkpoint_sha256=sha(cp),baseline_checkpoint_sha256=sha(basecp),original_state_tensors_equal=len(base),original_state_all_exact=True,additional_tensors=extras,additional_parameters=198016,legacy_prefix_explanation='smsa_adapters is the reused attachment field; contains full MSRA down/SMSA/up parameters; forward averages spatial attention maps',cpu_only=True,model_inference=False))
    del state,base
    ordinary=load_validation(ROOT/'reproduction/msra_plain_bottleneck_control_20261030/screen')
    ordinarybest=max(ordinary,key=lambda z:z['metrics']['raw']['mAP'])
    assert all(np.array_equal(ordinary[0]['data'][k],uniform[0]['data'][k]) for k in ['ids','labels','scores'])
    chosen=[('EI_original',uniform[0]),('MSRA_best_raw147',histbest),('Ordinary_bottleneck_best',ordinarybest),
            ('Uniform_best_raw',best),('Uniform_matched147',next(z for z in uniform if z['step']==147)),('Uniform_final',uniform[-1])]
    rows=[];classes=[]
    for name,item in chosen:
        m=item['metrics']['softmax'];d=item['data'];correct=int((d['scores'].argmax(1)==d['labels']).sum())
        rows.append(dict(model=name,step=item['step'],selection_raw_mAP=item['metrics']['raw']['mAP']*100,**{k:m[k]*100 for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},correct=correct,N=79))
        for c,cn in enumerate(CLASS_NAMES):
            classes.append(dict(model=name,step=item['step'],class_name=cn,support=m['class_support'][c],Precision=m['class_precision'][c]*100,Recall=m['recall'][c]*100,F1=m['class_F1'][c]*100,AP=m['class_AP'][c]*100,AUC=m['class_AUC'][c]*100,confusion_row=json.dumps(m['confusion_matrix'][c])))
    csvsave('comparison_metrics.csv',rows);csvsave('per_class_metrics.csv',classes)
    curve=[]
    for item in uniform:
        m=item['metrics']['softmax'];curve.append(dict(step=item['step'],raw_mAP=item['metrics']['raw']['mAP']*100,**{k:m[k]*100 for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},recalls=json.dumps(m['recall'])))
    csvsave('all_validation_metrics.csv',curve)
    contrasts=[]
    hist_by_step={z['step']:z for z in hist}
    for item in uniform:
        step=item['step'];other=hist_by_step[step]
        pm=item['metrics']['softmax'];sm=other['metrics']['softmax']
        row=dict(step=step)
        for key in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']:
            row['Uniform_'+key]=pm[key]*100;row['MSRA_'+key]=sm[key]*100
            row['Uniform_minus_MSRA_'+key+'_pp']=(pm[key]-sm[key])*100
        row['Uniform_recalls']=json.dumps(pm['recall']);row['MSRA_recalls']=json.dumps(sm['recall'])
        contrasts.append(row)
    csvsave('matched_step_contrasts.csv',contrasts)
    y=best['data']['labels'];pred=best['data']['scores'].argmax(1);ei=uniform[0]['data']['scores'].argmax(1);ms=histbest['data']['scores'].argmax(1)
    samples=[]
    for i,rid in enumerate(best['data']['ids']):
        samples.append(dict(record_id=str(rid),true_class=CLASS_NAMES[y[i]],EI_pred=CLASS_NAMES[ei[i]],MSRA_pred=CLASS_NAMES[ms[i]],Uniform_pred=CLASS_NAMES[pred[i]],Uniform_vs_EI_corrected=bool(ei[i]!=y[i] and pred[i]==y[i]),Uniform_vs_EI_new_error=bool(ei[i]==y[i] and pred[i]!=y[i]),Uniform_vs_MSRA_corrected=bool(ms[i]!=y[i] and pred[i]==y[i]),Uniform_vs_MSRA_new_error=bool(ms[i]==y[i] and pred[i]!=y[i])))
    csvsave('per_sample_changes.csv',samples)
    difference={k:100*(best['metrics']['softmax'][k]-histbest['metrics']['softmax'][k]) for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']}
    changes={name:dict(corrected=int(((ref!=y)&(pred==y)).sum()),new_errors=int(((ref==y)&(pred!=y)).sum()),predictions_changed=int((pred!=ref).sum())) for name,ref in [('EI',ei),('MSRA',ms)]}
    summary=dict(state='COMPLETED_AND_VERIFIED',completed_time=done['time'],iterations=done['iterations'],best_uniform_step=best['step'],msra_comparison_step=histbest['step'],rows=rows,difference_vs_MSRA_pp=difference,changes=changes,full_saved_predictions_recomputed=True,matched_step147_included=True,original_model_state_exact=True,single_exploratory_seed=True,test_access=False)
    save('summary.json',summary)
    report=['# MSRA与空间均匀权重对照结果','','## Material Passport','Type: controlled code experiment; status: COMPLETED_AND_VERIFIED; scope: exploratory seed0 reused development validation.','',f"完成：{done['time']}。空间均匀对照训练{done['iterations']}步，按历史raw验证mAP选中第{best['step']}步；MSRA历史选中第147步。两组展示指标均用Softmax概率复算，P/R/F1为Macro。",'', '| 条件 | 步数 | mAP | mAUC | mS2 | Precision | Recall | F1 | Accuracy | 正确数 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in rows:report.append('| '+row['model']+' | '+str(row['step'])+' | '+' | '.join(f'{row[k]:.4f}' for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy'])+f" | {row['correct']}/79 |")
    report += ['',f'空间均匀对照相对MSRA的百分点差：{json.dumps(difference,ensure_ascii=False)}。',f'空间均匀对照逐例取舍：{json.dumps(changes,ensure_ascii=False)}。','', '## 证据与边界','', '起始原EI checkpoint及1494个原参数/缓冲（具体计数见CPU核验JSON）逐项检查，原状态保持不变。空间均匀对照198016参数，完整MSRA198016，参数量与初始化逐值一致。普通瓶颈为196608参数，仅作背景比较。两组均从原EI最佳441步出发，冻结基础模型，使用原单OCT输入及原损失、优化器和训练预算；未加入多OCT均值或ABMIL。预检状态未用于正式训练。', '', '空间均匀对照保留完整卷积、GroupNorm、降升维，仍根据输入计算权重，只消除位置间增益差异，保留通道全局增益。它检验位置选择性，不能把单次结果当成空间机制唯一归因或稳定优劣。', '', '两组均为历史Test被查看后选择的探索性seed0，79例开发验证集反复使用，训练批次顺序不声称逐位一致，参数量与初始化完全相同，前向空间增益规则不同。相对原EI另有1470步适配预算。不能宣称独立泛化、显著性或临床有效性。', '', '## 当前主智能体三级串行自审','', '信源：原输入哈希、完成退出码、实际Python退出、全部保存验证数组与日志、CPU checkpoint逐项核验。', '逻辑：原raw-mAP选点不变，Softmax展示口径统一，最佳/匹配147步/终点分别报告，所有79例同时统计纠错与新增错误。', '未证实：不因少数样本或单个指标推断空间机制根因，不报告种子均值SD或独立泛化，不自动启动下一组实验。服务器保持开启。']
    (DEST/'空间均匀权重对照实验报告.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    (DEST/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.name}' for p in sorted(DEST.iterdir()) if p.is_file())+'\n',encoding='utf-8')
    print(json.dumps(summary))

if __name__=='__main__':main()
