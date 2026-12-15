"""CPU/file-only post-run audit. Never imports training loop or runs GPU inference."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support

TASK=Path('/root/autodl-tmp/ei_reproduction_20261017')
ROOT=TASK/'code'
OUT=ROOT/'reproduction/innovation_seed0_ccf_anchored_repair_20261021'
sys.path.insert(0,str(ROOT))
from reproduction.ccf_residual_20261021 import CrossMaskResidual
from reproduction.shared_gate_control_20261019 import tensor_hash


def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while b:=f.read(8*1024*1024):h.update(b)
    return h.hexdigest()
def save(p,v):
    with Path(p).open('x') as f:json.dump(v,f,indent=2)
def metrics(scores,labels):
    s=np.asarray(scores);y=np.asarray(labels,dtype=int)
    assert s.shape==(79,4) and np.isfinite(s).all()
    pred=s.argmax(1);onehot=np.eye(4)[y]
    cm=np.zeros((4,4),dtype=np.int64)
    np.add.at(cm,(y,pred),1)
    tp=cm.diagonal();rec=tp/cm.sum(1)
    tn=cm.sum()-cm.sum(0)-cm.sum(1)+tp
    spec=tn/(cm.sum()-cm.sum(1));s2=np.divide(2*rec*spec,rec+spec,out=np.zeros(4),where=(rec+spec)>0)
    p,r,f,_=precision_recall_fscore_support(y,pred,labels=[0,1,2,3],zero_division=0)
    aps=average_precision_score(onehot,s,average=None)
    aucs=roc_auc_score(onehot,s,average=None)
    return {'mAP':float(aps.mean()),'mAUC':float(aucs.mean()),'mS2':float(s2.mean()),
            'Precision':float(p.mean()),'Recall':float(r.mean()),'F1':float(f.mean()),
            'Accuracy':float((y==pred).mean()),'class_AP':aps.tolist(),'class_AUC':aucs.tolist(),
            'class_precision':p.tolist(),'class_recall':r.tolist(),'class_F1':f.tolist(),
            'class_S2':s2.tolist(),'confusion_matrix':cm.tolist()}


if __name__=='__main__':
    torch.set_num_threads(4)
    d=OUT/'screen';c=read(d/'completed.json');init=read(d/'initialization.json');pre=read(OUT/'preflight/passed.json');ref=read(OUT/'baseline_msra_reference.json')
    assert not (d/'failed.json').exists()
    assert (TASK/'logs/ccf_anchored_seed0_screen_20261021.exit').read_text().strip()=='0'
    assert c['state']=='completed' and c['seed']==0 and 0<c['iterations']<=1470
    started=read(d/'started.json');proc=Path('/proc')/str(started['pid'])
    assert not proc.exists() or proc.joinpath('stat').read_text().split()[2]=='Z', 'Training PID still exists; inspect before completion'
    assert all(c[k] for k in ['ccf_parameters_changed','source_inputs_unchanged','frozen_state_unchanged','delta_load_verified'])
    assert init['new_parameters']==197120 and init['optimizer_covers_only_ccf'] and init['old_EI_and_MSRA_frozen']
    assert init['base_parameter_sha256']==pre['initial_baseline_sha256']==c['base_parameter_sha256']
    assert all(sha(p)==h for p,h in init['source_input_sha256'].items())
    base=np.load(ref['validation_npz'],allow_pickle=False)
    assert len(set(base['ids']))==len(base['ids'])==79
    baseline=metrics(base['scores'],base['labels'])
    vals=[]
    for jp in sorted(d.glob('validation_step*.json')):
        row=read(jp);z=np.load(jp.with_suffix('.npz'),allow_pickle=False)
        assert np.array_equal(z['ids'],base['ids']) and np.array_equal(z['labels'],base['labels'])
        m=metrics(z['scores'],z['labels'])
        assert all(abs(m[k]-row['metrics'][k])<1e-10 for k in ['mAP','mAUC','mS2'])
        assert m['confusion_matrix']==row['metrics']['confusion_matrix']
        if row['iteration']==0:
            assert np.array_equal(z['scores'],base['scores'])
            assert m==baseline
        vals.append({'iteration':row['iteration'],'metrics':m})
    assert [r['iteration'] for r in vals]==list(range(0,c['iterations']+1,147))
    assert vals[-1]['iteration']==c['iterations']
    best=max(vals,key=lambda r:r['metrics']['mAP'])
    assert best['iteration']==c['best_by_original_validation_mAP']['iteration']
    assert abs(best['metrics']['mAP']-c['best_by_original_validation_mAP']['metrics']['mAP'])<1e-10
    accepted=best['metrics']['mAP']>baseline['mAP']+1e-10 and best['metrics']['mS2']>=baseline['mS2']-1e-10
    assert accepted==c['candidate_accepted']
    assert sha(ref['checkpoint'])==ref['checkpoint_sha256']
    state=torch.load(ref['checkpoint'],map_location='cpu',weights_only=True,mmap=True)
    assert len(state)==1522 and tensor_hash(state.items())==init['base_parameter_sha256']
    components=[json.loads(line) for line in (d/'training_components.jsonl').read_text().splitlines()]
    assert len(components)==c['iterations'] and [v['iteration'] for v in components]==list(range(1,c['iterations']+1))
    assert all(v['lambda_KL']==1.0 and v['KL_base_to_new']>=-1e-6 for v in components)
    assert all(np.isfinite([v['CCF_CE'],v['baseline_CE'],v['KL_base_to_new'],v['total_loss_with_anchor']]).all() for v in components)
    assert all(abs(v['effective_CCF_objective']-v['CCF_CE']-v['KL_base_to_new'])<1e-5 for v in components)
    assert all(abs(v['total_loss_with_anchor']-v['original_total_loss']-v['KL_base_to_new'])<1e-5 for v in components)
    config=read(d/'fusion_seed0_ccf_anchored.json')['training_params']
    assert config['lr']==.0001 and config['schedule_params']['total_epochs']==10
    assert config['schedule_params']['warmup_epochs']==1 and config['schedule_params']['eta_min']==1e-7
    assert c['loss_anchor_lambda']==1.0 and c['schedule_total_steps']==1470
    if c['iterations']==1470:assert abs(components[-1]['lr_after_step']-1e-7)<1e-12
    anchor_stats={'rows':len(components),'KL_mean':float(np.mean([v['KL_base_to_new'] for v in components])),
                  'KL_max':float(max(v['KL_base_to_new'] for v in components)),
                  'first':components[0],'last':components[-1],
                  'loss_components_match_optimized_total':True,'lambda_KL':1.0,'temperature':1.0,
                  'final_learning_rate':components[-1]['lr_after_step'],'schedule_total_steps':1470}
    assert anchor_stats['KL_max']>0
    checks={}

    expected={'value_o.weight':[64,768],'value_f.weight':[64,768],
              'mask_o.weight':[64,768],'mask_f.weight':[64,768],'head.weight':[4,128]}
    for label,path,digest,iteration in [('best',c['checkpoint'],c['checkpoint_sha256'],best['iteration']),
                                         ('final',c['final_delta'],c['final_delta_sha256'],c['iterations'])]:
        assert sha(path)==digest and Path(path).stat().st_size<2*1024*1024
        delta=torch.load(path,map_location='cpu',weights_only=True)
        assert delta['format']=='EI_MSRA_CCF_delta_v1' and delta['iteration']==iteration
        assert delta['base_checkpoint']==ref['checkpoint'] and delta['base_checkpoint_sha256']==ref['checkpoint_sha256']
        sd=delta['ccf_state_dict'];assert {k:list(v.shape) for k,v in sd.items()}==expected
        assert sum(v.numel() for v in sd.values())==197120 and all(torch.isfinite(v).all() for v in sd.values())
        module=CrossMaskResidual();module.load_state_dict(sd,strict=True)
        nonzero=int(torch.count_nonzero(module.head.weight))
        assert (iteration==0 and nonzero==0) or (iteration>0 and nonzero>0)
        combined=dict(state);combined.update({'ccf.'+k:v for k,v in sd.items()})
        assert len(combined)==1527 and all(torch.equal(combined[k],v) for k,v in state.items())
        checks[label]={'path':path,'sha256':digest,'bytes':Path(path).stat().st_size,
                       'ccf_shapes':expected,'head_nonzero':nonzero,'baseline_tensors_exactly_preserved':1522,
                       'reconstructed_full_state_sha256':tensor_hash(combined.items()),'cpu_only':True}
    audit={'state':'verified','time':datetime.now().astimezone().isoformat(),'completed_time':c['time'],
           'iterations':c['iterations'],'pipeline_exit':0,'training_python_exited':True,
           'all_source_input_hashes_match':True,'anchor_training_component_checks':anchor_stats,'frozen_EI_MSRA_base_hash':init['base_parameter_sha256'],
           'step0_all79_scores_exact':True,'validation_points':len(vals),'all_npz_metrics_match_json':True,
           'best_selected_by_raw_mAP':True,'candidate_accepted':bool(accepted),'delta_checkpoint_checks':checks,
           'baseline':baseline,'selected':best,'final':vals[-1],'trajectory':vals,
           'difference_pp':{k:100*(best['metrics'][k]-baseline[k]) for k in ['mAP','mAUC','mS2','Precision','Recall','F1','Accuracy']},
           'no_test':True,'new_gpu_inference_performed':False,'server_kept_on':True,
           'disk_available_GiB':shutil.disk_usage(TASK).free/2**30,
           'gpu_compute_pids_observed':subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip(),
           'scope':'Exploratory combined LR/schedule/KL repair, fresh CCF on selected seed0 EI+MSRA, extra1470 budget; no single-factor causal, Test or significance claim.'}
    save(OUT/'server_completion_audit.json',audit)
    print(json.dumps({'state':'verified','candidate_accepted':bool(accepted),'best_step':best['iteration'],
                      'best':best['metrics'],'final':vals[-1]['metrics'],'difference_pp':audit['difference_pp']}))
