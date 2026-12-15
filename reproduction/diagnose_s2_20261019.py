"""Read-only point-metric audit: all arms on val; baseline-only test replay."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
from datetime import datetime

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT);sys.path.insert(0,str(ROOT))
OUT=ROOT/'reproduction/mS2_audit_20261019'

def read(p):return json.loads(Path(p).read_text())
def save(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():raise RuntimeError('Refusing to overwrite audit record '+str(p))
    p.write_text(json.dumps(d,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while b:=f.read(8*1024*1024):h.update(b)
    return h.hexdigest()

def point_metrics(y,pred):
    y=np.asarray(y,dtype=int);pred=np.asarray(pred,dtype=int)
    cm=np.bincount(4*y+pred,minlength=16).reshape(4,4)
    tp=np.diag(cm).astype(float);fn=cm.sum(1)-tp;fp=cm.sum(0)-tp;tn=cm.sum()-tp-fn-fp
    rec=np.divide(tp,tp+fn,out=np.zeros(4),where=tp+fn>0)
    spec=np.divide(tn,tn+fp,out=np.zeros(4),where=tn+fp>0)
    s2=np.divide(2*rec*spec,rec+spec,out=np.zeros(4),where=rec+spec>0)
    f1=np.divide(2*tp,2*tp+fp+fn,out=np.zeros(4),where=2*tp+fp+fn>0)
    return {'confusion_matrix':cm.tolist(),'recall':rec.tolist(),'specificity':spec.tolist(),'class_S2':s2.tolist(),
            'mS2':float(s2.mean()),'macro_F1':float(f1.mean()),'accuracy':float(tp.sum()/cm.sum()),'correct':int(tp.sum())}

def metrics(scores,y):
    from utils import Evaluater
    _,rec,spec,f1,auc,ap,acc=Evaluater().evaluate(scores,y)
    p=point_metrics(y,scores.argmax(1))
    assert np.allclose(rec,p['recall'],atol=1e-8) and np.allclose(spec,p['specificity'],atol=1e-8)
    assert abs(float(np.mean(f1))-p['macro_F1'])<1e-8 and abs(float(acc)-p['accuracy'])<1e-8
    p.update(mAP=float(np.mean(ap)),mAUC=float(np.mean(auc)),class_AP=ap.tolist())
    return p

def unit():
    from sklearn.metrics import confusion_matrix
    cm=np.array([[3,0,0,0],[0,1,1,1],[0,0,2,1],[0,1,0,2]])
    y=[];pred=[]
    for i in range(4):
        for j in range(4):y.extend([i]*int(cm[i,j]));pred.extend([j]*int(cm[i,j]))
    p=point_metrics(y,pred)
    assert np.array_equal(p['confusion_matrix'],confusion_matrix(y,pred,labels=range(4)))
    expected_rec=np.array([1,1/3,2/3,2/3]);expected_spec=np.array([1,8/9,8/9,7/9])
    expected_s2=2*expected_rec*expected_spec/(expected_rec+expected_spec)
    assert np.allclose(p['recall'],expected_rec) and np.allclose(p['specificity'],expected_spec)
    assert abs(p['mS2']-expected_s2.mean())<1e-12
    assert abs(p['mS2']-p['macro_F1'])>.01
    scores=np.eye(4)[pred]*3+np.arange(4)[None,:]*.01
    metrics(scores,np.array(y))
    result={'passed':True,'independent_confusion_matrix_and_formula_check':p,'S2_distinct_from_F1':True}
    print(json.dumps(result,indent=2))

def run():
    import torch
    from data import build_dataloader
    from nets import build_model
    from reproduce import seed_all
    require_env=os.environ.get('EI_USE_SDPA')=='1'
    if not require_env:raise RuntimeError('Keep baseline attention backend EI_USE_SDPA=1')
    OUT.mkdir(parents=True,exist_ok=True)
    settings=read(ROOT/'reproduction/settings.json');plan=read(ROOT/'reproduction/protocol_controls_20261018/design_manifest.json')
    os.environ['DINOV2_B_CKPT']=settings['base_checkpoint'];torch.set_num_threads(4)
    mapping=read(ROOT/'datasplit/mapping_mmc-amd.json');classes=sorted(mapping,key=mapping.get)
    assert classes==['no_amd','dry_amd','pcv','wet_amd']
    jobs=[]
    for arm in ['baseline_cosine_nll','historical_cyclic_nll','cosine_legacy_gate_ce']:
        cfg=Path(settings['configs']['fusion'] if arm=='baseline_cosine_nll' else plan['arms'][arm]['configs']['fusion'])
        for seed in range(3):jobs.append((arm,cfg,seed))
    report={'created_at':datetime.now().astimezone().isoformat(),'scope':'Frozen checkpoints only; all arms on validation BF16; baseline-only FP32 test replay; no fitting or threshold selection',
            'class_order':classes,'metric_definition':'Per-class harmonic mean of recall and specificity, then macro average; multiclass argmax',
            'no_training':True,'new_control_arms_test_evaluated':False,'source_hashes':{s:sha(ROOT/s) for s in ['nets/processor.py','nets/ei_fusion.py','utils.py','predict.py','reproduction/diagnose_s2_20261019.py']},'runs':[]}
    for arm,config_path,seed in jobs:
        seed_all(seed);config=read(config_path);config_sha=sha(config_path)
        checkpoint=Path(config['paths']['output_root'])/settings['collections'][0]/'Models'/settings['collections'][1]/config_path.name/f'runs_{seed}/best_model.pkl'
        cp_sha=sha(checkpoint)
        receipt_path=ROOT/f'reproduction/completed/fusion_run{seed}.json' if arm=='baseline_cosine_nll' else ROOT/f'reproduction/protocol_controls_20261018/completed/{arm}/fusion_run{seed}.json'
        receipt=read(receipt_path)
        if 'checkpoint_sha256' in receipt:assert cp_sha==receipt['checkpoint_sha256']
        if 'config_sha256' in receipt:assert config_sha==receipt['config_sha256']
        config['training_params']['num_workers']=0
        processor=build_model(config['training_params']['net'],config['training_params'],False,'mmc',seed)
        processor.load_model(str(checkpoint));processor.requires_grad_false();model=processor.model.to('cuda:0').eval()
        sets=[('val',settings['collections'][1],'bf16')]
        if arm=='baseline_cosine_nll':sets.append(('test_replay',settings['collections'][2],'fp32'))
        row={'arm':arm,'seed':seed,'checkpoint':str(checkpoint),'checkpoint_sha256':cp_sha,'config_sha256':config_sha}
        for split,collection,precision in sets:
            loader=build_dataloader(config['paths'],config['training_params'],config['augmentation_params'],collection,config['paths']['mapping_path'],train=False)
            ids=[];labels=[];scores=[];gates=[];branches={0:[],1:[]}
            with torch.inference_mode():
                for names,xs,ys in loader:
                    xs={k:v.float().to('cuda:0') for k,v in xs.items()}
                    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=precision=='bf16'):
                        fused,first,second,route=model(xs)
                    ids.extend(names);labels.append(ys.numpy());scores.append(fused.float().cpu().numpy());gates.append(route.float().cpu().numpy())
                    for k in branches:branches[k].append(second[k].float().cpu().numpy())
            y=np.concatenate(labels);raw=np.concatenate(scores);route=np.concatenate(gates);b={k:np.concatenate(v) for k,v in branches.items()}
            assert len(ids)==len(set(ids))==len(y)==79 and raw.shape==(79,4)
            assert np.isfinite(raw).all() and np.isfinite(route).all()
            result={'precision':precision,'cases':79,'raw_fused':metrics(raw,y)}
            if split=='val':
                result['counterfactuals']={'CFP_second_only':metrics(b[0],y),'OCT_second_only':metrics(b[1],y),'uniform_second_average':metrics(.5*(b[0]+b[1]),y)}
                result['counterfactual_note']='Second-round branches already receive INT from the other modality; not standalone unimodal models'
                result['mean_oct_gate']=float(route[:,1].mean());result['gate_entropy_mean']=float((-route*np.log(np.clip(route,1e-8,1))).sum(1).mean())
                result['class_mean_oct_gate']={classes[k]:float(route[y==k,1].mean()) for k in range(4)}
                result['fused_vs_oct_disagreements']=int(np.sum(raw.argmax(1)!=b[1].argmax(1)))
                ce=[]
                for k in [0,1]:
                    a=b[k].astype(np.float64);shift=a-a.max(1,keepdims=True)
                    ce.append(np.log(np.exp(shift).sum(1))-shift[np.arange(len(y)),y])
                prior_weights=np.array(config['training_params']['prior_gaps'])
                assert prior_weights.shape==(2,)
                prior_target=(np.stack(ce,axis=1)*prior_weights).argmin(1)
                result['diagnostic_prior_weights']=prior_weights.tolist()
                result['diagnostic_prior_oct_target_fraction']=float(np.mean(prior_target==1))
                result['prior_target_disagrees_with_unweighted_CE_best_cases']=int(np.sum(prior_target!=np.stack(ce,axis=1).argmin(1)))
                result['recorded_best_validation_mAP']=receipt['best_validation_mAP']
                result['mAP_difference_from_recorded_best']=result['raw_fused']['mAP']-receipt['best_validation_mAP']
                if abs(result['mAP_difference_from_recorded_best'])>1e-6:raise RuntimeError('Validation replay differs from saved selection record')
            else:
                official_root=Path(settings['output_root'])/collection/'Predictions'/settings['collections'][0]/settings['collections'][1]/config_path.name/f'runs_{seed}'
                old={k:np.array(list(map(float,v.split(',')))) for k,v in (line.split('\t') for line in (official_root/'results.csv').read_text().splitlines())}
                assert set(ids)==set(old)
                old_scores=np.stack([old[k] for k in ids]);sigmoid=1/(1+np.exp(-raw));rounded=np.array([[float(f'{v:.4f}') for v in r] for r in sigmoid])
                if not np.array_equal(rounded,old_scores):raise RuntimeError('Baseline test replay differs from archived official scores')
                result['official_archived_rounded_sigmoid']=metrics(old_scores,y)
                result['raw_to_sigmoid_argmax_changes']=int(np.sum(raw.argmax(1)!=sigmoid.argmax(1)))
                result['sigmoid_to_rounding_argmax_changes']=int(np.sum(sigmoid.argmax(1)!=rounded.argmax(1)))
                result['archived_transform_argmax_changes']=int(np.sum(raw.argmax(1)!=old_scores.argmax(1)))
                result['archived_max_score_tie_cases']=int(np.sum(np.sum(old_scores==old_scores.max(1,keepdims=True),axis=1)>1))
                result['test_replay_matches_archived_scores_exactly']=True
            raw_path=OUT/f'{arm}_seed{seed}_{split}_raw.npz'
            if raw_path.exists():raise RuntimeError('Refusing to overwrite raw audit arrays')
            arrays={'ids':np.array(ids),'labels':y,'fused_logits':raw}
            if split=='val':arrays.update(gate_weights=route,cfp_second_logits=b[0],oct_second_logits=b[1])
            np.savez_compressed(raw_path,**arrays)
            result['raw_arrays']=str(raw_path);row[split]=result
        assert sha(checkpoint)==cp_sha and sha(config_path)==config_sha
        save(OUT/f'{arm}_seed{seed}.json',row);report['runs'].append(row)
        print(json.dumps({'arm':arm,'seed':seed,'val_mAP':row['val']['raw_fused']['mAP'],'val_mS2':row['val']['raw_fused']['mS2'],'oct_gate':row['val']['mean_oct_gate'],'test_replayed':arm=='baseline_cosine_nll'}),flush=True)
        del model,processor;gc.collect();torch.cuda.empty_cache()
    save(OUT/'diagnostics.json',report)
    print('READ_ONLY_DIAGNOSTICS_COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['unit','run']);args=p.parse_args()
    unit() if args.mode=='unit' else run()
