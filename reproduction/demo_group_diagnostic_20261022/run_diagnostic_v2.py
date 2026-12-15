"""Frozen DeMo441 cached-val diagnosis. No optimizer, backward, train or Test."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import numpy as np
import torch
TASK=Path(__file__).resolve().parent;P=TASK/'attempt2';ROOT=TASK.parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(TASK))
from reproduction.branch_diagnostic_20261019 import read,save,sha,now
from reproduction.shared_gate_control_20261019 import tensor_hash
from reproduction.demo_bimodal_interface_20261021.bimodal_demo import BimodalDeMo
from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate
from interventions import GROUPS,CONDITIONS,inputs

def execute():
    save(P/'started.json',{'time':now(),'pid':os.getpid(),'phase':'frozen_diagnostic'})
    torch.set_num_threads(4)
    cfg=read(P/'protocol.json');old=ROOT/cfg['source_directory']
    hashes=cfg['source_SHA256'];assert all(sha(ROOT/f)==h for f,h in hashes.items())
    jobs=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    assert not jobs,'Another GPU computation exists'
    assert torch.cuda.is_bf16_supported()
    expected=np.load(old/'run/demo/validation_step0441.npz',allow_pickle=False)
    base=np.load(old/'prepare/baseline_validation.npz',allow_pickle=False)
    meta=torch.load(old/'cache/metadata.pt',map_location='cpu',weights_only=True)['val']
    assert np.array_equal(expected['ids'],base['ids']) and np.array_equal(expected['labels'],base['labels'])
    assert expected['ids'].tolist()==meta['ids'] and np.array_equal(expected['labels'],meta['labels'].numpy())
    assert len(meta['ids'])==len(set(meta['ids']))==79
    checkpoint=torch.load(old/'run/demo/best_head.pt',map_location='cpu',weights_only=True)
    assert checkpoint['iteration']==441 and checkpoint['arm']=='demo'
    head=BimodalDeMo();head.load_state_dict(checkpoint['state_dict'],strict=True)
    head.requires_grad_(False).cuda().eval()
    state_before=tensor_hash(head.state_dict().items())
    assert state_before==cfg['head_tensor_sha256']
    assert all(not m.training for m in head.modules()) and all(not p.requires_grad for p in head.parameters())
    mm=np.load(old/'cache/val_tokens.npy',mmap_mode='r',allow_pickle=False)
    cache={};handles=[]
    def expert_hook(name):
        def hook(module,args,out):cache['expert_'+name]=out.detach().clone()
        return hook
    def attention_hook(name):
        def hook(module,args,out):cache['attention_'+name]=out[1].detach().clone()
        return hook
    def neck_hook(module,args,out):cache['neck']=out.detach().clone()
    for i,name in enumerate(GROUPS):
        handles.append(head.experts[0][i].register_forward_hook(expert_hook(name)))
        handles.append(head.attentions[name].register_forward_hook(attention_hook(name)))
    handles.append(head.bottleneck.register_forward_hook(neck_hook))
    original_dtypes={}
    collected={k:[] for k in ['scores','groups','experts','gates','weighted','neck','attention_entropy','attention_CLS_mass','joint_modality_mass']}
    try:
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for start in range(0,79,8):
                cache.clear();x=torch.from_numpy(np.array(mm[start:start+8],copy=True)).cuda()
                out,details=head(x[:,0,1:],x[:,1,1:],x[:,0,0],x[:,1,0],return_details=True)
                gates=details['gates'][:,0,:];experts=torch.stack([cache['expert_'+n] for n in GROUPS],dim=1)
                weighted=details['features'].reshape(len(x),3,64)
                assert torch.equal(weighted,experts*gates.unsqueeze(-1))
                values={'scores':out,'groups':details['groups'],'experts':experts,'gates':gates,
                    'weighted':weighted,'neck':cache['neck'].reshape(len(x),3,64)}
                att=[cache['attention_'+n][:,0,:].float() for n in GROUPS]
                ent=[];cls=[]
                for n,a in enumerate(att):
                    prob=a/a.sum(1,keepdim=True)
                    ent.append(-(prob*prob.clamp_min(1e-30).log()).sum(1)/np.log(a.shape[1]))
                    cls.append(a[:,0] if n<2 else a[:,0]+a[:,1025])
                values['attention_entropy']=torch.stack(ent,1)
                values['attention_CLS_mass']=torch.stack(cls,1)
                values['joint_modality_mass']=torch.stack([att[2][:,:1025].sum(1),att[2][:,1025:].sum(1)],1)
                for k,v in values.items():
                    if k in original_dtypes:assert original_dtypes[k]==v.dtype
                    else:original_dtypes[k]=v.dtype
                    collected[k].append(v.float().cpu().numpy())
    finally:
        for h in handles:h.remove()
    arrays={k:np.concatenate(v) for k,v in collected.items()}
    assert np.array_equal(arrays['scores'],expected['scores']),'Original DeMo441 output not exactly reproduced'
    pred=arrays['scores'].argmax(1);y=expected['labels'];focus=((y==1)|(y==2))&(pred==3)
    assert [int(((y==c)&(pred==3)).sum()) for c in [1,2]]==[8,10]
    save(P/'reproduction_passed.json',{'state':'passed','time':now(),'all79_logits_exact':True,
        'head_state_sha256':state_before,'dry_to_wet':8,'PCV_to_wet':10,'focus_cases':18,
        'class_order':cfg['class_order'],'canonical_probability_metrics':evaluate(arrays['scores'],y)['metrics']['softmax']})
    # All subsequent forwards use only the frozen existing neck/classifier, no new module.
    mean=arrays['gates'].astype(np.float64).mean(0);mean=mean/mean.sum()
    condition_scores={n:[] for n in CONDITIONS};applied_gates={n:[] for n in CONDITIONS}
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for start in range(0,79,8):
            end=start+8
            e=torch.from_numpy(arrays['experts'][start:end]).cuda().to(original_dtypes['experts'])
            g=torch.from_numpy(arrays['gates'][start:end]).cuda().to(original_dtypes['gates'])
            w=torch.from_numpy(arrays['weighted'][start:end]).cuda().to(original_dtypes['weighted'])
            data=inputs(e,g,w,torch.tensor(mean,device='cuda'))
            for name in CONDITIONS:
                features,used=data[name]
                scores=head.classifier(head.bottleneck(features.flatten(1)))
                condition_scores[name].append(scores.float().cpu().numpy())
                applied_gates[name].append(used.float().cpu().numpy())
    scores=np.stack([np.concatenate(condition_scores[n]) for n in CONDITIONS],axis=1)
    gates_used=np.stack([np.concatenate(applied_gates[n]) for n in CONDITIONS],axis=1)
    assert np.array_equal(scores[:,0],expected['scores'])
    assert tensor_hash(head.state_dict().items())==state_before
    assert all(p.grad is None for p in head.parameters())
    # Post-BN linear logit decomposition uses actual BF16 operands, before output rounding.
    weight=head.classifier.weight.detach().to(torch.bfloat16).float().cpu().numpy().astype(np.float64)
    neck=torch.from_numpy(arrays['neck']).to(torch.bfloat16).float().numpy().astype(np.float64)
    contributions=np.stack([neck[:,i]@weight[:,i*64:(i+1)*64].T for i in range(3)],1)
    reference=neck.reshape(79,192)@weight.T
    assert np.allclose(contributions.sum(1),reference,rtol=0,atol=1e-12)
    error=float(np.abs(reference-arrays['scores']).max())
    assert error<=float(np.abs(reference).max())/128+1e-3,'Contribution reconstruction exceeds BF16 rounding bound'
    bn=head.bottleneck
    gamma=bn.weight.detach().cpu().numpy().astype(float)
    beta=bn.bias.detach().cpu().numpy().astype(float)
    running_mean=bn.running_mean.detach().cpu().numpy().astype(float)
    running_var=bn.running_var.detach().cpu().numpy().astype(float)
    # Separately labelled FP64 affine analysis of fixed BN, not exact BF16 predictions.
    w32=head.classifier.weight.detach().float().cpu().numpy().astype(float)
    scale=gamma/np.sqrt(running_var+bn.eps);offset=beta-running_mean*scale
    signal=np.stack([(arrays['weighted'][:,i].astype(float)*scale[i*64:(i+1)*64])@w32[:,i*64:(i+1)*64].T for i in range(3)],1)
    bn_offset=np.stack([offset[i*64:(i+1)*64]@w32[:,i*64:(i+1)*64].T for i in range(3)])
    assert all(sha(ROOT/f)==h for f,h in hashes.items())
    save(P/'tensor_dtypes.json',{k:str(v) for k,v in original_dtypes.items()})
    arrays.update(effective_BF16_neck=neck.astype(np.float32),ids=expected['ids'],labels=y,baseline_scores=base['scores'],
        condition_scores=scores,applied_gates=gates_used,condition_names=np.array(CONDITIONS),
        post_BN_logit_contributions=contributions,linear_reference_logits=reference,
        affine_signal_contributions=signal,affine_BN_offset_by_group=bn_offset,
        effective_BF16_classifier_weight=weight,global_mean_gate=mean)
    np.savez_compressed(P/'diagnostic_arrays.npz',**arrays)
    save(P/'completed.json',{'state':'completed','time':now(),'pid':os.getpid(),'records':79,
        'conditions':list(CONDITIONS),'all79_original_logits_exact':True,'known_errors_reproduced':[8,10],
        'parameters_buffers_unchanged':True,'no_parameter_gradients':True,'source_cache_SHA_unchanged':True,
        'head_state_sha256':state_before,'post_BN_linear_reconstruction_max_BF16_rounding_error':error,
        'classifier_weight_norm_by_group':[float(np.linalg.norm(weight[:,i*64:(i+1)*64])) for i in range(3)],
        'diagnostic_arrays_sha256':sha(P/'diagnostic_arrays.npz'),'no_training':True,'no_Test':True,
        'historical_files_unchanged':True,'server_kept_on':True})
    os.sync();print(json.dumps(read(P/'completed.json')))

if __name__=='__main__':
    try:execute()
    except Exception as exc:
        save(P/'failed.json',{'state':'failed','time':now(),'error':str(exc),'traceback':traceback.format_exc()})
        os.sync();raise
