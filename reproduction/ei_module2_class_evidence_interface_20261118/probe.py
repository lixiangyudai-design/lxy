"""CPU synthetic and historical TRAIN-only interface probes; zero updates."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import time
import traceback
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call
from class_evidence_pool import ClassEvidenceResidualPool, frozen_fusion

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
S = ROOT/'reproduction/ei_oct_multi_instance_zero_train_20261025/layout_consistent_run'
E = ROOT/'reproduction/ei_oct_deep_evidence_audit_20261025'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(name, value):
    with (OUT/name).open('x',encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
def tensorhash(module):
    h=hashlib.sha256()
    for name,t in module.state_dict().items():
        h.update(name.encode());h.update(t.detach().contiguous().numpy().tobytes())
    return h.hexdigest()
def maxdiff(a,b): return float((a.detach()-b.detach()).abs().max())
def new_pool():
    with torch.random.fork_rng():
        torch.manual_seed(0)
        return ClassEvidenceResidualPool()
def grads(pool, loss, name):
    pool.zero_grad(set_to_none=True)
    loss.backward()
    rows=[]
    for key,p in pool.named_parameters():
        rows.append(dict(scope=name, parameter=key, present=p.grad is not None,
                         finite=bool(torch.isfinite(p.grad).all()) if p.grad is not None else None,
                         norm=float(p.grad.norm()) if p.grad is not None else None))
    assert all(r['present'] and r['finite'] for r in rows)
    pool.zero_grad(set_to_none=True)
    return rows

def main():
    start=time.perf_counter();torch.set_num_threads(2);torch.manual_seed(0)
    inputs=[S/'train_per_OCT_CLS.npz',S/'server_result_SHA256.json',S/'source_checks.json',
            E/'readout_state.npz',E/'head_export_receipt.json',E/'readout_result_SHA256.json',
            ROOT/'datasplit/mmc-amd_train_balance/anno.txt',ROOT/'datasplit/mapping_mmc-amd.json',
            ROOT/'nets/ei_fusion.py',ROOT/'reproduction/smsa_patch_adapter.py',
            ROOT/'reproduction/ei_module2_literature_design_20261118/模块二文献借鉴与最小改造建议.md']
    hashes={str(p):sha(p) for p in inputs}
    expected=read(S/'server_result_SHA256.json');receipt=read(E/'head_export_receipt.json')
    assert hashes[str(S/'train_per_OCT_CLS.npz')]==expected['train_per_OCT_CLS.npz']
    assert hashes[str(S/'source_checks.json')]==expected['source_checks.json']
    assert hashes[str(E/'readout_state.npz')]==receipt['readout_SHA256']
    assert hashes[str(E/'head_export_receipt.json')]==read(E/'readout_result_SHA256.json')['head_export_receipt.json']
    provenance=read(S/'source_checks.json')
    assert provenance['checkpoint_SHA256']==receipt['checkpoint_SHA256_before']==receipt['checkpoint_SHA256_after']
    for local in ['nets/ei_fusion.py','reproduction/smsa_patch_adapter.py']:
        assert sha(ROOT/local)==provenance['source_SHA256'][local]
    z=dict(np.load(S/'train_per_OCT_CLS.npz',allow_pickle=False))
    mapping=read(ROOT/'datasplit/mapping_mmc-amd.json')
    order=['no_amd','dry_amd','pcv','wet_amd'];assert [mapping[k] for k in order]==[0,1,2,3]
    annotations={};annotation_order=[]
    for line in (ROOT/'datasplit/mmc-amd_train_balance/anno.txt').read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():continue
        rid,label=line.rsplit('\t',1)
        if rid in annotations: assert annotations[rid]==mapping[label]
        else: annotation_order.append(rid)
        annotations[rid]=mapping[label]
    assert len(z['ids'])==len(set(map(str,z['ids'])))==len(annotations)==610
    assert set(map(str,z['ids']))==set(annotations)
    assert z['offsets'][0]==0 and z['offsets'][-1]==len(z['features'])==952
    assert np.array_equal(np.diff(z['offsets']),z['candidate_counts'])
    for rid,y,k in zip(z['ids'],z['labels'],z['candidate_counts']):
        assert annotations[str(rid)]==int(y)
        assert len(str(rid).split(',')[1].split())==int(k)
    assert np.isfinite(z['features']).all() and z['features'].shape==(952,768)
    ws=dict(np.load(E/'readout_state.npz',allow_pickle=False))
    def head(prefix,dim,classes):
        m=nn.Linear(dim,classes)
        with torch.no_grad():m.weight.copy_(torch.from_numpy(ws[prefix+'_W']));m.bias.copy_(torch.from_numpy(ws[prefix+'_b']))
        return m.requires_grad_(False).eval()
    frozen=nn.ModuleDict({'cfp':head('cfp',768,4),'oct':head('oct',768,4),'route':head('route',1536,2)}).eval()
    frozen_before=tensorhash(frozen)
    pool=new_pool();pool_before=tensorhash(pool)
    assert sum(p.numel() for p in pool.parameters())==12368
    H=torch.from_numpy(z['features']).clone()
    bags=[H[int(a):int(b)] for a,b in zip(z['offsets'][:-1],z['offsets'][1:])]
    # Only existing original linear readout tensors, never a backbone forward.
    with torch.no_grad():
        scores=[frozen['oct'](h) for h in bags]
        mean_scores=frozen['oct'](torch.stack([h.mean(0) for h in bags]))
    with torch.no_grad(): initial=pool(bags,scores,mean_scores)
    assert torch.count_nonzero(initial['delta'])==0 and torch.equal(initial['corrected'],mean_scores)
    assert all(torch.equal(a,torch.full_like(a,1/len(a))) for a in initial['weights'])
    assert torch.equal(initial['corrected'].softmax(1),mean_scores.softmax(1))
    # Real TRAIN-only gradient, no synthetic CFP inserted into real records.
    index={str(r):i for i,r in enumerate(z['ids'])}
    selected=[]
    for c in range(4):selected.extend([index[r] for r in annotation_order if annotations[r]==c][:2])
    real_out=pool([bags[i] for i in selected],[scores[i] for i in selected],mean_scores[selected])
    real_loss=F.cross_entropy(real_out['corrected'],torch.from_numpy(z['labels'][selected]))
    gradient_rows=grads(pool,real_loss,'REAL_TRAIN_OCT_CE_ONLY_CPU_FP32')
    assert next(r['norm'] for r in gradient_rows if r['parameter']=='output.weight')>0
    assert all(r['norm']==0 for r in gradient_rows if r['parameter'].startswith('hidden.'))
    # One synthetic mixed-K batch verifies the unchanged two-branch fusion formula.
    gen=torch.Generator().manual_seed(0)
    synth=[torch.randn(k,768,generator=gen) for k in [1,2,3,4,5]]
    cfp=torch.randn(5,768,generator=gen)
    with torch.no_grad():
        ss=[frozen['oct'](h) for h in synth]
        sm=frozen['oct'](torch.stack([h.mean(0) for h in synth]))
        sf=frozen['cfp'](cfp)
        route=frozen['route'](torch.cat([cfp,torch.stack([h.mean(0) for h in synth])],1)).softmax(1)
    so=pool(synth,ss,sm)
    pred,loss_input=frozen_fusion(sf,so['corrected'],route)
    baseline=(torch.stack([sf,sm],1)*route.unsqueeze(-1)).sum(1)
    assert torch.equal(pred,baseline) and torch.equal(loss_input,baseline)
    assert loss_input.requires_grad and not pred.requires_grad
    gradient_rows+=grads(pool,F.cross_entropy(loss_input,torch.tensor([0,1,2,3,0])), 'SYNTHETIC_FULL_FUSION_CE_CPU_FP32')
    assert gradient_rows[-1]['norm']>0
    # A separate functional parameter point tests structural properties, not a learned model.
    params={n:p.detach().clone() for n,p in pool.named_parameters()}
    params['output.weight']=torch.randn(params['output.weight'].shape,generator=gen)*0.01
    nonzero=functional_call(pool,params,(synth,ss,sm))
    assert torch.equal(nonzero['corrected'][0],sm[0])
    assert torch.count_nonzero(nonzero['delta'][1])>0
    padded_h=torch.full((5,5,768),float('nan'));padded_s=torch.full((5,5,4),float('nan'));mask=torch.zeros(5,5,dtype=torch.bool)
    for i,(h,s) in enumerate(zip(synth,ss)):padded_h[i,:len(h)]=h;padded_s[i,:len(s)]=s;mask[i,:len(h)]=True
    padded_bags=[h[m] for h,m in zip(padded_h,mask)]
    padded_scores=[s[m] for s,m in zip(padded_s,mask)]
    masked=functional_call(pool,params,(padded_bags,padded_scores,sm))
    assert torch.equal(masked['corrected'],nonzero['corrected'])
    with torch.no_grad():assert torch.equal(pool.padded(padded_h,padded_s,mask,sm)['corrected'],sm)
    other=[h.clone() for h in synth];other[-1]=other[-1]+100
    other_scores=[s.clone() for s in ss];other_scores[-1]=other_scores[-1]-50
    isolated=functional_call(pool,params,(other,other_scores,sm))
    assert torch.equal(isolated['corrected'][:-1],nonzero['corrected'][:-1])
    permuted=functional_call(pool,params,([h.flip(0) for h in synth],[s.flip(0) for s in ss],sm))
    perm_error=maxdiff(permuted['corrected'],nonzero['corrected'])
    assert perm_error<=1e-6
    # The original proposed terminal bias has no functional effect: exact cancellation in real arithmetic.
    # Measure FP64 roundoff separately; do not present it as a useful gradient.
    logits=torch.randn(5,4,dtype=torch.float64,generator=gen)
    bias=torch.tensor([0.1,-0.2,0.3,0.4],dtype=torch.float64,requires_grad=True)
    evidence=torch.randn(5,4,dtype=torch.float64,generator=gen)
    plain=logits.softmax(0)
    shifted=(logits+bias).softmax(0)
    bias_gradient=torch.autograd.grad((shifted*evidence).sum(),bias)[0]
    assert maxdiff(plain,shifted)<1e-14 and bias_gradient.abs().max()<1e-14
    # All K=1 must be insensitive even at a nonzero functional point.
    for i,h in enumerate(bags):
        if len(h)==1:
            answer=functional_call(pool,params,([h],[scores[i]],mean_scores[i:i+1]))
            assert torch.equal(answer['corrected'][0],mean_scores[i])
    assert tensorhash(pool)==pool_before and tensorhash(frozen)==frozen_before
    assert all(p.grad is None and not p.requires_grad for p in frozen.parameters())
    assert all(p.grad is None for p in pool.parameters())
    assert all(sha(Path(p))==h for p,h in hashes.items())
    source=dict(hashes=hashes, historical_checkpoint_SHA256=receipt['checkpoint_SHA256_before'],
                provenance_status='historical signed receipts and matching local exported readout; live full checkpoint NOT_REHASHED',
                training_cache='610 in-sample historical EI+MSRA records, not OOF; never substituted for current fit488',
                class_order=order, record_label_count_alignment=True, full_source_files_unchanged=True)
    save('source_manifest.json',source)
    result=dict(status='PARTIAL_PASS_NOT_TRAINING_READY',torch_version=torch.__version__,device='cpu',dtype='FP32',
        train_records=len(bags),train_instances=len(H),candidate_distribution=dict(Counter(map(len,bags))),
        initialized_head_parameters=sum(p.numel() for p in pool.parameters()),original_proposal_parameters=12372,
        removed_redundant_bias_parameters=4,terminal_bias_probability_max_diff=maxdiff(plain,shifted),
        terminal_bias_gradient_max=float(bias_gradient.abs().max()),
        initial_OCT_logit_max_diff=maxdiff(initial['corrected'],mean_scores),
        initial_OCT_probability_max_diff=maxdiff(initial['corrected'].softmax(1),mean_scores.softmax(1)),
        original_bone_forward=False, cached_linear_readout_only=True,
        CPU_OCT_zero_init_exact=True,synthetic_fusion_zero_init_exact=True,
        single_instance_identity_all_params=True,K2_nonzero_capacity=True,
        ragged_and_masked_agree=True,padding_NaN_ignored=True,no_cross_record_weights=True,
        permutation_max_roundoff=perm_error,
        terminal_gradient_finite_nonzero=True,hidden_initial_zero_expected=True,
        frozen_head_route_gradients_none=True,candidate_parameters_unchanged=True,
        frozen_readout_parameters_unchanged=True,
        original_full_EI_MSRA_state_check='NOT_RUN; full original model not instantiated',
        native_CUDA_BF16_baseline_replay='NOT_RUN',real_train_full_fusion_gradient='NOT_AVAILABLE in selected same-source training cache',
        current_fit488_per_image_CLS='NOT_AVAILABLE in checked current cached mean output',
        optimizer_instances=0,updates=0,training=False,dev_access=False,Test_access=False)
    save('probe_result.json',result)
    with (OUT/'梯度核验.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(gradient_rows[0]));w.writeheader();w.writerows(gradient_rows)
    with (OUT/'逐训练记录初始化核验.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['record_id','label','K','max_OCT_logit_diff','max_OCT_probability_diff','uniform_weights_exact','scope'])
        for i,r in enumerate(z['ids']):w.writerow([r,int(z['labels'][i]),len(bags[i]),maxdiff(initial['corrected'][i],mean_scores[i]),
            maxdiff(initial['corrected'][i].softmax(0),mean_scores[i].softmax(0)),True,'historical TRAIN CPU FP32 OCT interface only'])
    save('execution_log.json',dict(command='D:/python/python.exe reproduction/ei_module2_class_evidence_interface_20261118/probe.py',
        seconds=time.perf_counter()-start,read_files=list(hashes),
        actual_autograd='one real TRAIN OCT-only CE; one synthetic full-fusion CE; one redundant-bias derivative',
        functional_perturbation='separate fixed diagnostic tensor map, no parameter mutation or update',
        no_optimizer=True,no_updates=True,no_backbone=True,no_dev=True,no_Test=True,
        stop_reason='CPU interface probes complete; no same-source current per-instance cache or native CUDA production replay',
        full_original_checkpoint_hash='historical receipt only, not current verification'))
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':
    try:main()
    except Exception as exc:
        save('failed.json',dict(error=str(exc),traceback=traceback.format_exc(),updates=0))
        raise
