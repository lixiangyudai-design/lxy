"""CPU-only synthetic and existing-cache LMF checks. No optimizer/update.

The real validation labels are used for identity alignment only, never a loss,
prediction-quality evaluation or parameter selection. No backbone forward.
"""
from pathlib import Path
import sys,json,hashlib,time,datetime,traceback,csv,os
import numpy as np
OUT=Path(__file__).resolve().parent;sys.path.insert(0,str(OUT))

def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while b:=f.read(8*1024*1024):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,value):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def arr(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def state_hash(model):
    h=hashlib.sha256()
    for n,v in sorted(model.state_dict().items()):
        x=v.detach().cpu().contiguous();h.update(n.encode());h.update(str(x.dtype).encode());h.update(str(tuple(x.shape)).encode());h.update(x.numpy().tobytes())
    return h.hexdigest()
def table(path,rows):
    with Path(path).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    start=time.monotonic();dest=OUT/'runtime';dest.mkdir(exist_ok=False)
    save(dest/'started.json',dict(time=now(),pid=os.getpid(),device='cpu',training=False))
    p=read(OUT/'protocol.json');manifest=read(OUT/'input_manifest.json')
    for path,h in manifest.items():assert sha(path)==h,path
    import torch
    from bimodal_lmf import BimodalLMF,comparison_mlp
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_available()
    torch.set_num_threads(4)
    original_rng=torch.get_rng_state().clone();model=BimodalLMF()
    assert torch.equal(original_rng,torch.get_rng_state()),'Constructor changed global CPU RNG'
    assert sum(v.numel() for v in model.parameters())==24616==6153*4+4
    assert len(list(model.parameters()))==4
    shapes=[dict(parameter=n,shape=list(v.shape),parameters=v.numel(),trainable=v.requires_grad) for n,v in model.named_parameters()]
    with torch.random.fork_rng(devices=[]):mlp=comparison_mlp()
    assert sum(v.numel() for v in mlp.parameters())==24660
    before=state_hash(model);tests=[]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1729)
        for batch in [1,8]:
            a=torch.randn(batch,768,requires_grad=True);b=torch.randn(batch,768,requires_grad=True)
            y=model(a,b);assert y.shape==(batch,4) and torch.isfinite(y).all()
            coeff=torch.linspace(.3,1.7,batch*4).reshape(batch,4)
            gradients=torch.autograd.grad((y*coeff).sum(),list(model.parameters())+[a,b])
            assert all(torch.isfinite(g).all() and g.norm()>0 for g in gradients)
            tests.append(dict(test='synthetic_shape_and_label_free_gradient',batch=batch,shape=list(y.shape),dtype=str(y.dtype),all_gradients_finite_nonzero=True))
    rejected=0
    for a,b in [(torch.zeros(1,768),torch.zeros(2,768)),(torch.zeros(1,767),torch.zeros(1,768)),(torch.zeros(0,768),torch.zeros(0,768)),(torch.zeros(1,1,768),torch.zeros(1,768)),(torch.zeros(1,768).double(),torch.zeros(1,768))]:
        try:model(a,b)
        except ValueError:rejected+=1
        else:raise AssertionError('Invalid input accepted')
    assert rejected==5
    # Independent small dense tensor expansion, in FP64, with a portable fixture.
    small=BimodalLMF(3,5,4,2,seed=37).double();rng=np.random.default_rng(20261101)
    a=rng.normal(size=(8,3));b=rng.normal(size=(8,5));coeff=rng.normal(size=(8,4))
    af=small.factor_f.detach().numpy().copy();ao=small.factor_o.detach().numpy().copy();q=small.rank_weights.detach().numpy().copy();bias=small.bias.detach().numpy().copy()
    u=np.concatenate([np.ones((8,1)),a],1);v=np.concatenate([np.ones((8,1)),b],1)
    weight=np.einsum('r,ric,rjc->ijc',q[0],af,ao);expected=np.einsum('bi,ijc,bj->bc',u,weight,v)+bias
    ta=torch.tensor(a,requires_grad=True);tb=torch.tensor(b,requires_grad=True);out=small(ta,tb)
    error=float(np.max(np.abs(out.detach().numpy()-expected)));assert error<1e-12
    whole=out.detach().clone();separate=torch.cat([small(ta[i:i+1],tb[i:i+1]) for i in range(8)])
    assert torch.allclose(whole,separate,atol=1e-12,rtol=1e-12)
    gf,go,gq,gb,ga,gbo=torch.autograd.grad((out*torch.tensor(coeff)).sum(),list(small.parameters())+[ta,tb])
    np.savez_compressed(dest/'synthetic_fixture.npz',a=a,b=b,coeff=coeff,factor_f=af,factor_o=ao,rank_weights=q,bias=bias,
        output=out.detach().numpy(),gradient_factor_f=gf.numpy(),gradient_factor_o=go.numpy(),gradient_rank_weights=gq.numpy(),gradient_bias=gb.numpy(),gradient_a=ga.numpy(),gradient_b=gbo.numpy())
    # Source-qualified frozen existing features, not a new EI inference.
    z=arr(p['baseline_components']);ref=arr(p['baseline_reference']);receipt=read(p['baseline_receipt'])
    assert receipt['checkpoint']['sha256']==p['initial_adapter_sha256'] and receipt['exact_historical_single_and_mean']
    assert receipt['all_parameters_frozen'] and receipt['all_modules_eval'] and receipt['all_grads_None']
    assert all(np.array_equal(z[k],ref[k]) for k in ['ids','labels','counts'])
    assert np.array_equal(z['fused'],ref['mean']) and np.array_equal(z['single'],ref['single'])
    assert np.array_equal(np.concatenate([z['cls_0'],z['cls_1']],1),z['route_input'])
    assert z['cls_0'].shape==z['cls_1'].shape==(79,768) and len(set(z['ids']))==79
    assert all(np.isfinite(z[k]).all() for k in ['cls_0','cls_1'])
    c=arr(p['per_oct_val_cache']);assert all(np.array_equal(c[k],z[k]) for k in ['ids','labels'])
    assert np.array_equal(c['candidate_counts'],z['counts']) and len(c['offsets'])==80
    assert np.array_equal(np.diff(c['offsets']),z['counts']) and c['offsets'][-1]==len(c['features'])
    errors=[];bound_pass=True
    eps=np.finfo(np.float32).eps
    for i in range(79):
        features=c['features'][c['offsets'][i]:c['offsets'][i+1]];k=len(features)
        mean=features.mean(0);difference=np.abs(mean.astype('float64')-z['cls_1'][i].astype('float64'))
        # Bound two FP32 reductions with <=K additions/division operations each.
        gamma=(k+1)*eps/(1-(k+1)*eps)
        bound=2*gamma*np.abs(features.astype('float64')).mean(0)+np.finfo(np.float32).tiny
        passed=bool(np.all(difference<=bound));assert passed
        errors.append(dict(record_id=str(z['ids'][i]),OCT_count=k,max_absolute_mean_difference=float(difference.max()),
            arithmetic_bound_max=float(bound.max()),all_coordinates_within_FP32_reduction_bound=passed))
    # Inputs detached: only the isolated new readout has an active parameter graph.
    a=torch.from_numpy(z['cls_0']).detach();b=torch.from_numpy(z['cls_1']).detach()
    real=model(a,b);assert real.shape==(79,4) and torch.isfinite(real).all()
    coeff=torch.linspace(.1,1.1,79*4).reshape(79,4)
    grad=torch.autograd.grad((real*coeff).mean(),list(model.parameters()))
    assert all(torch.isfinite(g).all() and g.norm()>0 for g in grad)
    assert not a.requires_grad and not b.requires_grad and a.grad is None and b.grad is None
    assert state_hash(model)==before and all(v.grad is None for v in model.parameters())
    assert torch.equal(original_rng,torch.get_rng_state()),'Probe leaked RNG changes'
    for path,h in manifest.items():assert sha(path)==h,path
    table(dest/'parameter_counts.csv',shapes);table(dest/'feature_alignment.csv',errors)
    table(dest/'real_cache_label_free_gradients.csv',[dict(parameter=n,gradient_norm=float(g.norm()),finite=bool(torch.isfinite(g).all())) for (n,v),g in zip(model.named_parameters(),grad)])
    save(dest/'probe_results.json',dict(state='PASS',time=now(),seconds=time.monotonic()-start,torch_version=torch.__version__,device='cpu',
        constructor_global_CPU_RNG_preserved=True,global_CPU_RNG_unchanged_at_end=True,rank4_test_only_not_training_selection=True,
        LMF_parameters=24616,MLP_parameters=24660,parameter_difference=44,input_dims=[768,768],output_dim=4,rank=4,
        tests=tests,invalid_inputs_rejected=5,dense_tensor_FP64_max_error=error,batch_independence_FP64=True,
        real_cache_records=79,real_cache_output_shape=[79,4],real_cache_outputs_finite=True,real_cache_gradients_finite_nonzero=True,
        real_labels_used_for_loss=False,new_classification_metrics_computed=False,new_classification_predictions_saved=False,
        real_cache_mean_FP32_max_error=max(x['max_absolute_mean_difference'] for x in errors),all_coordinates_within_arithmetic_bound=True,
        source_checkpoint=p['initial_adapter_sha256'],standalone_state_before=before,standalone_state_after=state_hash(model),
        protected_inputs_unchanged=True,original_EI_live_integration='NOT_RUN: existing detached features only; source/checkpoint files hash checked',
        original_EI_parameter_gradients='NOT_RUN: EI not instantiated. Detached feature interface tested, no claim of live integrated gradient check',
        train_paired_CFP_cache='NOT_AVAILABLE_IN_AUDITED_RESOURCE_SET',no_pretrained_weights_or_dependencies_added=True,
        optimizer_instances=0,parameter_updates=0,backward_calls=0,autograd_grad_calls=4,backbone_forwards=0,GPU_tasks=0,no_test=True,
        decision='PASS isolated interface; no efficacy or initialization-equivalence claim; no automatic training'))
    print(json.dumps(read(dest/'probe_results.json')))

if __name__=='__main__':
    try:main()
    except Exception:
        folder=OUT/'runtime';folder.mkdir(exist_ok=True)
        save(folder/'failed.json',dict(time=now(),traceback=traceback.format_exc(),automatic_retry=False));raise
