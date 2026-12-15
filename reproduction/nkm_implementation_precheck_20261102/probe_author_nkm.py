"""Audit exact author NKM classes on CPU; no fixes, training or EI forward.

Only AST-extracted MLP/RevNetBlock/RevNet/NKM definitions are executed from
the pinned author source. No experiment entry point is imported or executed.
"""
from pathlib import Path
import ast,copy,csv,hashlib,json,os,time,datetime,traceback,io
import numpy as np
OUT=Path(__file__).resolve().parent

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,v):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def table(p,rows):
    with Path(p).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load(p,keys):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in keys}

def main():
    start=time.monotonic();dest=OUT/'runtime';dest.mkdir(exist_ok=False)
    save(dest/'started.json',dict(time=now(),pid=os.getpid(),device='CPU',updates=0))
    p=read(OUT/'protocol.json');manifest=read(OUT/'input_manifest.json')
    for f,h in manifest.items():assert sha(f)==h,f
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_available()
    torch.set_num_threads(4)
    path=OUT/'author_source/utils/modelutils.py';tree=ast.parse(path.read_text(encoding='utf-8'))
    names=['MLP','RevNetBlock','RevNet','NKM']
    nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in names]
    assert [n.name for n in nodes]==names
    scope={'torch':torch,'nn':nn,'F':F}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)
    NKM=scope['NKM']
    original_rng=torch.get_rng_state().clone()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0);m=NKM(input_dim=768).eval()
    assert torch.equal(original_rng,torch.get_rng_state())
    def digest(model):
        h=hashlib.sha256()
        for name,x in sorted(list(model.state_dict().items())+[(f'UNREGISTERED_SPLIT_MASK_{i}',b.mask) for i,b in enumerate(model.psi.blocks)]):
            a=x.detach().cpu().contiguous();h.update(name.encode());h.update(str(a.dtype).encode());h.update(str(tuple(a.shape)).encode());h.update(a.numpy().tobytes())
        return h.hexdigest()
    before=digest(m)
    parameter_rows=[dict(name=n,shape=list(v.shape),parameters=v.numel(),dtype=str(v.dtype)) for n,v in m.named_parameters()]
    param_count=sum(v.numel() for v in m.parameters());assert param_count==395264
    # Each half is384; default two blocks, each with F/G MLP384->128->384.
    assert param_count==2*2*(384*128+128+128*384+384)
    rng=np.random.default_rng(20261102);cases=[];gradient_rows=[]
    for dtype in [torch.float32,torch.float64]:
        model=copy.deepcopy(m).to(dtype=dtype)
        for batch,k in [(1,1),(4,1),(4,2),(4,3),(4,5),(4,6)]:
            x=torch.tensor(rng.normal(size=(batch,k,768)),dtype=dtype);mask=torch.ones(batch,k,dtype=torch.bool)
            with torch.no_grad():
                encoded=model.psi(x);restored=model.psi.inverse(encoded);reverse=model.psi(model.psi.inverse(x));out=model(x,mask)
                expected=model.psi.inverse(model.psi(x).mean(1));permuted=model(x.flip(1),mask)
            assert out.shape==(batch,768) and torch.isfinite(out).all()
            cases.append(dict(source='synthetic',dtype=str(dtype),B=batch,K=k,
                inverse_max_abs=float((restored-x).abs().max()),reverse_inverse_max_abs=float((reverse-x).abs().max()),
                literal_formula_max_abs=float((out-expected).abs().max()),permutation_max_abs=float((out-permuted).abs().max()),
                singleton_identity_max_abs=float((out-x[:,0]).abs().max()) if k==1 else None,
                default_vs_arithmetic_mean_max_abs=float((out-x.mean(1)).abs().max())))
        for k in [1,3]:
            x=torch.tensor(rng.normal(size=(2,k,768)),dtype=dtype,requires_grad=True);mask=torch.ones(2,k,dtype=torch.bool)
            out=model(x,mask);coeff=torch.linspace(.1,1.1,out.numel(),dtype=dtype).reshape_as(out)
            gs=torch.autograd.grad((out*coeff).mean(),list(model.parameters())+[x],allow_unused=True)
            for (name,v),g in zip(list(model.named_parameters())+[('INPUT',x)],gs):
                assert g is not None and torch.isfinite(g).all()
                gradient_rows.append(dict(source='synthetic',dtype=str(dtype),K=k,parameter=name,
                    norm=float(g.norm()),max_abs=float(g.abs().max()),nonzero_elements=int(torch.count_nonzero(g)),elements=g.numel()))
    # Same records alone or in differently padded batches: diagnose, do not repair.
    x=torch.tensor(rng.normal(size=(2,6,768)),dtype=torch.float64);mask=torch.zeros(2,6,dtype=torch.bool);mask[0,:1]=True;mask[1,:3]=True
    md=copy.deepcopy(m).double()
    with torch.no_grad():
        padded=md(x,mask);ragged=torch.cat([md(x[i:i+1,:k],torch.ones(1,k,dtype=torch.bool)) for i,k in enumerate([1,3])])
        psi_expected=md.psi.inverse((md.psi(x)*mask[:,:,None]).sum(1)/mask.sum(1)[:,None])
        raw_formula=md.psi.inverse((md.psi(x)*mask[:,:,None]).sum(1)/6)
        assert torch.allclose(raw_formula,padded,atol=1e-12,rtol=1e-12)
        zeros=md(x,torch.zeros_like(mask))
    padding=dict(counts=[1,3],padded_length=6,max_abs_vs_unpadded=float((padded-ragged).abs().max()),
        row1_singleton_max_abs=float((padded[0]-x[0,0]).abs().max()),
        raw_divide_by_padded_length_formula_max_abs=float((raw_formula-padded).abs().max()),
        valid_count_reference_max_abs_vs_ragged=float((psi_expected-ragged).abs().max()),
        all_invalid_input_accepted=True,all_invalid_output_norm=float(zeros.norm()),
        diagnosis='Author zeroes padded elements but mean divides by padded length, not valid count. Ragged/equal-length use avoids this issue.')
    # Serialization: state_dict lacks random split masks, strict load does not detect it.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(73);other=NKM(input_dim=768).eval()
    buf=io.BytesIO();torch.save(m.state_dict(),buf);buf.seek(0)
    loaded=other.load_state_dict(torch.load(buf,map_location='cpu',weights_only=True),strict=True)
    test=torch.tensor(rng.normal(size=(3,3,768)),dtype=torch.float32);testmask=torch.ones(3,3,dtype=torch.bool)
    with torch.no_grad():delta=(m(test,testmask)-other(test,testmask)).abs()
    serialization=dict(strict_load_missing=list(loaded.missing_keys),strict_load_unexpected=list(loaded.unexpected_keys),
        split_masks_in_state_dict=any('mask' in n for n in m.state_dict()),named_buffers=list(dict(m.named_buffers())),
        different_split_mask_elements=[int((a.mask!=b.mask).sum()) for a,b in zip(m.psi.blocks,other.psi.blocks)],
        reload_output_max_abs=float(delta.max()),diagnosis='Split masks are ordinary Tensor attributes, so independently rebuilt models can differ after strict state_dict load.')
    # Input grad + all parameter grad numerical check on the unmodified small core.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23);small=NKM(input_dim=8,num_blocks=2,psi_dims=[4]).double().eval()
    tx=torch.tensor(rng.normal(size=(1,3,8)),dtype=torch.float64,requires_grad=True);tm=torch.ones(1,3,dtype=torch.bool)
    ps=tuple(v.detach().clone().requires_grad_(True) for v in small.parameters());keys=[n for n,v in small.named_parameters()]
    def fn(x,*weights):return torch.func.functional_call(small,dict(zip(keys,weights)),(x,tm))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        gradcheck=torch.autograd.gradcheck(fn,(tx,*ps),eps=1e-6,atol=1e-5,rtol=1e-3,fast_mode=True)
    assert gradcheck
    fixture={'x':tx.detach().numpy(),'out':small(tx,tm).detach().numpy()}
    for n,v in small.state_dict().items():fixture['state__'+n]=v.detach().numpy()
    for i,block in enumerate(small.psi.blocks):fixture['mask__'+str(i)]=block.mask.numpy()
    np.savez_compressed(dest/'small_numeric_fixture.npz',**fixture)
    # Historical source-qualified OCT CLS only; labels are not loaded or used.
    # The later baseline component cache is used ONLY to compare IDs/counts;
    # its checkpoint differs and its features/logits are not read or combined.
    features=load(p['val_features'],['ids','features','candidate_counts','offsets']);assert features['features'].shape==(134,768)
    component=load(p['baseline_components'],['ids','counts']);assert np.array_equal(features['ids'],component['ids'])
    assert np.array_equal(features['candidate_counts'],component['counts'])
    f=torch.from_numpy(features['features']).double();counts=features['candidate_counts'];offsets=features['offsets']
    assert np.isfinite(features['features']).all() and len(np.unique(features['ids']))==79
    assert np.array_equal(np.diff(offsets),counts) and offsets[0]==0 and offsets[-1]==134
    real_rows=[];all_out=[]
    with torch.no_grad():
        inverse=md.psi.inverse(md.psi(f));actual_inverse_error=float((inverse-f).abs().max())
        for i,rid in enumerate(features['ids']):
            k=int(counts[i]);a=f[offsets[i]:offsets[i+1]][None];o=md(a,torch.ones(1,k,dtype=torch.bool))
            all_out.append(o);real_rows.append(dict(record_id=str(rid),K=k,finite=bool(torch.isfinite(o).all()),
                singleton_max_abs=float((o-a[:,0]).abs().max()) if k==1 else None,
                default_vs_mean_max_abs=float((o-a.mean(1)).abs().max())))
        ragged_real=torch.cat(all_out);padded_real=f.new_zeros((79,int(counts.max()),768));valid=torch.zeros(79,int(counts.max()),dtype=torch.bool)
        for i,k in enumerate(counts):padded_real[i,:k]=f[offsets[i]:offsets[i+1]];valid[i,:k]=True
        raw_padded=md(padded_real,valid);correct_count=md.psi.inverse((md.psi(padded_real)*valid[:,:,None]).sum(1)/valid.sum(1)[:,None])
    assert all(r['finite'] for r in real_rows)
    # Real K=1 vs real multiview gradients, without any diagnosis labels.
    for k in [1,2]:
        indices=np.flatnonzero(counts==k)[:4];a=torch.stack([f[offsets[i]:offsets[i+1]] for i in indices])
        o=md(a,torch.ones(len(a),k,dtype=torch.bool));coeff=torch.linspace(.1,1.1,o.numel(),dtype=torch.float64).reshape_as(o)
        gs=torch.autograd.grad((o*coeff).mean(),list(md.parameters()),allow_unused=True)
        for (name,v),g in zip(md.named_parameters(),gs):
            assert g is not None and torch.isfinite(g).all()
            gradient_rows.append(dict(source='real_val_features_label_free',dtype='torch.float64',K=k,parameter=name,
                norm=float(g.norm()),max_abs=float(g.abs().max()),nonzero_elements=int(torch.count_nonzero(g)),elements=g.numel()))
    assert digest(m)==before and all(v.grad is None for v in m.parameters())
    assert torch.equal(original_rng,torch.get_rng_state())
    for path,h in manifest.items():assert sha(path)==h,path
    table(dest/'shape_and_inverse_tests.csv',cases);table(dest/'parameter_counts.csv',parameter_rows)
    table(dest/'gradient_tests.csv',gradient_rows);table(dest/'real_record_checks.csv',real_rows)
    save(dest/'padding_diagnostic.json',padding);save(dest/'serialization_diagnostic.json',serialization)
    save(dest/'completed.json',dict(state='AUDIT_COMPLETED_WITH_BLOCKERS',time=now(),seconds=time.monotonic()-start,torch_version=torch.__version__,device='cpu',
        source_commit=p['source_commit'],executed_author_classes=[dict(name=n.name,start=n.lineno,end=n.end_lineno) for n in nodes],
        real_feature_checkpoint=p['real_feature_checkpoint'],later_component_cache_usage='IDs and counts only, different checkpoint; no feature/logit mixing',
        config=dict(input_dim=768,num_blocks=2,psi_dims=[128],basis='Author NKM defaults, fixed for audit, not selected on labels'),
        parameters=param_count,parameter_tensors=len(parameter_rows),registered_buffers=0,
        raw_768_shape_supported=True,inverse_cases=len(cases),small_full_parameter_and_input_gradcheck=bool(gradcheck),
        real_inverse_FP64_max_abs=actual_inverse_error,real_records=79,real_views=134,
        real_singleton_count=int((counts==1).sum()),real_singleton_identity_FP64_max_abs=max(r['singleton_max_abs'] or 0 for r in real_rows),
        real_padded_vs_ragged_max_abs=float((raw_padded-ragged_real).abs().max()),
        real_valid_count_reference_vs_ragged_max_abs=float((correct_count-ragged_real).abs().max()),
        direct_copy_padding_safe=False,direct_copy_checkpoint_safe=False,
        default_initialization_equals_mean=False,original_state_unchanged=True,protected_source_and_cache_hashes_unchanged=True,
        model_forwards='Standalone NKM only; no EI, no backbone or classifier',optimizer_instances=0,parameter_updates=0,
        backward_calls=0,autograd_grad_api_used=True,EI_forward_calls=0,GPU_tasks=0,test_access=0,
        candidate_model_weights_saved=False,small_fixture='Synthetic numeric fixture only, not a trained checkpoint',
        author_files_modified=False,other_modules_advanced=False,
        decision='NO_GO direct integration/training. 768 and differentiability pass; padded-length divisor and unsaved random masks require isolated engineering correction and retest. No fixes implemented.'))
    print(json.dumps(read(dest/'completed.json')))

if __name__=='__main__':
    try:main()
    except Exception:
        p=OUT/'runtime';p.mkdir(exist_ok=True)
        save(p/'failed.json',dict(time=now(),traceback=traceback.format_exc(),no_training=True,automatic_retry=False));raise
