"""One fixed CPU verification run, no optimizer or EI model evaluation."""
from pathlib import Path
import ast,copy,csv,datetime,hashlib,io,json,os,time,traceback
import numpy as np

O=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def csvout(p,rows):
    with Path(p).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()

def main():
    start=time.monotonic();R=O/'runtime';R.mkdir(exist_ok=False)
    write(R/'started.json',dict(time=now(),pid=os.getpid(),scope='CPU isolated NKM only'))
    protocol=read(O/'protocol.json');manifest=read(O/'input_manifest.json')
    for path,h in manifest.items():assert sha(path)==h,path
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    import torch
    from torch import nn
    from nkm_pool import RepairedNKM
    assert not torch.cuda.is_available();torch.set_num_threads(4)
    rng_before=torch.get_rng_state().clone();model=RepairedNKM()
    assert torch.equal(rng_before,torch.get_rng_state())
    def digest(m):
        h=hashlib.sha256()
        for k,v in sorted(m.state_dict().items()):
            a=v.detach().cpu().contiguous();h.update(k.encode());h.update(str(a.dtype).encode());h.update(str(tuple(a.shape)).encode());h.update(a.numpy().tobytes())
        return h.hexdigest()
    before=digest(model);params=[dict(name=n,shape=list(v.shape),numel=v.numel()) for n,v in model.named_parameters()]
    assert sum(v.numel() for v in model.parameters())==395264
    assert len(params)==16 and list(dict(model.named_buffers()))==['psi.blocks.0.mask','psi.blocks.1.mask']
    source=Path(protocol['author_model_source']);nodes=[n for n in ast.parse(source.read_text(encoding='utf-8')).body if isinstance(n,ast.ClassDef) and n.name in ['MLP','RevNetBlock','RevNet','NKM']]
    namespace={'torch':torch,'nn':nn};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),namespace)
    def donor(dim=768,hidden=128):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            return namespace['NKM'](dim,num_blocks=2,psi_dims=[hidden]).eval()
    def author_state(m):
        state={k:v.detach().clone() for k,v in m.state_dict().items()}
        state.update({f'psi.blocks.{i}.mask':b.mask.clone() for i,b in enumerate(m.psi.blocks)})
        return state
    original=donor();nontrivial=RepairedNKM(seed=73).eval();nontrivial.load_state_dict(author_state(original),strict=True)
    random_before=digest(nontrivial)
    rng=np.random.default_rng(20261102);cases=[];gradients=[]
    def grad_rows(m,x,mask,label,dtype):
        x=x.detach().requires_grad_(True);out=m(x,mask)
        coeff=torch.linspace(.1,1.1,out.numel(),dtype=out.dtype).reshape_as(out)
        values=torch.autograd.grad((coeff*out).mean(),list(m.parameters())+[x],allow_unused=True)
        for (name,v),g in zip(list(m.named_parameters())+[('INPUT',x)],values):
            if g is not None:assert torch.isfinite(g).all()
            gradients.append(dict(test=label,dtype=dtype,parameter=name,present=g is not None,norm=None if g is None else float(g.norm()),max_abs=None if g is None else float(g.abs().max())))
        return values
    for dtype in [torch.float32,torch.float64]:
        m=copy.deepcopy(model).to(dtype=dtype);n=copy.deepcopy(nontrivial).to(dtype=dtype);a=copy.deepcopy(original).to(dtype=dtype)
        for k in [1,2,3,5,6]:
            x=torch.tensor(rng.normal(size=(4,k,768)),dtype=dtype);mask=torch.ones(4,k,dtype=torch.bool)
            with torch.no_grad():
                out=m(x,mask);reference=torch.stack([h.mean(0) for h in x]);random_out=n(x,mask)
                inv=n.psi.inverse(n.psi(x));reverse=n.psi(n.psi.inverse(x));author=a(x,mask)
                perm=n(x.flip(1),mask)
            assert torch.equal(out,reference)
            if k==1:assert torch.equal(random_out,x[:,0])
            tolerance=1e-5 if dtype==torch.float32 else 1e-12
            assert float((inv-x).abs().max())<tolerance and float((random_out-author).abs().max())<tolerance
            cases.append(dict(dtype=str(dtype),K=k,initial_mean_exact=bool(torch.equal(out,reference)),initial_mean_max_abs=float((out-reference).abs().max()),single_bypass_exact=bool(torch.equal(random_out,x[:,0])) if k==1 else None,nontrivial_inverse_max_abs=float((inv-x).abs().max()),nontrivial_reverse_inverse_max_abs=float((reverse-x).abs().max()),nontrivial_vs_author_max_abs=float((random_out-author).abs().max()),permutation_max_abs=float((perm-random_out).abs().max())))
        # Change padding contents (including NaN), max length and batch peers.
        x=torch.tensor(rng.normal(size=(4,8,768)),dtype=dtype);mask=torch.zeros(4,8,dtype=torch.bool)
        for i,k in enumerate([1,2,3,6]):mask[i,:k]=True
        with torch.no_grad():
            outputs=[]
            for tested in [m,n]:
                padded=tested(x,mask);ragged=torch.cat([tested(x[i:i+1,:k]) for i,k in enumerate([1,2,3,6])])
                noisy=x.clone();noisy[~mask]=float('nan');masked=tested(noisy,mask)
                wider=torch.cat([x,torch.full((4,3,768),float('nan'),dtype=dtype)],1)
                wmask=torch.cat([mask,torch.zeros(4,3,dtype=torch.bool)],1)
                assert torch.equal(padded,ragged) and torch.equal(masked,padded) and torch.equal(tested(wider,wmask),padded)
                assert torch.equal(tested(x.flip(0),mask.flip(0)),padded.flip(0))
                outputs.append(dict(initial_or_nontrivial='identity' if tested is m else 'author_random_state',padded_vs_ragged_max_abs=float((padded-ragged).abs().max()),padding_value_invariant=True,padding_length_invariant=True,batch_peer_invariant=True))
        write(R/f'padding_{str(dtype).split(".")[-1]}.json',outputs)
        xx=torch.tensor(rng.normal(size=(4,3,768)),dtype=dtype)
        gs=grad_rows(m,xx,torch.ones(4,3,dtype=torch.bool),'identity_init_multi_K3',str(dtype))
        param_list=list(m.named_parameters())
        assert all(g is not None for g in gs)
        assert sum(float(g.norm())**2 for (name,v),g in zip(param_list,gs) if name.endswith('layers.2.weight'))>0
        assert all(torch.count_nonzero(g)==0 for (name,v),g in zip(param_list,gs) if '.layers.0.' in name)
        singles=grad_rows(m,xx[:,:1],torch.ones(4,1,dtype=torch.bool),'strict_singleton_K1',str(dtype))
        assert all(g is None for g in singles[:-1]) and singles[-1] is not None
    # Persistence must work with a nontrivial psi, not merely zero transforms.
    reloaded=RepairedNKM(seed=99).eval();buf=io.BytesIO();torch.save(nontrivial.state_dict(),buf);buf.seek(0)
    result=reloaded.load_state_dict(torch.load(buf,map_location='cpu',weights_only=True),strict=True)
    tx=torch.tensor(rng.normal(size=(4,3,768)),dtype=torch.float32)
    with torch.no_grad():r1=nontrivial(tx);r2=reloaded(tx)
    assert digest(nontrivial)==digest(reloaded) and torch.equal(r1,r2)
    write(R/'serialization.json',dict(strict_missing=list(result.missing_keys),strict_unexpected=list(result.unexpected_keys),mask_buffers=list(dict(reloaded.named_buffers())),full_state_sha256=digest(reloaded),nontrivial_outputs_exact=bool(torch.equal(r1,r2)),max_abs=float((r1-r2).abs().max()),different_constructor_seed=True,saved_to='BytesIO only; no candidate model checkpoint saved'))
    # Finite-difference check at identity, then author random state, all small parameters.
    small=RepairedNKM(input_dim=8,hidden_dim=4).double();sx=torch.tensor(rng.normal(size=(1,3,8)),dtype=torch.float64,requires_grad=True)
    checks=[]
    for kind in ['identity_init','author_random_state']:
        if kind=='author_random_state':small.load_state_dict(author_state(donor(8,4)),strict=True)
        keys=[name for name,v in small.named_parameters()];weights=tuple(v.detach().clone().requires_grad_(True) for v in small.parameters())
        def fn(x,*vv):return torch.func.functional_call(small,dict(zip(keys,vv)),(x,))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(31)
            ok=torch.autograd.gradcheck(fn,(sx,*weights),eps=1e-6,atol=1e-5,rtol=1e-3,fast_mode=True)
        assert ok;checks.append(dict(state=kind,dimension=8,all_parameters_and_input=True,passed=bool(ok)))
    fixture={'x':sx.detach().numpy(),'output':small(sx).detach().numpy()}
    fixture.update({k:v.detach().numpy() for k,v in small.state_dict().items()});np.savez_compressed(R/'nontrivial_small_fixture.npz',**fixture)
    # Historical exact cached CLS; do not load labels, logits or other model outputs.
    with np.load(protocol['val_features'],allow_pickle=False) as z:
        ids=z['ids'].copy();features=z['features'].copy();counts=z['candidate_counts'].copy();offsets=z['offsets'].copy()
    assert features.shape==(134,768) and len(np.unique(ids))==79 and np.array_equal(np.diff(offsets),counts)
    assert offsets[0]==0 and offsets[-1]==134 and np.isfinite(features).all()
    f=torch.from_numpy(features);records=[];real_max=0
    for dtype in [torch.float32,torch.float64]:
        m=copy.deepcopy(model).to(dtype=dtype);n=copy.deepcopy(nontrivial).to(dtype=dtype);ff=f.to(dtype=dtype)
        padded=ff.new_full((79,6,768),float('nan'));mask=torch.zeros(79,6,dtype=torch.bool)
        for i,k in enumerate(counts):padded[i,:k]=ff[offsets[i]:offsets[i+1]];mask[i,:k]=True
        with torch.no_grad():
            out=m(padded,mask);expected=torch.stack([torch.stack([view for view in ff[offsets[i]:offsets[i+1]]]).mean(0) for i in range(79)])
            assert torch.equal(out,expected)
            other=n(padded,mask);separate=torch.cat([n(ff[offsets[i]:offsets[i+1]][None]) for i in range(79)])
            assert torch.equal(other,separate)
            for i,k in enumerate(counts):
                single=bool(torch.equal(other[i],ff[offsets[i]])) if k==1 else None
                if k==1:assert single
                records.append(dict(record_id=str(ids[i]),K=int(k),dtype=str(dtype),initial_mean_exact=bool(torch.equal(out[i],expected[i])),initial_mean_max_abs=float((out[i]-expected[i]).abs().max()),nontrivial_single_exact=single,nontrivial_padding_exact=bool(torch.equal(other[i],separate[i]))))
        gs=grad_rows(m,padded,mask,'historical_real_identity_init',str(dtype))
        assert all(g is not None for g in gs)
        norm=sum(float(g.norm())**2 for (name,v),g in zip(m.named_parameters(),gs) if name.endswith('layers.2.weight'))**.5
        assert norm>0
        real_max=max(real_max,norm)
    errors=[]
    for name,x,mask in [('empty_mask',torch.zeros(1,2,768),torch.zeros(1,2,dtype=torch.bool)),('non_bool_mask',torch.zeros(1,2,768),torch.ones(1,2)),('wrong_dim',torch.zeros(1,2,767),None)]:
        try:model(x,mask)
        except ValueError as e:errors.append(dict(case=name,rejected=True,reason=str(e)))
        else:raise AssertionError(name)
    assert digest(model)==before and digest(nontrivial)==random_before
    assert all(v.grad is None for v in model.parameters()) and torch.equal(rng_before,torch.get_rng_state())
    for path,h in manifest.items():assert sha(path)==h,path
    csvout(R/'synthetic_checks.csv',cases);csvout(R/'gradient_checks.csv',gradients);csvout(R/'parameter_inventory.csv',params);csvout(R/'historical_record_equivalence.csv',records)
    write(R/'rejected_invalid_inputs.json',errors);write(R/'numerical_gradcheck.json',checks)
    write(R/'completed.json',dict(state='PASSED_LOCAL_ZERO_TRAIN_REPAIR',time=now(),elapsed_seconds=time.monotonic()-start,torch_version=torch.__version__,device='cpu',parameters=395264,parameter_tensors=16,persistent_split_masks=2,initial_mean_exact_all_cases=True,historical_records=79,historical_singletons=int((counts==1).sum()),historical_views=134,historical_feature_checkpoint=protocol['historical_feature_checkpoint'],padding_batch_and_singleton_checks_passed=True,nontrivial_serialization_exact=True,initial_multi_instance_gradient_finite_nonzero=True,initial_hidden_layer_gradient_zero_expected=True,singleton_parameter_gradient_absent_expected=True,small_input_and_parameter_gradcheck_passed=True,real_output_weight_gradient_norm_max_across_dtypes=real_max,original_source_and_cache_hashes_unchanged=True,local_probe_states_unchanged=True,global_CPU_RNG_unchanged=True,EI_forward=0,optimizer_steps=0,GPU_tasks=0,Test_access=0,classification_metrics='NOT_RUN',end_to_end_EI_current_checkpoint='NOT_RUN',CUDA_BF16='NOT_RUN',other_modules='NOT_ADVANCED',next_gate='Only eligible for current-EI integration review; no training automatically approved'))
    print(json.dumps(read(R/'completed.json')))

if __name__=='__main__':
    try:main()
    except Exception:
        r=O/'runtime';r.mkdir(exist_ok=True)
        write(r/'failed.json',dict(time=now(),traceback=traceback.format_exc(),training=False,automatic_retry=False));raise
