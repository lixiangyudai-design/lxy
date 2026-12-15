"""Paired MSRA-off/on single-view audit. No optimizer or gradient execution."""
from pathlib import Path
import os,sys,json,time,csv,hashlib,copy,traceback
os.environ.setdefault('EI_USE_SDPA','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
torch.set_grad_enabled(False)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for data in iter(lambda:f.read(8*1024*1024),b''):h.update(data)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(name,value):
    with (HERE/name).open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def csvsave(name,rows):
    with (HERE/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def hash_state(state):
    h=hashlib.sha256()
    for n,v in sorted(state.items()):
        v=v.detach().cpu().contiguous();h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode())
        h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def finite_arrays(data):
    assert all(np.isfinite(v).all() for v in data.values() if v.dtype.kind=='f')

def main():
    import subprocess
    from data import build_dataloader
    from nets import build_model
    from reproduction.smsa_patch_adapter import PatchSMSAAdapter,attach_smsa_adapters
    p=read(HERE/'protocol_locked.json');src=ROOT/'reproduction'/p['source_run'];start=time.monotonic()
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    assert os.environ['EI_USE_SDPA']=='1'
    torch.set_num_threads(4);torch.manual_seed(0);np.random.seed(0);torch.cuda.manual_seed_all(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    for rel,h in p['source_code_SHA256'].items():assert sha(ROOT/rel)==h,rel
    cp=src/'checkpoints/MSRA/runs_0/best_model.pkl';assert sha(cp)==p['source_checkpoint_SHA256']
    reference=src/'heldout122_outputs.npz';assert sha(reference)==p['heldout_reference_SHA256']
    assert sha(src/'collections/fit_unique/anno.txt')==p['train_unique_reference_SHA256']
    assert sha(src/'collections/heldout122/anno.txt')==p['heldout_unique_reference_SHA256']
    save('started.json',dict(unix=time.time(),pid=os.getpid(),scope=p['scope'],updates=0,backward=0))
    weights=torch.load(cp,map_location='cpu',weights_only=True);assert hash_state(weights)==p['source_state_SHA256']
    initial_adapters=torch.nn.ModuleDict({key:PatchSMSAAdapter() for key in ['0','1']}).eval().requires_grad_(False)
    initial=initial_adapters.state_dict()
    reconstructed=dict(weights)
    for key,value in initial.items():reconstructed['smsa_adapters.'+key]=value
    assert hash_state(reconstructed)==p['MSRA_initial_state_SHA256'],'Regenerated initializer differs from real recorded initial state'
    param_rows=[]
    def parameter_rows(label,learned):
        for name,value in initial.items():
            actual=learned[name].float();original=value.float();difference=actual-original
            norm=float(original.norm());delta=float(difference.norm())
            param_rows.append(dict(checkpoint=label,modality='CFP' if name.startswith('0.') else 'OCT',parameter=name,
                n=value.numel(),initial_norm=norm,endpoint_norm=float(actual.norm()),update_norm=delta,
                update_to_initial_ratio=delta/norm if norm>0 else 'NOT_DEFINED_ZERO_INITIAL_NORM',
                initial_rms=float(original.square().mean().sqrt()),endpoint_rms=float(actual.square().mean().sqrt()),
                update_max_abs=float(difference.abs().max()),changed_elements=int(torch.count_nonzero(difference))))
    parameter_rows('NEW488_FIXED147',{k[len('smsa_adapters.'):]:v for k,v in weights.items() if k.startswith('smsa_adapters.')})
    historical=ROOT/p['historical_adapter_path'];history_status='NOT_AVAILABLE'
    if historical.is_file():
        assert sha(historical)==p['historical_adapter_SHA256']
        old=torch.load(historical,map_location='cpu',weights_only=True)
        assert old['base_checkpoint_sha256']=='0db171833280a5241d9c808f9bc950975d52034e9914e500312d4c0aa7ee4b63'
        assert set(old['adapter_state'])==set(initial)
        parameter_rows('HISTORICAL610_A_MSRA147',old['adapter_state']);history_status='HASH_VERIFIED_PARAMETERS_ONLY'
        del old
    csvsave('适配器参数更新统计.csv',param_rows)
    save('初始化及参数来源核验.json',dict(real_initial_state_reconstructed_exact=True,source_state=p['source_state_SHA256'],
        initial_state=p['MSRA_initial_state_SHA256'],parameter_count=sum(t.numel() for t in initial.values()),historical_status=history_status,
        historical_limit='Different upstream,data and LR trajectory; parameter amplitude comparison is descriptive only'))
    del reconstructed,initial_adapters,initial
    cfg=read(src/'configs/EI.json');cfg['paths']['image_root']=read(src/'runtime_verified.json')['image_root']
    tp=copy.deepcopy(cfg['training_params']);tp['num_workers']=0
    proc=build_model(tp['net'],tp,False,'mmc',0);model=attach_smsa_adapters(proc.model)
    model.load_state_dict(weights,strict=True);del weights
    model.cuda().eval().requires_grad_(False)
    assert hash_state(model.state_dict())==p['source_state_SHA256']
    assert hash_state({n:v for n,v in model.state_dict().items() if not n.startswith('smsa_adapters.')})==p['EI_state_SHA256']
    sys.path.insert(0,str(ROOT/'reproduction/ei_dsmil_patch_interface_20261108'))
    from integration_helpers import controlled_readout,frozen_forward
    with np.load(reference,allow_pickle=False) as f:authoritative={k:f[k].copy() for k in f.files}
    split=read(src/'split_locked.json');outputs={};activation_rows=[];batch_context={'ids':None,'split':None}
    handles=[]
    for key,adapter in model.smsa_adapters.items():
        def observe(module,args,out,key=key):
            x=args[0].float();delta=out.float()-x
            assert torch.isfinite(delta).all()
            incoming=x.square().mean((1,2)).sqrt();change=delta.square().mean((1,2)).sqrt()
            maximum=delta.abs().flatten(1).amax(1);nz=(delta!=0).float().mean((1,2))
            for j,rid in enumerate(batch_context['ids']):
                activation_rows.append(dict(split=batch_context['split'],record_id=rid,modality='CFP' if key=='0' else 'OCT',patch_count=x.shape[1],feature_dim=x.shape[2],dtype=str(args[0].dtype),
                    patch_input_rms=float(incoming[j]),effective_residual_rms=float(change[j]),relative_residual_l2=float(change[j]/incoming[j].clamp_min(1e-30)),
                    residual_max_abs=float(maximum[j]),nonzero_residual_fraction=float(nz[j])))
        handles.append(adapter.register_forward_hook(observe))
    try:
        with torch.inference_mode(),controlled_readout(model) as ctx:
            # Validate reused122 first. Any mismatch prevents train-side interpretation.
            for split_name,collection,idkey in [('heldout122','heldout122','holdout_ids'),('fit488','fit_unique','fit_ids')]:
                loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],collection,str(src/'mapping.json'),False)
                assert [i for i,c in loader.dataset.lst]==split[idkey]
                data={'ids':[],'labels':[]};gains=[]
                for ids,xs,y in loader:
                    batch_context.update(ids=list(ids),split=split_name)
                    x={k:v.float().contiguous().cuda() for k,v in xs.items()}
                    model._smsa_enabled=False;off,off_cls,off_prompts=frozen_forward(model,x,ctx)
                    model._smsa_enabled=True;on,on_cls,on_prompts=frozen_forward(model,x,ctx)
                    assert all(torch.equal(on[1][k],off[1][k]) for k in (0,1))
                    assert all(torch.equal(on_prompts[k],off_prompts[k]) for k in off_prompts)
                    data['ids']+=list(ids);data['labels']+=y.tolist()
                    for condition,result,features in [('EI',off,off_cls),('MSRA',on,on_cls)]:
                        values=dict(fused=result[0],CFP=result[2][0],OCT=result[2][1],route=result[3],CFP_CLS=features['0'],OCT_CLS=features['1'])
                        for k,v in values.items():data.setdefault(condition+'_'+k,[]).extend(v.float().cpu().numpy())
                    if len(data['ids'])%64==0 or len(data['ids'])==len(loader.dataset):
                        print(json.dumps(dict(split=split_name,records=len(data['ids']),seconds=time.monotonic()-start)),flush=True)
                z={k:np.asarray(v) for k,v in data.items()};finite_arrays(z)
                assert z['ids'].tolist()==split[idkey]
                if split_name=='heldout122':
                    assert np.array_equal(z['ids'],authoritative['ids']) and np.array_equal(z['labels'],authoritative['labels'])
                    for key,ref in [('EI_fused','new_EI_single'),('MSRA_fused','new_EI_MSRA_single')]:
                        assert np.array_equal(z[key],authoritative[ref]),('STOP: authoritative fused output mismatch',key)
                    assert np.array_equal(z['MSRA_CFP'],authoritative['CFP_logits'])
                    assert np.array_equal(z['MSRA_OCT'],authoritative['OCT_per_view_logits'][authoritative['offsets'][:-1]])
                    save('权威122基线复现.json',dict(state='PASS_BITWISE',ids=True,labels=True,EI_single_logits=True,MSRA_single_logits=True,MSRA_branch_logits=True,max_difference=0))
                with (HERE/f'{split_name}_paired_outputs.npz').open('xb') as f:np.savez_compressed(f,**z)
                outputs[split_name]=dict(records=len(z['ids']),SHA256=sha(HERE/f'{split_name}_paired_outputs.npz'))
    finally:
        for h in handles:h.remove()
    assert len(activation_rows)==2*(488+122)
    csvsave('逐记录有效残差统计.csv',activation_rows)
    assert hash_state(model.state_dict())==p['source_state_SHA256']
    assert all(not m.training for m in model.modules()) and all(not t.requires_grad and t.grad is None for t in model.parameters())
    for rel,h in p['source_code_SHA256'].items():assert sha(ROOT/rel)==h,rel
    assert sha(cp)==p['source_checkpoint_SHA256'] and sha(reference)==p['heldout_reference_SHA256']
    save('completed.json',dict(state='COMPLETE_FROZEN_PAIRED_PROBE_STOPPED',outputs=outputs,source_model_unchanged=True,source_checkpoint_unchanged=True,source_files_unchanged=True,
        seconds=time.monotonic()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),GPU=torch.cuda.get_device_name(0),
        optimizer_steps=0,backward_calls=0,training=False,Test=False,development79=False,historical_status=history_status,no_automatic_followup=True))
    print(json.dumps(dict(state='COMPLETE_FROZEN_PAIRED_PROBE_STOPPED',seconds=time.monotonic()-start)),flush=True)

if __name__=='__main__':
    try:main()
    except Exception:
        save(f'FAILED_{time.time_ns()}.json',dict(state='STOP_NO_TRAINING',traceback=traceback.format_exc()));raise
