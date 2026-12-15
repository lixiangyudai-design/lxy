"""Fit488-only frozen original EI (no MSRA) extraction and zero-update residual interface probe."""
from pathlib import Path
import os,sys,time,json,hashlib,copy,traceback,csv
os.environ.setdefault('EI_USE_SDPA','1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch.nn import functional as F
from class_evidence_pool import ClassEvidenceResidualPool,frozen_fusion

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for part in iter(lambda:f.read(8*1024*1024),b''):h.update(part)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(name,value):
    with (HERE/name).open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def state_sha(state):
    h=hashlib.sha256()
    for n,v in sorted(state.items()):
        v=v.detach().cpu().contiguous()
        h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def exact(a,b,name):
    if not np.array_equal(a,b):raise AssertionError(f'{name}: max abs {np.max(np.abs(a-b))}')

def main():
    import subprocess
    from data import build_dataloader
    from data.dataset import read_rgb_image
    from nets import build_model
    sys.path.insert(0,str(ROOT/'reproduction/ei_dsmil_patch_interface_20261108'))
    from integration_helpers import controlled_readout,frozen_forward
    start=time.monotonic();p=read(HERE/'protocol_locked.json')
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),'GPU occupied; stop'
    for rel,h in p['input_SHA256'].items():assert sha(ROOT/rel)==h,rel
    prior=read(ROOT/p['chain_audit_protocol'])
    source=ROOT/'reproduction'/prior['source_run']
    cp=source/'checkpoints/EI/runs_0/best_model.pkl'
    assert sha(cp)==prior['EI_checkpoint_SHA256']
    cfg=read(source/'configs/EI.json');cfg['paths']['image_root']=read(source/'runtime_verified.json')['image_root']
    tp=copy.deepcopy(cfg['training_params']);tp['num_workers']=0;tp['batch_size']=8
    torch.set_num_threads(4);torch.manual_seed(0);np.random.seed(0);torch.cuda.manual_seed_all(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    save('started.json',dict(pid=os.getpid(),time_unix=time.time(),scope='fit488 only',training=False))
    proc=build_model(tp['net'],tp,False,'mmc',0)
    model=proc.model
    assert not hasattr(model, 'smsa_adapters')
    assert not any('smsa' in n.lower() or 'msra' in n.lower() for n,_ in model.named_parameters())
    weights=torch.load(cp,map_location='cpu',weights_only=True)
    assert state_sha(weights)==prior['EI_state_SHA256']
    model.load_state_dict(weights,strict=True);del weights
    model.cuda().eval().requires_grad_(False)
    before=state_sha(model.state_dict());assert before==prior['EI_state_SHA256']
    with np.load(ROOT/p['fit_single_reference'],allow_pickle=False) as f:reference={k:f[k].copy() for k in f.files}
    loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'fit_unique',str(source/'mapping.json'),False)
    ids_expected=[r for r,c in loader.dataset.lst]
    assert len(ids_expected)==488 and reference['ids'].tolist()==ids_expected
    data={k:[] for k in ['ids','labels','counts','paths','features','per_image_scores','mean_OCT_CLS','CFP','OCT','route','mean_fused']}
    offsets=[0];done=0;forwards=0
    with torch.inference_mode(),controlled_readout(model) as ctx:
        for ids,xs,y in loader:
            x={k:v.float().contiguous().cuda() for k,v in xs.items()}
            base,firstcls,prompts=frozen_forward(model,x,ctx);forwards+=1
            assert list(ids)==ids_expected[done:done+len(ids)]
            for key,value in [('fused',base[0]),('CFP',base[2][0]),('OCT',base[2][1]),('route',base[3]),('CFP_CLS',firstcls['0']),('OCT_CLS',firstcls['1'])]:
                exact(value.float().cpu().numpy(),reference['EI_'+key][done:done+len(ids)],'single source reproduction '+key)
            exact(y.numpy(),reference['labels'][done:done+len(ids)],'label alignment')
            paths=[sorted(r.split(',')[1].split()) for r in ids]
            features=[[firstcls['1'][i].clone()] for i in range(len(ids))]
            scores=[[base[2][1][i].float().clone()] for i in range(len(ids))]
            for slot in range(1,max(map(len,paths))):
                views=[loader.dataset.aug_img(read_rgb_image(Path(loader.dataset.img_root)/(v[slot] if slot<len(v) else v[0])),1)[None] for v in paths]
                view=torch.from_numpy(np.stack(views)).float().contiguous().cuda();assert view.stride()==x[1].stride()
                extra,cls,pr=frozen_forward(model,{0:x[0],1:view},ctx,anchor=x[1]);forwards+=1
                assert torch.equal(cls['0'],firstcls['0']) and torch.equal(extra[2][0],base[2][0])
                assert all(torch.equal(pr[k],prompts[k]) for k in pr)
                assert all(torch.equal(extra[1][k],base[1][k]) for k in (0,1))
                for i,v in enumerate(paths):
                    if slot<len(v):features[i].append(cls['1'][i].clone());scores[i].append(extra[2][1][i].float().clone())
            pooled=torch.stack([torch.stack(v).mean(0) for v in features])
            mean,cls,pr=frozen_forward(model,x,ctx,pooled=pooled);forwards+=1
            assert torch.equal(cls['1'],pooled) and torch.equal(cls['0'],firstcls['0'])
            assert torch.equal(mean[2][0],base[2][0]) and all(torch.equal(pr[k],prompts[k]) for k in pr)
            replay=(torch.stack([mean[2][0].float(),mean[2][1].float()],1)*mean[3].float().unsqueeze(-1)).sum(1)
            assert torch.equal(replay,mean[0].float()),'FP32 wrapper does not reproduce native baseline; stop'
            for i,v in enumerate(paths):
                if len(v)==1:assert torch.equal(mean[0][i],base[0][i])
                data['features'].extend(torch.stack(features[i]).float().cpu().numpy())
                data['per_image_scores'].extend(torch.stack(scores[i]).float().cpu().numpy())
                data['paths'].extend(v);offsets.append(offsets[-1]+len(v))
            data['ids'].extend(ids);data['labels'].extend(y.tolist());data['counts'].extend(map(len,paths))
            for k,v in [('mean_OCT_CLS',pooled),('CFP',mean[2][0]),('OCT',mean[2][1]),('route',mean[3]),('mean_fused',mean[0])]:data[k].extend(v.float().cpu().numpy())
            done+=len(ids)
            if done%64==0 or done==488:print(json.dumps(dict(records=done,total=488,seconds=time.monotonic()-start)),flush=True)
    assert done==488
    z={k:np.asarray(v) for k,v in data.items()};z['offsets']=np.asarray(offsets,dtype=np.int64)
    assert np.array_equal(np.diff(z['offsets']),z['counts'])
    assert all(np.isfinite(v).all() for v in z.values() if v.dtype.kind=='f')
    # Materialize regular tensors after inference_mode; frozen upstream has no graph.
    h=torch.from_numpy(z['features']).cuda();s=torch.from_numpy(z['per_image_scores']).cuda()
    bags=[h[a:b] for a,b in zip(offsets[:-1],offsets[1:])];scorebags=[s[a:b] for a,b in zip(offsets[:-1],offsets[1:])]
    sf=torch.from_numpy(z['CFP']).cuda();so=torch.from_numpy(z['OCT']).cuda();g=torch.from_numpy(z['route']).cuda()
    pool=ClassEvidenceResidualPool().cuda();pool_before=state_sha(pool.state_dict())
    assert sum(q.numel() for q in pool.parameters())==12368
    with torch.no_grad():
        out=pool(bags,scorebags,so);pred,lossinput=frozen_fusion(sf,out['corrected'],g)
        exact(pred.cpu().numpy(),z['mean_fused'],'all fit488 native mean baseline vs initialized pool')
        assert torch.count_nonzero(out['delta'])==0
        assert all(torch.equal(w,torch.full_like(w,1/len(w))) for w in out['weights'])
        probability_diff=float((pred.softmax(1)-torch.from_numpy(z['mean_fused']).cuda().softmax(1)).abs().max())
        assert probability_diff==0
    selected=[]
    for c in range(4):selected.extend(np.flatnonzero(z['labels']==c)[:2].tolist())
    fresh=pool([bags[i] for i in selected],[scorebags[i] for i in selected],so[selected])
    native_prediction,train_logits=frozen_fusion(sf[selected],fresh['corrected'],g[selected])
    assert train_logits.requires_grad and not native_prediction.requires_grad
    loss=F.cross_entropy(train_logits,torch.from_numpy(z['labels'][selected]).long().cuda())
    loss.backward();rows=[]
    for n,q in pool.named_parameters():
        assert q.grad is not None and torch.isfinite(q.grad).all()
        norm=float(q.grad.float().norm());rows.append(dict(parameter=n,finite=True,norm=norm,expected_zero=n.startswith('hidden.')))
    assert rows[-1]['norm']>0 and all(r['norm']==0 for r in rows if r['expected_zero'])
    pool.zero_grad(set_to_none=True)
    assert state_sha(pool.state_dict())==pool_before
    assert state_sha(model.state_dict())==before
    assert all(not q.requires_grad and q.grad is None for q in model.parameters()) and all(not m.training for m in model.modules())
    assert sha(cp)==prior['EI_checkpoint_SHA256']
    for rel,digest in p['input_SHA256'].items():assert sha(ROOT/rel)==digest
    with (HERE/'fit488_per_image_cache.npz').open('xb') as f:np.savez_compressed(f,**z)
    headstate={}
    for prefix,module in [('cfp',model.second_backbones['0'].fc),('oct',model.second_backbones['1'].fc),('route',model.route)]:
        headstate[prefix+'_W']=module.weight.detach().float().cpu().numpy();headstate[prefix+'_b']=module.bias.detach().float().cpu().numpy()
    with (HERE/'readout_state.npz').open('xb') as f:np.savez_compressed(f,**headstate)
    with (HERE/'fusion_gradient.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save('precheck.json',dict(state='PASS_ORIGINAL_EI_NO_MSRA_FIT488_ZERO_UPDATE',records=488,instances=len(h),
        checkpoint_SHA256=prior['EI_checkpoint_SHA256'],model_state_before=before,model_state_after=before,
        MSRA_enabled=False,MSRA_modules_present=False,encoder_precision='original CUDA BF16',pool_and_loss_precision='FP32',
        first_stage='sorted first OCT fixed',aggregation='native postnorm CLS mean; same existing frozen_forward override',
        single_reference_all_arrays_exact=True,initial_fusion_logits_max_diff=0.0,initial_probability_max_diff=probability_diff,
        all_K1_exact=True,uniform_weights_exact=True,train_inference_values_exact=True,
        real_fusion_gradient_finite_nonzero=True,initial_hidden_zero_expected=True,gradient_records=selected,
        parameter_count=12368,original_parameters_and_buffers_unchanged=True,original_gradients_none=True,
        original_modules_eval=True,candidate_parameters_unchanged=True,source_files_unchanged=True,
        training=False,optimizer_instances=0,parameter_updates=0,backward_calls=1,dev_read=False,Test=False,
        source_is_OOF=False,patient_independence='UNKNOWN'))
    output_files=['fit488_per_image_cache.npz','readout_state.npz','fusion_gradient.csv','precheck.json','started.json']
    save('completed.json',dict(state='COMPLETE_STOPPED_NO_TRAINING',outputs={n:sha(HERE/n) for n in output_files},
        seconds=time.monotonic()-start,full_model_forward_calls=forwards,GPU=torch.cuda.get_device_name(0),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),updates=0,training=False,dev=False,Test=False))
    print(json.dumps(dict(state='COMPLETE_STOPPED_NO_TRAINING',seconds=time.monotonic()-start)),flush=True)

if __name__=='__main__':
    try:main()
    except Exception:
        save('failed.json',dict(state='STOP',traceback=traceback.format_exc(),training=False,updates=0));raise
