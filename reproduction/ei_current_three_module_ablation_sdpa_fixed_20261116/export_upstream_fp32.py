"""Frozen TRAIN610 upstream export for CURRENT ablation; no Patch arrays or fitting."""
from pathlib import Path
import os,sys,json,time,hashlib,traceback,gc,shutil
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1];REP=ROOT/'reproduction';I=REP/'ei_dsmil_patch_interface_20261108'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(I))
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset
from cache_engine import ReplayEngine,exact
START=time.monotonic();READ={};STAGE='sources'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while data:=f.read(8*1024*1024):h.update(data)
    return h.hexdigest()
def read(p):
    p=Path(p);READ[str(p)]=sha(p)
    return json.loads(p.read_text())
def save(n,x):
    with (HERE/n).open('x',encoding='utf-8') as f:json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False)
def arrays(p):
    READ[str(p)]=sha(p)
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def model_state(m):
    h=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()):
        v=v.detach().cpu().contiguous();h.update(k.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def main():
    global STAGE
    assert os.environ.get('EI_USE_SDPA')=='1', 'Original attention backend must be explicitly restored'
    save('export_started.json',dict(pid=os.getpid(),unix=time.time(),scope='Formal TRAIN610 only, frozen MSRA on/off, FP32 CLS/scores/route',training=False))
    pins=read(HERE/'source_pins.json')
    for rel,h in pins['code_SHA256'].items():
        p=ROOT/rel;assert sha(p)==h,rel;READ[str(p)]=h
    source=read(I/'protocol.json');cfg=read(source['configuration']);q=read(source['resume_reference'])
    for path,h in read(I/'input_manifest.json').items():
        assert sha(path)==h,path;READ[path]=h
    assert sha(q['base_checkpoint'])==pins['base_checkpoint_SHA256']==q['base_checkpoint_sha256']
    assert sha(q['current_adapter_reference']['path'])==pins['adapter_SHA256']==q['current_adapter_reference']['sha256']
    READ[q['base_checkpoint']]=q['base_checkpoint_sha256'];READ[q['current_adapter_reference']['path']]=q['current_adapter_reference']['sha256']
    assert shutil.disk_usage(HERE).free>256*1024**2,'Need256MiB free, do not delete historical files'
    torch.manual_seed(0);np.random.seed(0);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available()
    save('export_protocol.json',dict(source=source,source_hashes=READ.copy(),schema='CLS and scores FP32,no FP16 compression or Patch tensors',
        train_records=610,read_splits=['mmc-amd_train_balance'],Test=False,development79=False,
        adapter_bypass='Existing model._smsa_enabled=False',new_module=False,optimizer=False,updates=0,
        baseline_gate='Every historical MSRA-on TRAIN metadata array must reproduce exactly',
        M2_off='Original sorted first OCT in both stages, original direct fusion',
        M2_on='First OCT stage1 unchanged;all candidate postnorm stage2CLS mean plus native median correction',
        no_auto_retry=True))
    from reproduce import seed_all
    from data import build_dataloader
    from reproduction.msra_scale_condition_control_20261031.model_control import build_control
    os.chdir(ROOT);seed_all(0);tp=dict(cfg['training_params']);tp['num_workers']=0
    os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt']
    STAGE='model_load'
    proc=build_control('A_MSRA',tp['net'],tp,False,'mmc',0);assert not hasattr(proc,'opt')
    model=proc.model.cuda().eval().requires_grad_(False)
    bundle=torch.load(q['current_adapter_reference']['path'],map_location='cpu',weights_only=True)
    assert bundle['base_checkpoint_sha256']==q['base_checkpoint_sha256']
    model.smsa_adapters.load_state_dict(bundle['adapter_state'],strict=True)
    before=model_state(model);assert before==source['original_model_state']
    loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_train_balance',cfg['paths']['mapping_path'],False)
    meta=arrays(I/'train_metadata.npz');index={}
    for i,(rid,label) in enumerate(loader.dataset.lst):index.setdefault(rid,i)
    assert len(index)==610 and len(meta['ids'])==610
    indices=[index[str(rid)] for rid in meta['ids']]
    unique=DataLoader(Subset(loader.dataset,indices),batch_size=8,shuffle=False,num_workers=0)
    engine=ReplayEngine(model,None);results={};state_checks={}
    try:
        for on in [True,False]:
            model._smsa_enabled=on;STAGE='MSRA_ON' if on else 'MSRA_OFF'
            data={k:[] for k in ['ids','labels','counts','baseline_logits','native_mean_logits','CFP_logits','OCT_mean_logits','route','native_per_view_OCT_logits','OCT_paths',
                'CFP_CLS','OCT_mean_CLS','OCT_first_CLS','OCT_per_view_CLS','single_logits','single_CFP_logits','single_OCT_logits','single_route','corrected_OCT_logits']}
            offsets=[0];pos=0
            for ids,xs,y in unique:
                first=[]
                def hook(module,args,out):
                    if not first:first.append(tuple(t.detach().clone() if torch.is_tensor(t) else t for t in out))
                handle=model.register_forward_hook(hook)
                try:rows,paths,first_scores=engine.capture(loader,ids,xs)
                finally:handle.remove()
                hf=rows[0]['clsF'];ho=torch.stack([torch.stack([rows[k]['clsO'][j] for k in range(len(pp))]).mean(0) for j,pp in enumerate(paths)])
                out=engine.pooled(hf,ho,rows[0]['normF'],rows[0]['normO'])
                single=engine.pooled(hf,rows[0]['clsO'],rows[0]['normF'],rows[0]['normO'])
                exact(single['mean'],first[0][0],'Original single-image direct model output')
                exact(single['route'],first[0][3],'Original single-image route')
                bags=[torch.stack([rows[k]['scoreO'][j].float() for k in range(len(pp))]) for j,pp in enumerate(paths)]
                corrected=engine.median(out['OCT'],bags)
                median=(torch.stack([out['CFP'].float(),corrected],1)*out['route'].unsqueeze(-1)).sum(1)
                stop=pos+len(ids)
                assert list(ids)==meta['ids'][pos:stop].tolist() and np.array_equal(y.numpy(),meta['labels'][pos:stop])
                data['ids']+=list(ids);data['labels']+=y.tolist();data['counts']+=list(map(len,paths))
                for key,t in [('baseline_logits',median),('native_mean_logits',out['mean']),('CFP_logits',out['CFP']),('OCT_mean_logits',out['OCT']),('route',out['route']),
                    ('CFP_CLS',hf),('OCT_mean_CLS',ho),('OCT_first_CLS',rows[0]['clsO']),('single_logits',single['mean']),
                    ('single_CFP_logits',single['CFP']),('single_OCT_logits',single['OCT']),('single_route',single['route']),('corrected_OCT_logits',corrected)]:
                    data[key].extend(t.detach().float().cpu().numpy())
                for j,pp in enumerate(paths):
                    data['native_per_view_OCT_logits'].extend(bags[j].cpu().numpy());data['OCT_paths'].extend(pp)
                    data['OCT_per_view_CLS'].extend(torch.stack([rows[k]['clsO'][j] for k in range(len(pp))]).float().cpu().numpy())
                    offsets.append(offsets[-1]+len(pp))
                pos=stop
                if pos%40==0 or pos==610:print(json.dumps(dict(stage=STAGE,records=pos,seconds=time.monotonic()-START)),flush=True)
                del rows,first,first_scores,hf,ho,out,single,bags,corrected,median
            result={k:np.asarray(v) for k,v in data.items()};result['offsets']=np.asarray(offsets)
            for key in result:
                if result[key].dtype.kind=='f':result[key]=result[key].astype(np.float32)
            for key in ['ids','labels','counts','offsets','OCT_paths']:assert np.array_equal(result[key],meta[key]),key
            if on:
                for key in meta:assert key in result and np.array_equal(result[key],meta[key]),'Authoritative TRAIN mismatch:'+key
                save('MSRA_on_authority_receipt.json',dict(all610_train_metadata_arrays_exact=True,source_state=before,extra_single_path_exact=True))
            with (HERE/f'{STAGE}_train610.npz').open('xb') as f:np.savez_compressed(f,**result)
            results[STAGE]=dict(path=str(HERE/f'{STAGE}_train610.npz'),SHA256=sha(HERE/f'{STAGE}_train610.npz'),
                records=len(result['ids']),views=int(result['offsets'][-1]),schema={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in result.items()})
            after=model_state(model);assert after==before
            assert all(not m.training for m in model.modules()) and all(not p.requires_grad and p.grad is None for p in model.parameters())
            state_checks[STAGE]=dict(original_parameters_and_buffers_unchanged=True,gradients_None=True)
    finally:engine.close()
    for path,h in READ.items():assert sha(path)==h,path
    save('export_completed.json',dict(state='COMPLETE_FROZEN_UPSTREAM_EXPORT',source_inputs_unchanged=True,
        model_state=before,original_model_checks=state_checks,outputs=results,elapsed_seconds=time.monotonic()-START,
        GPU_name=torch.cuda.get_device_name(0),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        parameter_updates=0,optimizer=0,Test=False,development79=False,no_auto_followup=True))
    print(json.dumps(dict(state='EXPORT_COMPLETE',outputs=results,seconds=time.monotonic()-START)),flush=True)
if __name__=='__main__':
    try:main()
    except Exception:
        save('export_failed.json',dict(stage=STAGE,traceback=traceback.format_exc(),state='STOP_NO_AUTO_RETRY'));raise
