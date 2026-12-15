"""Frozen native-BF16 export of new upstream390, to this isolated system-disk dir."""
from pathlib import Path
import sys,os,json,hashlib,time,copy,traceback
os.environ.setdefault('EI_USE_SDPA','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent
ROOT=Path('/root/autodl-tmp/ei_reproduction_20261017/code')
S=ROOT/'reproduction/ei_correction_calibration_protocol_20261118'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(S))
from run_chain import read,sha,state_hash,seed,config,checkpoint
def save(name,value):
    with (H/name).open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def emit(value):print(json.dumps(value,ensure_ascii=True),flush=True)
def verify():
    lock=read(S/'execution_lock.json')
    for rel,digest in lock['source_SHA256'].items():assert sha(ROOT/rel)==digest,rel
    needed=['run_chain.py','export_calibration.py','split_execution.json','known_duplicates.json','mapping.json','configs/CFP.json','configs/OCT.json','configs/EI.json','collections/upstream_unique/anno.txt']
    hashes={str(ROOT/rel):sha(ROOT/rel) for rel in lock['source_SHA256']}
    for rel in needed:
        assert sha(S/rel)==lock['payload_SHA256'][rel],rel
        hashes[str(S/rel)]=sha(S/rel)
    cp=checkpoint('EI');receipt=read(S/'stages/EI/completed.json');p=read(H/'protocol_locked.json')
    assert sha(cp)==receipt['checkpoint_SHA256']==p['checkpoint_SHA256']
    assert receipt['unique_seen']==390 and not receipt['calibration_seen'] and not receipt['development_seen'] and not receipt['Test']
    assert sha(S/'split_execution.json')==p['source_split_SHA256']
    assert sha(S/'collections/upstream_unique/anno.txt')==p['train_unique_annotation_SHA256']
    hashes[str(cp)]=receipt['checkpoint_SHA256']
    return hashes,receipt

def main():
    import torch,numpy as np,subprocess,shutil
    from data import build_dataloader
    from nets import build_model
    sys.path.insert(0,str(ROOT/'reproduction/ei_dsmil_patch_interface_20261108'))
    from integration_helpers import controlled_readout,frozen_forward,collect_bags
    start=time.monotonic();seed()
    assert not (H/'train390_outputs.npz').exists() and not (H/'export_started.json').exists()
    assert shutil.disk_usage(H).free>512*1024**2
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader'],text=True).strip()
    assert not apps,('GPU occupied; no automatic competing inference',apps)
    hashes,receipt=verify();split=read(S/'split_execution.json');allowed=set(split['upstream_ids'])
    runtime=read(S/'runtime_verified.json');cfg=config('EI',runtime);tp=copy.deepcopy(cfg['training_params']);tp['num_workers']=0
    loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'upstream_unique',str(S/'mapping.json'),False)
    assert len(loader.dataset)==390 and not loader.dataset.train
    assert [r for r,c in loader.dataset.lst]==split['upstream_ids']
    assert not allowed&set(split['calibration_ids']+split['development_ids']+split['quarantine_ids'])
    proc=build_model(tp['net'],tp,False,'mmc',0);model=proc.model
    model.load_state_dict(torch.load(checkpoint('EI'),map_location='cpu',weights_only=True),strict=True)
    assert not hasattr(model,'smsa_adapters')
    model.cuda().eval().requires_grad_(False);before=state_hash(model)
    assert before==receipt['final_state_SHA256']==read(H/'protocol_locked.json')['state_SHA256']
    save('export_started.json',dict(pid=os.getpid(),time_unix=time.time(),source_checkpoint_SHA256=receipt['checkpoint_SHA256'],records=390,original_model_updates=False))
    torch.cuda.reset_peak_memory_stats()
    data={k:[] for k in ['ids','labels','counts','single','mean','CFP','OCT_mean','route','CFP_CLS','OCT_mean_CLS']}
    with torch.inference_mode(),controlled_readout(model) as ctx:
        for ids,xs,y in loader:
            assert set(ids)<=allowed
            x={k:v.float().contiguous().cuda() for k,v in xs.items()}
            base,mean,bags,firstcls,prompts=collect_bags(model,loader,ids,x,ctx)
            if not data['ids']:
                ctx.update(override=None,anchor=None,cls={},prompts={},route_input=None)
                with torch.autocast('cuda',dtype=torch.bfloat16):direct=model(x)
                assert torch.equal(direct[0],base[0]) and torch.equal(direct[3],base[3])
                assert all(torch.equal(direct[2][k],base[2][k]) for k in [0,1])
            pooled=torch.stack([bag.mean(0) for bag in bags])
            # collect_bags has already checked anchored INT, fixed CFP and original mean-head interfaces.
            for i,bag in enumerate(bags):
                if len(bag)==1:assert torch.equal(base[0][i],mean[0][i])
            data['ids'].extend(ids);data['labels'].extend(y.tolist());data['counts'].extend(len(b) for b in bags)
            for key,value in [('single',base[0]),('mean',mean[0]),('CFP',mean[2][0]),('OCT_mean',mean[2][1]),('route',mean[3]),('CFP_CLS',firstcls['0']),('OCT_mean_CLS',pooled)]:
                data[key].extend(value.float().cpu().numpy())
            emit(dict(stage='frozen_train390_export',records=len(data['ids']),seconds=time.monotonic()-start))
    z={k:np.asarray(v) for k,v in data.items()}
    assert z['ids'].tolist()==split['upstream_ids'] and len(set(z['ids']))==390
    assert z['CFP_CLS'].shape==z['OCT_mean_CLS'].shape==(390,768)
    assert all(np.isfinite(v).all() for v in z.values() if v.dtype.kind=='f')
    reconstructed=z['CFP']*z['route'][:,0,None]+z['OCT_mean']*z['route'][:,1,None]
    assert np.array_equal(reconstructed,z['mean'])
    assert state_hash(model)==before and all(not m.training for m in model.modules())
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    hashes_after,receipt_after=verify();assert hashes_after==hashes
    with (H/'train390_outputs.npz').open('xb') as f:np.savez_compressed(f,**z)
    save('export_completed.json',dict(status='COMPLETE_FROZEN_TRAIN390_EXPORT',N=390,
        train_IDs_SHA256=hashlib.sha256('\n'.join(z['ids']).encode()).hexdigest(),
        class_counts=np.bincount(z['labels'],minlength=4).tolist(),all_candidate_OCT_count=int(z['counts'].sum()),
        checkpoint_SHA256=receipt['checkpoint_SHA256'],state_SHA256=before,inputs_SHA256=hashes,original_parameters_and_buffers_unchanged=True,
        original_gradients_none=True,all_eval=True,native_fusion_bitwise_equal=True,
        precision='CUDA BF16 native model; exported scores and CLS cast to float32',GPU=torch.cuda.get_device_name(0),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-start,
        cache_SHA256=sha(H/'train390_outputs.npz'),calibration_run=False,development_run=False,Test=False))
    emit(dict(status='COMPLETE_STOPPED',seconds=time.monotonic()-start))

if __name__=='__main__':
    try:main()
    except Exception:
        save('export_failed.json',dict(traceback=traceback.format_exc(),no_automatic_retry=True));raise
