"""Fixed 2x2 diagnostic: saved weights, two evaluation modes, no training."""
from pathlib import Path
import os,sys,json,time,hashlib,random,subprocess,traceback,gc
os.environ.setdefault('EI_USE_SDPA','1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'reproduction/ei_full_single_multi_zero_update_20261117'),
             str(ROOT/'reproduction/ei_module2_bag_consistent_revision_20261116'),
             str(ROOT/'reproduction/demo_metric_audit_20261022')]
import numpy as np
import torch
from bag_data import RecordOCTBags,collate_bags
from trainable_bag_forward import TrainableBagForward
from single_label_metrics import evaluate,CLASS_NAMES

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(name,z):
    with (HERE/name).open('x',encoding='utf-8') as f:json.dump(z,f,ensure_ascii=False,indent=2,allow_nan=False)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def statehash(state):
    h=hashlib.sha256()
    for n,v in sorted(state.items()):
        v=v.detach().cpu().contiguous();h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode())
        h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def arrays(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def emit(x):print(json.dumps(x,ensure_ascii=True,allow_nan=False),flush=True)
def verify(p):
    for n,h in p['input_SHA256'].items():assert sha(ROOT/n)==h,n
    for n,h in p['new_code_SHA256'].items():assert sha(HERE/n)==h,n


def main():
    started=time.monotonic()
    save('started.json',dict(pid=os.getpid(),unix=time.time(),scope='FROZEN_2X2_ONLY'))
    p=read(HERE/'protocol_locked.json');verify(p)
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),'GPU occupied'
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(4);random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
    run=ROOT/'reproduction/ei_full_single_multi_matched_training_20261117'
    upstream=ROOT/'reproduction/ei_upstream_excluded_single_chain_20261116_posix_verified'
    cfg=read(upstream/'configs/EI.json');cfg['paths']['image_root']=read(upstream/'runtime_verified.json')['image_root']
    init=read(upstream/'stages/EI/initialization.json');allowed=set(init['trainable_names'])
    from data import build_dataloader
    from nets import build_model
    base=build_dataloader(cfg['paths'],cfg['training_params'],cfg['augmentation_params'],'heldout122',str(upstream/'mapping.json'),False).dataset
    assert len(base)==122
    expected=[line.split('\t') for line in (upstream/'collections/heldout122/anno.txt').read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    assert base.lst==[tuple(v) for v in expected] or [list(v) for v in base.lst]==expected
    counts=np.asarray([len(v[0].split(',')[1].split()) for v in expected],dtype=np.int64)
    assert int((counts==1).sum())==67 and int((counts>1).sum())==55
    loader=torch.utils.data.DataLoader(RecordOCTBags(base),batch_size=8,shuffle=False,num_workers=0,
         collate_fn=collate_bags,generator=torch.Generator().manual_seed(0))
    results={};proofs=[]
    for arm,diagonal,cross in [('S_SINGLE','single','mean'),('M_MEAN','mean','single')]:
        receipt=read(run/arm/'completed.json');delta=torch.load(run/arm/'endpoint1911_delta.pt',map_location='cpu',weights_only=True)
        assert set(delta['state'])==allowed and delta['updates']==1911
        reference=ROOT/delta['reference_relative']
        assert sha(reference)==delta['reference_SHA256']
        state=torch.load(reference,map_location='cpu',weights_only=True)
        assert statehash({n:v for n,v in state.items() if n not in allowed})==receipt['frozen_SHA256']
        state.update(delta['state']);assert statehash(state)==receipt['final_state_SHA256']
        proc=build_model(cfg['training_params']['net'],cfg['training_params'],False,'mmc',0);model=proc.model
        model.load_state_dict(state,strict=True);del state,delta
        model.requires_grad_(False).cuda().eval();wrapper=TrainableBagForward(model,False).eval()
        assert all(not m.training for m in model.modules()) and all(not t.requires_grad for t in model.parameters())
        before=statehash(model.state_dict());assert before==receipt['final_state_SHA256']
        existing=arrays(run/arm/'heldout_step1911.npz');own={}
        for mode in [diagonal,cross]:
            values={k:[] for k in ['fused','CFP','OCT','route','CFP_CLS','OCT_CLS','INT_to_CFP','INT_to_OCT']}
            ids=[];labels=[];ts=time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                for batch in loader:
                    b=batch.to('cuda');out,d=wrapper(b,mode,True)
                    for k,v in dict(fused=out[0],CFP=out[2][0],OCT=out[2][1],route=out[3],CFP_CLS=d['CFP_CLS'],
                         OCT_CLS=d['pooled_OCT_CLS'],INT_to_CFP=d['INT_prompts'][0],INT_to_OCT=d['INT_prompts'][1]).items():values[k].append(v.float().cpu().numpy())
                    ids.extend(b.record_ids);labels.extend(b.labels.cpu().tolist())
                    del out,d,b
            actual={k:np.concatenate(v) for k,v in values.items()};actual.update(ids=np.asarray(ids),labels=np.asarray(labels,dtype=np.int64),OCT_counts=counts)
            assert actual['ids'].tolist()==[r[0] for r in expected]
            assert np.array_equal(actual['ids'],existing['ids']) and np.array_equal(actual['labels'],existing['labels'])
            assert all(np.isfinite(v).all() for v in actual.values() if v.dtype.kind=='f')
            if mode==diagonal:
                errors={k:float(np.abs(actual[k]-existing[k]).max()) for k in ['fused','CFP','OCT','route']}
                assert all(np.array_equal(actual[k],existing[k]) for k in errors),('DIAGONAL_REPLAY_FAILED',arm,errors)
                proof=dict(arm=arm,diagonal_mode=mode,status='PASS_BITWISE',max_differences=errors)
                save(f'{arm}_diagonal_replay.json',proof);proofs.append(proof)
            else:
                for k in ['CFP','CFP_CLS','INT_to_CFP','INT_to_OCT']:
                    assert np.array_equal(actual[k],own[diagonal][k]),('FIXED_CONTEXT_CHANGED',arm,k)
                for k in ['fused','CFP','OCT','route','OCT_CLS']:
                    assert np.array_equal(actual[k][counts==1],own[diagonal][k][counts==1]),('K1_NOT_IDENTITY',arm,k)
            key=f'{arm}__{mode}'
            with (HERE/f'{key}.npz').open('xb') as f:np.savez_compressed(f,**actual)
            met=evaluate(actual['fused'],actual['labels'])['metrics']['softmax']
            result=dict(arm=arm,eval_mode=mode,correct=int((actual['fused'].argmax(1)==actual['labels']).sum()),N=122,
                 metrics=met,class_order=list(CLASS_NAMES),seconds=time.monotonic()-ts,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                 output_SHA256=sha(HERE/f'{key}.npz'),new_missing_cell=mode==cross)
            save(f'{key}.json',result);results[key]=result;own[mode]=actual
            emit(dict(cell=key,correct=result['correct'],mAP=met['mAP'],F1=met['F1'],seconds=result['seconds']))
        assert statehash(model.state_dict())==before,'MODEL_STATE_CHANGED'
        assert all(t.grad is None and not t.requires_grad for t in model.parameters())
        assert all(not m.training for m in model.modules())
        del wrapper,model,proc,own;gc.collect();torch.cuda.empty_cache()
    verify(p)
    save('completed.json',dict(status='PASS_FROZEN_CROSS_EVALUATION',cells=results,diagonal_replay=proofs,
        single_OCT_identity_records_each_model=67,multi_OCT_records=55,model_states_unchanged=True,input_hashes_unchanged=True,
        optimizer_created=False,backward=False,parameter_updates=0,Test=False,development79=False,
        evaluated_dataset='heldout122 repeated development',patient_independence='UNKNOWN',seconds=time.monotonic()-started,
        no_checkpoint_selection=True,no_automatic_followup=True))
    emit(dict(status='COMPLETE_NO_TRAINING',seconds=time.monotonic()-started))


if __name__=='__main__':
    try:main()
    except Exception:
        save(f'FAILED_{time.time_ns()}.json',dict(status='STOP_NO_AUTO_RETRY',traceback=traceback.format_exc(),parameter_updates=0))
        raise
