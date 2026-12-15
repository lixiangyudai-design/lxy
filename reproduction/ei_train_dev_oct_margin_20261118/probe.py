"""Only missing fit488 frozen means; existing dev122 outputs are reused."""
from pathlib import Path
import os,sys,json,time,hashlib,subprocess,gc,traceback
os.environ.setdefault('EI_USE_SDPA','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'reproduction/ei_full_single_multi_cross_eval_20261117')]
from frozen_cross_eval import statehash,sha,arrays,TrainableBagForward,RecordOCTBags,collate_bags
import numpy as np
import torch
from torch.nn import functional as F
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(n,z):
    with (HERE/n).open('x',encoding='utf-8') as f:json.dump(z,f,ensure_ascii=False,indent=2)
def main():
    t=time.monotonic();save('started.json',dict(pid=os.getpid(),unix=time.time(),updates=0))
    p=read(HERE/'protocol.json')
    for n,h in p['inputs'].items():assert sha(ROOT/n)==h,n
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),'GPU occupied'
    torch.set_num_threads(4);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
    from data import build_dataloader
    from nets import build_model
    up=ROOT/'reproduction/ei_upstream_excluded_single_chain_20261116_posix_verified'
    run=ROOT/'reproduction/ei_full_single_multi_matched_training_20261117'
    cfg=read(up/'configs/EI.json');cfg['paths']['image_root']=read(up/'runtime_verified.json')['image_root']
    base=build_dataloader(cfg['paths'],cfg['training_params'],cfg['augmentation_params'],'fit_unique',str(up/'mapping.json'),False).dataset
    split=read(up/'split_locked.json')
    assert len(base)==488 and len(set(r for r,y in base.lst))==488
    assert [r for r,y in base.lst]==split['fit_ids'] and not(set(split['fit_ids'])&set(split['holdout_ids']))
    loader=torch.utils.data.DataLoader(RecordOCTBags(base),batch_size=8,shuffle=False,num_workers=0,collate_fn=collate_bags)
    old=torch.load(run/'S_SINGLE/endpoint1911_delta.pt',map_location='cpu',weights_only=True)['state']
    oldw=old['second_backbones.1.fc.weight'].cuda();oldb=old['second_backbones.1.fc.bias'].cuda();del old
    proofs=[]
    for arm in ['S_SINGLE','M_MEAN']:
        cp=run/arm/'endpoint1911_delta.pt';rec=read(run/arm/'completed.json');assert sha(cp)==rec['checkpoint_SHA256']
        packed=torch.load(cp,map_location='cpu',weights_only=True)
        ref=ROOT/packed['reference_relative'];assert sha(ref)==packed['reference_SHA256']
        state=torch.load(ref,map_location='cpu',weights_only=True);state.update(packed['state'])
        assert statehash(state)==rec['final_state_SHA256']
        proc=build_model(cfg['training_params']['net'],cfg['training_params'],False,'mmc',0);model=proc.model
        model.load_state_dict(state,strict=True);del state,packed
        model.requires_grad_(False).cuda().eval();wrapper=TrainableBagForward(model,False).eval()
        data={};ids=[];labels=[];counts=[]
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for batch in loader:
                batch=batch.to('cuda');out,d=wrapper(batch,'mean',True)
                fixed=F.linear(d['pooled_OCT_CLS'],oldw,oldb)
                for k,v in dict(fused=out[0],OCT=out[2][1],CFP=out[2][0],route=out[3],fixed_head_OCT=fixed,OCT_CLS=d['pooled_OCT_CLS']).items():data.setdefault(k,[]).append(v.float().cpu().numpy())
                ids.extend(batch.record_ids);labels.extend(batch.labels.cpu().tolist());counts.extend(batch.counts)
        assert ids==split['fit_ids'] and len(ids)==488
        z={k:np.concatenate(v) for k,v in data.items()};z.update(ids=np.asarray(ids),labels=np.asarray(labels),OCT_counts=np.asarray(counts))
        assert np.bincount(z['labels'],minlength=4).tolist()==[124,15,115,234]
        assert all(np.isfinite(v).all() for v in z.values() if v.dtype.kind=='f')
        if arm=='S_SINGLE':assert np.array_equal(z['OCT'],z['fixed_head_OCT'])
        assert statehash(model.state_dict())==rec['final_state_SHA256']
        assert all(not v.requires_grad and v.grad is None for v in model.parameters())
        assert all(not m.training for m in model.modules())
        with (HERE/(arm+'.npz')).open('xb') as f:np.savez_compressed(f,**z)
        proofs.append(dict(arm=arm,N=488,state_unchanged=True,output_SHA256=sha(HERE/(arm+'.npz'))))
        print(json.dumps(proofs[-1]),flush=True)
        del wrapper,model,proc,data,z;gc.collect();torch.cuda.empty_cache()
    for n,h in p['inputs'].items():assert sha(ROOT/n)==h,n
    save('completed.json',dict(status='PASS_FIT488_FROZEN_ONLY',proofs=proofs,updates=0,backward=False,optimizer_created=False,Test=False,dev_forward=False,elapsed_seconds=time.monotonic()-t,no_automatic_training=True))
if __name__=='__main__':
    try:main()
    except Exception:
        save('FAILED.json',dict(status='STOP_NO_RETRY',traceback=traceback.format_exc()));raise
