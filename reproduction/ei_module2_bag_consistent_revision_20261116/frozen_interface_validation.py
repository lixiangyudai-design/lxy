"""Frozen engineering replay only: no training, metrics selection or Test."""
from pathlib import Path
import sys,os,time,json,hashlib,copy,subprocess,traceback
os.environ.setdefault('EI_USE_SDPA','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(HERE));sys.path.insert(0,str(ROOT))
import numpy as np
import torch
torch.set_grad_enabled(False)
from bag_data import RecordOCTBags,collate_bags
from bag_forward import BagMeanForward
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def statehash(state):
    h=hashlib.sha256()
    for n,v in sorted(state.items()):
        v=v.detach().cpu().contiguous();h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def save(n,v):
    with (HERE/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def main():
    from data import build_dataloader
    from nets import build_model
    p=read(HERE/'validation_protocol.json');src=ROOT/'reproduction'/p['upstream_run'];start=time.monotonic()
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    for n,h in p['original_source_SHA256'].items():assert sha(ROOT/n)==h,n
    for n,h in p['metadata_SHA256'].items():assert sha(src/n)==h,n
    ref=ROOT/p['reference_relative'];assert sha(ref)==p['reference_SHA256']
    cp=src/'checkpoints/EI/runs_0/best_model.pkl';assert sha(cp)==p['EI_checkpoint_SHA256']
    assert sha(src/'collections/heldout122/anno.txt')==p['heldout_annotation_SHA256']
    with np.load(ref,allow_pickle=False) as a:r={k:a[k] for k in a.files}
    torch.set_num_threads(4);torch.manual_seed(0);np.random.seed(0);torch.cuda.manual_seed_all(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
    cfg=read(src/'configs/EI.json');cfg['paths']['image_root']=read(src/'runtime_verified.json')['image_root'];tp=copy.deepcopy(cfg['training_params']);tp['num_workers']=0
    proc=build_model(tp['net'],tp,False,'mmc',0);ei=proc.model
    w=torch.load(cp,map_location='cpu',weights_only=True);assert statehash(w)==p['EI_state_SHA256'];ei.load_state_dict(w,strict=True);del w
    model=BagMeanForward(ei).cuda().eval().requires_grad_(False);before=statehash(ei.state_dict())
    assert before==p['EI_state_SHA256']
    assert sum(v.numel() for v in model.parameters())==sum(v.numel() for v in ei.parameters())
    original=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'heldout122',str(src/'mapping.json'),False).dataset
    loader=torch.utils.data.DataLoader(RecordOCTBags(original),batch_size=8,shuffle=False,num_workers=0,collate_fn=collate_bags)
    assert [i for i,y in original.lst]==r['ids'].tolist()
    save('validation_started.json',dict(pid=os.getpid(),unix=time.time(),scope='frozen interface equivalence only',training=False,backward=False))
    arrays={};gates=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for mode,key in [('single','A_single'),('mean','B_mean'),('legacy_median_eval_only','C_mean_median')]:
            ids=[];labels=[];values=[];counts=[];at=0
            for batch in loader:
                batch=batch.to('cuda');result=model(batch,mode=mode)
                actual=result[0].float().cpu().numpy();target=r[key][at:at+len(batch.record_ids)]
                assert np.array_equal(actual,target),(mode,at,float(abs(actual-target).max()))
                ids+=list(batch.record_ids);labels+=batch.labels.cpu().tolist();counts+=list(batch.counts);values.extend(actual);at+=len(batch.record_ids)
            assert ids==r['ids'].tolist() and labels==r['labels'].tolist() and counts==r['counts'].tolist()
            arrays[key]=np.asarray(values);gates.append(dict(mode=mode,records=at,ids_labels_counts_exact=True,logits_bitwise_exact=True,max_logits_difference=0))
            print(json.dumps(dict(mode=mode,state='PASS_BITWISE',seconds=time.monotonic()-start)),flush=True)
        arrays.update(ids=np.asarray(ids),labels=np.asarray(labels),counts=np.asarray(counts))
    assert statehash(ei.state_dict())==before
    assert all(not m.training for m in model.modules()) and all(not v.requires_grad and v.grad is None for v in model.parameters())
    assert not ei.first_backbones['1']._forward_pre_hooks and not ei.second_backbones['1'].backbone.norm._forward_hooks
    for n,h in p['original_source_SHA256'].items():assert sha(ROOT/n)==h,n
    assert sha(cp)==p['EI_checkpoint_SHA256'] and sha(ref)==p['reference_SHA256']
    with (HERE/'interface_replay_outputs.npz').open('xb') as f:np.savez_compressed(f,**arrays)
    save('validation_completed.json',dict(state='PASS_ALL_THREE_BITWISE_FROZEN_INTERFACE',gates=gates,output_SHA256=sha(HERE/'interface_replay_outputs.npz'),new_parameters=0,EI_state_before=before,EI_state_after=statehash(ei.state_dict()),source_unchanged=True,temporary_hooks_removed=True,seconds=time.monotonic()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),GPU=torch.cuda.get_device_name(0),optimizer_steps=0,backward_calls=0,Test=False,dev79=False,classification_improvement='NOT_CLAIMED',no_automatic_training=True))
if __name__=='__main__':
    try:main()
    except Exception:
        save(f'FAILED_validation_{time.time_ns()}.json',dict(state='STOP_NO_AUTO_RETRY',traceback=traceback.format_exc()));raise
