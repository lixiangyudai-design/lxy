"""Reconstruct missing branch scores from frozen cached CLS; no encoder or fitting."""
from pathlib import Path
import hashlib,json,subprocess,time,traceback
import numpy as np
import torch
from cdra_probe_module import TemporaryCDRA
from isolated_readout import FrozenReadout
from median_readout import CenteredMedianEvidence
H=Path(__file__).resolve().parent;ROOT=H.parents[1];R=ROOT/'reproduction'
START=time.monotonic();READS={}


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()


def mark(p):READS[str(p)]=sha(p);return p
def read(p):return json.loads(mark(p).read_text(encoding='utf-8-sig'))
def arr(p):
    with np.load(mark(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,x):
    with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,indent=2,allow_nan=False)
def state(module):
    return {n:hashlib.sha256(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest() for n,t in module.state_dict().items()}


def main():
    busy=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True)
    assert not busy.stdout.strip(),'GPU occupied; stop without interrupting jobs'
    torch.set_num_threads(4);torch.set_grad_enabled(False);torch.manual_seed(0)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    task=R/'cdra_formal_entry_single_screen_20261113'
    protocol=read(task/'protocol.json');completed=read(task/'completed.json');pins=read(task/'input_SHA256.json')
    paths={k:ROOT/protocol['sources'][k] for k in ['val_OCT','val_CFP','val_baseline','readout_weights']}
    for path in paths.values():assert sha(path)==pins[str(path)]
    oc=arr(paths['val_OCT']);cf=arr(paths['val_CFP']);native=arr(paths['val_baseline']);weights=arr(paths['readout_weights'])
    original={s:arr(task/f'validation_step{s:04d}.npz') for s in [0,147]}
    assert len(oc['ids'])==79
    for source in [cf,native,*original.values()]:
        assert np.array_equal(oc['ids'],source['ids']) and np.array_equal(oc['labels'],source['labels'])
    assert np.array_equal(np.diff(oc['offsets']),oc['candidate_counts']) and np.array_equal(oc['offsets'],native['offsets'])
    readout=FrozenReadout(weights,CenteredMedianEvidence()).cuda().eval().requires_grad_(False)
    frozen_before=state(readout);stored={};checks=[]
    for step in [0,147]:
        ckpt=mark(task/f'cdra_step{step:04d}.pt')
        if step==147:assert sha(ckpt)==completed['endpoint_checkpoint_sha256']
        bundle=torch.load(ckpt,map_location='cpu',weights_only=True)
        op=TemporaryCDRA().cuda().eval().requires_grad_(False);op.load_state_dict(bundle['cdra'],strict=True)
        before=state(op);values={k:[] for k in ['CFP','OCT','corrected','route','prediction']};flat=[]
        with torch.inference_mode():
            for start in range(0,79,8):
                indices=list(range(start,min(start+8,79)))
                f=torch.from_numpy(cf['cfp'][indices].copy()).float().cuda()
                bags=[torch.from_numpy(oc['features'][oc['offsets'][i]:oc['offsets'][i+1]].copy()).float().cuda() for i in indices]
                o=f.new_zeros((len(indices),max(map(len,bags)),768));mask=torch.zeros(o.shape[:2],device='cuda',dtype=torch.bool)
                for j,b in enumerate(bags):o[j,:len(b)]=b;mask[j,:len(b)]=True
                new_f,new_o=op(f,o,mask)
                out=readout(new_f,new_o,mask,native_bf16=True)
                assert all(not x.requires_grad and torch.isfinite(x).all() for x in out.values() if isinstance(x,torch.Tensor))
                for k in values:values[k].append(out[k].float().cpu().numpy())
                flat.extend([bag.float().cpu().numpy() for bag in out['per_image_scores']])
        result={k:np.concatenate(v) for k,v in values.items()};result['per_image']=np.concatenate(flat)
        exact=bool(np.array_equal(result['prediction'],original[step]['logits']))
        assert exact,'Replayed fused logits differ; do not interpret branches'
        if step==0:
            for key,reference in [('CFP','CFP_logits'),('OCT','OCT_mean_logits'),('route','route'),('per_image','native_per_view_OCT_logits')]:
                assert np.array_equal(result[key],native[reference]),key
        assert state(op)==before and all(p.grad is None and not p.requires_grad for p in op.parameters())
        stored[step]=result;checks.append(dict(step=step,all79_fused_logits_exact=True,max_abs=0,all_loaded_parameters_unchanged=True))
    assert state(readout)==frozen_before and all(p.grad is None and not p.requires_grad for p in readout.parameters())
    assert all(sha(Path(p))==s for p,s in READS.items())
    with (H/'branch_scores_replayed.npz').open('xb') as f:
        np.savez_compressed(f,ids=oc['ids'],labels=oc['labels'],counts=oc['candidate_counts'],offsets=oc['offsets'],
            steps=np.asarray([0,147]),**{k:np.stack([stored[s][k] for s in [0,147]]) for k in stored[0]})
    save('readout_replay_receipt.json',dict(status='EXACT_FROZEN_REPLAY_PASS',checks=checks,scope='cached CLS+fixed CDRA+original six head/router tensors only',
        classification_source='original saved79 logits retained as authority; branches newly derived and equality-qualified',
        source_SHA256=READS,output_sha256=sha(H/'branch_scores_replayed.npz'),gradient_enabled=False,
        optimizer_instances=0,parameter_updates=0,encoder_forward_calls=0,no_raw_images=True,no_Test=True,
        torch_version=torch.__version__,device=torch.cuda.get_device_name(0),elapsed_seconds=time.monotonic()-START))
    print(json.dumps(dict(status='PASS',zip_candidate='branch_scores_replayed.npz',seconds=time.monotonic()-START)),flush=True)


if __name__=='__main__':
    try:main()
    except Exception as e:
        save('failed_replay.json',dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),parameter_updates=0));raise
