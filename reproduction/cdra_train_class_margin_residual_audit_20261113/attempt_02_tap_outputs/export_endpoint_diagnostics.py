"""Frozen cached TRAIN/VAL endpoint arithmetic; no encoder, backward or fitting."""
from pathlib import Path
import hashlib,json,subprocess,time,traceback
import numpy as np
import torch
from cdra_probe_module import TemporaryCDRA
from isolated_readout import FrozenReadout
from median_readout import CenteredMedianEvidence
H=Path(__file__).resolve().parent;ROOT=H.parents[2];R=ROOT/'reproduction';READS={};START=time.monotonic()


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
def state(m):
    return {n:hashlib.sha256(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest() for n,v in m.state_dict().items()}


def main():
    busy=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True)
    assert not busy.stdout.strip(),'GPU occupied; stop without interrupting any job'
    torch.set_num_threads(4);torch.set_grad_enabled(False);torch.manual_seed(0)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    task=R/'cdra_formal_entry_single_screen_20261113';p=read(task/'protocol.json');done=read(task/'completed.json');pins=read(task/'input_SHA256.json')
    protocol=read(H/'protocol.json')
    checkpoints={}
    for step in [0,147]:
        path=task/f'cdra_step{step:04d}.pt';assert sha(mark(path))==pins.get(str(path),done['endpoint_checkpoint_sha256'] if step==147 else sha(path))
        bundle=torch.load(path,map_location='cpu',weights_only=True);assert bundle['step']==step
        assert bundle['base_checkpoint_sha256']==p['base_checkpoint_sha256'] and bundle['MSRA_sha256']==p['adapter_sha256']
        checkpoints[step]=bundle['cdra']
    wpath=ROOT/p['sources']['readout_weights'];assert sha(wpath)==pins[str(wpath)]
    weights=arr(wpath);readout=FrozenReadout(weights,CenteredMedianEvidence()).cuda().eval().requires_grad_(False);before_readout=state(readout)
    outputs={};checks=[]
    for split,expected_records in [('train',610),('val',79)]:
        paths={k:ROOT/p['sources'][split+'_'+k] for k in ['OCT','CFP','baseline']}
        for path in paths.values():assert sha(path)==pins[str(path)]
        oc=arr(paths['OCT']);cf=arr(paths['CFP']);native=arr(paths['baseline'])
        assert len(oc['ids'])==expected_records and len(set(oc['ids']))==expected_records
        for ref in [cf,native]:assert np.array_equal(oc['ids'],ref['ids']) and np.array_equal(oc['labels'],ref['labels'])
        assert np.array_equal(oc['offsets'],native['offsets']) and np.array_equal(np.diff(oc['offsets']),oc['candidate_counts'])
        stage_results=[];new_features={}
        for step in [0,147]:
            op=TemporaryCDRA().cuda().eval().requires_grad_(False);op.load_state_dict(checkpoints[step],strict=True);before=state(op)
            tap={};handles=[]
            if step==147:
                def tap_f(module,args,out):tap['df']=out
                def tap_o(module,args,out):tap['do']=out
                handles=[op.cfp_residual.register_forward_hook(tap_f),op.oct_residual.register_forward_hook(tap_o)]
            values={k:[] for k in ['CFP','OCT','corrected','route','prediction']};flat=[];after_f=[];after_o=[];cancel=[];raw_mean_norm=[];raw_pair_norm=[]
            with torch.inference_mode():
                for start in range(0,expected_records,8):
                    indices=list(range(start,min(start+8,expected_records)))
                    f=torch.from_numpy(cf['cfp'][indices].copy()).float().cuda()
                    bags=[torch.from_numpy(oc['features'][oc['offsets'][i]:oc['offsets'][i+1]].copy()).float().cuda() for i in indices]
                    o=f.new_zeros((len(indices),max(map(len,bags)),768));mask=torch.zeros(o.shape[:2],device='cuda',dtype=torch.bool)
                    for j,b in enumerate(bags):o[j,:len(b)]=b;mask[j,:len(b)]=True
                    nf,no=op(f,o,mask)
                    if step==0:assert torch.equal(nf,f) and torch.equal(no,o)
                    out=readout(nf,no,mask,native_bf16=True)
                    for key in values:values[key].append(out[key].float().cpu().numpy())
                    flat.extend([v.float().cpu().numpy() for v in out['per_image_scores']])
                    if step==147:
                        record,inst=mask.nonzero(as_tuple=True)
                        # Observe the actual forward outputs; never rerun the
                        # shared MLP or a second atomic index_add reduction.
                        df=tap['df'];do=tap['do']
                        assert torch.equal(o[record,inst]+do,no[record,inst])
                        after_f.extend(nf.cpu().numpy())
                        for j,m in enumerate(mask):
                            after_o.extend(no[j,m].cpu().numpy());part=df[record==j];mean_norm=float(part.norm(dim=1).mean());aggregate=float(part.mean(0).norm())
                            raw_pair_norm.append(mean_norm);raw_mean_norm.append(aggregate);cancel.append(aggregate/mean_norm if mean_norm>0 else 0.0)
            for handle in handles:handle.remove()
            result={k:np.concatenate(v) for k,v in values.items()};result['per_image']=np.concatenate(flat)
            assert all(np.isfinite(v).all() for v in result.values())
            if step==0:
                for key,refkey in [('CFP','CFP_logits'),('OCT','OCT_mean_logits'),('route','route'),('prediction','baseline_logits'),('per_image','native_per_view_OCT_logits')]:
                    assert np.array_equal(result[key],native[refkey]),split+'/'+key
            if split=='val':
                saved=arr(task/f'validation_step{step:04d}.npz');assert np.array_equal(result['prediction'],saved['logits'])
            assert state(op)==before and all(v.grad is None and not v.requires_grad for v in op.parameters())
            stage_results.append(result)
            if step==147:new_features=dict(new_f=np.asarray(after_f,dtype=np.float32),new_o=np.asarray(after_o,dtype=np.float32),
                 CFP_pair_residual_mean_norm=np.asarray(raw_pair_norm),CFP_aggregate_raw_residual_norm=np.asarray(raw_mean_norm),CFP_residual_cancellation_ratio=np.asarray(cancel))
            checks.append(dict(split=split,step=step,records=expected_records,baseline_exact=step==0,val_saved_endpoint_exact=split=='val',frozen_parameters_unchanged=True))
        outpath=H/f'{split}_endpoint_diagnostics.npz'
        with outpath.open('xb') as f:
            np.savez_compressed(f,ids=oc['ids'],labels=oc['labels'],counts=oc['candidate_counts'],offsets=oc['offsets'],steps=np.asarray([0,147]),
                **{k:np.stack([v[k] for v in stage_results]) for k in stage_results[0]},**new_features)
        outputs[split]=dict(path=outpath.name,sha256=sha(outpath),bytes=outpath.stat().st_size,records=expected_records)
    assert state(readout)==before_readout and all(v.grad is None and not v.requires_grad for v in readout.parameters())
    assert all(sha(Path(path))==digest for path,digest in READS.items())
    # Limited cache inventory only; never recurse into images or Test.
    inventory={}
    for rel in ['cdra_formal_entry_single_screen_20261113','lmf_integration_zero_train_20261104','cmsa_frozen_gradient_precheck_20261105','ei_dsmil_patch_interface_20261108']:
        folder=R/rel
        inventory[rel]=[x.name for x in folder.iterdir() if x.is_file() and x.suffix in ['.npz','.npy'] and 'test' not in x.name.lower()] if folder.exists() else []
    save('endpoint_export_receipt.json',dict(status='PASS',checks=checks,outputs=outputs,source_SHA256=READS,
         protected_input_files_unchanged=True,all_loaded_parameters_unchanged=True,gradient_enabled=False,optimizer_instances=0,parameter_updates=0,
         encoder_forward_calls=0,no_raw_images=True,no_Test=True,INT_remote_bounded_inventory=inventory,
         INT_vectors_exported=False,elapsed_seconds=time.monotonic()-START,torch_version=torch.__version__,device=torch.cuda.get_device_name(0)))
    print(json.dumps(dict(status='PASS',outputs=outputs,seconds=time.monotonic()-START)),flush=True)


if __name__=='__main__':
    try:main()
    except Exception as e:
        save('failed_export.json',dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),parameter_updates=0,auto_retry=False));raise
