"""Fixed A/B/C frozen heldout122 forward. No adapter, training or Test access."""
from pathlib import Path
import os,sys,json,hashlib,time,copy,traceback,subprocess
os.environ.setdefault('EI_USE_SDPA','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
torch.set_grad_enabled(False)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(name,obj):
    with (HERE/name).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def statehash(state):
    h=hashlib.sha256()
    for n,v in sorted(state.items()):
        v=v.detach().cpu().contiguous();h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def arrayssave(name,z):
    assert all(np.isfinite(v).all() for v in z.values() if v.dtype.kind=='f')
    with (HERE/name).open('xb') as f:np.savez_compressed(f,**z)

def main():
    from data import build_dataloader
    from data.dataset import read_rgb_image
    from nets import build_model
    sys.path.insert(0,str(ROOT/'reproduction/ei_dsmil_patch_interface_20261108'))
    from integration_helpers import controlled_readout,frozen_forward
    from median_readout import CenteredMedianEvidence
    p=read(HERE/'protocol_locked.json');src=ROOT/'reproduction'/p['upstream_run'];started=time.monotonic()
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),'GPU occupied; stop'
    for name,h in p['source_code_SHA256'].items():assert sha(ROOT/name)==h,name
    for name,h in p['metadata_SHA256'].items():assert sha(src/name)==h,name
    assert sha(src/'collections/heldout122/anno.txt')==p['heldout_annotation_SHA256']
    ref=Path(p['server_reference']);assert sha(ref)==p['reference_SHA256']
    cp=src/p['checkpoint_relative'];assert sha(cp)==p['EI_checkpoint_SHA256']
    with np.load(ref,allow_pickle=False) as a:r={k:a[k].copy() for k in a.files}
    split=read(src/'split_locked.json');assert r['ids'].tolist()==split['holdout_ids']
    torch.set_num_threads(4);torch.manual_seed(p['seed']);np.random.seed(p['seed']);torch.cuda.manual_seed_all(p['seed'])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
    cfg=read(src/'configs/EI.json');cfg['paths']['image_root']=read(src/'runtime_verified.json')['image_root'];tp=copy.deepcopy(cfg['training_params']);tp['num_workers']=0
    assert tp['batch_size']==8
    save('started.json',dict(pid=os.getpid(),unix=time.time(),conditions=['A_single','B_mean','C_mean_median'],training=False,Test=False,dev79=False))
    proc=build_model(tp['net'],tp,False,'mmc',0);model=proc.model
    assert not hasattr(model,'smsa_adapters')
    weights=torch.load(cp,map_location='cpu',weights_only=True);assert statehash(weights)==p['EI_state_SHA256'];model.load_state_dict(weights,strict=True);del weights
    model.cuda().eval().requires_grad_(False);assert statehash(model.state_dict())==p['EI_state_SHA256']
    corrector=CenteredMedianEvidence().cuda().eval();assert not list(corrector.parameters())
    loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'heldout122',str(src/'mapping.json'),False)
    assert [i for i,y in loader.dataset.lst]==split['holdout_ids'] and not(set(split['fit_ids'])&set(split['holdout_ids']))
    assert read(src/'mapping.json')==dict(zip(p['class_order'],range(4)))
    # First full pass: all original EI outputs must reproduce before B/C run.
    a_data={'ids':[],'labels':[],'A_single':[],'A_CFP':[],'A_OCT':[],'A_route':[],'A_CFP_CLS':[],'A_OCT_CLS':[]}
    with torch.inference_mode(),controlled_readout(model) as ctx:
        for ids,xs,y in loader:
            x={k:v.float().contiguous().cuda() for k,v in xs.items()};out,cls,pr=frozen_forward(model,x,ctx)
            a_data['ids']+=list(ids);a_data['labels']+=y.tolist()
            for name,val in dict(A_single=out[0],A_CFP=out[2][0],A_OCT=out[2][1],A_route=out[3],A_CFP_CLS=cls['0'],A_OCT_CLS=cls['1']).items():a_data[name].extend(val.float().cpu().numpy())
        aa={k:np.asarray(v) for k,v in a_data.items()}
        assert np.array_equal(aa['ids'],r['ids']) and np.array_equal(aa['labels'],r['labels'])
        for key,reference in [('A_single','EI_fused'),('A_CFP','EI_CFP'),('A_OCT','EI_OCT'),('A_route','EI_route'),('A_CFP_CLS','EI_CFP_CLS'),('A_OCT_CLS','EI_OCT_CLS')]:
            assert np.array_equal(aa[key],r[reference]),('A_STOP_BITWISE_MISMATCH',key)
        arrayssave('A_baseline_reproduced.npz',aa)
        save('A_gate_passed.json',dict(state='PASS_BITWISE',records=122,max_logits_difference=0,all_ids_labels_branch_scores_routes_CLS_exact=True,MSRA_instantiated=False,seconds=time.monotonic()-started))
        print(json.dumps(dict(state='A_GATE_PASS_BITWISE',seconds=time.monotonic()-started)),flush=True)
        z={k:v.copy() for k,v in aa.items()};extra_arrays={};offsets=[0];paths_flat=[];counts=[];checks=[];done=0
        for ids,xs,y in loader:
            x={k:v.float().contiguous().cuda() for k,v in xs.items()};base,c0,prompts=frozen_forward(model,x,ctx)
            assert np.array_equal(base[0].float().cpu().numpy(),aa['A_single'][done:done+len(ids)])
            paths=[sorted(rid.split(',')[1].split()) for rid in ids]
            bags=[[c0['1'][i].clone()] for i in range(len(ids))];scores=[[base[2][1][i].float().clone()] for i in range(len(ids))]
            for slot in range(1,max(map(len,paths))):
                ims=[loader.dataset.aug_img(read_rgb_image(Path(loader.dataset.img_root)/(group[slot] if slot<len(group) else group[0])),1)[None] for group in paths]
                view=torch.from_numpy(np.stack(ims)).float().contiguous().cuda();assert view.stride()==x[1].stride()
                ext,cls,pr=frozen_forward(model,{0:x[0],1:view},ctx,anchor=x[1])
                assert torch.equal(ext[2][0],base[2][0]) and torch.equal(cls['0'],c0['0'])
                assert all(torch.equal(pr[k],prompts[k]) for k in pr) and all(torch.equal(ext[1][m],base[1][m]) for m in [0,1])
                for i,group in enumerate(paths):
                    if slot<len(group):bags[i].append(cls['1'][i].clone());scores[i].append(ext[2][1][i].float().clone())
            pool=torch.stack([torch.stack(v).mean(0) for v in bags])
            mean,cls,pr=frozen_forward(model,x,ctx,pooled=pool)
            assert torch.equal(cls['1'],pool) and torch.equal(cls['0'],c0['0']) and torch.equal(mean[2][0],base[2][0])
            assert all(torch.equal(pr[k],prompts[k]) for k in pr)
            corrected=corrector(mean[2][1],[torch.stack(v) for v in scores])
            final=(torch.stack([mean[2][0].float(),corrected],1)*mean[3].unsqueeze(-1)).sum(1)
            for i,group in enumerate(paths):
                if len(group)==1:assert torch.equal(mean[0][i],base[0][i]) and torch.equal(final[i],base[0][i]),('K1_identity',ids[i])
                if len(group)<=2:assert torch.equal(corrected[i],mean[2][1][i].float()),('K1_K2_median_identity',ids[i])
            values=dict(B_mean=mean[0],C_mean_median=final,B_CFP=mean[2][0],B_OCT=mean[2][1],C_OCT=corrected,B_route=mean[3],B_CFP_CLS=cls['0'],B_OCT_CLS=pool)
            for name,v in values.items():extra_arrays.setdefault(name,[]).extend(v.float().cpu().numpy())
            for i,group in enumerate(paths):
                extra_arrays.setdefault('OCT_per_view_CLS',[]).extend(torch.stack(bags[i]).float().cpu().numpy())
                extra_arrays.setdefault('OCT_per_view_logits',[]).extend(torch.stack(scores[i]).float().cpu().numpy())
                paths_flat+=group;counts.append(len(group));offsets.append(offsets[-1]+len(group))
            checks.append(dict(batch=len(checks),records=len(ids),stage1_scores_INT_prompts_CFP_unchanged=True,original_model_semantics=True,K1_identity=True,K1_K2_median_identity=True,layout_strides_equal=True))
            done+=len(ids);print(json.dumps(dict(stage='B_C_export',records=done,seconds=time.monotonic()-started)),flush=True)
        z.update({k:np.asarray(v) for k,v in extra_arrays.items()});z.update(offsets=np.asarray(offsets),counts=np.asarray(counts),OCT_paths=np.asarray(paths_flat))
        assert done==122 and len(offsets)==123 and len(paths_flat)==sum(counts)
        assert all(z[c].shape==(122,4) for c in ['A_single','B_mean','C_mean_median'])
        arrayssave('heldout122_no_msra_ABC.npz',z)
    assert statehash(model.state_dict())==p['EI_state_SHA256']
    assert all(not m.training for m in model.modules()) and all(not v.requires_grad and v.grad is None for v in model.parameters())
    for name,h in p['source_code_SHA256'].items():assert sha(ROOT/name)==h,name
    for name,h in p['metadata_SHA256'].items():assert sha(src/name)==h,name
    assert sha(cp)==p['EI_checkpoint_SHA256'] and sha(ref)==p['reference_SHA256']
    save('completed.json',dict(state='COMPLETE_NO_MSRA_FROZEN_ABC_STOPPED',output_SHA256=sha(HERE/'heldout122_no_msra_ABC.npz'),source_checkpoint_SHA256=sha(cp),model_state_before=p['EI_state_SHA256'],model_state_after=statehash(model.state_dict()),source_files_unchanged=True,model_parameters_and_buffers_unchanged=True,MSRA_instantiated=False,records=122,total_OCT_candidates=len(paths_flat),multi_OCT_records=sum(c>1 for c in counts),checks=checks,seconds=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated(),GPU=torch.cuda.get_device_name(0),model_eval=True,inference_mode=True,optimizer_steps=0,backward_calls=0,Test=False,dev79=False,M3=False,no_automatic_followup=True))
    print(json.dumps(dict(state='COMPLETE_NO_MSRA_FROZEN_ABC_STOPPED',seconds=time.monotonic()-started)),flush=True)

if __name__=='__main__':
    try:main()
    except Exception:
        save(f'FAILED_{time.time_ns()}.json',dict(state='STOP_NO_AUTO_RETRY',traceback=traceback.format_exc()));raise
