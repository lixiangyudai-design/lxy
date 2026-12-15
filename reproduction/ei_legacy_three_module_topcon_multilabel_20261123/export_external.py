"""Gated frozen upstream extraction for a locked8 formal-Test comparison."""
from pathlib import Path
import os,sys,json,hashlib,time,traceback,argparse,subprocess,shutil
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];I=ROOT/'reproduction/ei_dsmil_patch_interface_20261108'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(I))
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset
from cache_engine import ReplayEngine,exact
READ={};START=time.monotonic();PHASE='NOT_STARTED';OUT=None
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while x:=f.read(8*1024*1024):h.update(x)
    return h.hexdigest()
def rj(p):
    p=Path(p);READ[str(p)]=sha(p);return json.loads(p.read_text())
def arr(p):
    READ[str(p)]=sha(p)
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,d):
    with (OUT/n).open('x',encoding='utf-8') as f:json.dump(d,f,indent=2,ensure_ascii=False,allow_nan=False)
def model_state(m):
    h=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()):
        v=v.detach().cpu().contiguous();h.update(k.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def records(p):
    READ[str(p)]=sha(p);out=[]
    for l in p.read_text().splitlines():
        if l.strip():out.append(tuple(l.rsplit('\t',1) if '\t' in l else l.rsplit('\\t',1)))
    return out
def paths(ids):return {p for rid in ids for part in rid.split(',') for p in part.split()}

@torch.inference_mode()
def main(image_root):
    global OUT,PHASE
    PHASE='topcon_frozen_export';phase=PHASE;OUT=HERE/'frozen_upstream'
    plan=rj(HERE/'external_protocol.json')
    assert os.environ.get('EI_USE_SDPA')=='1'
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    pins=rj(HERE/'source_pins.json')
    for n in ('source_pins.json','readout_preflight_passed.json'):
        assert sha(HERE/n)==plan['local_original_assets'][n],n
    assert pins['base_checkpoint_SHA256']==plan['base_checkpoint_SHA256']
    assert pins['adapter_SHA256']==plan['adapter_SHA256']
    for rel,h in pins['code_SHA256'].items():
        q=ROOT/rel;assert sha(q)==h,rel;READ[str(q)]=h
    gate=rj(HERE/'readout_preflight_passed.json')
    assert gate['state']=='PASS_ALL8_EXACT_TRAIN_SOURCE_REPLAY' and len(gate['checks'])==16
    source=rj(I/'protocol.json');cfg=rj(source['configuration']);ref=rj(source['resume_reference'])
    assert sha(ref['base_checkpoint'])==pins['base_checkpoint_SHA256']==ref['base_checkpoint_sha256']
    assert sha(ref['current_adapter_reference']['path'])==pins['adapter_SHA256']==ref['current_adapter_reference']['sha256']
    READ[ref['base_checkpoint']]=pins['base_checkpoint_SHA256']
    READ[ref['current_adapter_reference']['path']]=pins['adapter_SHA256']
    mapping=rj(Path(cfg['paths']['mapping_path']))
    assert mapping==dict(no_amd=0,dry_amd=1,pcv=2,wet_amd=3)
    q=HERE/'collections/topcon_frozen_export/anno.txt'
    assert sha(q)==plan['annotation_SHA256'];pairs=records(q)
    ids0=np.asarray([x[0] for x in pairs])
    labels0=np.asarray([mapping[x[1]] for x in pairs],dtype=np.int64)
    assert len(set(ids0))==len(ids0)==798
    cohort=rj(HERE/'cohort.json');assert READ[str(HERE/'cohort.json')]==plan['cohort_SHA256']
    for (rid,y),record in zip(pairs,cohort,strict=True):
        assert rid==record['cfp']+','+' '.join(record['oct']) and y=='no_amd'
        assert all((image_root/p).is_file() for p in [record['cfp'],*record['oct']])
    image_hashes=rj(HERE/'image_manifest.json')
    assert READ[str(HERE/'image_manifest.json')]==plan['image_manifest_SHA256']
    expected_images={p for rec in cohort for p in [rec['cfp'],*rec['oct']]}
    assert set(image_hashes)==expected_images
    assert all(sha(image_root/p)==v['sha256'] for p,v in image_hashes.items())
    active=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    assert not active,'GPU is in use'
    from reproduce import seed_all
    from data import build_dataloader
    from reproduction.msra_scale_condition_control_20261031.model_control import build_control
    os.chdir(ROOT);seed_all(0);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    tp=dict(cfg['training_params']);tp['num_workers']=0;os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt']
    paths_cfg=cfg['paths'].copy();paths_cfg.update(collection_root=str(HERE/'collections'),image_root=str(image_root))
    loader=build_dataloader(paths_cfg,tp,cfg['augmentation_params'],PHASE,cfg['paths']['mapping_path'],False)
    indices=list(range(len(ids0)))
    assert loader.batch_size==8 and [row[0] for row in loader.dataset.lst]==ids0.tolist()
    OUT.mkdir(exist_ok=False)
    save('started.json',dict(training=False,records=len(ids0),source_hashes=READ))
    proc=build_control('A_MSRA',tp['net'],tp,False,'mmc',0);assert not hasattr(proc,'opt')
    model=proc.model.cuda().eval().requires_grad_(False)
    bundle=torch.load(ref['current_adapter_reference']['path'],map_location='cpu',weights_only=True)
    assert bundle['base_checkpoint_sha256']==ref['base_checkpoint_sha256'];model.smsa_adapters.load_state_dict(bundle['adapter_state'],strict=True)
    before=model_state(model);assert before==source['original_model_state']
    engine=ReplayEngine(model,None);results={};statechecks={}
    try:
        for enabled in [True,False]:
            model._smsa_enabled=enabled;stage='MSRA_ON' if enabled else 'MSRA_OFF'
            unique=DataLoader(Subset(loader.dataset,indices),batch_size=8,shuffle=False,num_workers=0)
            data={k:[] for k in ['ids','labels','counts','baseline_logits','native_mean_logits','CFP_logits','OCT_mean_logits','route','native_per_view_OCT_logits','OCT_paths','CFP_CLS','OCT_mean_CLS','OCT_first_CLS','OCT_per_view_CLS','single_logits','single_CFP_logits','single_OCT_logits','single_route','corrected_OCT_logits']}
            offsets=[0];pos=0
            for ids,xs,y in unique:
                first=[]
                def hook(m,args,value):
                    if not first:first.append(tuple(t.detach().clone() if torch.is_tensor(t) else t for t in value))
                handle=model.register_forward_hook(hook)
                try:rows,pp,unused=engine.capture(loader,ids,xs)
                finally:handle.remove()
                hf=rows[0]['clsF'];ho=torch.stack([torch.stack([rows[k]['clsO'][j] for k in range(len(p))]).mean(0) for j,p in enumerate(pp)])
                out=engine.pooled(hf,ho,rows[0]['normF'],rows[0]['normO']);single=engine.pooled(hf,rows[0]['clsO'],rows[0]['normF'],rows[0]['normO'])
                exact(single['mean'],first[0][0],'Native original EI single forward');exact(single['route'],first[0][3],'Native route')
                bags=[torch.stack([rows[k]['scoreO'][j].float() for k in range(len(p))]) for j,p in enumerate(pp)]
                corrected=engine.median(out['OCT'],bags);median=(torch.stack((out['CFP'].float(),corrected),1)*out['route'].unsqueeze(-1)).sum(1)
                end=pos+len(ids);assert list(ids)==ids0[pos:end].tolist() and np.array_equal(y.numpy(),labels0[pos:end])
                data['ids']+=list(ids);data['labels']+=y.tolist();data['counts']+=list(map(len,pp))
                for key,t in [('baseline_logits',median),('native_mean_logits',out['mean']),('CFP_logits',out['CFP']),('OCT_mean_logits',out['OCT']),('route',out['route']),('CFP_CLS',hf),('OCT_mean_CLS',ho),('OCT_first_CLS',rows[0]['clsO']),('single_logits',single['mean']),('single_CFP_logits',single['CFP']),('single_OCT_logits',single['OCT']),('single_route',single['route']),('corrected_OCT_logits',corrected)]:data[key].extend(t.detach().float().cpu().numpy())
                for j,p in enumerate(pp):
                    data['native_per_view_OCT_logits'].extend(bags[j].cpu().numpy());data['OCT_paths'].extend(p)
                    data['OCT_per_view_CLS'].extend(torch.stack([rows[k]['clsO'][j] for k in range(len(p))]).float().cpu().numpy());offsets.append(offsets[-1]+len(p))
                pos=end;print(json.dumps(dict(phase=phase,stage=stage,records=pos,total=len(ids0),seconds=time.monotonic()-START)),flush=True)
                del rows,first,unused,hf,ho,out,single,bags,corrected,median
            z={k:np.asarray(v) for k,v in data.items()};z['offsets']=np.asarray(offsets)
            for k in z:
                if z[k].dtype.kind=='f':z[k]=z[k].astype(np.float32)
            file=OUT/f'{stage}.npz'
            with file.open('xb') as f:np.savez_compressed(f,**z)
            results[stage]=dict(path=str(file),SHA256=sha(file),records=len(z['ids']),views=int(z['offsets'][-1]))
            assert model_state(model)==before
            assert all(not m.training for m in model.modules()) and all(not p.requires_grad and p.grad is None for p in model.parameters())
            statechecks[stage]=True
    finally:engine.close()
    for p,h in READ.items():assert sha(p)==h,p
    save('completed.json',dict(state='COMPLETE_EXTERNAL_FROZEN_EXPORT',outputs=results,
        all_frozen=all(statechecks.values()),old_EI_Test_opened=False,training_updates=0,
        elapsed_seconds=time.monotonic()-START,gpu=torch.cuda.get_device_name(0),
        peak_allocated_bytes=torch.cuda.max_memory_allocated()))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('topcon_root',type=lambda arg:Path(arg).resolve())
    main(parser.parse_args().topcon_root)
