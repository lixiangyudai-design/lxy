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
def main(phase):
    global PHASE,OUT
    PHASE=phase;OUT=HERE/phase;OUT.mkdir(exist_ok=False)
    save('started.json',dict(phase=phase,pid=os.getpid(),time=time.time(),training=False))
    READ[str(Path(__file__).resolve())]=sha(__file__)
    assert os.environ.get('EI_USE_SDPA')=='1'
    plan=rj(HERE/'protocol.json');p=rj(HERE/'source_pins.json');gate=rj(HERE/'readout_preflight_passed.json')
    assert gate['state']=='PASS_ALL8_EXACT_TRAIN_SOURCE_REPLAY' and len(gate['checks'])==16
    if phase=='Test':assert rj(HERE/'train_gate/completed.json')['state']=='PASS_FROZEN_UPSTREAM_TRAIN_GATE'
    assert shutil.disk_usage(HERE).free>256*1024**2
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
    used,util=map(int,gpu.splitlines()[0].split(','));assert used<=256 and util==0,'GPU busy; stop, never interrupt another process'
    for rel,h in p['code_SHA256'].items():
        q=ROOT/rel;assert sha(q)==h,rel;READ[str(q)]=h
    source=rj(I/'protocol.json');cfg=rj(source['configuration']);ref=rj(source['resume_reference'])
    assert sha(ref['base_checkpoint'])==p['base_checkpoint_SHA256']==ref['base_checkpoint_sha256']
    assert sha(ref['current_adapter_reference']['path'])==p['adapter_SHA256']==ref['current_adapter_reference']['sha256']
    READ[ref['base_checkpoint']]=p['base_checkpoint_SHA256'];READ[ref['current_adapter_reference']['path']]=p['adapter_SHA256']
    mapping=rj(Path(cfg['paths']['mapping_path']));assert mapping==dict(no_amd=0,dry_amd=1,pcv=2,wet_amd=3)
    from reproduce import seed_all
    from data import build_dataloader
    from reproduction.msra_scale_condition_control_20261031.model_control import build_control
    os.chdir(ROOT);seed_all(0);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    tp=dict(cfg['training_params']);tp['num_workers']=0;os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt']
    trainmeta=arr(I/'train_metadata.npz')
    if phase=='train_gate':
        loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_train_balance',cfg['paths']['mapping_path'],False)
        index={}
        for j,(rid,y) in enumerate(loader.dataset.lst):index.setdefault(rid,j)
        requested=np.array(plan['gpu_nonTest_gate_indices']);ids0=trainmeta['ids'][requested]
        indices=[index[str(r)] for r in ids0];labels0=trainmeta['labels'][requested]
        request_reference=requested
    else:
        # Test annotations are opened only after BOTH frozen-readout and GPU TRAIN gates.
        basedir=Path(cfg['paths']['collection_root'])
        tables={}
        for collection,key in [('mmc-amd_train','train'),('mmc-amd_val','val'),('mmc-amd_test','test')]:
            q=basedir/collection/'anno.txt';assert sha(q)==plan['expected_annotation_SHA256'][key],collection;tables[key]=records(q)
        trainids=[x[0] for x in tables['train']];valids=[x[0] for x in tables['val']];testids=[x[0] for x in tables['test']]
        assert len(set(testids))==len(testids)>0
        assert set(trainids)==set(trainmeta['ids'].tolist())
        assert not set(testids)&(set(trainids)|set(valids))
        assert not paths(testids)&(paths(trainids)|paths(valids))
        assert all(y in mapping for _,y in tables['test'])
        save('split_integrity.json',dict(records=len(testids),record_overlap_train=0,record_overlap_val=0,image_path_overlap_train_val=0,
            annotation_hashes_match_historical_manifest=True,patient_independence='UNKNOWN',exact_pixel_duplicate_checks='Historical report only; not repeated'))
        loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_test',cfg['paths']['mapping_path'],False)
        assert [x[0] for x in loader.dataset.lst]==testids
        indices=list(range(len(testids)));ids0=np.asarray(testids);labels0=np.asarray([mapping[y] for _,y in tables['test']],dtype=np.int64)
        request_reference=None
    assert loader.batch_size==8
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
            if phase=='train_gate':
                original=arr(ROOT/f'reproduction/ei_current_three_module_ablation_sdpa_fixed_20261116/{stage}_train610.npz')
                for k in ['ids','labels','counts','baseline_logits','native_mean_logits','CFP_logits','OCT_mean_logits','route','CFP_CLS','OCT_mean_CLS','OCT_first_CLS','single_logits','single_CFP_logits','single_OCT_logits','single_route','corrected_OCT_logits']:
                    assert np.array_equal(z[k],original[k][request_reference]),'Existing nonTest upstream mismatch:'+stage+':'+k
                for j,refidx in enumerate(request_reference):
                    l,u=original['offsets'][refidx:refidx+2];a,b=z['offsets'][j:j+2]
                    for k in ['native_per_view_OCT_logits','OCT_paths','OCT_per_view_CLS']:assert np.array_equal(z[k][a:b],original[k][l:u]),k
            file=OUT/f'{stage}.npz'
            with file.open('xb') as f:np.savez_compressed(f,**z)
            results[stage]=dict(path=str(file),SHA256=sha(file),records=len(z['ids']),views=int(z['offsets'][-1]))
            assert model_state(model)==before
            assert all(not m.training for m in model.modules()) and all(not p.requires_grad and p.grad is None for p in model.parameters())
            statechecks[stage]=True
    finally:engine.close()
    for p,h in READ.items():assert sha(p)==h,p
    save('completed.json',dict(state='PASS_FROZEN_UPSTREAM_TRAIN_GATE' if phase=='train_gate' else 'COMPLETE_FORMAL_TEST_UPSTREAM_FIXED8',phase=phase,
        outputs=results,model_state_before=before,model_state_after=model_state(model),all_original_inputs_unchanged=True,original_model_checks=statechecks,
        source_hashes=READ,elapsed_seconds=time.monotonic()-START,GPU_name=torch.cuda.get_device_name(0),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        parameter_updates=0,optimizer_instances=0,classification_metrics='NOT_RUN',no_auto_followup=True))
    print(json.dumps(dict(state='COMPLETE',phase=phase,outputs=results)),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['train_gate','Test']);args=parser.parse_args()
    try:main(args.phase)
    except Exception:
        if OUT is not None and OUT.is_dir() and not (OUT/'failed.json').exists():save('failed.json',dict(state='STOP_NO_AUTO_RETRY',phase=PHASE,traceback=traceback.format_exc()))
        raise
