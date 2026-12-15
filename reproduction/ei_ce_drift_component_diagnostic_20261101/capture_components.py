"""Frozen original69 versus CE64 component capture. No optimizer/backward."""
from pathlib import Path
import hashlib,json,os,sys,time,traceback
import numpy as np
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1];sys.path.insert(0,str(ROOT))
READS={}
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while b:=f.read(8*1024*1024):h.update(b)
    return h.hexdigest()
def check(p,h=None):
    p=Path(p);actual=sha(p)
    if h is not None:assert actual==h,(str(p),actual,h)
    READS[str(p)]=actual;return p
def read(p,h=None):return json.loads(check(p,h).read_text(encoding='utf-8-sig'))
def save(p,obj):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def now():
    import datetime
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def state_hash(items):
    import torch
    h=hashlib.sha256()
    for n,t in sorted(items):
        v=t.detach().cpu().contiguous();h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode())
        h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def main():
    p=read(OUT/'protocol.json');manifest=read(OUT/'input_manifest.json')
    for path,h in manifest.items():check(path,h)
    for name in ['capture_components.py','protocol.json','input_manifest.json','baseline_reference.npz','ce_reference.npz']:
        check(OUT/name)
    import torch
    from reproduce import seed_all
    from data import build_dataloader
    from reproduction.msra_scale_condition_control_20261031.model_control import build_control
    from reproduction.msra_scale_condition_control_20261031.mean_validation import evaluate_mean,preserve_rng
    os.chdir(ROOT);torch.set_num_threads(4);seed_all(0)
    assert os.environ.get('EI_USE_SDPA')=='1' and torch.cuda.is_available()
    free,_=torch.cuda.mem_get_info();assert free>=5*1024**3,'GPU resource unavailable; no process will be stopped'
    cfg=read(p['config']);tp=cfg['training_params'];assert tp['batch_size']==8 and tp['img_size']==448
    os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt']
    loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_val',cfg['paths']['mapping_path'],False)
    assert len(loader.dataset)==79
    proc=build_control('A_MSRA',tp['net'],tp,False,'mmc',0);assert not hasattr(proc,'opt')
    model=proc.model.cuda().eval();model.requires_grad_(False);model.zero_grad(set_to_none=True)
    assert all(not m.training for m in model.modules()) and not any(v.requires_grad for v in model.parameters())
    baseline_base=state_hash((n,v) for n,v in model.state_dict().items() if not n.startswith('smsa_adapters.'))
    assert baseline_base==p['base_state_sha256']
    torch.cuda.reset_peak_memory_stats();outputs={};receipts={};t0=time.monotonic()
    for condition in ['BASELINE','CE147']:
        cp=p['checkpoints'][condition]
        bundle=torch.load(cp['path'],map_location='cpu',weights_only=True)
        assert bundle['base_checkpoint_sha256']==p['base_checkpoint_sha256']
        model.smsa_adapters.load_state_dict(bundle['adapter_state'],strict=True)
        assert all(torch.isfinite(v).all() for v in model.state_dict().values())
        before_base=state_hash((n,v) for n,v in model.state_dict().items() if not n.startswith('smsa_adapters.'))
        before_adapter=state_hash(model.smsa_adapters.state_dict().items())
        assert before_base==baseline_base and before_adapter==cp['state_sha256']
        tag={'ids':None,'labels':None,'current':{},'last':None,'forward_calls':0,'batch_calls':0}
        chunks=[];batch_log=[];dtype_info={};handles=[]
        def cpu(t):return t.detach().float().cpu().numpy().copy()
        for key in ['0','1']:
            def head_pre(module,args,key=key):
                tag['current']['cls_'+key]=cpu(args[0]);dtype_info['cls_'+key]=str(args[0].dtype)
            handles.append(model.second_backbones[key].fc.register_forward_pre_hook(head_pre))
        def route_pre(module,args):
            tag['current']['route_input']=cpu(args[0]);dtype_info['route_input']=str(args[0].dtype)
        def route_post(module,args,out):tag['current']['route_logits']=cpu(out)
        handles.append(model.route.register_forward_pre_hook(route_pre));handles.append(model.route.register_forward_hook(route_post))
        for key in model.projs_cls:
            def prompt_hook(module,args,out,key=key):tag['current']['prompt_'+key]=cpu(out)
            handles.append(model.projs_cls[key].register_forward_hook(prompt_hook))
        def model_post(module,args,result):
            fused,first,second,route=result
            assert not torch.is_grad_enabled()
            assert not fused.requires_grad and not route.requires_grad
            rebuilt=(torch.stack([second[m] for m in [0,1]],1)*route.unsqueeze(-1)).sum(1)
            assert torch.equal(rebuilt,fused)
            assert torch.equal(torch.softmax(torch.from_numpy(tag['current']['route_logits']).to(route.device,route.dtype),1),route)
            value={k:v.copy() for k,v in tag['current'].items()}
            value.update(fused=cpu(fused),route=cpu(route),score_0=cpu(second[0]),score_1=cpu(second[1]),
                         first_score_0=cpu(first[0]),first_score_1=cpu(first[1]))
            assert np.array_equal(np.concatenate([value['cls_0'],value['cls_1']],1),value['route_input'])
            dtype_info.update(fused=str(fused.dtype),score=str(second[0].dtype),route=str(route.dtype))
            tag['last']=value;tag['forward_calls']+=1;tag['batch_calls']+=1
        handles.append(model.register_forward_hook(model_post))
        class TaggedLoader:
            def __init__(self,base):self.base=base
            def __getattr__(self,key):return getattr(self.base,key)
            def __iter__(self):
                for ids,xs,labels in self.base:
                    tag.update(ids=list(ids),labels=labels.tolist(),current={},last=None,batch_calls=0)
                    yield ids,xs,labels
                    assert tag['last'] is not None
                    chunks.append(dict(ids=np.array(ids),labels=np.array(labels),**tag['last']))
                    batch_log.append(dict(records=list(ids),forward_calls=tag['batch_calls']))
        try:
            with preserve_rng():data,_=evaluate_mean(model,TaggedLoader(loader),'cuda')
        finally:
            for handle in handles:handle.remove()
        component={key:np.concatenate([chunk[key] for chunk in chunks]) for key in chunks[0]}
        assert np.array_equal(component['ids'],data['ids']) and np.array_equal(component['labels'],data['labels'])
        assert np.array_equal(component['fused'],data['mean'])
        reference=read(OUT/'protocol.json')['reference_files'][condition]
        with np.load(OUT/reference,allow_pickle=False) as z:
            assert all(np.array_equal(data[key],z[key]) for key in ['ids','labels','counts','single','mean'])
        component['counts']=data['counts'];component['single']=data['single']
        assert int((data['mean'].argmax(1)==data['labels']).sum())==cp['expected_correct']
        for key,value in component.items():
            if value.dtype.kind not in ['U','S']:assert np.isfinite(value).all(),key
        after_base=state_hash((n,v) for n,v in model.state_dict().items() if not n.startswith('smsa_adapters.'))
        after_adapter=state_hash(model.smsa_adapters.state_dict().items())
        assert before_base==after_base and before_adapter==after_adapter
        assert all(v.grad is None for v in model.parameters()) and all(not m.training for m in model.modules())
        assert not any(v.requires_grad for v in model.parameters())
        np.savez_compressed(OUT/(condition+'_components.npz'),**component)
        outputs[condition]=component
        receipts[condition]=dict(checkpoint=cp,base_before=before_base,base_after=after_base,adapter_before=before_adapter,adapter_after=after_adapter,
            exact_historical_single_and_mean=True,component_fused_exact=True,native_roundtrip_exact=True,
            all_grads_None=True,all_parameters_frozen=True,all_modules_eval=True,forward_calls=tag['forward_calls'],batches=batch_log,dtypes=dtype_info)
        save(OUT/(condition+'_receipt.json'),receipts[condition]);print(condition+'_CAPTURE_PASS',flush=True)
    a=outputs['BASELINE'];b=outputs['CE147']
    assert all(np.array_equal(a[k],b[k]) for k in ['ids','labels','counts','first_score_0','first_score_1','prompt_0_1','prompt_1_0'])
    assert receipts['BASELINE']['dtypes']==receipts['CE147']['dtypes']
    dtype_map={'torch.bfloat16':torch.bfloat16,'torch.float32':torch.float32,'torch.float16':torch.float16}
    dt=receipts['BASELINE']['dtypes'];native={}
    with torch.inference_mode():
        for name,weights,scores in [('A_old_old',a,a),('B_oldroute_newscores',a,b),('C_newroute_oldscores',b,a),('D_new_new',b,b)]:
            g=torch.from_numpy(weights['route']).to('cuda',dtype_map[dt['route']])
            s=torch.stack([torch.from_numpy(scores['score_'+k]).to('cuda',dtype_map[dt['score']]) for k in ['0','1']],1)
            value=(s*g.unsqueeze(-1)).sum(1);native[name]=value.float().cpu().numpy()
    assert np.array_equal(native['A_old_old'],a['fused']) and np.array_equal(native['D_new_new'],b['fused'])
    np.savez_compressed(OUT/'fixed_mix_native.npz',ids=a['ids'],labels=a['labels'],counts=a['counts'],**native)
    for path,h in READS.items():assert sha(path)==h,path
    save(OUT/'capture_completed.json',dict(state='completed',time=now(),seconds=time.monotonic()-t0,conditions=receipts,
        original_INT_projection_and_first_scores_exact_between_checkpoints=True,fixed_four_mixes_native_roundtrip=True,
        input_SHA256=READS,all_read_files_unchanged=True,optimizer_instances=0,backwards=0,updates=0,
        test_access=0,training_data_access=0,validation_records=79,
        max_reserved_bytes=torch.cuda.max_memory_reserved(),max_allocated_bytes=torch.cuda.max_memory_allocated(),
        scope='two frozen checkpoints on same79 development records; fixed arithmetic mixes only'))
    print('FROZEN_COMPONENT_CAPTURE_COMPLETED',flush=True)

if __name__=='__main__':
    save(OUT/'capture_started.json',dict(time=now(),pid=os.getpid(),training=False))
    try:main()
    except Exception:
        save(OUT/'capture_failed.json',dict(time=now(),traceback=traceback.format_exc(),automatic_retry=False));raise
