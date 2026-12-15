"""Finite read-only stage2 OCT CLS leave-one-out. No training or backward.

All 79 original/mean outputs must reproduce exactly before any LOO forward.
Stage1 OCT remains sorted-first, even when its stage2 CLS is omitted.
"""
from pathlib import Path
import copy,hashlib,json,os,sys,time,traceback
import numpy as np

TASK=Path(__file__).resolve().parent;ROOT=TASK.parents[1]
ZERO=ROOT/'reproduction/ei_oct_multi_instance_zero_train_20261025'
SRC=ZERO/'layout_consistent_run';START=time.monotonic();STAGE='source_checks'
sys.path.insert(0,str(ROOT))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(n,d):
    with (TASK/n).open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2)
def main():
    global STAGE
    save('started.json',dict(pid=os.getpid(),time_unix=time.time(),mode='frozen_LOO',training_updates=0))
    import torch
    from data import build_dataloader
    from nets import build_model
    from reproduce import seed_all
    from reproduction.ccf_residual_20261021 import load_msra_baseline
    from reproduction.shared_gate_control_20261019 import tensor_hash
    assert os.environ.get('EI_USE_SDPA')=='1'
    torch.set_num_threads(4);torch.set_grad_enabled(False);seed_all(0)
    protocol=read(TASK/'protocol.json')
    assert protocol['training_updates']==0 and protocol['backward']==0
    sources={}
    for rel,expected in protocol['input_SHA256'].items():
        actual=sha(ROOT/rel);assert actual==expected,(rel,actual,expected);sources[rel]=actual
    cfg=read(ROOT/'runtime_configs/mmc_dinov2_b_ei_modal01_all_sgd_ft_448.json')
    ref=read(ROOT/'reproduction/fusion_gradient_repair_20261021/baseline_msra_reference.json')
    assert sha(ref['checkpoint'])==protocol['checkpoint_SHA256']==ref['checkpoint_sha256']
    cache=np.load(SRC/'val_per_OCT_CLS.npz',allow_pickle=False)
    authorized=read(ZERO/'authorized_records.json');rows=[r for r in authorized if r['split']=='val']
    assert len(rows)==len(cache['ids'])==79
    assert [r['record_id'] for r in rows]==cache['ids'].tolist()
    assert np.array_equal(np.diff(cache['offsets']),cache['candidate_counts'])
    assert cache['features'].shape==(134,768) and np.isfinite(cache['features']).all()
    classes=protocol['class_order']
    assert [classes.index(r['label']) for r in rows]==cache['labels'].tolist()
    tp=copy.deepcopy(cfg['training_params']);tp['num_workers']=0
    val=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_val',cfg['paths']['mapping_path'],False)
    assert [r[0] for r in val.dataset.lst]==cache['ids'].tolist()
    assert tp['batch_size']==8
    STAGE='load_frozen_model'
    model=load_msra_baseline(build_model(tp['net'],tp,False,'mmc',0).model,ref).cuda().eval()
    assert not any(p.requires_grad for p in model.parameters())
    assert not any(m.training for m in model.modules())
    before=tensor_hash(model.state_dict().items());assert before==protocol['state_SHA256']
    ctx={'override':None,'cls':{},'fc':{},'prompts':{},'route':None};handles=[]
    def normhook(key):
        def hook(module,args,out):
            assert out.ndim==3 and out.shape[-1]==768
            if key=='1' and ctx['override'] is not None:
                assert ctx['override'].shape==out[:,0].shape
                out=out.clone();out[:,0]=ctx['override'].to(out.dtype)
            ctx['cls'][key]=out[:,0].detach().clone()
            return out
        return hook
    for key in ('0','1'):
        handles.append(model.second_backbones[key].backbone.norm.register_forward_hook(normhook(key)))
        def fc(module,args,key=key):ctx['fc'][key]=args[0].detach().clone()
        handles.append(model.second_backbones[key].fc.register_forward_pre_hook(fc))
    for key in model.projs_cls:
        def prompt(module,args,out,key=key):ctx['prompts'][key]=out.detach().clone()
        handles.append(model.projs_cls[key].register_forward_hook(prompt))
    def route(module,args):ctx['route']=args[0].detach().clone()
    handles.append(model.route.register_forward_pre_hook(route))
    def forward(xs,override=None):
        ctx['override']=override;ctx['cls'].clear();ctx['fc'].clear();ctx['prompts'].clear()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):out=model(xs)
        assert all(torch.equal(ctx['fc'][k],ctx['cls'][k]) for k in ('0','1'))
        assert torch.equal(ctx['route'],torch.cat([ctx['cls'][k] for k in model.modality_names],1))
        captured={group:{k:v.clone() for k,v in ctx[group].items()} for group in ('cls','prompts')}
        return out,captured
    def fixed(a,b,ca,cb):
        assert all(torch.equal(a[1][k],b[1][k]) for k in (0,1)),'Stage1 output changed'
        assert torch.equal(a[2][0],b[2][0]),'CFP classifier output changed'
        assert torch.equal(ca['cls']['0'],cb['cls']['0']),'CFP CLS changed'
        assert all(torch.equal(ca['prompts'][k],cb['prompts'][k]) for k in ca['prompts']),'INT output changed'
    STAGE='all_79_single_and_mean_exact_reproduction'
    features=torch.from_numpy(cache['features']).cuda();batches=[];aa=[];bb=[];cfp=[];position=0
    for ids,xs,y in val:
        n=len(ids);indices=list(range(position,position+n))
        assert list(ids)==cache['ids'][indices].tolist() and np.array_equal(y.numpy(),cache['labels'][indices])
        x={k:v.float().cuda() for k,v in xs.items()}
        r0,c0=forward(x)
        bags=[features[int(cache['offsets'][i]):int(cache['offsets'][i+1])] for i in indices]
        for j,bag in enumerate(bags):assert torch.equal(c0['cls']['1'][j],bag[0]),'Selected first OCT CLS differs'
        pooled=torch.stack([bag.mean(0) for bag in bags])
        rb,cb=forward(x,pooled);fixed(r0,rb,c0,cb)
        sa=r0[0].float().cpu().numpy();sb=rb[0].float().cpu().numpy()
        assert np.array_equal(sa,cache['single_logits'][indices]),'STOP single logits differ'
        assert np.array_equal(sb,cache['mean_logits'][indices]),'STOP mean logits differ'
        assert torch.equal(cb['cls']['1'],pooled)
        for j,i in enumerate(indices):
            if len(bags[j])==1:assert np.array_equal(sa[j],sb[j])
        aa.append(sa);bb.append(sb);cfp.append(c0['cls']['0'].float().cpu().numpy())
        batches.append((indices,{k:v.cpu() for k,v in xs.items()}));position+=n
    assert position==79
    np.savez_compressed(TASK/'reproduced_validation.npz',ids=cache['ids'],labels=cache['labels'],single_logits=np.concatenate(aa),mean_logits=np.concatenate(bb),cfp_cls=np.concatenate(cfp))
    save('preflight_passed.json',dict(all_79_single_logits_exact=True,all_79_mean_logits_exact=True,max_abs_single_logits_difference=0.,max_abs_mean_logits_difference=0.,all_K1_exact=True,CFP_stage1_INT_exact=True,cached_first_CLS_exact=True,original_downstream_fc_route_verified=True))
    print(json.dumps(dict(stage='preflight_passed',cases=79)),flush=True)
    STAGE='92_actual_leave_one_out_forwards'
    emitted=[];loo_logits=[];controls=[]
    for batch_no,(indices,xcpu) in enumerate(batches):
        x={k:v.float().cuda() for k,v in xcpu.items()}
        bags=[features[int(cache['offsets'][i]):int(cache['offsets'][i+1])] for i in indices]
        full=torch.stack([bag.mean(0) for bag in bags]);rb,cb=forward(x,full)
        assert np.array_equal(rb[0].float().cpu().numpy(),cache['mean_logits'][indices])
        for slot in range(max(map(len,bags))):
            active=[j for j,bag in enumerate(bags) if len(bag)>1 and slot<len(bag)]
            if not active:continue
            pools=[]
            for j,bag in enumerate(bags):
                keep=torch.cat([bag[:slot],bag[slot+1:]],0) if j in active else bag
                pools.append(keep.mean(0))
            pooled=torch.stack(pools);rr,cc=forward(x,pooled);fixed(rb,rr,cb,cc)
            assert torch.equal(cc['cls']['1'],pooled)
            logits=rr[0].float().cpu().numpy()
            for j,i in enumerate(indices):
                if j not in active:assert np.array_equal(logits[j],cache['mean_logits'][i])
                else:
                    if len(bags[j])==2 and slot==1:assert np.array_equal(logits[j],cache['single_logits'][i]),'Remaining original view failed single identity'
                    emitted.append((i,slot));loo_logits.append(logits[j])
            controls.append(dict(batch=batch_no,slot=slot,active_records=len(active),CFP_stage1_INT_unchanged=True,original_fc_route_verified=True,inactive_rows_mean_exact=True))
        print(json.dumps(dict(stage='LOO',batch=batch_no,interventions=len(emitted),seconds=round(time.monotonic()-START,2))),flush=True)
    expected={(i,j) for i,n in enumerate(cache['candidate_counts']) if n>1 for j in range(int(n))}
    assert len(emitted)==92 and set(emitted)==expected
    np.savez_compressed(TASK/'loo_outputs.npz',record_indices=np.array([i for i,j in emitted]),removed_indices=np.array([j for i,j in emitted]),logits=np.stack(loo_logits),class_order=np.array(classes))
    save('controlled_interface_checks.json',controls)
    STAGE='final_immutability'
    after=tensor_hash(model.state_dict().items());assert after==before
    assert not any(m.training for m in model.modules())
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert all(sha(ROOT/rel)==v for rel,v in sources.items())
    assert sha(ref['checkpoint'])==protocol['checkpoint_SHA256']
    for handle in handles:handle.remove()
    save('actual_read_files.json',dict(explicit_files_SHA256=sources,checkpoint=dict(path=ref['checkpoint'],SHA256=sha(ref['checkpoint'])),validation_raw_images=[dict(record_id=r['record_id'],paths=[r['deterministic_CFP'],r['deterministic_OCT']]) for r in rows],raw_image_hashes='Reused prior audited image manifest; no claim of rehashing all candidate images',no_Test=True))
    save('completed.json',dict(state='completed',time_unix=time.time(),elapsed_seconds=time.monotonic()-START,actual_interventions=92,multi_val_records=37,single_exact=True,mean_exact=True,source_unchanged=True,checkpoint_unchanged=True,state_SHA256_before=before,state_SHA256_after=after,state_tensor_count=len(model.state_dict()),all_modules_eval=True,all_gradients_none=True,parameters_and_buffers_unchanged=True,training_updates=0,backward=0,peak_reserved_bytes=torch.cuda.max_memory_reserved(),no_Test=True))
    print(json.dumps(dict(state='completed',seconds=time.monotonic()-START)),flush=True)
if __name__=='__main__':
    try:main()
    except Exception as e:
        if not (TASK/'failed.json').exists():save('failed.json',dict(state='failed',stage=STAGE,error_type=type(e).__name__,error=str(e),seconds=time.monotonic()-START))
        traceback.print_exc();sys.exit(1)
