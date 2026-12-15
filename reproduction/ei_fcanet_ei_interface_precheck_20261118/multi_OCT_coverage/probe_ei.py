"""Native-EI, fixed training batch, no parameter updates; never run calibration/Test."""
from pathlib import Path
import os,sys,json,time,hashlib,copy,csv,traceback
os.environ.setdefault('EI_USE_SDPA','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent
ROOT=Path('/root/autodl-tmp/ei_reproduction_20261017/code')
S=ROOT/'reproduction/ei_correction_calibration_protocol_20261118'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(S))
from run_chain import read,sha,state_hash,seed,config,checkpoint
from gate import OCTFrequencyGate
def save(n,v):
    with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def emit(v):print(json.dumps(v,ensure_ascii=True),flush=True)
def compare(a,b,name):
    import torch
    assert a.shape==b.shape and a.dtype==b.dtype,(name,a.shape,b.shape,a.dtype,b.dtype)
    delta=float((a.detach().float()-b.detach().float()).abs().max())
    assert torch.equal(a.detach(),b.detach()),(name,'not bitwise equal',delta)
    return dict(name=name,shape=list(a.shape),dtype=str(a.dtype),max_abs_delta=delta,bitwise_equal=True)

def main():
    import torch,numpy as np,subprocess
    from torch.nn import functional as F
    from data import build_dataloader
    from data.dataset import read_rgb_image
    from nets import build_model
    sys.path.insert(0,str(ROOT/'reproduction/ei_dsmil_patch_interface_20261108'))
    from integration_helpers import controlled_readout,collect_bags
    start=time.monotonic();seed();p=read(H/'protocol_locked.json')
    assert not (H/'started.json').exists()
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader'],text=True).strip()
    assert not apps,('GPU occupied',apps)
    lock=read(S/'execution_lock.json');sourcehash={}
    for rel,digest in lock['source_SHA256'].items():
        q=ROOT/rel;sourcehash[str(q)]=sha(q);assert sourcehash[str(q)]==digest,rel
    for q,expected in [(H/'FcaNet_layer.py',p['author_source_SHA256']),
        (S/'split_execution.json',p['split_SHA256']),(S/'collections/upstream_unique/anno.txt',p['annotation_SHA256']),
        (Path('/root/ei_full_cls_train390_readout_20261118/train390_outputs.npz'),p['reference_train_cache_SHA256']),
        (checkpoint('EI'),p['source_checkpoint_SHA256'])]:
        sourcehash[str(q)]=sha(q);assert sourcehash[str(q)]==expected,str(q)
    reference=dict(np.load('/root/ei_full_cls_train390_readout_20261118/train390_outputs.npz',allow_pickle=False))
    split=read(S/'split_execution.json');runtime=read(S/'runtime_verified.json');cfg=config('EI',runtime)
    tp=copy.deepcopy(cfg['training_params']);tp['num_workers']=0
    loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'upstream_unique',str(S/'mapping.json'),False)
    assert [r for r,c in loader.dataset.lst]==split['upstream_ids'] and not loader.dataset.train
    selected=p['selected_indices'];from torch.utils.data._utils.collate import default_collate
    ids,xs,y=default_collate([loader.dataset[int(i)] for i in selected]);assert len(ids)==8 and list(ids)==reference['ids'][selected].tolist()
    assert not set(ids)&set(split['calibration_ids']+split['development_ids']+split['quarantine_ids'])
    model=build_model(tp['net'],tp,False,'mmc',0).model
    model.load_state_dict(torch.load(checkpoint('EI'),map_location='cpu',weights_only=True),strict=True)
    model.cuda().eval().requires_grad_(False)
    before=state_hash(model);assert before==p['source_state_SHA256'] and not hasattr(model,'smsa_adapters')
    original_param_count=sum(t.numel() for t in model.parameters())
    save('started.json',dict(pid=os.getpid(),records=list(ids),original_model_training=False,optimizer=False,updates=0))
    torch.cuda.reset_peak_memory_stats();x={k:v.float().contiguous().cuda() for k,v in xs.items()};y=y.cuda()
    oct_model=model.second_backbones['1'].backbone
    patch_size=tuple(oct_model.patch_embed.patch_size)
    grid=(x[1].shape[-2]//patch_size[0],x[1].shape[-1]//patch_size[1])
    assert grid==(32,32) and patch_size==(14,14) and tuple(x[1].shape[-2:])==(448,448)
    prefix=1+int(oct_model.num_register_tokens);assert prefix==5
    rows=[];checks=[];gstate={};gradient_payload={};active={'gate':None,'trace':[]}

    def gate_hook(block,args):
        tokens=args[0]
        assert tokens.ndim==3 and tokens.shape[1:]==(prefix+1024+1,768),tokens.shape
        if active['gate'] is None:return None
        patches=tokens[:,prefix:prefix+1024]
        changed=active['gate'](patches)
        assert torch.equal(changed.detach(),patches.detach()),'Zero-init Patch identity failed'
        out=torch.cat([tokens[:,:prefix],changed,tokens[:,prefix+1024:]],dim=1)
        assert torch.equal(out[:,:prefix].detach(),tokens[:,:prefix].detach())
        assert torch.equal(out[:,prefix+1024:].detach(),tokens[:,prefix+1024:].detach())
        active['trace'].append(dict(full_tokens=list(tokens.shape),patches=list(patches.shape),
            prefix=prefix,INT_suffix=1,patch_identity=True,prefix_and_INT_unchanged=True))
        return (out,)+args[1:]

    with controlled_readout(model) as ctx:
        with torch.inference_mode():
            single,base,bags,c0,prompt0=collect_bags(model,loader,ids,x,ctx)
        route_input0=ctx['route_input'].clone()
        checks.append(compare(base[0].float().cpu(),torch.from_numpy(reference['mean'][selected]),'existing390_native_mean_cache'))
        checks.append(compare(single[0].float().cpu(),torch.from_numpy(reference['single'][selected]),'existing390_native_single_cache'))
        checks.append(compare(c0['0'].float().cpu(),torch.from_numpy(reference['CFP_CLS'][selected]),'existing_CFP_CLS'))
        means=torch.stack([v.mean(0) for v in bags])
        checks.append(compare(means.float().cpu(),torch.from_numpy(reference['OCT_mean_CLS'][selected]),'existing_OCT_mean_CLS'))
        handles=[oct_model.blocks[-1].register_forward_pre_hook(gate_hook)]
        # Additional norm capture keeps the graph; the established readout's metadata capture is detached.
        live={'cls':None}
        def capture_norm(module,args,out):live['cls']=out[:,0]
        handles.append(oct_model.norm.register_forward_hook(capture_norm))

        def forward_live(inp,pooled=None,anchor=None):
            ctx.update(override=pooled,anchor=anchor,cls={},prompts={},route_input=None)
            with torch.autocast('cuda',dtype=torch.bfloat16):result=model(inp)
            return result,live['cls'],{k:v.clone() for k,v in ctx['prompts'].items()}

        def collect_live():
            first,firstcls,pr=forward_live(x)
            paths=[sorted(r.split(',')[1].split()) for r in ids]
            views=[[firstcls[i]] for i in range(len(ids))]
            for slot in range(1,max(map(len,paths))):
                images=[loader.dataset.aug_img(read_rgb_image(Path(loader.dataset.img_root)/(v[slot] if slot<len(v) else v[0])),1)[None] for v in paths]
                image=torch.from_numpy(np.stack(images)).float().contiguous().cuda()
                assert image.stride()==x[1].stride()
                extra,cls,epr=forward_live({0:x[0],1:image},anchor=x[1])
                assert torch.equal(extra[2][0].detach(),first[2][0].detach())
                assert all(torch.equal(epr[k],pr[k]) for k in pr)
                for i,v in enumerate(paths):
                    if slot<len(v):views[i].append(cls[i])
            pooled=torch.stack([torch.stack(v).mean(0) for v in views])
            result,cls,mpr=forward_live(x,pooled=pooled)
            assert all(torch.equal(mpr[k],pr[k]) for k in pr)
            return result,pooled,mpr

        first_parameters=None
        try:
            for method in ['top1','top16']:
                gate=OCTFrequencyGate(method).cuda().eval()
                assert sum(v.numel() for v in gate.parameters())==73728
                if first_parameters is None:first_parameters={n:v.detach().clone() for n,v in gate.named_parameters()}
                else:assert all(torch.equal(v,first_parameters[n]) for n,v in gate.named_parameters())
                before_gate=state_hash(gate);active.update(gate=gate,trace=[])
                with torch.no_grad():out,pooled,prompts=collect_live()
                for name,left,right in [('inference_final_logits',out[0],base[0]),('inference_CFP_scores',out[2][0],base[2][0]),
                    ('inference_OCT_scores',out[2][1],base[2][1]),('inference_route',out[3],base[3]),('inference_mean_CLS',pooled,means),
                    ('inference_route_input',ctx['route_input'],route_input0)]:checks.append(dict(method=method,**compare(left,right,name)))
                assert all(torch.equal(prompts[k],prompt0[k]) for k in prompt0)
                gate.train()  # Only the isolated Linear/ReLU gate; original EI remains eval.
                with torch.enable_grad():
                    gout,gpooled,gprompts=collect_live()
                    for name,left,right in [('gradient_final_logits',gout[0],base[0]),('gradient_CFP_scores',gout[2][0],base[2][0]),
                        ('gradient_OCT_scores',gout[2][1],base[2][1]),('gradient_route',gout[3],base[3]),('gradient_mean_CLS',gpooled,means)]:
                        checks.append(dict(method=method,**compare(left,right,name)))
                    assert gout[2][1].requires_grad and gpooled.requires_grad
                    assert not gout[0].requires_grad,'Untouched original final logits should remain detached from the gate'
                    loss=F.cross_entropy(gout[2][1].float(),y)
                    fusion_loss=F.cross_entropy(gout[0].float(),y)
                    params=list(gate.named_parameters());grads=torch.autograd.grad(loss,[v for n,v in params],allow_unused=True)
                assert torch.isfinite(loss) and torch.isfinite(fusion_loss)
                assert all(g is not None and torch.isfinite(g).all() for g in grads)
                assert float(grads[0].float().norm())==0 and float(grads[1].float().norm())>0
                for (name,value),grad in zip(params,grads):
                    rows.append(dict(method=method,parameter=name,present=True,finite=True,norm=float(grad.float().norm()),
                        auxiliary_CE=float(loss.detach()),fusion_CE=float(fusion_loss.detach()),
                        auxiliary_loss_requires_grad=True,fusion_loss_requires_grad=False,updates=0))
                    gradient_payload[method+'_'+name]=grad.float().cpu().numpy()
                assert state_hash(gate)==before_gate and all(v.grad is None for v in gate.parameters())
                assert all(not m.training for m in model.modules()) and all(not v.requires_grad and v.grad is None for v in model.parameters())
                assert sum(t.numel() for t in model.parameters())==original_param_count
                gstate[method]=dict(state_unchanged=True,parameters=73728,trace=list(active['trace']),last_metadata=gate.last_metadata)
                emit(dict(method=method,status='INITIALIZATION_AND_AUX_GRADIENT_PASS',loss=float(loss.detach())))
                gradient_payload[method+'_final_logits']=gout[0].float().detach().cpu().numpy()
                gradient_payload[method+'_OCT_logits']=gout[2][1].float().detach().cpu().numpy()
                active['gate']=None
        finally:
            for handle in handles:handle.remove()
    assert state_hash(model)==before
    assert all(sha(Path(q))==digest for q,digest in sourcehash.items())
    with (H/'gradient_and_initial_outputs.npz').open('xb') as f:
        np.savez_compressed(f,ids=np.asarray(ids),labels=y.cpu().numpy(),baseline_logits=base[0].float().cpu().numpy(),**gradient_payload)
    with (H/'gradient_checks.csv').open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    save('completed.json',dict(status='REAL_EI_NATIVE_BF16_PRECHECK_PASS_STOPPED',records=8,record_ids=list(ids),
        OCT_counts=[len(bag) for bag in bags],class_counts=torch.bincount(y,minlength=4).cpu().tolist(),
        source_checkpoint_SHA256=p['source_checkpoint_SHA256'],source_state_SHA256=before,source_SHA256=sourcehash,
        native_cache_reference_bitwise=True,all_initialization_checks=checks,variants=gstate,
        original_parameters_buffers_unchanged=True,all_original_gradients_none=True,all_original_eval=True,
        gate_parameters_buffers_unchanged=True,optimizer=False,updates=0,training_started=False,
        gradient_objective='original second-stage OCT auxiliary CE only',final_fusion_loss_detached_as_expected=True,
        calibration97=False,development122=False,Test=False,seconds=time.monotonic()-start,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),GPU=torch.cuda.get_device_name(0)))
    emit(dict(status='COMPLETE_NO_UPDATES_STOPPED',seconds=time.monotonic()-start))

if __name__=='__main__':
    try:main()
    except Exception:
        save('failed.json',dict(traceback=traceback.format_exc(),no_training=True,no_automatic_retry=True));raise
