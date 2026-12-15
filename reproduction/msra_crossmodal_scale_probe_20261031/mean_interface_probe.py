"""Two TRAIN records: reuse audited stage1-anchor/post-norm-mean semantics.

No all-dataset extraction, validation metrics, optimizer or backward. The
candidate's zero-up initialization is compared to the same original EI base,
not to the already trained MSRA checkpoint. No predictions are saved.
"""
from pathlib import Path
import copy,json,os,sys,time,traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
OUT=Path(__file__).resolve().parent;DEST=OUT/'mean_interface'
from reproduction.branch_diagnostic_20261019 import read,save,sha,now
from reproduction.msra_crossmodal_scale_probe_20261031.crossmodal_scale_adapter import attach_candidate


def main():
    import torch
    from data import build_dataloader
    from data.dataset import read_rgb_image
    from nets import build_model
    from reproduce import seed_all
    from reproduction.smsa_frozen_repair import load_frozen_baseline
    from reproduction.shared_gate_control_20261019 import tensor_hash
    assert read(OUT/'real_v2/passed.json')['state']=='PASS_INTERFACE_ONLY'
    os.chdir(ROOT);torch.set_num_threads(4);torch.set_grad_enabled(False);seed_all(0)
    assert os.environ.get('EI_USE_SDPA')=='1'
    settings=read(ROOT/'reproduction/settings.json');cfg=read(settings['configs']['fusion'])
    os.environ['DINOV2_B_CKPT']=settings['base_checkpoint']
    tp=copy.deepcopy(cfg['training_params']);tp['num_workers']=0
    loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_train',cfg['paths']['mapping_path'],False)
    authorized_path=ROOT/'reproduction/ei_oct_multi_instance_zero_train_20261025/authorized_records.json'
    by_id={r['record_id']:r for r in read(authorized_path) if r['split']=='train'}
    candidates=[sorted(r[0].split(',')[1].split()) for r in loader.dataset.lst]
    picks=[next(i for i,p in enumerate(candidates) if len(p)>1),next(i for i,p in enumerate(candidates) if len(p)==1)]
    data=[loader.dataset[i] for i in picks];paths=[candidates[i] for i in picks]
    for row,p in zip(data,paths):assert p==sorted(by_id[row[0]]['OCT_paths'])
    xs={k:torch.from_numpy(np.stack([r[1][k] for r in data])).float().cuda() for k in (0,1)}
    model=load_frozen_baseline(build_model(tp['net'],tp,False,'mmc',0).model)
    base_hash=tensor_hash(model.state_dict().items());attach_candidate(model)
    new_hash=tensor_hash(model.smsa_adapters.state_dict().items());model.cuda().eval()
    ctx=dict(anchor=None,override=None,cls={},prompts={},fc={},route=None);handles=[]
    def anchor(module,args):
        if ctx['anchor'] is not None:return ({1:ctx['anchor']},)
    handles.append(model.first_backbones['1'].register_forward_pre_hook(anchor))
    for key in ('0','1'):
        def norm_hook(module,args,out,key=key):
            value=out
            if key=='1' and ctx['override'] is not None:
                value=out.clone();value[:,0]=ctx['override'].to(out.dtype)
            ctx['cls'][key]=value[:,0].clone();return value
        handles.append(model.second_backbones[key].backbone.norm.register_forward_hook(norm_hook))
        def fc_hook(module,args,key=key):ctx['fc'][key]=args[0].clone()
        handles.append(model.second_backbones[key].fc.register_forward_pre_hook(fc_hook))
    def route_hook(module,args):ctx['route']=args[0].clone()
    handles.append(model.route.register_forward_pre_hook(route_hook))
    for key in model.projs_cls:
        def prompt_hook(module,args,out,key=key):ctx['prompts'][key]=out.clone()
        handles.append(model.projs_cls[key].register_forward_hook(prompt_hook))
    def forward(inputs):
        ctx['cls'].clear();ctx['fc'].clear();ctx['prompts'].clear()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):result=model(inputs)
        cls={k:v.clone() for k,v in ctx['cls'].items()}
        assert all(torch.equal(ctx['fc'][k],cls[k]) for k in ('0','1'))
        assert torch.equal(ctx['route'],torch.cat([cls[k] for k in model.modality_names],1))
        return result,cls
    results={};checks=[];forward_count=0
    for enabled in (False,True):
        model._candidate_enabled=enabled;ctx['anchor']=None;ctx['override']=None
        base,c0=forward(xs);forward_count+=1
        prompts={k:v.clone() for k,v in ctx['prompts'].items()}
        features=[[c0['1'][i].clone()] for i in range(len(data))]
        for slot in range(1,max(map(len,paths))):
            views=[]
            for p in paths:
                rel=p[slot] if slot<len(p) else p[0]
                views.append(loader.dataset.aug_img(read_rgb_image(Path(cfg['paths']['image_root'])/rel),1)[None])
            view=torch.from_numpy(np.stack(views)).float().contiguous().cuda()
            assert view.stride()==xs[1].stride()
            ctx['anchor']=xs[1];extra,cls=forward({0:xs[0],1:view});forward_count+=1
            assert all(torch.equal(extra[1][m],base[1][m]) for m in (0,1))
            assert all(torch.equal(ctx['prompts'][k],v) for k,v in prompts.items())
            assert torch.equal(extra[2][0],base[2][0]) and torch.equal(cls['0'],c0['0'])
            for i,p in enumerate(paths):
                if slot<len(p):features[i].append(cls['1'][i].clone())
        pooled=torch.stack([torch.stack(v).mean(0) for v in features])
        ctx['anchor']=None;ctx['override']=pooled
        result,cls=forward(xs);forward_count+=1
        assert torch.equal(cls['1'],pooled)
        assert torch.equal(result[0][1],base[0][1]),'Single-OCT record changed'
        assert torch.equal(result[2][0],base[2][0]) and torch.equal(cls['0'],c0['0'])
        assert all(torch.equal(ctx['prompts'][k],v) for k,v in prompts.items())
        results[enabled]=(result[0].clone(),pooled.clone())
        checks.append(dict(candidate_enabled=enabled,stage1_anchor_exact=True,
                           original_INT_and_CFP_exact=True,mean_CLS_at_original_fc_and_route=True,
                           single_OCT_record_exact=True))
    assert all(torch.equal(a,b) for a,b in zip(results[False],results[True]))
    for handle in handles:handle.remove()
    assert tensor_hash((n,v) for n,v in model.state_dict().items() if not n.startswith('smsa_adapters.'))==base_hash
    assert tensor_hash(model.smsa_adapters.state_dict().items())==new_hash
    assert all(p.grad is None for p in model.parameters())
    sources=read(OUT/'real_v2/passed.json')['source_input_sha256']
    # Earlier original-source hashes are reused from the completed real check;
    # here add the exact small input/interface sources actually reused.
    for p in [Path(__file__),authorized_path,ROOT/'reproduction/ei_oct_multi_instance_zero_train_20261025/frozen_mean_probe_v3.py']:
        sources[str(p)]=sha(p)
    save(DEST/'passed.json',dict(state='PASS_TWO_TRAIN_RECORD_MEAN_INTERFACE',time=now(),
         record_ids=[r[0] for r in data],candidate_counts=list(map(len,paths)),
         same_record_paths_confirmed=True,checks=checks,forward_count=forward_count,
         candidate_initial_mean_logits_and_features_exact_to_original_EI=True,
         mean_logits_max_difference=float((results[False][0]-results[True][0]).abs().max()),
         current_trained_MSRA_metrics_reproduction='NOT_RUN; comparison uses original frozen EI',
         all_candidate_images_used_for_selected_record=True,optimizer_updates=0,
         backward=False,parameters_unchanged=True,gradients_none=True,
         source_input_sha256=sources,no_test=True,classification_metrics='NOT_RUN'))


if __name__=='__main__':
    assert not DEST.exists();DEST.mkdir();started=time.monotonic()
    save(DEST/'started.json',dict(time=now(),pid=os.getpid()))
    try:
        main();save(DEST/'execution.json',dict(state='completed',seconds=time.monotonic()-started))
        print(json.dumps(dict(state='PASS',seconds=time.monotonic()-started)))
    except Exception:
        save(DEST/'failed.json',dict(time=now(),traceback=traceback.format_exc(),automatic_retry=False))
        raise
