"""Frozen EI/MSRA OCT-instance probe. No optimizer, backward, Test or source edit.

The original full forward is used throughout. Additional OCT views are presented
only to stage2: a first-OCT pre-hook anchors stage1 to its original selected image.
The readout condition substitutes mean(post-norm per-view CLS) at that same
post-norm CLS interface; original OCT fc and router run unchanged.
"""
from pathlib import Path
import copy,csv,hashlib,importlib.util,json,os,sys,time,traceback
from collections import defaultdict
import numpy as np

ROOT=Path(__file__).resolve().parents[2];TASK=Path(__file__).resolve().parent;OUT=TASK/'layout_consistent_run'
sys.path.insert(0,str(ROOT))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(name,data):
    with (OUT/name).open('x',encoding='utf-8') as f:json.dump(data,f,ensure_ascii=False,indent=2)
def writecsv(name,rows):
    with (OUT/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

STAGE='initial_source_checks';START=time.monotonic()
def main():
    global STAGE
    save('started.json',dict(pid=os.getpid(),time_unix=time.time(),mode='frozen_forward_only',training_updates=0))
    import torch
    from data import build_dataloader
    from data.dataset import read_rgb_image
    from nets import build_model
    from reproduce import seed_all
    from reproduction.ccf_residual_20261021 import load_msra_baseline
    from reproduction.shared_gate_control_20261019 import tensor_hash
    assert os.environ.get('EI_USE_SDPA')=='1'
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(4);torch.set_grad_enabled(False);seed_all(0)
    p=read(TASK/'protocol.json');assert p['training_updates']==0 and not p['allow_backward']
    cfg=read(ROOT/'runtime_configs/mmc_dinov2_b_ei_modal01_all_sgd_ft_448.json')
    settings=read(ROOT/'reproduction/settings.json')
    ref=read(ROOT/'reproduction/fusion_gradient_repair_20261021/baseline_msra_reference.json')
    assert ref['checkpoint_sha256']==p['baseline_checkpoint_SHA256']
    assert sha(ref['checkpoint'])==p['baseline_checkpoint_SHA256']
    assert sha(ref['validation_npz'])==p['baseline_prediction_SHA256']
    source_checks={}
    for rel,h in p['source_SHA256'].items():
        actual=sha(ROOT/rel);assert actual==h,(rel,actual,h);source_checks[rel]=actual
    manifest=read(TASK/'candidate_image_manifest.json')
    for rel,item in manifest.items():
        q=Path(cfg['paths']['image_root'])/rel
        assert sha(q)==item['file_SHA256'],rel
    spec=importlib.util.spec_from_file_location('audited_metrics',ROOT/'reproduction/demo_metric_audit_20261022/single_label_metrics.py')
    metricsmod=importlib.util.module_from_spec(spec);spec.loader.exec_module(metricsmod)
    tp=copy.deepcopy(cfg['training_params']);tp['num_workers']=0
    val=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_val',cfg['paths']['mapping_path'],False)
    train=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_train_balance',cfg['paths']['mapping_path'],False)
    unique={}
    for row in train.dataset.lst:
        assert row[0] not in unique or unique[row[0]]==row;unique[row[0]]=row
    train.dataset.lst=list(unique.values())
    assert len(train.dataset)==610 and len(val.dataset)==79
    authorized=read(TASK/'authorized_records.json')
    by_id={r['record_id']:r for r in authorized}
    for split,loader in [('train',train),('val',val)]:
        assert [r[0] for r in loader.dataset.lst]==[r['record_id'] for r in authorized if r['split']==split]
    assert not set(unique)&{r[0] for r in val.dataset.lst}
    STAGE='load_frozen_model'
    model=load_msra_baseline(build_model(tp['net'],tp,False,'mmc',0).model,ref).cuda().eval()
    assert model.proj_dim==768 and not any(x.requires_grad for x in model.parameters())
    before=tensor_hash(model.state_dict().items())
    assert before==p['baseline_state_SHA256']
    assert not any(m.training for m in model.modules())
    bn_before={n:{k:v.detach().cpu().clone() for k,v in m.state_dict().items()} for n,m in model.named_modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)}
    # This dict controls only observational hooks and the two explicit interventions.
    ctx={'anchor':None,'override':None,'cls':{},'fc_input':{},'route_input':None,'prompts':{}}
    handles=[]
    def first_oct_anchor(module,args):
        if ctx['anchor'] is not None:
            assert len(args)==1 and set(args[0])=={1}
            return ({1:ctx['anchor']},)
    handles.append(model.first_backbones['1'].register_forward_pre_hook(first_oct_anchor))
    def norm_hook(key):
        def hook(module,args,out):
            assert out.ndim==3 and out.shape[-1]==768
            value=out
            if key=='1' and ctx['override'] is not None:
                assert ctx['override'].shape==out[:,0].shape
                value=out.clone();value[:,0]=ctx['override'].to(out.dtype)
            ctx['cls'][key]=value[:,0].detach().clone()
            return value
        return hook
    for key in ('0','1'):
        handles.append(model.second_backbones[key].backbone.norm.register_forward_hook(norm_hook(key)))
        def fc_hook(module,args,key=key):ctx['fc_input'][key]=args[0].detach().clone()
        handles.append(model.second_backbones[key].fc.register_forward_pre_hook(fc_hook))
    def route_hook(module,args):ctx['route_input']=args[0].detach().clone()
    handles.append(model.route.register_forward_pre_hook(route_hook))
    for key in model.projs_cls:
        def prompt_hook(module,args,out,key=key):ctx['prompts'][key]=out.detach().clone()
        handles.append(model.projs_cls[key].register_forward_hook(prompt_hook))
    def forward(xs):
        ctx['cls'].clear();ctx['fc_input'].clear();ctx['route_input']=None;ctx['prompts'].clear()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):r=model(xs)
        c={k:v.clone() for k,v in ctx['cls'].items()}
        assert all(torch.equal(ctx['fc_input'][k],c[k]) for k in ('0','1'))
        assert torch.equal(ctx['route_input'],torch.cat([c[k] for k in model.modality_names],dim=1))
        return r,c
    baseline=np.load(ref['validation_npz'],allow_pickle=False)
    STAGE='exact_single_view_baseline_reproduction'
    ids_a=[];ys_a=[];scores_a=[]
    for ids,xs,y in val:
        x={k:v.float().cuda() for k,v in xs.items()}
        r,c=forward(x);ids_a+=list(ids);ys_a+=y.tolist();scores_a.append(r[0].float().cpu().numpy())
    scores_a=np.concatenate(scores_a);ys_a=np.array(ys_a)
    np.savez_compressed(OUT/'single_view_reproduction.npz',ids=np.array(ids_a),labels=ys_a,scores=scores_a)
    align=np.array_equal(np.array(ids_a),baseline['ids']) and np.array_equal(ys_a,baseline['labels'])
    exact=align and np.array_equal(scores_a,baseline['scores'])
    check=dict(aligned=align,logits_exact=exact,max_abs_logits_difference=float(np.max(np.abs(scores_a-baseline['scores']))) if align else 'UNKNOWN',
        argmax_exact=bool(np.array_equal(scores_a.argmax(1),baseline['scores'].argmax(1))) if align else False,
        source_prediction=ref['validation_npz'],source_SHA256=sha(ref['validation_npz']),checkpoint_SHA256=sha(ref['checkpoint']))
    save('baseline_reproduction_check.json',check)
    if not exact:raise RuntimeError('STOP: original single-view logits did not exactly reproduce; no mean-pooling comparison performed')
    assert int((scores_a.argmax(1)==ys_a).sum())==67
    save('source_checks.json',dict(source_SHA256=source_checks,state_SHA256=before,checkpoint_SHA256=sha(ref['checkpoint']),
        original_prediction_exact=True,image_files_checked=len(manifest),all_parameters_frozen=True,all_modules_eval=True))
    print(json.dumps({'stage':'baseline_exact_pass','correct':67,'cases':79}),flush=True)
    all_feature_stats=[];outputs={};interface_checks=[]
    STAGE='extract_frozen_per_view_features'
    for split,loader in [('val',val),('train',train)]:
        flat_features=[];offsets=[0];ids_all=[];ys=[];base_logits=[];mean_logits=[];counts=[]
        for batch_no,(ids,xs,y) in enumerate(loader):
            x={k:v.float().cuda() for k,v in xs.items()};ctx['anchor']=None;ctx['override']=None
            r0,c0=forward(x);base0=r0[0].float().cpu().numpy()
            prompts0={k:v.clone() for k,v in ctx['prompts'].items()}
            candidates=[sorted(by_id[rid]['OCT_paths']) for rid in ids]
            counts_batch=[len(z) for z in candidates]
            features=[[c0['1'][i].clone()] for i in range(len(ids))]
            for slot in range(1,max(counts_batch)):
                # Baseline CFP unchanged. Hold the entire stage1 OCT input to A.
                per_view=[]
                for i,paths in enumerate(candidates):
                    selected=paths[slot] if slot<len(paths) else paths[0]
                    image=read_rgb_image(Path(cfg['paths']['image_root'])/selected)
                    per_view.append(loader.dataset.aug_img(image,1)[None])
                view_tensor=torch.from_numpy(np.stack(per_view)).float().contiguous().cuda()
                assert view_tensor.stride()==x[1].stride(), 'Additional view layout differs from original loader'
                ctx['anchor']=x[1];ctx['override']=None
                rr,cc=forward({0:x[0],1:view_tensor})
                # First-stage scores and the CFP branch must remain exactly A.
                assert all(torch.equal(rr[1][m],r0[1][m]) for m in (0,1)), 'Stage1 changed despite fixed anchor'
                assert all(torch.equal(ctx['prompts'][k],v) for k,v in prompts0.items()),'INT projection output changed'
                assert torch.equal(rr[2][0],r0[2][0]) and torch.equal(cc['0'],c0['0']), 'CFP/INT semantics changed'
                for i,n in enumerate(counts_batch):
                    if slot<n:features[i].append(cc['1'][i].clone())
            pooled=torch.stack([torch.stack(v).mean(0) for v in features])
            # Same original forward/readout; change only OCT post-norm CLS.
            ctx['anchor']=None;ctx['override']=pooled
            rb,cb=forward(x)
            ctx['override']=None
            assert torch.equal(rb[2][0],r0[2][0]) and torch.equal(cb['0'],c0['0'])
            assert all(torch.equal(ctx['prompts'][k],v) for k,v in prompts0.items())
            assert torch.equal(cb['1'],pooled)
            base_np=r0[0].float().cpu().numpy();mean_np=rb[0].float().cpu().numpy()
            for i,n in enumerate(counts_batch):
                if n==1:assert np.array_equal(base_np[i],mean_np[i]),'I=1 condition changed'
                values=torch.stack(features[i]).float().cpu().numpy()
                assert values.shape==(n,768) and np.isfinite(values).all()
                image_hashes=[manifest[rel]['file_SHA256'] for rel in candidates[i]]
                for ai in range(n):
                    for bi in range(ai+1,n):
                        if image_hashes[ai]==image_hashes[bi]:
                            assert np.array_equal(values[ai],values[bi]), 'Identical image still yields different features'
                norm=np.linalg.norm(values,axis=1);unit=values/np.maximum(norm[:,None],1e-30)
                cos=unit@unit.T;pair=cos[np.triu_indices(n,1)]
                exact_unique=len({hashlib.sha256(v.tobytes()).hexdigest() for v in values})
                max_l2=max((float(np.linalg.norm(values[a]-values[b])) for a in range(n) for b in range(a+1,n)),default=0.)
                all_feature_stats.append(dict(split=split,record_id=ids[i],label=int(y[i]),OCT_candidates=n,
                    feature_shape=f'{n}x768',unique_exact_features=exact_unique,pair_count=int(len(pair)),
                    cosine_min=float(pair.min()) if len(pair) else 'NA_SINGLE_INSTANCE',
                    cosine_mean=float(pair.mean()) if len(pair) else 'NA_SINGLE_INSTANCE',
                    cosine_max=float(pair.max()) if len(pair) else 'NA_SINGLE_INSTANCE',max_pair_L2=max_l2,
                    all_features_identical=exact_unique==1,duplicate_image_bytes=by_id[ids[i]]['duplicate_file_bytes_within_record'],
                    source='actual second OCT backbone.norm output CLS; same CFP and anchored stage1 OCT; eval BF16'))
                flat_features.extend(values);offsets.append(len(flat_features));counts.append(n)
            ids_all+=list(ids);ys+=y.tolist();base_logits.append(base_np);mean_logits.append(mean_np)
            interface_checks.append(dict(split=split,batch=batch_no,stage1_exact=True,INT_projection_outputs_exact=True,CFP_branch_exact=True,fc_and_route_input_verified=True,single_instance_exact=True))
            if batch_no%10==0:
                print(json.dumps({'stage':'features','split':split,'records':len(ids_all),'elapsed_seconds':round(time.monotonic()-START,2)}),flush=True)
        logits_a=np.concatenate(base_logits);logits_b=np.concatenate(mean_logits);labels=np.array(ys)
        if split=='val':assert np.array_equal(logits_a,scores_a) and np.array_equal(np.array(ids_all),baseline['ids'])
        np.savez_compressed(OUT/f'{split}_per_OCT_CLS.npz',ids=np.array(ids_all),labels=labels,offsets=np.array(offsets),
            candidate_counts=np.array(counts),features=np.asarray(flat_features,dtype=np.float32),single_logits=logits_a,mean_logits=logits_b)
        outputs[split]=dict(ids=ids_all,labels=labels,counts=np.array(counts),single=logits_a,mean=logits_b)
    writecsv('逐图特征差异统计.csv',all_feature_stats)
    save('interface_checks.json',interface_checks)
    varied=[r for r in all_feature_stats if r['OCT_candidates']>1 and r['unique_exact_features']>1]
    if not varied:raise RuntimeError('STOP: all multi-image features identical; no candidate evidence')
    STAGE='same_code_softmax_evaluation'
    valout=outputs['val'];a=metricsmod.evaluate(valout['single'],valout['labels'])['metrics']['softmax']
    b=metricsmod.evaluate(valout['mean'],valout['labels'])['metrics']['softmax']
    save('full_metrics.json',dict(single=a,mean=b,class_order=list(metricsmod.CLASS_NAMES),protocol='single_label_metrics.evaluate / softmax, fixed four-class Macro'))
    def softmax(z):
        z=z.astype(np.float64);t=np.exp(z-z.max(1,keepdims=True));return t/t.sum(1,keepdims=True)
    ap=softmax(valout['single']);bp=softmax(valout['mean']);y=valout['labels'];preda=ap.argmax(1);predb=bp.argmax(1)
    changes=[]
    for i,rid in enumerate(valout['ids']):
        row=dict(record_id=rid,true_class=int(y[i]),OCT_candidates=int(valout['counts'][i]),single_prediction=int(preda[i]),mean_prediction=int(predb[i]),
            corrected=bool(preda[i]!=y[i] and predb[i]==y[i]),new_error=bool(preda[i]==y[i] and predb[i]!=y[i]),prediction_changed=bool(preda[i]!=predb[i]))
        for c in range(4):row[f'single_prob_{c}']=float(ap[i,c]);row[f'mean_prob_{c}']=float(bp[i,c])
        changes.append(row)
    writecsv('逐样本预测变化.csv',changes)
    save('comparison_summary.json',dict(corrected=sum(r['corrected'] for r in changes),new_errors=sum(r['new_error'] for r in changes),
        changed=sum(r['prediction_changed'] for r in changes),varied_multi_image_records=len(varied),
        single_instance_exact=True,mean_effect='diagnostic development comparison only',all_masks_untouched=True))
    STAGE='final_immutability_check'
    assert tensor_hash(model.state_dict().items())==before
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert not any(m.training for m in model.modules())
    for n,m in model.named_modules():
        if n in bn_before:assert all(torch.equal(v.detach().cpu(),bn_before[n][k]) for k,v in m.state_dict().items())
    assert all(sha(ROOT/rel)==h for rel,h in source_checks.items())
    assert sha(ref['checkpoint'])==p['baseline_checkpoint_SHA256']
    for h in handles:h.remove()
    save('completed.json',dict(state='completed',device=torch.cuda.get_device_name(0),elapsed_seconds=time.monotonic()-START,
        checkpoint_SHA256=p['baseline_checkpoint_SHA256'],state_SHA256_before=before,state_SHA256_after=before,
        parameters_and_buffers_unchanged=True,all_gradients_none=True,all_modules_eval=True,optimizer_step=0,backward=0,
        train_records=610,val_records=79,all_input_image_hashes_match=True,no_Test=True,peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        baseline_exact=True,feature_variation_records=len(varied),source_unchanged=True))
    print(json.dumps({'state':'completed','seconds':time.monotonic()-START}),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        # Evidence preserved; no automatic retry, no source/checkpoint changes.
        if not (OUT/'failed.json').exists():save('failed.json',dict(state='failed',stage=STAGE,error_type=type(e).__name__,error=str(e),elapsed_seconds=time.monotonic()-START))
        traceback.print_exc();sys.exit(1)
