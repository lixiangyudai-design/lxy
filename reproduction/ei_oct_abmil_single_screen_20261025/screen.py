"""One fixed cached-feature ABMIL run. Formal validation only at 0 and147."""
from pathlib import Path
import copy,csv,hashlib,importlib.util,json,os,sys,time,traceback
from collections import Counter
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from abmil_pool import OCTAttentionPool

ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
SRC=ROOT/'reproduction/ei_oct_multi_instance_zero_train_20261025/layout_consistent_run'
sys.path.insert(0,str(ROOT))
STAGE='initial';UPDATES=0;START=time.monotonic()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def save(name,data):
    with (OUT/name).open('x',encoding='utf-8') as f:json.dump(data,f,ensure_ascii=False,indent=2)
def inventory(model):
    ans={}
    for n,v in model.state_dict().items():
        x=v.detach().cpu().contiguous()
        ans[n]=dict(shape=list(x.shape),dtype=str(x.dtype),SHA256=hashlib.sha256(x.numpy().tobytes()).hexdigest())
    return ans

def main():
    global STAGE,UPDATES
    from data import build_dataloader
    from nets import build_model
    from nets.optimizer import Optimizer
    from reproduce import seed_all
    from reproduction.ccf_residual_20261021 import load_msra_baseline
    from reproduction.shared_gate_control_20261019 import tensor_hash
    save('started.json',dict(pid=os.getpid(),time_unix=time.time(),max_updates=147,seed=0))
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported() and os.environ.get('EI_USE_SDPA')=='1'
    torch.set_num_threads(4);seed_all(0)
    p=read(OUT/'run_config.json');assert p['max_optimizer_step_calls']==147 and p['gradient_interpretation_user_confirmed']
    cfg_path=ROOT/'runtime_configs/mmc_dinov2_b_ei_modal01_all_sgd_ft_448.json';cfg=read(cfg_path)
    tp=copy.deepcopy(cfg['training_params']);tp['num_workers']=0;tp['inter_val']=147
    for k,v in p['optimizer_from_current_runtime_config'].items():assert tp[k]==v,(k,tp[k],v)
    checks={}
    for rel,h in p['source_SHA256'].items():assert sha(ROOT/rel)==h,rel;checks[str(ROOT/rel)]=h
    for name,h in p['authoritative_input_SHA256'].items():
        f=ROOT/name[5:] if name.startswith('ROOT:') else SRC/name
        assert sha(f)==h,name;checks[str(f)]=h
    checks[str(cfg_path)]=sha(cfg_path)
    ref=read(ROOT/'reproduction/fusion_gradient_repair_20261021/baseline_msra_reference.json')
    assert sha(ref['checkpoint'])==p['baseline_checkpoint_SHA256'];checks[ref['checkpoint']]=p['baseline_checkpoint_SHA256']
    data={s:dict(np.load(SRC/f'{s}_per_OCT_CLS.npz',allow_pickle=False)) for s in ('train','val')}
    mappings=read(ROOT/'datasplit/mapping_mmc-amd.json');assert [mappings[n] for n in p['class_order']]==[0,1,2,3]
    index={str(rid):i for i,rid in enumerate(data['train']['ids'])}
    rows=[];labels=[]
    for line in (ROOT/'datasplit/mmc-amd_train_balance/anno.txt').read_text().splitlines():
        rid,label=line.rsplit('\t',1);i=index[rid];assert int(data['train']['labels'][i])==mappings[label]
        rows.append(i);labels.append(mappings[label])
    assert len(rows)==1168 and Counter(labels)==Counter({0:292,1:292,2:292,3:292})
    assert not set(index)&set(map(str,data['val']['ids']))
    for split,total in [('train',610),('val',79)]:
        z=data[split];assert len(z['ids'])==total and z['features'].shape[1]==768 and np.isfinite(z['features']).all()
        assert np.array_equal(np.diff(z['offsets']),z['candidate_counts'])
        z['cuda_features']=torch.from_numpy(z['features']).float().contiguous().cuda()
    # Verify exact val record ordering and candidate membership from formal annotation.
    val=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_val',cfg['paths']['mapping_path'],False)
    assert [r[0] for r in val.dataset.lst]==data['val']['ids'].tolist()
    for i,(rid,label) in enumerate(val.dataset.lst):
        assert mappings[label]==int(data['val']['labels'][i])
        assert len(rid.split(',')[1].split())==int(data['val']['candidate_counts'][i])
    spec=importlib.util.spec_from_file_location('same_metrics',ROOT/'reproduction/demo_metric_audit_20261022/single_label_metrics.py')
    mm=importlib.util.module_from_spec(spec);spec.loader.exec_module(mm)
    save('actual_runtime_config_snapshot.json',cfg)
    save('verified_input_sources.json',checks)
    STAGE='load_frozen_EI_MSRA'
    base=load_msra_baseline(build_model(tp['net'],tp,False,'mmc',0).model,ref).cuda().eval()
    assert base._smsa_enabled and base.proj_dim==768
    assert all(not q.requires_grad and q.grad is None for q in base.parameters()) and not any(m.training for m in base.modules())
    before_hash=tensor_hash(base.state_dict().items());assert before_hash==p['baseline_state_SHA256']
    before=inventory(base);save('frozen_state_before.json',before)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0);pool=OCTAttentionPool().cuda()
    assert sum(q.numel() for q in pool.parameters())==49280
    def bag(split,i):
        z=data[split];a,b=map(int,z['offsets'][i:i+2]);return z['cuda_features'][a:b]
    # All bags, not a favorable subset: strict initialization and K=1 tests.
    for split in ('train','val'):
        for i in range(len(data[split]['ids'])):
            x=bag(split,i);v,w=pool(x)
            assert torch.equal(w,torch.full_like(w,1/len(w)))
            assert torch.equal(v,x.mean(0,keepdim=True))
            if len(x)==1:assert w.item()==1 and torch.equal(v,x)
    ctx={'override':None,'cls':{},'prompts':{}};hooks=[]
    for k in ('0','1'):
        def nh(module,args,out,k=k):
            z=out
            if k=='1' and ctx['override'] is not None:
                z=out.clone();z[:,0]=ctx['override'].to(out.dtype)
            ctx['cls'][k]=z[:,0].detach().clone();return z
        hooks.append(base.second_backbones[k].backbone.norm.register_forward_hook(nh))
    for k in base.projs_cls:
        def ph(module,args,out,k=k):ctx['prompts'][k]=out.detach().clone()
        hooks.append(base.projs_cls[k].register_forward_hook(ph))
    def forward(xs,override):
        ctx['override']=override;ctx['cls'].clear();ctx['prompts'].clear()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):r=base(xs)
        return r,{k:v.clone() for k,v in ctx['cls'].items()},{k:v.clone() for k,v in ctx['prompts'].items()}
    controls={};validation={}
    def evaluate(step,initial=False):
        pool.eval();actual=[];aa=[];bb=[];ids_all=[];ys_all=[];offset=0
        for batch,(ids,xs,yy) in enumerate(val):
            xs={k:v.float().cuda() for k,v in xs.items()};indices=range(offset,offset+len(ids))
            with torch.inference_mode():
                pooled=torch.cat([pool(bag('val',i))[0] for i in indices],0)
                if initial:
                    ra,ca,pa=forward(xs,None)
                    mean=torch.cat([bag('val',i).mean(0,keepdim=True) for i in indices],0)
                    rb,cb,pb=forward(xs,mean)
                    rc,cc,pc=forward(xs,pooled)
                    for k in (0,1):assert torch.equal(ra[1][k],rb[1][k]) and torch.equal(rb[1][k],rc[1][k])
                    assert torch.equal(ra[2][0],rb[2][0]) and torch.equal(rb[2][0],rc[2][0])
                    assert torch.equal(ca['0'],cb['0']) and torch.equal(cb['0'],cc['0'])
                    assert all(torch.equal(pa[k],pb[k]) and torch.equal(pb[k],pc[k]) for k in pa)
                    assert torch.equal(rb[2][1],rc[2][1]) and torch.equal(rb[3],rc[3])
                    assert torch.equal(rb[0],rc[0])
                    controls[batch]=dict(cfp=cb['0'].cpu(),first={k:v.cpu() for k,v in rb[1].items()},
                        cfp_scores=rb[2][0].cpu(),prompts={k:v.cpu() for k,v in pb.items()})
                    aa.append(ra[0].float().cpu().numpy());bb.append(rb[0].float().cpu().numpy())
                else:
                    rc,cc,pc=forward(xs,pooled);control=controls[batch]
                    assert torch.equal(cc['0'].cpu(),control['cfp'])
                    assert torch.equal(rc[2][0].cpu(),control['cfp_scores'])
                    assert all(torch.equal(rc[1][k].cpu(),v) for k,v in control['first'].items())
                    assert all(torch.equal(pc[k].cpu(),v) for k,v in control['prompts'].items())
                actual.append(rc[0].float().cpu().numpy());ids_all+=list(ids);ys_all+=yy.tolist();offset+=len(ids)
        scores=np.concatenate(actual);ys=np.array(ys_all)
        assert ids_all==data['val']['ids'].tolist() and np.array_equal(ys,data['val']['labels'])
        if initial:
            A=np.concatenate(aa);B=np.concatenate(bb)
            assert np.array_equal(A,data['val']['single_logits']),'original EI reproduction failed'
            assert np.array_equal(B,data['val']['mean_logits']),'authoritative mean reproduction failed'
            assert np.array_equal(scores,B),'ABMIL0 is not exact mean'
        singles=data['val']['candidate_counts']==1
        assert np.array_equal(scores[singles],data['val']['single_logits'][singles]),'K1 output changed'
        m=mm.evaluate(scores,ys)['metrics']['softmax']
        np.savez_compressed(OUT/f'validation_step{step:04d}.npz',ids=np.array(ids_all),labels=ys,scores=scores)
        save(f'validation_step{step:04d}.json',dict(step=step,metrics=m))
        validation[step]=m
        print(json.dumps({'validation_step':step,'metrics':m}),flush=True)
    STAGE='exact_preflight_and_step0'
    evaluate(0,True)
    # Construct fixed balanced sampler. Reuse its first batch after no-step probe.
    generator=torch.Generator().manual_seed(0)
    loader=DataLoader(rows,batch_size=8,shuffle=True,generator=generator,num_workers=0,drop_last=False)
    iterator=iter(loader);first_batch=next(iterator)
    def loss_for(indices):
        pooled=torch.cat([pool(bag('train',int(i)))[0] for i in indices],0)
        y=torch.tensor([int(data['train']['labels'][int(i)]) for i in indices],device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=base.second_backbones['1'].fc(pooled)
            loss=F.cross_entropy(logits,y)
        return loss
    def gradients():
        ans={n:float(q.grad.detach().float().norm()) for n,q in pool.named_parameters() if q.grad is not None}
        assert set(ans)=={n for n,q in pool.named_parameters()}
        assert all(torch.isfinite(q.grad).all() for q in pool.parameters())
        assert all(q.grad is None for q in base.parameters())
        return ans
    pool.train();pool.zero_grad(set_to_none=True)
    probe_loss=loss_for(first_batch);probe_loss.backward();g0=gradients()
    assert g0['w.weight']>0 and g0['V.weight']==0 and g0['V.bias']==0
    pool.zero_grad(set_to_none=True)
    assert tensor_hash(base.state_dict().items())==before_hash
    save('preflight_passed.json',dict(state='passed',parameter_count=49280,step0_logits_equal_mean=True,
        original_A_exact=True,original_B_exact=True,all_K1_exact=True,INT_CFP_and_heads_equal_mean=True,
        initial_gradients=g0,gradient_rule_user_confirmed=p['gradient_interpretation_user_confirmed'],extra_optimizer_steps=0,
        frozen_state_unchanged=True,all_base_gradients_none=True,initial_loss=float(probe_loss.detach())))
    def checkpoint(step):
        dest=OUT/f'abmil_step{step:04d}.pt'
        assert not dest.exists()
        torch.save(dict(format='EI_OCT_ABMIL_only_v1',step=step,seed=0,pool_state_dict={n:v.detach().cpu().clone() for n,v in pool.state_dict().items()},
            base_checkpoint=ref['checkpoint'],base_checkpoint_SHA256=p['baseline_checkpoint_SHA256'],config_SHA256=sha(OUT/'run_config.json'),
            feature_source=p['feature_source'],class_order=p['class_order']),dest)
        return sha(dest)
    initial_checkpoint_sha=checkpoint(0)
    attention_rows=[]
    annotation={}
    for coll in ('mmc-amd_train_balance','mmc-amd_val'):
        for line in (ROOT/'datasplit'/coll/'anno.txt').read_text().splitlines():
            rid,label=line.rsplit('\t',1);annotation[rid]=sorted(rid.split(',')[1].split())
    def attention_snapshot(step):
        pool.eval()
        with torch.inference_mode():
            for split in ('train','val'):
                for i,rid in enumerate(data[split]['ids']):
                    x=bag(split,i);v,w=pool(x)
                    if len(w)==1:assert w.item()==1 and torch.equal(v,x)
                    assert torch.isfinite(w).all() and (w>=0).all() and abs(float(w.sum())-1)<1e-6
                    if len(w)>1:
                        ww=w.float().cpu().numpy()
                        attention_rows.append(dict(step=step,split=split,record_id=str(rid),label=int(data[split]['labels'][i]),K=len(ww),
                            OCT_paths=json.dumps(annotation[str(rid)]),weights=json.dumps(ww.tolist()),
                            min_weight=float(ww.min()),max_weight=float(ww.max()),entropy=float(-(ww*np.log(np.maximum(ww,1e-30))).sum()),
                            effective_instances=float(1/(ww*ww).sum())))
    attention_snapshot(0)
    # Only now create optimizer; all equality/gradient checks have passed.
    optimizer=Optimizer([pool],copy.deepcopy(tp))
    assert {id(q) for g in optimizer.optim.param_groups for q in g['params']}=={id(q) for q in pool.parameters()}
    STAGE='single_training_group';first_w_move=None;inner_verified_step=None;train_rows=[]
    with (OUT/'training.jsonl').open('x') as log:
        for step in range(1,148):
            if step==1:indices=first_batch
            else:
                try:indices=next(iterator)
                except StopIteration:iterator=iter(loader);indices=next(iterator)
            pool.train();optimizer.z_grad();loss=loss_for(indices)
            assert torch.isfinite(loss);loss.backward();g=gradients()
            contains_multi=any(int(data['train']['candidate_counts'][int(i)])>1 for i in indices)
            if first_w_move is not None and step>first_w_move and contains_multi and inner_verified_step is None:
                assert g['V.weight']>0 and g['V.bias']>0,'Inner gradient missing after first effective w update'
                inner_verified_step=step
            lr_before=optimizer.get_lr();optimizer.g_step();UPDATES+=1;optimizer.update_lr()
            if first_w_move is None and torch.count_nonzero(pool.w.weight)>0:first_w_move=step
            row=dict(step=step,loss=float(loss.detach()),lr_before=lr_before,lr_after=optimizer.get_lr(),gradient_norms=g,
                total_gradient_norm=float(sum(v*v for v in g.values())**.5),indices=list(map(int,indices)),
                record_ids=[str(data['train']['ids'][int(i)]) for i in indices],labels=[int(data['train']['labels'][int(i)]) for i in indices],
                contains_multi=contains_multi,all_original_gradients_none=True)
            log.write(json.dumps(row)+'\n');log.flush();train_rows.append(row)
            assert all(torch.isfinite(q).all() for q in pool.parameters())
            if step%49==0:print(json.dumps({'train_step':step,'loss':row['loss'],'lr':row['lr_after']}),flush=True)
    assert UPDATES==147 and inner_verified_step is not None
    pool.zero_grad(set_to_none=True)
    STAGE='formal_step147_evaluation';evaluate(147);attention_snapshot(147)
    final_sha=checkpoint(147)
    with (OUT/'多OCT逐记录注意力权重.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(attention_rows[0]));w.writeheader();w.writerows(attention_rows)
    flat=[dict(step=r['step'],loss=r['loss'],lr_before=r['lr_before'],lr_after=r['lr_after'],
        V_weight_grad=r['gradient_norms']['V.weight'],V_bias_grad=r['gradient_norms']['V.bias'],w_weight_grad=r['gradient_norms']['w.weight'],
        total_gradient_norm=r['total_gradient_norm'],all_original_gradients_none=True,contains_multi=r['contains_multi']) for r in train_rows]
    with (OUT/'训练损失与梯度核验.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    STAGE='final_freeze_and_source_audit'
    after=inventory(base);after_hash=tensor_hash(base.state_dict().items());changed=[n for n in before if before[n]!=after[n]]
    assert not changed and before_hash==after_hash
    assert not any(m.training for m in base.modules()) and all(q.grad is None and not q.requires_grad for q in base.parameters())
    assert all(sha(path)==h for path,h in checks.items())
    save('冻结参数及缓冲区前后核验.json',dict(state='passed',all_state_tensors=len(before),changed=changed,
        state_hash_before=before_hash,state_hash_after=after_hash,all_modules_eval=True,all_original_gradients_none=True,
        per_tensor={n:dict(before=before[n],after=after[n],equal=True) for n in before}))
    mean=mm.evaluate(data['val']['mean_logits'],data['val']['labels'])['metrics']['softmax'];m=validation[147]
    correct=int(round(m['accuracy']*79));rules=dict(mAP_gt_mean=m['mAP']>mean['mAP'],correct_ge69=correct>=69,
        mS2_ge_mean=m['mS2']>=mean['mS2'],dry_recall_ge80=m['recall'][1]>=.8,pcv_recall_ge85=m['recall'][2]>=.85)
    accepted=all(rules.values())
    for h in hooks:h.remove()
    save('completed.json',dict(state='completed',seed=0,updates=UPDATES,validation_steps=list(validation),
        accepted=accepted,acceptance_rules=rules,final_metrics=m,mean_metrics=mean,correct=correct,
        checkpoint_SHA256=final_sha,initial_checkpoint_SHA256=initial_checkpoint_sha,all_frozen_state_unchanged=True,
        first_effective_w_update=first_w_move,inner_gradients_verified_step=inner_verified_step,
        elapsed_seconds=time.monotonic()-START,time_unix=time.time(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        no_Test=True,source_unchanged=True,no_extra_training=True,server_remains_on=True))
    print(json.dumps({'state':'completed','accepted':accepted,'metrics':m,'rules':rules}),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        if not (OUT/'failed.json').exists():save('failed.json',dict(state='failed',stage=STAGE,updates=UPDATES,error_type=type(e).__name__,error=str(e),time_unix=time.time()))
        traceback.print_exc();sys.exit(1)
