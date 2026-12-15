"""One matched original-router prior control. Frozen upstream; no Test."""
from pathlib import Path
import os,sys,json,time,csv,hashlib,copy,traceback,argparse
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ.setdefault('EI_USE_SDPA','1')
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
import numpy as np

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(name,x):
    p=HERE/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def csvsave(name,rows):
    p=HERE/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def emit(x):print(json.dumps(x,ensure_ascii=True),flush=True)
def arrays(p):
    with np.load(p,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}
def verify():
    p=read(HERE/'protocol_locked.json');base=ROOT/'reproduction'/p['source_run']
    assert sha(base/'checkpoints/MSRA/runs_0/best_model.pkl')==p['source_checkpoint_SHA256']
    assert sha(base/'heldout122_outputs.npz')==p['source_heldout_SHA256']
    for rel,h in p['source_code_SHA256'].items():assert sha(ROOT/rel)==h,rel
    return p,base
def setup():
    import torch
    torch.set_num_threads(4);torch.manual_seed(0);np.random.seed(0)
    torch.cuda.manual_seed_all(0);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()

def extract():
    import torch,subprocess
    from data import build_dataloader
    from data.dataset import read_rgb_image
    from nets import build_model
    from reproduction.smsa_patch_adapter import attach_smsa_adapters
    sys.path.insert(0,str(ROOT/'reproduction/ei_dsmil_patch_interface_20261108'))
    from integration_helpers import controlled_readout,frozen_forward
    from median_readout import CenteredMedianEvidence
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    setup();p,base=verify();started=time.monotonic()
    save('cache_started.json',dict(pid=os.getpid(),unix=time.time(),updates=0))
    sys.path.insert(0,str(base));from run_locked_chain import state_hash
    cfg=read(base/'configs/EI.json');cfg['paths']['image_root']=read(base/'runtime_verified.json')['image_root']
    tp=copy.deepcopy(cfg['training_params']);tp['num_workers']=0
    loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'fit_unique',str(base/'mapping.json'),False)
    split=read(base/'split_locked.json');assert [i for i,c in loader.dataset.lst]==split['fit_ids']
    assert not(set(split['fit_ids'])&set(split['holdout_ids']))
    proc=build_model(tp['net'],tp,False,'mmc',0)
    model=attach_smsa_adapters(proc.model)
    model.load_state_dict(torch.load(base/'checkpoints/MSRA/runs_0/best_model.pkl',map_location='cpu',weights_only=True),strict=True)
    model.cuda().eval().requires_grad_(False);before=state_hash(model);assert before==p['source_model_state']
    assert isinstance(model.route,torch.nn.Linear) and model.route.in_features==1536 and model.route.out_features==2
    assert sum(t.numel() for t in model.route.parameters())==3074
    with (HERE/'original_router.npz').open('xb') as f:
        np.savez_compressed(f,weight=model.route.weight.detach().cpu().numpy(),bias=model.route.bias.detach().cpu().numpy())
    data={k:[] for k in ['ids','labels','counts','CFP_CLS','OCT_mean_CLS','CFP_logits','OCT_mean_logits','OCT_corrected_logits','route','mean','median','first_CFP_logits','first_OCT_logits']}
    corrector=CenteredMedianEvidence().cuda().eval();checks=[]
    with torch.inference_mode(),controlled_readout(model) as ctx:
        for ids,xs,y in loader:
            assert set(ids)<=set(split['fit_ids'])
            x={k:v.float().contiguous().cuda() for k,v in xs.items()}
            base_out,c0,prompts=frozen_forward(model,x,ctx)
            paths=[sorted(i.split(',')[1].split()) for i in ids]
            features=[[c0['1'][j].clone()] for j in range(len(ids))]
            bags=[[base_out[2][1][j].float().clone()] for j in range(len(ids))]
            for slot in range(1,max(map(len,paths))):
                views=[loader.dataset.aug_img(read_rgb_image(Path(loader.dataset.img_root)/(v[slot] if slot<len(v) else v[0])),1)[None] for v in paths]
                view=torch.from_numpy(np.stack(views)).float().contiguous().cuda();assert view.stride()==x[1].stride()
                extra,cc,pr=frozen_forward(model,{0:x[0],1:view},ctx,anchor=x[1])
                assert torch.equal(cc['0'],c0['0']) and torch.equal(extra[2][0],base_out[2][0])
                assert all(torch.equal(pr[k],prompts[k]) for k in pr)
                assert all(torch.equal(extra[1][k],base_out[1][k]) for k in (0,1))
                for j,v in enumerate(paths):
                    if slot<len(v):features[j].append(cc['1'][j].clone());bags[j].append(extra[2][1][j].float().clone())
            pooled=torch.stack([torch.stack(v).mean(0) for v in features])
            out,cc,pr=frozen_forward(model,x,ctx,pooled=pooled)
            assert torch.equal(cc['1'],pooled) and torch.equal(cc['0'],c0['0'])
            corrected=corrector(out[2][1],[torch.stack(v) for v in bags])
            median=(torch.stack([out[2][0].float(),corrected],1)*out[3].unsqueeze(-1)).sum(1)
            values=dict(CFP_CLS=cc['0'],OCT_mean_CLS=pooled,CFP_logits=out[2][0],OCT_mean_logits=out[2][1],
                OCT_corrected_logits=corrected,route=out[3],mean=out[0],median=median,
                first_CFP_logits=base_out[1][0],first_OCT_logits=base_out[1][1])
            data['ids']+=list(ids);data['labels']+=y.tolist();data['counts']+=list(map(len,paths))
            for k,v in values.items():data[k].extend(v.float().cpu().numpy())
            checks.append(dict(batch=len(checks),fixed_INT_and_CFP=True,layout_equal=True))
            if len(data['ids'])%64==0 or len(data['ids'])==488:emit(dict(stage='frozen_train_cache',records=len(data['ids']),seconds=time.monotonic()-started))
    z={k:np.asarray(v) for k,v in data.items()}
    assert z['ids'].tolist()==split['fit_ids'] and len(z['ids'])==488
    assert np.bincount(z['labels'],minlength=4).tolist()==[124,15,115,234]
    assert state_hash(model)==before
    assert all(not m.training for m in model.modules()) and all(not t.requires_grad and t.grad is None for t in model.parameters())
    with (HERE/'train488_outputs.npz').open('xb') as f:np.savez_compressed(f,**z)
    verify();save('cache_completed.json',dict(state='COMPLETE_FROZEN_TRAIN488_CACHE',records=488,cache_SHA256=sha(HERE/'train488_outputs.npz'),
        router_SHA256=sha(HERE/'original_router.npz'),source_model_unchanged=True,source_state=before,checks=checks,
        seconds=time.monotonic()-started,updates=0,training_source_type='In-sample488 upstream predictions; legitimate training data, not OOF',Test=False))
    emit(dict(state='CACHE_COMPLETE',records=488,seconds=time.monotonic()-started))

def router_forward(router,data,index):
    import torch
    x=torch.cat([data['CFP_CLS'][index],data['OCT_mean_CLS'][index]],1).detach()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        logits=router(x);g=torch.softmax(logits,dim=1)
        out={k:(torch.stack([data['CFP_logits'][index],data[oc][index]],1)*g.unsqueeze(-1)).sum(1) for k,oc in [('mean','OCT_mean_logits'),('median','OCT_corrected_logits')]}
    return g,out

def tensor_data(z):
    import torch
    return {k:torch.from_numpy(v).cuda() for k,v in z.items() if v.dtype.kind in 'fiu' and k not in ['counts','offsets']}

def eval_arrays(router,data,n):
    import torch
    out={'route':[],'mean':[],'median':[]}
    with torch.inference_mode():
        for begin in range(0,n,8):
            idx=torch.arange(begin,min(n,begin+8),device='cuda');g,v=router_forward(router,data,idx)
            out['route'].append(g.float().cpu().numpy())
            for k in ['mean','median']:out[k].append(v[k].float().cpu().numpy())
    return {k:np.concatenate(v) for k,v in out.items()}

def run():
    import torch
    from torch.nn import functional as F
    from nets.optimizer import Optimizer
    from nets.processor import route_supervision_loss
    from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate,CLASS_NAMES
    setup();p,base=verify();started=time.monotonic();receipt=read(HERE/'cache_completed.json')
    assert receipt['cache_SHA256']==sha(HERE/'train488_outputs.npz') and receipt['router_SHA256']==sha(HERE/'original_router.npz')
    save('run_started.json',dict(pid=os.getpid(),unix=time.time(),updates_each=200,arms=2))
    train=arrays(HERE/'train488_outputs.npz');held=arrays(base/'heldout122_outputs.npz');initial=arrays(HERE/'original_router.npz')
    held['mean']=held['new_EI_MSRA_mean'];held['median']=held['new_EI_MSRA_median']
    split=read(base/'split_locked.json');assert train['ids'].tolist()==split['fit_ids'] and held['ids'].tolist()==split['holdout_ids']
    assert not(set(train['ids'])&set(held['ids']))
    t=tensor_data(train);v=tensor_data(held)
    initial_t={k:torch.from_numpy(a).cuda() for k,a in initial.items()}
    def new_router():
        r=torch.nn.Linear(1536,2).cuda();r.load_state_dict(initial_t,strict=True)
        assert sum(x.numel() for x in r.parameters())==3074;return r
    router=new_router();initial_output=eval_arrays(router,v,122)
    for key in ['route','mean','median']:assert np.array_equal(initial_output[key],held[key]),('Strict heldout step0 failure',key,float(np.max(np.abs(initial_output[key]-held[key]))))
    train_output=eval_arrays(router,t,488)
    for key in ['route','mean','median']:assert np.array_equal(train_output[key],train[key]),('Strict train step0 failure',key)
    assert all(not a.requires_grad for d in [t,v] for a in d.values())
    save('step0_equivalence.json',dict(state='PASS_BITWISE',train_records=488,heldout_records=122,route_exact=True,mean_logits_exact=True,
        median_logits_exact=True,max_difference=0,trainable_parameters=3074,backbone_called_in_this_phase=False))
    del router
    balance=[]
    for line in (base/'collections/fit_balance/anno.txt').read_text().splitlines():
        sep='\t' if '\t' in line else '\\t';balance.append(line.rsplit(sep,1)[0])
    index={rid:i for i,rid in enumerate(train['ids'])};mapping=np.array([index[r] for r in balance],np.int64)
    assert len(mapping)==936 and set(mapping)==set(range(488))
    rng=np.random.default_rng(0);batches=[]
    while len(batches)<200:
        positions=rng.permutation(936)
        batches.extend([mapping[positions[k:k+8]].tolist() for k in range(0,936,8)])
    batches=np.asarray(batches[:200],np.int64)
    with (HERE/'paired_batch_indices.npy').open('xb') as f:np.save(f,batches,allow_pickle=False)
    fixed_hashes={str(HERE/n):sha(HERE/n) for n in ['protocol_locked.json','train488_outputs.npz','original_router.npz','paired_batch_indices.npy']}
    all_metrics=[];classes=[];sample_rows=[];group_rows=[];all_outputs={};target_counts=[]
    y=held['labels'];reference=held['median'].argmax(1);cf=held['CFP_logits'].argmax(1);oc=held['OCT_corrected_logits'].argmax(1)
    groups=np.where((cf==y)&(oc==y),'both_correct',np.where((cf==y)&(oc!=y),'CFP_only_correct',np.where((cf!=y)&(oc==y),'OCT_only_correct','both_wrong')))
    def record_metrics(arm,out):
        for readout in ['median','mean']:
            m=evaluate(out[readout],y)['metrics']['softmax'];pred=out[readout].argmax(1)
            all_metrics.append(dict(arm=arm,readout=readout,n=122,correct=int((pred==y).sum()),corrected_vs_baseline=int(((reference!=y)&(pred==y)).sum()),
                new_errors_vs_baseline=int(((reference==y)&(pred!=y)).sum()),**{k:m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']}))
            for c,name in enumerate(CLASS_NAMES):classes.append(dict(arm=arm,readout=readout,class_name=name,n=m['class_support'][c],AP=m['class_AP'][c],AUC=m['class_AUC'][c],
                Precision=m['class_precision'][c],Recall=m['recall'][c],F1=m['class_F1'][c],confusion_row=json.dumps(m['confusion_matrix'][c])))
    record_metrics('FROZEN_BASELINE',initial_output)
    for arm,gaps in p['arms'].items():
        d=HERE/arm;d.mkdir(exist_ok=False);torch.manual_seed(0);router=new_router()
        assert all(torch.equal(q,initial_t[n]) for n,q in router.state_dict().items())
        tp=copy.deepcopy(read(base/'configs/EI.json')['training_params']);tp['inter_val']=118
        opt=Optimizer([router],tp);loss_rows=[];trace=[]
        weight=torch.tensor(gaps,dtype=torch.float32,device='cuda')[:,None]
        unique_perf=torch.stack([F.cross_entropy(t[k],t['labels'],reduction='none') for k in ['CFP_logits','OCT_mean_logits']])
        unique_targets=(unique_perf*weight).argmin(0)
        for c in range(4):
            pick=t['labels']==c;bal=torch.as_tensor(mapping,device='cuda');bp=t['labels'][bal]==c
            target_counts.append(dict(arm=arm,class_name=CLASS_NAMES[c],unique_n=int(pick.sum()),unique_target_CFP=int((unique_targets[pick]==0).sum()),
                unique_target_OCT=int((unique_targets[pick]==1).sum()),balance_rows=int(bp.sum()),balance_target_CFP=int((unique_targets[bal][bp]==0).sum()),balance_target_OCT=int((unique_targets[bal][bp]==1).sum())))
        for step,arr in enumerate(batches,1):
            ix=torch.as_tensor(arr,device='cuda');labels=t['labels'][ix];opt.z_grad();lr=opt.get_lr()
            g,out=router_forward(router,t,ix)
            with torch.autocast('cuda',enabled=False):
                ceF=F.cross_entropy(t['CFP_logits'][ix],labels,reduction='none');ceO=F.cross_entropy(t['OCT_mean_logits'][ix],labels,reduction='none')
                target=(torch.stack([ceF,ceO])*weight).argmin(0).detach()
                assert torch.equal(target,unique_targets[ix])
                fusion=F.cross_entropy(out['median'].float(),labels)
                route_loss=route_supervision_loss(g,target,'nll')
                first=sum(F.cross_entropy(t[k][ix],labels) for k in ['first_CFP_logits','first_OCT_logits'])
                second=ceF.mean()+ceO.mean();total=fusion+.1*route_loss+.3*first+second
            assert torch.isfinite(total).all();total.backward()
            assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in router.parameters())
            norm=float(torch.sqrt(sum(q.grad.float().square().sum() for q in router.parameters())))
            assert all(not q.requires_grad and q.grad is None for data in [t,v] for q in data.values())
            opt.g_step();opt.update_lr();assert all(torch.isfinite(q).all() for q in router.parameters())
            loss_rows.append(dict(step=step,lr_before=lr,fusion_CE=float(fusion.detach()),route_NLL=float(route_loss.detach()),
                first_aux_constant=float(first),second_aux_constant=float(second),total=float(total.detach()),route_gradient_norm=norm,target_CFP=int((target==0).sum()),target_OCT=int((target==1).sum())))
            trace.append(arr.tolist())
        assert np.array_equal(np.asarray(trace),batches)
        router.zero_grad(set_to_none=True);router.eval();out=eval_arrays(router,v,122);all_outputs[arm]=out
        record_metrics(arm,out)
        cp=d/'router_step0200.pt'
        torch.save(dict(format='original_router_only_v1',route_state={n:q.detach().cpu() for n,q in router.state_dict().items()},
            arm=arm,updates=200,source_checkpoint_SHA256=p['source_checkpoint_SHA256'],protocol_SHA256=sha(HERE/'protocol_locked.json')),cp)
        with (d/'heldout_step0200.npz').open('xb') as f:np.savez_compressed(f,ids=held['ids'],labels=y,**out)
        csvsave(arm+'/training_loss.csv',loss_rows)
        save(arm+'/completed.json',dict(state='COMPLETE_FIXED200',updates=200,trainable_parameters=3074,checkpoint_SHA256=sha(cp),
            paired_batches_SHA256=sha(HERE/'paired_batch_indices.npy'),original_upstream_unchanged=True,source_checkpoint_SHA256=p['source_checkpoint_SHA256']))
        pred=out['median'].argmax(1)
        for i,rid in enumerate(held['ids']):
            row=dict(arm=arm,record_id=str(rid),true_class=CLASS_NAMES[int(y[i])],group=str(groups[i]),baseline_prediction=CLASS_NAMES[int(reference[i])],prediction=CLASS_NAMES[int(pred[i])],
                corrected=bool(reference[i]!=y[i] and pred[i]==y[i]),new_error=bool(reference[i]==y[i] and pred[i]!=y[i]),
                baseline_OCT_weight=float(held['route'][i,1]),updated_OCT_weight=float(out['route'][i,1]))
            for c,name in enumerate(CLASS_NAMES):row['logit_'+name]=float(out['median'][i,c])
            sample_rows.append(row)
        for group in ['CFP_only_correct','OCT_only_correct','both_correct','both_wrong']:
            take=groups==group;group_rows.append(dict(arm=arm,group=group,n=int(take.sum()),baseline_correct=int((take&(reference==y)).sum()),
                endpoint_correct=int((take&(pred==y)).sum()),corrected=int((take&(reference!=y)&(pred==y)).sum()),new_error=int((take&(reference==y)&(pred!=y)).sum())))
        emit(dict(arm=arm,updates=200,primary=next(r for r in all_metrics if r['arm']==arm and r['readout']=='median')))
    csvsave('完整指标.csv',all_metrics);csvsave('逐类指标与混淆矩阵.csv',classes);csvsave('逐样本变化.csv',sample_rows)
    csvsave('九例纠错与八例保护分组.csv',group_rows);csvsave('训练监督目标分布.csv',target_counts)
    for path,h in fixed_hashes.items():assert sha(path)==h,path
    verify()
    baseline=next(r for r in all_metrics if r['arm']=='FROZEN_BASELINE' and r['readout']=='median')
    a=next(r for r in all_metrics if r['arm']=='A_ORIGINAL_PRIOR' and r['readout']=='median')
    b=next(r for r in all_metrics if r['arm']=='B_UNSCALED_CE' and r['readout']=='median')
    recalls={arm:[r['Recall'] for r in classes if r['arm']==arm and r['readout']=='median'] for arm in ['FROZEN_BASELINE','A_ORIGINAL_PRIOR','B_UNSCALED_CE']}
    passed=b['correct']>max(a['correct'],baseline['correct']) and b['F1']>max(a['F1'],baseline['F1']) and b['mAP']>=max(a['mAP'],baseline['mAP']) and all(x>=y for x,y in zip(recalls['B_UNSCALED_CE'],recalls['FROZEN_BASELINE']))
    save('completed.json',dict(state='COMPLETE_STOPPED',seconds=time.monotonic()-started,updates_each=200,step0_bitwise=True,
        primary_readout='median',baseline=baseline,A=a,B=b,class_recalls=recalls,protection_gate_pass=passed,
        current_upstream_checkpoint_unchanged=True,no_Test=True,no_development79=True,no_new_module=True,scope='Previously developed122 task-upstream-excluded records; exploratory mechanism control',no_automatic_followup=True))
    emit(dict(state='COMPLETE_STOPPED',protection_gate_pass=passed))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['extract','run']);phase=parser.parse_args().phase
    try:extract() if phase=='extract' else run()
    except Exception:
        save(f'FAILED_{phase}_{time.time_ns()}.json',dict(state='STOP_NO_AUTOMATIC_RETRY',traceback=traceback.format_exc()));raise
