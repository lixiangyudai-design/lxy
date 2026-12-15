"""Fixed-state TRAIN-only gradient attribution. Never update a parameter or feature."""
from pathlib import Path
import csv,hashlib,json,time,traceback,subprocess,sys
import numpy as np
import torch
from torch.nn import functional as F
from cdra_probe_module import TemporaryCDRA
from isolated_readout import FrozenReadout
from median_readout import CenteredMedianEvidence
H=Path(__file__).resolve().parent;ROOT=H.parents[1];R=ROOT/'reproduction'
START=time.monotonic();READS={}
CPU='--cpu' in sys.argv
DEVICE='cpu' if CPU else 'cuda'
OUT=H/'local_cpu_fp32' if CPU else H
AXES=['CFP_dry_minus_wet','OCT_native_dry_minus_wet','OCT_corrected_dry_minus_wet','OCT_corrected_pcv_minus_wet']


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()
def mark(p):READS[str(p)]=sha(p);return p
def read(p):return json.loads(mark(p).read_text(encoding='utf-8-sig'))
def arr(p):
    with np.load(mark(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,x):
    with (OUT/n).open('x',encoding='utf-8') as f:json.dump(x,f,indent=2,allow_nan=False)
def state(m):
    return {n:hashlib.sha256(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest() for n,v in m.state_dict().items()}
def vector(grads,params):
    return np.concatenate([(np.zeros(p.numel(),dtype=np.float64) if g is None else g.detach().float().cpu().numpy().reshape(-1).astype(np.float64)) for g,p in zip(grads,params)])
def norm2(x):return float((x.double()*x.double()).sum().detach().cpu())


def main():
    if CPU:OUT.mkdir(exist_ok=False)
    else:
        busy=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True)
        assert not busy.stdout.strip(),'GPU occupied; do not interrupt other jobs'
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(4);torch.manual_seed(0);torch.set_grad_enabled(True)
    protocol=read(H/'protocol.json')
    task=R/'cdra_formal_entry_single_screen_20261113'
    if CPU:task=task/'verified_download'
    p=read(task/'protocol.json');pins=read(task/'input_SHA256.json')
    paths={k:ROOT/p['sources'][k] for k in ['train_OCT','train_CFP','train_baseline','readout_weights']}
    if CPU:
        paths['train_OCT']=R/'cdra_zero_update_precheck_20261113/current_train_CLS.npz'
        paths['train_CFP']=R/'lmf_integration_zero_train_20261104/verified_download/paired_train_CLS.npz'
    for key,path in paths.items():
        canonical='/root/autodl-tmp/ei_reproduction_20261017/code/'+p['sources'][key]
        assert sha(path)==pins[canonical],str(path)
    oc=arr(paths['train_OCT']);cf=arr(paths['train_CFP']);native=arr(paths['train_baseline']);w=arr(paths['readout_weights'])
    assert len(oc['ids'])==610 and len(set(oc['ids']))==610
    for z in [cf,native]:assert np.array_equal(oc['ids'],z['ids']) and np.array_equal(oc['labels'],z['labels'])
    assert np.array_equal(oc['offsets'],native['offsets']) and np.array_equal(np.diff(oc['offsets']),oc['candidate_counts'])
    mapping=read(ROOT/'datasplit/mapping_mmc-amd.json');classes=['no_amd','dry_amd','pcv','wet_amd']
    assert [mapping[c] for c in classes]==[0,1,2,3]
    anno=mark(ROOT/'datasplit/mmc-amd_train_balance/anno.txt');reps={};labels_by_id={}
    for line in anno.read_text().splitlines():
        if not line:continue
        rid,label=line.split('\t');reps[rid]=reps.get(rid,0)+1;labels_by_id[rid]=mapping[label]
    assert list(labels_by_id)==oc['ids'].tolist() and list(labels_by_id.values())==oc['labels'].tolist()
    mult=np.array([reps[str(rid)] for rid in oc['ids']],dtype=np.float64);counts=np.bincount(oc['labels'],minlength=4)
    class_rows=np.array([mult[oc['labels']==c].sum() for c in range(4)])
    assert mult.sum()==1168 and np.array_equal(class_rows,np.full(4,292.))
    previous=arr(R/'cdra_train_class_margin_residual_audit_20261113/attempt_02_tap_outputs/train_endpoint_diagnostics.npz')
    assert np.array_equal(previous['ids'],oc['ids']) and np.array_equal(previous['labels'],oc['labels'])
    learned_feature_directions=[]
    oldm=np.stack([oc['features'][l:u].astype(np.float64).mean(0) for l,u in zip(oc['offsets'][:-1],oc['offsets'][1:])])
    newm=np.stack([previous['new_o'][l:u].astype(np.float64).mean(0) for l,u in zip(oc['offsets'][:-1],oc['offsets'][1:])])
    learned_feature_directions=np.stack([(previous['new_f'].astype(np.float64)-cf['cfp']).mean(0),(newm-oldm).mean(0)])
    checkpoint_reference=read(R/'cdra_prediction_ranking_diagnostic_20261113/readout_replay_receipt.json')
    checkpoints={}
    for step in [0,147]:
        path=mark(task/f'cdra_step{step:04d}.pt')
        canonical='/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/cdra_formal_entry_single_screen_20261113/'+path.name
        assert sha(path)==checkpoint_reference['source_SHA256'][canonical]
        checkpoints[step]=torch.load(path,map_location='cpu',weights_only=True)
        assert checkpoints[step]['base_checkpoint_sha256']==p['base_checkpoint_sha256']
    readout=FrozenReadout(w,CenteredMedianEvidence()).to(DEVICE).eval().requires_grad_(False)
    readout_before=state(readout);results={};checks=[];manifest=None
    for step in [0,147]:
        for bf16 in ([False] if CPU else [False,True]):
            label=('CPU_' if CPU else '')+('BF16' if bf16 else 'FP32')+f'_step{step:04d}'
            op=TemporaryCDRA().to(DEVICE).float().eval();op.load_state_dict(checkpoints[step]['cdra'],strict=True)
            initial=state(op);named=list(op.named_parameters());names=[n for n,v in named];params=[v for n,v in named]
            offsets=np.cumsum([0]+[v.numel() for v in params]);size=int(offsets[-1]);assert size==149024
            if manifest is None:manifest=[dict(name=n,shape=list(v.shape),start=int(offsets[k]),end=int(offsets[k+1])) for k,(n,v) in enumerate(named)]
            G=np.zeros((4,size));Q=np.zeros((len(AXES),4,size));loss_values=np.zeros(4);axis_values=np.zeros((len(AXES),4))
            feature_free=np.zeros((len(AXES),4));node_feature_sum=np.zeros((4,2,768));node_sq=np.zeros((4,2));score_sq=np.zeros((4,2))
            score_identity_error=0.;native_diff=0.;grad_equivalence=True;all_out=[]
            for start in range(0,610,8):
                idx=list(range(start,min(start+8,610)))
                f=torch.from_numpy(cf['cfp'][idx].copy()).float().to(DEVICE)
                bags=[torch.from_numpy(oc['features'][oc['offsets'][i]:oc['offsets'][i+1]].copy()).float().to(DEVICE) for i in idx]
                o=f.new_zeros((len(idx),max(map(len,bags)),768));mask=torch.zeros(o.shape[:2],device=DEVICE,dtype=torch.bool)
                for j,b in enumerate(bags):o[j,:len(b)]=b;mask[j,:len(b)]=True
                y=torch.from_numpy(oc['labels'][idx].copy()).long().to(DEVICE);mw=torch.from_numpy(mult[idx].astype(np.float32)).to(DEVICE)
                nf,no=op(f,o,mask);out=readout(nf,no,mask,native_bf16=bf16)
                # Observe actual returned score nodes by an identical expression.
                sf=out['CFP'];so=out['corrected'];z=(torch.stack([sf,so],1)*out['route'].detach().unsqueeze(-1)).sum(1)
                assert torch.equal(z,out['fusion_for_loss']) and torch.equal(z,out['prediction'])
                assert z.requires_grad and not out['route'].requires_grad
                finite_values=[z,nf,no,sf,so]
                assert all(torch.isfinite(x).all() for x in finite_values)
                values=z.detach().cpu().numpy();all_out.append(values)
                if bf16:assert np.array_equal(values,previous['prediction'][int(step==147),idx]),label+': native score mismatch'
                else:native_diff=max(native_diff,float(np.max(abs(values-previous['prediction'][int(step==147),idx]))))
                lv=F.cross_entropy(z,y,reduction='none')
                if start==0:
                    a=torch.autograd.grad(F.cross_entropy(z,y),params,retain_graph=True,allow_unused=False)
                    b=torch.autograd.grad(F.cross_entropy(out['fusion_for_loss'],y),params,retain_graph=True,allow_unused=False)
                    assert all(torch.equal(x,v) for x,v in zip(a,b)),'Observing score nodes changed parameter gradient'
                node_grads={}
                present=torch.unique(y).tolist()
                for c in present:
                    active=y==c;coef=mw*active/class_rows[c]
                    loss=(lv*coef).sum();loss_values[c]+=float(loss.detach())
                    gs=torch.autograd.grad(loss,params+[nf,no,sf,so],retain_graph=True,allow_unused=True)
                    assert all(g is not None for g in gs),label+': loss path lost gradient'
                    assert all(torch.isfinite(g).all() for g in gs)
                    G[c]+=vector(gs[:len(params)],params)
                    gf,go,g_sf,g_so=gs[-4:]
                    node_grads[c]=(gf.detach(),go.detach())
                    assert torch.count_nonzero(go[~mask])==0,'Padding received evidence gradient'
                    node_feature_sum[c,0]+=gf.detach().double().sum(0).cpu().numpy()
                    node_feature_sum[c,1]+=go.detach().double()[mask].sum(0).cpu().numpy()
                    node_sq[c,0]+=norm2(gf);node_sq[c,1]+=norm2(go)
                    score_sq[c,0]+=norm2(g_sf);score_sq[c,1]+=norm2(g_so)
                    err=torch.softmax(z.detach(),1);err[torch.arange(len(y),device=DEVICE),y]-=1
                    expected_f=err*coef[:,None]*out['route'][:,0,None]
                    expected_o=err*coef[:,None]*out['route'][:,1,None]
                    difference=max(float((expected_f-g_sf).abs().max()),float((expected_o-g_so).abs().max()))
                    score_identity_error=max(score_identity_error,difference)
                    assert difference<=protocol['gradient_identity_atol']
                axis_vectors=[sf[:,1]-sf[:,3],out['OCT'][:,1]-out['OCT'][:,3],so[:,1]-so[:,3],so[:,2]-so[:,3]]
                for ai,av in enumerate(axis_vectors):
                    for c in present:
                        q=av[y==c].sum()/int(counts[c]);axis_values[ai,c]+=float(q.detach())
                        hs=torch.autograd.grad(q,params+[nf,no],retain_graph=True,allow_unused=True)
                        assert all(g is None or torch.isfinite(g).all() for g in hs)
                        Q[ai,c]+=vector(hs[:len(params)],params)
                        gf,go=node_grads[c]
                        if hs[-2] is not None:feature_free[ai,c]-=float((hs[-2].double()*gf.double()).sum().detach())
                        if hs[-1] is not None:feature_free[ai,c]-=float((hs[-1].double()*go.double()).sum().detach())
                assert all(v.grad is None for v in params)
                assert all(v.grad is None and not v.requires_grad for v in readout.parameters())
                if start%160==0:print(json.dumps(dict(state=label,records=min(start+8,610),seconds=time.monotonic()-START)),flush=True)
            assert state(op)==initial and state(readout)==readout_before
            assert np.isfinite(G).all() and np.isfinite(Q).all()
            if step==0:
                shared_end=offsets[2];assert np.count_nonzero(G[:,:shared_end])==0
            results[label]=dict(G=G,H=Q,loss_values=loss_values,axis_values=axis_values,
                free_feature_axis_effect=feature_free,node_feature_sum=node_feature_sum,
                node_feature_norm=np.sqrt(node_sq),score_gradient_norm=np.sqrt(score_sq))
            checks.append(dict(step=step,precision='CUDA_BF16' if bf16 else ('CPU_FP32' if CPU else 'CUDA_FP32'),records=610,
                 native_expected_exact=bf16,native_all610_exact=True if bf16 else None,
                 FP32_vs_native_max_logit_difference=native_diff if not bf16 else 0.,
                 returned_score_loss_parameter_gradient_exact=True,score_gradient_identity_max_abs=score_identity_error,
                 original_frozen_parameters_unchanged=True,CDRA_parameters_unchanged=True,all_parameter_gradients_None=True))
    names=[x['name'] for x in manifest]
    delta=np.concatenate([(checkpoints[147]['cdra'][n].double()-checkpoints[0]['cdra'][n].double()).reshape(-1).numpy() for n in names])
    theta147=np.concatenate([checkpoints[147]['cdra'][n].reshape(-1).double().numpy() for n in names])
    optim=checkpoints[147]['optimizer'];param_ids=[i for g in optim['param_groups'] for i in g['params']]
    assert len(param_ids)==len(names)
    momentum=[]
    for pid,item in zip(param_ids,manifest):
        m=optim['state'][pid]['momentum_buffer'];assert list(m.shape)==item['shape'];momentum.append(m.reshape(-1).double().numpy())
    momentum=np.concatenate(momentum)
    with (OUT/'fixed_gradient_vectors.npz').open('xb') as f:
        np.savez_compressed(f,**{label+'__'+key:value for label,d in results.items() for key,value in d.items()},
            parameter_change=delta,theta147=theta147,momentum147=momentum,learned_feature_directions=learned_feature_directions,
            class_unique_counts=counts,class_balanced_rows=class_rows)
    save('parameter_manifest.json',dict(parameters=manifest,total=149024,classes=classes,axes=AXES,
         optimizer_parameter_mapping='Original Optimizer([entry.cdra]) iterates list(model.parameters()); same named_parameters order and every buffer shape checked'))
    assert all(sha(Path(path))==digest for path,digest in READS.items())
    save('gradient_runtime_receipt.json',dict(state='PASS_ZERO_UPDATE_ATTRIBUTION',checks=checks,source_SHA256=READS,
        vectors_sha256=sha(OUT/'fixed_gradient_vectors.npz'),vector_bytes=(OUT/'fixed_gradient_vectors.npz').stat().st_size,
        encoder_forward_calls=0,backward_calls=0,optimizer_instances=0,parameter_updates=0,
        fixed_states=[0,147],train_unique=610,balanced_rows=1168,no_79_arrays_read=True,no_Test=True,
        torch_version=torch.__version__,device='CPU' if CPU else torch.cuda.get_device_name(0),elapsed_seconds=time.monotonic()-START))
    print('FIXED_STATE_CLASS_GRADIENTS_COMPLETE_NO_UPDATES',flush=True)


if __name__=='__main__':
    try:main()
    except Exception as e:
        save('failed_gradient_attribution.json',dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),parameter_updates=0,auto_retry=False));raise
