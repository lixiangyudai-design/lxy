"""No-grad CPU referral applied only to pinned existing TRAIN arrays."""
from pathlib import Path
import hashlib,json,csv,time,traceback
import numpy as np
import torch
from ei_bilinear_referral import EIBilinearReferral
from median_readout import CenteredMedianEvidence
P=Path(__file__).resolve().parent;ROOT=P.parents[1];R=ROOT/'reproduction';READS={};START=time.monotonic()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mark(p):READS[str(p)]=sha(p);return p
def read(p):return json.loads(mark(p).read_text(encoding='utf-8-sig'))
def arrays(p,keys):
    with np.load(mark(p),allow_pickle=False) as z:return {k:z[k].copy() for k in keys}
def save(n,x):
    with (P/n).open('x',encoding='utf-8') as f:json.dump(x,f,indent=2,allow_nan=False)
def state(m):return {n:hashlib.sha256(t.detach().cpu().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest() for n,t in m.state_dict().items()}
def exact(a,b,name):
    if not torch.equal(a,b):raise AssertionError(name+' max diff='+str(float((a-b).abs().max())))
def main():
    torch.set_num_threads(4);torch.manual_seed(0)
    protocol=read(P/'protocol.json');p=read(R/'cdra_formal_entry_single_screen_20261113/verified_download/protocol.json')
    pins=read(R/'cdra_formal_entry_single_screen_20261113/verified_download/input_SHA256.json')
    native_receipt=read(R/'cdra_class_gradient_attribution_20261113/native_cuda/gradient_runtime_receipt.json')
    assert any(c['precision']=='CUDA_BF16' and c['step']==0 and c['native_all610_exact'] for c in native_receipt['checks'])
    paths={'train_OCT':R/'cdra_zero_update_precheck_20261113/current_train_CLS.npz','train_CFP':R/'lmf_integration_zero_train_20261104/verified_download/paired_train_CLS.npz','train_baseline':R/'ei_raw_patch_region_probe_20261108/train_baseline_reference.npz'}
    for key,f in paths.items():assert sha(f)==pins['/root/autodl-tmp/ei_reproduction_20261017/code/'+p['sources'][key]]
    oc=arrays(paths['train_OCT'],['ids','labels','candidate_counts','offsets','features'])
    cf=arrays(paths['train_CFP'],['ids','labels','candidate_counts','cfp','oct_mean'])
    n=arrays(paths['train_baseline'],['ids','labels','counts','offsets','baseline_logits','CFP_logits','OCT_mean_logits','route','native_per_view_OCT_logits'])
    dep=R/'cdra_train_class_margin_residual_audit_20261113/attempt_02_tap_outputs/train_endpoint_diagnostics.npz'
    assert sha(dep)==native_receipt['source_SHA256']['/root/autodl-tmp/ei_reproduction_20261017/code/'+dep.relative_to(ROOT).as_posix()]
    d=arrays(dep,['ids','labels','counts','offsets','steps','CFP','OCT','corrected','route','prediction','per_image'])
    assert d['steps'][0]==0
    assert len(oc['ids'])==len(set(oc['ids']))==610
    for z in [cf,n,d]:
        assert np.array_equal(z['ids'],oc['ids']) and np.array_equal(z['labels'],oc['labels'])
    assert np.array_equal(cf['candidate_counts'],oc['candidate_counts'])
    for z in [n,d]:assert np.array_equal(z['offsets'],oc['offsets']) and np.array_equal(z['counts'],oc['candidate_counts'])
    assert np.array_equal(np.diff(oc['offsets']),oc['candidate_counts']) and oc['offsets'][-1]==952
    for a,b in [('CFP_logits','CFP'),('OCT_mean_logits','OCT'),('route','route'),('baseline_logits','prediction'),('native_per_view_OCT_logits','per_image')]:assert np.array_equal(n[a],d[b][0]),a
    assert cf['cfp'].shape==cf['oct_mean'].shape==(610,768) and oc['features'].shape==(952,768)
    mapping=read(ROOT/'datasplit/mapping_mmc-amd.json');assert [mapping[x] for x in ['no_amd','dry_amd','pcv','wet_amd']]==[0,1,2,3]
    anno=mark(ROOT/'datasplit/mmc-amd_train_balance/anno.txt').read_text().splitlines();pairs=[x.split('\t') for x in anno if x];unique=dict((i,mapping[y]) for i,y in pairs)
    assert list(unique)==oc['ids'].tolist() and list(unique.values())==oc['labels'].tolist() and len(pairs)==1168
    assert all(sum(mapping[y]==c for i,y in pairs)==292 for c in range(4))
    for f,h in protocol['source_code_SHA256'].items():assert sha(Path(f))==h;mark(Path(f))
    op=EIBilinearReferral().float().eval();before=state(op);assert sum(x.numel() for x in op.parameters())==12292
    median=CenteredMedianEvidence().eval();rows=[];outs=[];probs=[];routes=[];trusts=[];mean_difference=0.;corrected_records=0
    with torch.inference_mode():
        for start in range(0,610,8):
            end=min(start+8,610);sl=slice(start,end)
            f=torch.from_numpy(cf['cfp'][sl].copy());o=torch.from_numpy(cf['oct_mean'][sl].copy())
            sf=torch.from_numpy(n['CFP_logits'][sl].copy());base_o=torch.from_numpy(n['OCT_mean_logits'][sl].copy())
            g=torch.from_numpy(n['route'][sl].copy());expected=torch.from_numpy(n['baseline_logits'][sl].copy())
            bags=[torch.from_numpy(n['native_per_view_OCT_logits'][oc['offsets'][i]:oc['offsets'][i+1]].copy()) for i in range(start,end)]
            corrected=median(base_o,bags)
            exact(corrected,torch.from_numpy(d['corrected'][0,sl].copy()),'Saved native second-module score')
            corrected_records+=int((corrected!=base_o).any(1).sum())
            baseline=(torch.stack([sf,corrected],1)*g[:,:,None]).sum(1)
            exact(baseline,expected,'Baseline arithmetic before referral')
            # Diagnostic only. Existing saved mean remains the actual new-head input.
            remean=torch.stack([torch.from_numpy(oc['features'][oc['offsets'][i]:oc['offsets'][i+1]].copy()).mean(0) for i in range(start,end)])
            mean_difference=max(mean_difference,float((remean-o).abs().max()))
            result=op(f,o,sf,corrected,g)
            exact(result['trust'],torch.full_like(g,0.5),'Trust initialization')
            exact(result['route'],g,'Neutral route')
            exact(result['prediction'],expected,'Full cached baseline')
            expected_p=torch.softmax(expected,1);new_p=torch.softmax(result['prediction'],1)
            exact(new_p,expected_p,'Same-CPU-path final probabilities')
            exact(result['branch_probabilities'][:,1],torch.softmax(corrected,1),'Uses corrected OCT scores')
            assert torch.equal(result['prediction'].argmax(1),expected.argmax(1))
            op.train();train=op(f,o,sf,corrected,g);op.eval()
            exact(train['prediction'],result['prediction'],'train/eval')
            for k,i in enumerate(range(start,end)):
                rows.append(dict(record_id=str(oc['ids'][i]),label=int(oc['labels'][i]),OCT_count=int(oc['candidate_counts'][i]),baseline_prediction=int(expected[k].argmax()),referral_prediction=int(result['prediction'][k].argmax()),max_logit_difference=float((result['prediction'][k]-expected[k]).abs().max()),max_probability_difference=float((new_p[k]-expected_p[k]).abs().max()),max_route_difference=float((result['route'][k]-g[k]).abs().max()),CFP_trust=float(result['trust'][k,0]),OCT_trust=float(result['trust'][k,1]),corrected_OCT_differs_from_native=bool(torch.any(corrected[k]!=base_o[k]))))
            outs.append(result['prediction'].numpy().copy());probs.append(new_p.numpy().copy());routes.append(result['route'].numpy().copy());trusts.append(result['trust'].numpy().copy())
    assert state(op)==before and all(x.grad is None for x in op.parameters())
    assert all(sha(Path(f))==h for f,h in READS.items())
    with (P/'per_record_identity.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    with (P/'initialization_predictions_TRAIN_ONLY.npz').open('xb') as f:np.savez_compressed(f,ids=oc['ids'],labels=oc['labels'],counts=oc['candidate_counts'],baseline_logits=n['baseline_logits'],referral_logits=np.concatenate(outs),referral_probabilities=np.concatenate(probs),referral_route=np.concatenate(routes),trust=np.concatenate(trusts))
    save('cache_identity_receipt.json',dict(state='PASS_TRAIN_CACHED_INTERFACE_IDENTITY_ONLY',records=610,unique_OCT_images=952,single_OCT_records=int((oc['candidate_counts']==1).sum()),multi_OCT_records=int((oc['candidate_counts']>1).sum()),corrected_OCT_differs_from_native_records=corrected_records,source_SHA256=READS,zero_init_max_logit_difference=0.,zero_init_max_probability_difference=0.,zero_init_max_route_difference=0.,unchanged_predictions=610,truth_used='Alignment and CSV labels only; no loss or fitting',mean_CLS_source='Existing paired_train_CLS.oct_mean retained',CPU_recomputed_mean_max_difference=mean_difference,probability_comparison_scope='Both outputs softmaxed via identical CPU FP32 path; historical CUDA probabilities not independently verified',native_baseline_scope='Original CUDA BF16 scores from previously exact-verified step0 cache; no learned CDRA residual used',frozen_backbone_forward_calls=0,original_head_forward_calls=0,median_on_cached_scores=True,referral_forward_on_real_cached_inputs=True,real_CUDA_formal_entry='NOT_RUN',new_head_parameter_count=12292,new_head_state_before=before,new_head_state_after=state(op),all_gradients_None=True,autograd_calls=0,optimizer_instances=0,parameter_updates=0,development79=False,Test=False,elapsed_seconds=time.monotonic()-START,torch_version=torch.__version__))
    print('PASS610_TRAIN_CACHED_BASELINE_EXACT_ZERO_DIFF_NO_UPDATES')
if __name__=='__main__':
    try:main()
    except Exception as e:
        save('failed_identity_check.json',dict(state='STOPPED',error=repr(e),traceback=traceback.format_exc(),parameter_updates=0,auto_retry=False));raise
