"""Cache/provenance audit and fixed input preparation, with no optimizer or updates."""
from pathlib import Path
import json,csv,hashlib,time,datetime
import numpy as np
import torch
from matched_readout import MatchedContextReadout
from median_readout import CenteredMedianEvidence
P=Path(__file__).resolve().parent;READS={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mark(p):READS[str(p)]=sha(p);return p
def read(p):return json.loads(mark(p).read_text(encoding='utf-8'))
def arrays(p,keys):
    with np.load(mark(p),allow_pickle=False) as z:return {k:z[k].copy() for k in keys}
def save(p,x):
    with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def standardize(a,fit):
    mean=a[fit].mean(0);scale=np.maximum(a[fit].std(0),1e-6);return (a-mean)/scale,mean,scale
def state(m):return {n:hashlib.sha256(v.detach().numpy().tobytes()).hexdigest() for n,v in m.state_dict().items()}
def main():
    start=time.monotonic();torch.set_num_threads(4);c=read(P/'protocol.json');paths={k:Path(v) for k,v in c['paths'].items()}
    for p,h in c['source_SHA256'].items():assert sha(mark(Path(p)))==h,p
    for p,h in c['scripts_SHA256'].items():assert sha(P/p)==h,p
    ident=read(paths['identity']);pins=read(paths['checkpoint_pins']);prov=read(paths['provenance'])
    assert prov['base_checkpoint_sha256']=='0db171833280a5241d9c808f9bc950975d52034e9914e500312d4c0aa7ee4b63'
    assert prov['adapter_sha256']=='6eed89ed3c8b8a1e3545c8bc075c0dedbc2c85a141620f6811e618af77ec5172'
    for key in ['oct','paired','baseline','scores']:assert sha(paths[key])==ident['source_SHA256'][str(paths[key])]
    oc=arrays(paths['oct'],['ids','labels','candidate_counts','offsets','features']);pair=arrays(paths['paired'],['ids','labels','candidate_counts','cfp','oct_mean'])
    n=arrays(paths['baseline'],['ids','labels','counts','offsets','baseline_logits','CFP_logits','OCT_mean_logits','route','native_per_view_OCT_logits'])
    dep=arrays(paths['scores'],['ids','labels','counts','offsets','steps','CFP','OCT','corrected','route','prediction','per_image']);assert dep['steps'][0]==0
    ids=oc['ids'];y=oc['labels'];assert len(ids)==len(set(ids.tolist()))==610
    for z in [pair,n,dep]:assert np.array_equal(z['ids'],ids) and np.array_equal(z['labels'],y)
    assert np.array_equal(pair['candidate_counts'],oc['candidate_counts']) and np.array_equal(np.diff(oc['offsets']),oc['candidate_counts'])
    for z in [n,dep]:assert np.array_equal(z['offsets'],oc['offsets']) and np.array_equal(z['counts'],oc['candidate_counts'])
    for key,dkey in [('CFP_logits','CFP'),('OCT_mean_logits','OCT'),('route','route'),('baseline_logits','prediction'),('native_per_view_OCT_logits','per_image')]:assert np.array_equal(n[key],dep[dkey][0])
    assert pair['cfp'].shape==pair['oct_mean'].shape==(610,768) and oc['features'].shape==(952,768) and oc['offsets'][-1]==952
    assert all(np.isfinite(z).all() for z in [pair['cfp'],pair['oct_mean'],oc['features'],n['CFP_logits'],dep['corrected'][0],n['route']])
    median=CenteredMedianEvidence().eval()
    with torch.inference_mode():
        bags=[torch.from_numpy(n['native_per_view_OCT_logits'][oc['offsets'][i]:oc['offsets'][i+1]].copy()) for i in range(610)]
        corrected=median(torch.from_numpy(n['OCT_mean_logits'].copy()),bags).numpy()
        assert np.array_equal(corrected,dep['corrected'][0])
        base=(np.stack((n['CFP_logits'],corrected),1)*n['route'][:,:,None]).sum(1,dtype=np.float32);assert np.array_equal(base,n['baseline_logits'])
        remean=torch.stack([torch.from_numpy(oc['features'][oc['offsets'][i]:oc['offsets'][i+1]].copy()).mean(0) for i in range(610)]).numpy()
    mean_error=float(np.max(np.abs(remean-pair['oct_mean'])));assert mean_error==ident['CPU_recomputed_mean_max_difference']
    split=read(paths['split']);fit=np.asarray(split['fit_indices']);internal=np.asarray(split['holdout_indices']);assert len(fit)==488 and len(internal)==122 and not set(fit)&set(internal)
    assert ids[fit].tolist()==split['fit_ids'] and ids[internal].tolist()==split['holdout_ids']
    anchor_route=np.empty_like(n['route']);anchor_logits=np.empty_like(base)
    for sub,ii,key in [('fit',fit,'fit_anchor'),('internal',internal,'internal_anchor')]:
        a=arrays(paths[key],['record_ids','labels','B_TRAIN_CALIBRATED_route','B_TRAIN_CALIBRATED_logits','BASELINE_logits']);assert np.array_equal(a['record_ids'],ids[ii]) and np.array_equal(a['labels'],y[ii]);assert np.array_equal(a['BASELINE_logits'],base[ii])
        anchor_route[ii]=a['B_TRAIN_CALIBRATED_route'];anchor_logits[ii]=a['B_TRAIN_CALIBRATED_logits']
    assert np.array_equal((np.stack((n['CFP_logits'],corrected),1)*anchor_route[:,:,None]).sum(1,dtype=np.float32),anchor_logits)
    # Label-free representation preparation, fit-index moments only, no supervised fitting.
    score=np.concatenate((n['CFP_logits']-n['CFP_logits'].mean(1,keepdims=True),corrected-corrected.mean(1,keepdims=True),n['route']),1).astype(np.float64)
    cls=np.concatenate((pair['cfp'],pair['oct_mean']),1).astype(np.float64)
    rng=np.random.default_rng(0);rs=rng.standard_normal((10,8))/np.sqrt(10.);rh=rng.standard_normal((1536,8))/np.sqrt(1536.)
    zs,sm,ss=standardize(score@rs,fit);zh,hm,hs=standardize(cls@rh,fit);zc,cm,cs=standardize(zs+zh,fit)
    views={'SCORES_ONLY':zs.astype(np.float32),'SCORES_PLUS_CLS':zc.astype(np.float32)}
    assert all(v.shape==(610,8) and np.isfinite(v).all() for v in views.values());assert not np.array_equal(*views.values())
    out=P/'prepared';out.mkdir(exist_ok=False)
    with (out/'fixed_input_views_TRAIN_SOURCE_ONLY.npz').open('xb') as f:np.savez_compressed(f,record_ids=ids,labels=y,candidate_counts=oc['candidate_counts'],fit_indices=fit,internal_indices=internal,CFP_scores=n['CFP_logits'],corrected_OCT_scores=corrected,original_route=n['route'],anchor_route=anchor_route,anchor_logits=anchor_logits,**views)
    with (out/'fixed_preprocessing_NOT_TRAINED_WEIGHTS.npz').open('xb') as f:np.savez_compressed(f,score_projection=rs,CLS_projection=rh,score_mean=sm,score_scale=ss,CLS_mean=hm,CLS_scale=hs,augmented_mean=cm,augmented_scale=cs)
    state0=None;initial=[]
    for name,v in views.items():
        model=MatchedContextReadout().float().eval();before=state(model);assert sum(p.numel() for p in model.parameters())==9
        if state0 is None:state0=before
        assert before==state0
        with torch.inference_mode():
            r=model(torch.from_numpy(v),torch.from_numpy(n['CFP_logits'].copy()),torch.from_numpy(corrected.copy()),torch.from_numpy(anchor_route.copy()))
        assert torch.count_nonzero(r['delta']).item()==0 and np.array_equal(r['route'].numpy(),anchor_route) and np.array_equal(r['logits'].numpy(),anchor_logits)
        assert state(model)==before and all(p.grad is None for p in model.parameters())
        initial.append(dict(arm=name,total_parameters=9,trainable_parameters=9,zero_init_route_max_difference=0.,zero_init_logits_max_difference=0.,all610_predictions_identical=True,parameters_unchanged=True,gradients_all_None=True))
    corrected_records=int((corrected!=n['OCT_mean_logits']).any(1).sum());assert corrected_records==75
    with (out/'record_alignment.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['record_id','label','OCT_count','offset_start','offset_end','subset','second_module_changes_scores']);w.writeheader()
        for i in range(610):w.writerow(dict(record_id=str(ids[i]),label=int(y[i]),OCT_count=int(oc['candidate_counts'][i]),offset_start=int(oc['offsets'][i]),offset_end=int(oc['offsets'][i+1]),subset='fit488' if i in set(fit) else 'internal122',second_module_changes_scores=bool((corrected[i]!=n['OCT_mean_logits'][i]).any())))
    save(out/'cache_and_initialization_receipt.json',dict(state='PASS_CACHE_PROVENANCE_AND_MATCHED_ZERO_INIT_PREPARATION',completed_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),source_SHA256=READS,record_count=610,OCT_image_count=952,CFP_CLS_shape=[610,768],saved_OCTmean_shape=[610,768],per_image_CLS_shape=[952,768],single_OCT=int((oc['candidate_counts']==1).sum()),multi_OCT=int((oc['candidate_counts']>1).sum()),corrected_OCT_records=corrected_records,saved_mean_retained=True,CPU_mean_difference=mean_error,checkpoint_identity='Historical provenance chain verified locally, no remote large checkpoint rehash this turn',base_checkpoint_SHA256=prov['base_checkpoint_sha256'],MSRA_checkpoint_SHA256=prov['adapter_sha256'],class_order=prov['class_order'],historical_CLS_heads_already_tried=True,arm_checks=initial,anchor='Frozen previously observed seed0 B train-only calibrated reference, same as protected MLP_SEED0_REFERENCE',statistical_normalization_fit_indices_only=True,projection_seed=0,trainable_parameters_per_arm=9,frozen_projection_scalar_count=int(rs.size+rh.size),effective_capacity_exactly_equal='NOT_CLAIMED: same9 trainables, different frozen input functions',optimizer_instances=0,autograd_calls=0,training_updates=0,original_model_forward=0,new_head_zero_only_forward=2,DEV79=False,Test=False,training_script_created=False,elapsed_seconds=time.monotonic()-start))
    assert all(sha(Path(p))==h for p,h in READS.items())
    print(json.dumps(dict(state='PREPARED_NO_TRAINING',records=610,CLS_dim=768,arms=initial,CPU_mean_difference=mean_error),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
