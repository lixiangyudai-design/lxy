"""Read-only endpoint statistics. No predictive rule fitting or optimizer."""
from pathlib import Path
import csv,hashlib,json,sys
from datetime import datetime,timezone,timedelta
import numpy as np
import torch
H=Path(__file__).resolve().parent;R=H.parent;ROOT=R.parent
E=H/'attempt_02_tap_outputs';T=R/'cdra_formal_entry_single_screen_20261113';READS={}
sys.dont_write_bytecode=True;sys.path.insert(0,str(H))
from single_label_metrics import evaluate
CLASSES=['no_amd','dry_amd','pcv','wet_amd']


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def mark(p):READS[str(p)]=sha(p);return p
def read(p):return json.loads(mark(p).read_text(encoding='utf-8-sig'))
def arr(p):
    with np.load(mark(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,x):
    with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
    if not rows:return
    with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def soft(z):
    z=np.asarray(z,dtype=np.float64);v=np.exp(z-z.max(-1,keepdims=True));return v/v.sum(-1,keepdims=True)
def ce(z,y):
    z=np.asarray(z,dtype=np.float64);m=z.max(1)
    return m+np.log(np.exp(z-m[:,None]).sum(1))-z[np.arange(len(y)),y]
def margin(z,y):
    z=np.asarray(z,dtype=np.float64);other=z.copy();other[np.arange(len(y)),y]=-np.inf
    return z[np.arange(len(y)),y]-other.max(1)
def cosine(a,b):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    if b.ndim==1:b=np.broadcast_to(b,a.shape)
    den=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
    return np.divide((a*b).sum(-1),den,out=np.full(den.shape,np.nan),where=den>0)
def distribution(v):
    v=np.asarray(v,dtype=np.float64);v=v[np.isfinite(v)]
    if not len(v):return dict(n_defined=0,mean=None,median=None,q25=None,q75=None,min=None,max=None)
    return dict(n_defined=len(v),mean=float(v.mean()),median=float(np.median(v)),q25=float(np.quantile(v,.25)),q75=float(np.quantile(v,.75)),min=float(v.min()),max=float(v.max()))
def prefixed(prefix,d):return {prefix+k:v for k,v in d.items()}


def main():
    p=read(H/'protocol.json');receipt=read(E/'endpoint_export_receipt.json');assert receipt['status']=='PASS'
    assert receipt['optimizer_instances']==receipt['parameter_updates']==receipt['encoder_forward_calls']==0
    assert not receipt['gradient_enabled']
    # Source checkpoint identity cross-checks against an earlier independent replay.
    earlier=read(R/'cdra_prediction_ranking_diagnostic_20261113/readout_replay_receipt.json')
    for path,digest in earlier['source_SHA256'].items():
        if path in receipt['source_SHA256']:assert receipt['source_SHA256'][path]==digest,path
    inputs={
      'train':dict(oct=R/'cdra_zero_update_precheck_20261113/current_train_CLS.npz',cfp=R/'lmf_integration_zero_train_20261104/verified_download/paired_train_CLS.npz'),
      'val':dict(oct=R/'nkm_ei_integration_resume_20261103/verified_download/current_val_CLS.npz',cfp=R/'lmf_integration_zero_train_20261104/verified_download/paired_val_CLS.npz')}
    mapping=read(ROOT/'datasplit/mapping_mmc-amd.json')
    lines=mark(ROOT/'datasplit/mmc-amd_train_balance/anno.txt').read_text(encoding='utf-8-sig').splitlines()
    repetitions={}
    for line in lines:
        rid,label=line.split('\t');repetitions[rid]=repetitions.get(rid,0)+1
    assert len(lines)==1168 and len(repetitions)==610
    w=arr(R/'cdra_zero_update_precheck_20261113/current_readout_state.npz')
    checkpoint_path=mark(T/'verified_download/cdra_step0147.pt')
    checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=True)
    assert sha(checkpoint_path)=='62b5376834d946e25ed973a0c760329b21efa3f60728f0ffba46cdc314377001'
    A=[];Agroups=[];Acases=[];B=[];Brecords=[];Bimages=[];C=[];global_rows=[];objective=[];changes=[];data={}
    summaries={};all_geometry={};bias_rows=[]
    for split in ['train','val']:
        path=E/receipt['outputs'][split]['path'];assert sha(path)==receipt['outputs'][split]['sha256']
        z=arr(path);oc=arr(inputs[split]['oct']);cf=arr(inputs[split]['cfp'])
        for other in [oc,cf]:
            assert np.array_equal(z['ids'],other['ids']) and np.array_equal(z['labels'],other['labels'])
        assert np.array_equal(z['offsets'],oc['offsets']) and np.array_equal(z['counts'],oc['candidate_counts'])
        # Check current-source hashes, not merely matching IDs.
        for key,local in inputs[split].items():
            needle=('current_train_CLS.npz' if split=='train' else 'current_val_CLS.npz') if key=='oct' else f'paired_{split}_CLS.npz'
            matches=[s for path,s in receipt['source_SHA256'].items() if path.endswith('/'+needle)]
            assert len(matches)==1 and sha(local)==matches[0],str(local)
        y=z['labels'];n=len(y);pred=z['prediction'].argmax(-1);f=z['CFP'].argmax(-1);o=z['corrected'].argmax(-1)
        if split=='val':
            for si,step in enumerate([0,147]):
                old=arr(T/'verified_download'/f'validation_step{step:04d}.npz')
                assert np.array_equal(z['prediction'][si],old['logits'])
        counts=np.array([repetitions[str(rid)] for rid in z['ids']]) if split=='train' else np.ones(n,dtype=int)
        assert int(counts.sum())==(1168 if split=='train' else 79)
        cefused=[ce(z['prediction'][s],y) for s in [0,1]]
        for s,step in enumerate([0,147]):
            m=evaluate(z['prediction'][s],y)['metrics']['softmax']
            objective.append(dict(split=split,step=step,unique_records=n,weighted_rows=int(counts.sum()),
                 correct_unique=int((pred[s]==y).sum()),accuracy_unique=100*float((pred[s]==y).mean()),
                 correct_weighted_rows=int(counts[pred[s]==y].sum()),CE_unique_mean=float(cefused[s].mean()),
                 CE_actual_row_weighted=float(np.average(cefused[s],weights=counts)),Macro_F1=100*m['F1'],mAP=100*m['mAP'],mAUC=100*m['mAUC'],mS2=100*m['mS2']))
            for cls,name in enumerate(CLASSES):
                mask=y==cls;correct_f=f[s]==y;correct_o=o[s]==y;correct_z=pred[s]==y
                both=correct_f&correct_o;only_f=correct_f&~correct_o;only_o=~correct_f&correct_o;neither=~correct_f&~correct_o
                favored=z['route'][s].argmax(1);favored_correct=np.where(favored==0,correct_f,correct_o)
                row=dict(split=split,step=step,class_name=name,n=int(mask.sum()),CFP_correct=int((mask&correct_f).sum()),
                    OCT_native_correct=int((mask&(z['OCT'][s].argmax(1)==y)).sum()),OCT_corrected_correct=int((mask&correct_o).sum()),fusion_correct=int((mask&correct_z).sum()),
                    CFP_recall=100*float(correct_f[mask].mean()),OCT_recall=100*float(correct_o[mask].mean()),fusion_recall=100*float(correct_z[mask].mean()),
                    OCT_minus_CFP_recall_pp=100*float(correct_o[mask].mean()-correct_f[mask].mean()),
                    both_correct=int((mask&both).sum()),CFP_only_correct=int((mask&only_f).sum()),OCT_only_correct=int((mask&only_o).sum()),both_wrong=int((mask&neither).sum()),
                    fusion_wrong_with_one_correct_branch=int((mask&~correct_z&(only_f|only_o)).sum()),
                    fusion_correct_both_branches_wrong=int((mask&correct_z&neither).sum()),
                    favored_branch_correct=int((mask&favored_correct).sum()),
                    CE_fusion_unique=float(cefused[s][mask].mean()),CE_fusion_row_weighted=float(np.average(cefused[s][mask],weights=counts[mask])),
                    actual_weighted_objective_class_contribution=float((cefused[s][mask]*counts[mask]).sum()/counts.sum()))
                row.update(prefixed('OCT_weight_',distribution(z['route'][s,mask,1])));A.append(row)
                for category,cmask in [('both_correct',both),('CFP_only_correct',only_f),('OCT_only_correct',only_o),('both_wrong',neither)]:
                    active=mask&cmask
                    if active.any():Agroups.append(dict(split=split,step=step,class_name=name,correctness_group=category,n=int(active.sum()),**prefixed('OCT_weight_',distribution(z['route'][s,active,1]))))
            for i,rid in enumerate(z['ids']):
                Acases.append(dict(split=split,step=step,record_id=str(rid),true_class=CLASSES[int(y[i])],OCT_count=int(z['counts'][i]),
                    CFP_prediction=CLASSES[int(f[s,i])],OCT_prediction=CLASSES[int(o[s,i])],fusion_prediction=CLASSES[int(pred[s,i])],
                    CFP_correct=bool(f[s,i]==y[i]),OCT_correct=bool(o[s,i]==y[i]),fusion_correct=bool(pred[s,i]==y[i]),
                    CFP_weight=float(z['route'][s,i,0]),OCT_weight=float(z['route'][s,i,1]),
                    CFP_true_margin=float(margin(z['CFP'][s],y)[i]),OCT_true_margin=float(margin(z['corrected'][s],y)[i]),
                    fusion_true_margin=float(margin(z['prediction'][s],y)[i])))
        for branch in ['CFP','OCT','corrected','prediction']:
            for contrast in ['true_vs_max_other','dry_minus_wet','pcv_minus_wet']:
                margins=np.stack([margin(z[branch][s],y) for s in [0,1]]) if contrast=='true_vs_max_other' else z[branch][:,:,1 if contrast=='dry_minus_wet' else 2]-z[branch][:,:,3]
                for cls,name in enumerate(CLASSES):
                    active=y==cls;delta=margins[1,active]-margins[0,active]
                    B.append(dict(split=split,branch=branch,contrast=contrast,true_class=name,n=int(active.sum()),
                        baseline_margin_mean=float(margins[0,active].mean()),endpoint_margin_mean=float(margins[1,active].mean()),
                        delta_positive=int((delta>0).sum()),delta_negative=int((delta<0).sum()),delta_zero=int((delta==0).sum()),
                        baseline_positive=int((margins[0,active]>0).sum()),endpoint_positive=int((margins[1,active]>0).sum()),
                        **prefixed('delta_',distribution(delta))))
        oldf=cf['cfp'].astype(np.float64);oldo=oc['features'].astype(np.float64);newf=z['new_f'].astype(np.float64);newo=z['new_o'].astype(np.float64)
        deltaf=newf-oldf;deltao=newo-oldo
        oldmean=np.stack([oldo[l:u].mean(0) for l,u in zip(z['offsets'][:-1],z['offsets'][1:])])
        newmean=np.stack([newo[l:u].mean(0) for l,u in zip(z['offsets'][:-1],z['offsets'][1:])])
        deltam=newmean-oldmean
        all_geometry[split]=dict(CFP=deltaf,OCT=deltam)
        for branch,delta,own,partner,prefix in [('CFP',deltaf,oldf,oldmean,'cfp'),('OCT',deltam,oldmean,oldf,'oct')]:
            mu=delta.mean(0);den=float(np.mean((delta*delta).sum(1)));ratio=float(mu@mu/den) if den>0 else None
            global_rows.append(dict(split=split,branch=branch,n=n,mean_vector_energy_fraction=ratio,
                 cosine_to_own_global_mean_median=float(np.nanmedian(cosine(delta,mu))),
                 cosine_to_own_global_mean_min=float(np.nanmin(cosine(delta,mu))),
                 note='descriptive uncentered mean energy; no prediction rule fitted'))
            wdw=(w[prefix+'_W'][1]-w[prefix+'_W'][3]).astype(np.float64);wpw=(w[prefix+'_W'][2]-w[prefix+'_W'][3]).astype(np.float64)
            bias=checkpoint['cdra'][prefix+'_residual.bias'].numpy().astype(np.float64)
            bias_rows.append(dict(split=split,branch=branch,contrast='dry_minus_wet',output_bias_projection=float(wdw@bias),mean_effective_feature_projection=float((delta@wdw).mean()),
                 projection_status='ideal FP64 fixed-head geometry, not native BF16 logits'))
            for cls,name in enumerate(CLASSES):
                mask=y==cls
                vectors={'residual_vs_original_CLS':cosine(delta,own),'residual_vs_partner_gap':cosine(delta,partner-own),
                         'residual_vs_dry_wet_head_direction':cosine(delta,wdw),'residual_vs_pcv_wet_head_direction':cosine(delta,wpw)}
                for relation,values in vectors.items():C.append(dict(split=split,branch=branch,true_class=name,n=int(mask.sum()),relation=relation,**distribution(values[mask])))
        vdw=(w['oct_W'][1]-w['oct_W'][3]).astype(np.float64);vpw=(w['oct_W'][2]-w['oct_W'][3]).astype(np.float64)
        for i,rid in enumerate(z['ids']):
            l,u=map(int,z['offsets'][i:i+2]);nf=float(np.linalg.norm(deltaf[i]));no=float(np.linalg.norm(deltam[i]));originalnorm=float(np.linalg.norm(oldmean[i]))
            row=dict(split=split,record_id=str(rid),true_class=CLASSES[int(y[i])],OCT_count=int(z['counts'][i]),
                 CFP_residual_norm=nf,CFP_relative_residual=nf/max(float(np.linalg.norm(oldf[i])),1e-12),
                 OCT_mean_residual_norm=no,OCT_mean_relative_residual=no/max(originalnorm,1e-12),
                 OCT_per_image_residual_norm_mean=float(np.linalg.norm(deltao[l:u],axis=1).mean()),
                 OCT_ideal_dry_wet_projection=float(deltam[i]@vdw),OCT_ideal_pcv_wet_projection=float(deltam[i]@vpw),
                 OCT_native_dry_wet_margin_delta=float((z['OCT'][1,i,1]-z['OCT'][1,i,3])-(z['OCT'][0,i,1]-z['OCT'][0,i,3])),
                 OCT_corrected_dry_wet_margin_delta=float((z['corrected'][1,i,1]-z['corrected'][1,i,3])-(z['corrected'][0,i,1]-z['corrected'][0,i,3])),
                 baseline_fusion_prediction=CLASSES[int(pred[0,i])],endpoint_fusion_prediction=CLASSES[int(pred[1,i])],
                 baseline_fusion_correct=bool(pred[0,i]==y[i]),endpoint_fusion_correct=bool(pred[1,i]==y[i]),
                 CFP_raw_pair_mean_norm=float(z['CFP_pair_residual_mean_norm'][i]),CFP_raw_mean_norm=float(z['CFP_aggregate_raw_residual_norm'][i]),
                 CFP_residual_cancellation_ratio=float(z['CFP_residual_cancellation_ratio'][i]))
            Brecords.append(row)
            if pred[0,i]!=pred[1,i]:changes.append(dict(split=split,record_id=str(rid),true_class=CLASSES[int(y[i])],baseline_prediction=CLASSES[int(pred[0,i])],endpoint_prediction=CLASSES[int(pred[1,i])],
                 corrected=bool(pred[0,i]!=y[i] and pred[1,i]==y[i]),new_error=bool(pred[0,i]==y[i] and pred[1,i]!=y[i]),
                 baseline_true_margin=float(margin(z['prediction'][0],y)[i]),endpoint_true_margin=float(margin(z['prediction'][1],y)[i])))
            paths=sorted(str(rid).split(',')[1].split())
            assert len(paths)==u-l
            for k,j in enumerate(range(l,u)):
                Bimages.append(dict(split=split,record_id=str(rid),true_class=CLASSES[int(y[i])],OCT_slot=k,OCT_path=paths[k],
                    residual_norm=float(np.linalg.norm(deltao[j])),relative_residual=float(np.linalg.norm(deltao[j])/max(np.linalg.norm(oldo[j]),1e-12)),
                    ideal_dry_wet_projection=float(deltao[j]@vdw),
                    native_dry_wet_margin_before=float(z['per_image'][0,j,1]-z['per_image'][0,j,3]),
                    native_dry_wet_margin_after=float(z['per_image'][1,j,1]-z['per_image'][1,j,3])))
        summaries[split]=dict(n=n,correct_before=int((pred[0]==y).sum()),correct_after=int((pred[1]==y).sum()),
             corrected=int(((pred[0]!=y)&(pred[1]==y)).sum()),new_errors=int(((pred[0]==y)&(pred[1]!=y)).sum()),
             OCT_native_all_dry_wet_shift_negative=bool(np.all((z['OCT'][1,:,1]-z['OCT'][1,:,3])-(z['OCT'][0,:,1]-z['OCT'][0,:,3])<0)),
             OCT_corrected_all_dry_wet_shift_negative=bool(np.all((z['corrected'][1,:,1]-z['corrected'][1,:,3])-(z['corrected'][0,:,1]-z['corrected'][0,:,3])<0)))
        data[split]=dict(z=z,oldf=oldf,oldo=oldo,y=y,cf=cf)
    cross=[]
    for branch in ['CFP','OCT']:
        train_delta=all_geometry['train'][branch];val_delta=all_geometry['val'][branch]
        v0=train_delta.mean(0);v1=val_delta.mean(0)
        cross.append(dict(branch=branch,train_val_mean_residual_cosine=float(cosine(v0[None],v1)[0]),
             val_residual_cosine_to_training_mean_median=float(np.nanmedian(cosine(val_delta,v0))),note='endpoint geometry only; no INT vectors available'))
    table('A_逐类分支表现与路由.csv',A);table('A_正确性分组路由分布.csv',Agroups);table('A_逐记录分支冲突.csv',Acases)
    table('B_逐类边际变化.csv',B);table('B_逐记录残差与边际.csv',Brecords);table('B_逐图OCT变化.csv',Bimages);table('B_预测类别变化.csv',changes)
    table('C_可用残差方向统计.csv',C);table('C_残差全局均值分量.csv',global_rows);table('C_训练开发残差方向比较.csv',cross)
    table('B_输出偏置投影分解.csv',bias_rows);table('训练开发固定端点对比.csv',objective)
    inventory=read(H/'INT_cache_inventory.json')
    save('C_INT可用性结论.json',dict(status='PARTIAL_INT_NOT_AVAILABLE',checked_local=inventory,checked_remote=receipt['INT_remote_bounded_inventory'],
         available='Current cached pre-CDRA late CLS and actual endpoint residuals, original classifier directions',
         missing='Per-record first-stage CLS or actual projs_cls INT prompt output, both directions, with matching current model/record provenance',
         not_substituted=['late CLS projected through projs_cls','post-transformer INT tokens','other-checkpoint prompts','classification scores inverted into768-dim CLS'],
         actual_INT_input_correlation='NOT_RUN',INT_CDRA_redundancy='INCONCLUSIVE',new_backbone_capture='NOT_RUN'))
    sourcefacts=[('nets/ei_fusion.py',74,90),('nets/ei_fusion.py',118,130),('reproduction/cdra_formal_entry_single_screen_20261113/cdra_entry.py',92,122),('reproduction/cdra_formal_entry_single_screen_20261113/run_single.py',200,245)]
    evidence=[]
    for rel,lo,hi in sourcefacts:
        path=mark(ROOT/rel);lines=path.read_text(encoding='utf-8').splitlines()
        evidence.append(dict(path=str(path),sha256=sha(path),start_line=lo,end_line=hi,text='\n'.join(f'{k+1}: {lines[k]}' for k in range(lo-1,min(hi,len(lines))))))
    save('source_evidence.json',evidence)
    # Structured synopsis for report authoring; no model/parameter choice is made.
    objective_delta={split:{k:next(r[k] for r in objective if r['split']==split and r['step']==147)-next(r[k] for r in objective if r['split']==split and r['step']==0)
         for k in ['CE_unique_mean','CE_actual_row_weighted','correct_unique','Macro_F1','mAP','mAUC']} for split in ['train','val']}
    dry_train=[r for r in B if r['split']=='train' and r['true_class']=='dry_amd' and r['branch']=='OCT' and r['contrast']=='dry_minus_wet'][0]
    dry_val=[r for r in B if r['split']=='val' and r['true_class']=='dry_amd' and r['branch']=='OCT' and r['contrast']=='dry_minus_wet'][0]
    summary=dict(split_results=summaries,objective_deltas=objective_delta,dry_training_margin=dry_train,dry_development_margin=dry_val,
        global_residual=global_rows,cross_dataset_direction=cross,bias_projections=bias_rows,
        C='INCONCLUSIVE_MISSING_INT_VECTORS',temporal_status='TWO_ENDPOINTS_ONLY_NOT_A_CONTINUOUS_TRAJECTORY',
        class_conditioned_reliability_learning='NOT_ESTABLISHED_BY_IN_SAMPLE_OR_REUSED_DEVELOPMENT_STATISTICS',
        no_new_module=True,no_training=True,no_rule_fitting=True,no_Test=True)
    save('analysis_summary.json',summary)
    save('input_SHA256.json',READS)
    assert all(sha(Path(path))==digest for path,digest in READS.items())
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':main()
