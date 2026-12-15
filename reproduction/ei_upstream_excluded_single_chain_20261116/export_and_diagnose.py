"""Single frozen export after all488-only upstream stages. No M3 fitting."""
from pathlib import Path
import os,sys,json,time,csv,copy,traceback
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('EI_USE_SDPA','1');sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(HERE))
from run_locked_chain import verify_sources,read,save,sha,seed,checkpoint,config,state_hash,emit

def csvsave(name,rows):
    assert rows
    with (HERE/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def global_route_possible(sf,so,label):
    # Existence diagnostic only. Never emits a weight or a modified prediction.
    lo,hi=0.,1.
    for c in range(4):
        if c==label:continue
        a=float(sf[label]-sf[c]);b=float((so[label]-so[c])-a)
        if b==0:
            if a<0 or (a==0 and c<label):return False
        elif b>0:lo=max(lo,-a/b)
        else:hi=min(hi,-a/b)
    if lo>hi or hi<0 or lo>1:return False
    for w in [max(0.,lo),min(1.,hi),max(0.,lo)+(min(1.,hi)-max(0.,lo))/2]:
        if int(((1-w)*sf+w*so).argmax())==label:return True
    return False

def main():
    import torch,numpy as np
    from data import build_dataloader
    from data.dataset import read_rgb_image
    from nets import build_model
    from reproduction.smsa_patch_adapter import attach_smsa_adapters
    from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate,CLASS_NAMES
    sys.path.insert(0,str(ROOT/'reproduction/ei_dsmil_patch_interface_20261108'))
    from integration_helpers import controlled_readout,frozen_forward
    from median_readout import CenteredMedianEvidence
    p,runtime=verify_sources();seed(0);started=time.monotonic()
    assert all((HERE/'stages'/s/'completed.json').is_file() for s in ['CFP','OCT','EI','MSRA'])
    save(HERE/'export_started.json',dict(time_unix=time.time(),scope='heldout122 frozen diagnostic',optimizer=False))
    cfg=config('MSRA',runtime);tp=copy.deepcopy(cfg['training_params']);tp['num_workers']=0
    loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'heldout122',str(HERE/'mapping.json'),False)
    split=read(HERE/'split_locked.json')
    assert [i for i,y in loader.dataset.lst]==split['holdout_ids']
    assert not(set(split['fit_ids'])&set(split['holdout_ids']))
    proc=build_model(tp['net'],tp,False,'mmc',0)
    model=attach_smsa_adapters(proc.model)
    cp=checkpoint('MSRA');assert sha(cp)==read(HERE/'stages/MSRA/completed.json')['checkpoint_SHA256']
    model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True),strict=True)
    model.cuda().eval().requires_grad_(False)
    assert state_hash(model,lambda n:not n.startswith('smsa_adapters.'))==read(HERE/'stages/EI/completed.json')['final_state_SHA256']
    before=state_hash(model);corrector=CenteredMedianEvidence().cuda().eval()
    arrays={k:[] for k in ['ids','labels','counts','new_EI_single','new_EI_MSRA_single','new_EI_MSRA_mean','new_EI_MSRA_median',
        'CFP_logits','OCT_mean_logits','OCT_corrected_logits','route','CFP_CLS','OCT_mean_CLS','OCT_per_view_CLS','OCT_per_view_logits','OCT_paths']}
    offsets=[0];checks=[]
    with torch.inference_mode(),controlled_readout(model) as ctx:
        for ids,xs,y in loader:
            assert set(ids)<=set(split['holdout_ids'])
            x={k:v.float().contiguous().cuda() for k,v in xs.items()}
            model._smsa_enabled=False
            original,_,_=frozen_forward(model,x,ctx)
            model._smsa_enabled=True
            base,firstcls,prompts=frozen_forward(model,x,ctx)
            paths=[sorted(i.split(',')[1].split()) for i in ids]
            features=[[firstcls['1'][i].clone()] for i in range(len(ids))]
            bags=[[base[2][1][i].float().clone()] for i in range(len(ids))]
            for slot in range(1,max(map(len,paths))):
                views=[loader.dataset.aug_img(read_rgb_image(Path(loader.dataset.img_root)/(v[slot] if slot<len(v) else v[0])),1)[None] for v in paths]
                view=torch.from_numpy(np.stack(views)).float().contiguous().cuda()
                assert view.stride()==x[1].stride()
                extra,cls,pr=frozen_forward(model,{0:x[0],1:view},ctx,anchor=x[1])
                assert all(torch.equal(pr[k],prompts[k]) for k in pr)
                assert torch.equal(cls['0'],firstcls['0']) and torch.equal(extra[2][0],base[2][0])
                assert all(torch.equal(extra[1][k],base[1][k]) for k in (0,1))
                for i,v in enumerate(paths):
                    if slot<len(v):features[i].append(cls['1'][i].clone());bags[i].append(extra[2][1][i].float().clone())
            pooled=torch.stack([torch.stack(v).mean(0) for v in features])
            mean,cls,pr=frozen_forward(model,x,ctx,pooled=pooled)
            assert torch.equal(cls['1'],pooled) and torch.equal(cls['0'],firstcls['0'])
            assert torch.equal(mean[2][0],base[2][0]) and all(torch.equal(pr[k],prompts[k]) for k in pr)
            for i,v in enumerate(paths):
                if len(v)==1:assert torch.equal(mean[0][i],base[0][i])
            corrected=corrector(mean[2][1],[torch.stack(v) for v in bags])
            final=(torch.stack([mean[2][0].float(),corrected],1)*mean[3].unsqueeze(-1)).sum(1)
            values={'new_EI_single':original[0],'new_EI_MSRA_single':base[0],'new_EI_MSRA_mean':mean[0],
                'new_EI_MSRA_median':final,'CFP_logits':mean[2][0],'OCT_mean_logits':mean[2][1],
                'OCT_corrected_logits':corrected,'route':mean[3],'CFP_CLS':cls['0'],'OCT_mean_CLS':pooled}
            arrays['ids']+=list(ids);arrays['labels']+=y.tolist();arrays['counts']+=list(map(len,paths))
            for k,v in values.items():arrays[k].extend(v.float().cpu().numpy())
            for i,v in enumerate(paths):
                arrays['OCT_per_view_CLS'].extend(torch.stack(features[i]).float().cpu().numpy())
                arrays['OCT_per_view_logits'].extend(torch.stack(bags[i]).float().cpu().numpy())
                arrays['OCT_paths']+=v;offsets.append(offsets[-1]+len(v))
            checks.append(dict(batch=len(checks),INT_and_CFP_preserved=True,single_record_identity=True,layout_equal=True))
            emit(dict(stage='heldout_export',records=len(arrays['ids']),seconds=time.monotonic()-started))
    z={k:np.asarray(v) for k,v in arrays.items()};z['offsets']=np.asarray(offsets)
    assert z['ids'].tolist()==split['holdout_ids'] and z['new_EI_MSRA_mean'].shape==(122,4)
    for k,v in z.items():
        if v.dtype.kind=='f':assert np.isfinite(v).all(),k
    assert state_hash(model)==before
    assert all(not m.training for m in model.modules())
    assert all(not t.requires_grad and t.grad is None for t in model.parameters())
    with (HERE/'heldout122_outputs.npz').open('xb') as f:np.savez_compressed(f,**z)
    metrics=[];perclass=[];preds=[];source=[];summary={}
    for condition in p['diagnostic_conditions']:
        m=evaluate(z[condition],z['labels'])['metrics']['softmax']
        metrics.append(dict(condition=condition,n=122,correct=int((z[condition].argmax(1)==z['labels']).sum()),
            **{k:m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']}))
        for c,name in enumerate(CLASS_NAMES):
            perclass.append(dict(condition=condition,class_name=name,n=m['class_support'][c],
                AP=m['class_AP'][c],AUC=m['class_AUC'][c],Precision=m['class_precision'][c],Recall=m['recall'][c],F1=m['class_F1'][c],
                confusion_row=json.dumps(m['confusion_matrix'][c])))
        summary[condition]=m
    y=z['labels'];pf=z['CFP_logits'].argmax(1);po=z['OCT_mean_logits'].argmax(1);pm=z['new_EI_MSRA_mean'].argmax(1)
    for c,name in enumerate(CLASS_NAMES):
        take=y==c;f=pf==y;o=po==y;good=pm==y
        possible=np.array([global_route_possible(z['CFP_logits'][i],z['OCT_mean_logits'][i],int(y[i])) for i in range(122)])
        source.append(dict(class_name=name,n=int(take.sum()),CFP_correct=int((take&f).sum()),OCT_correct=int((take&o).sum()),
            both_correct=int((take&f&o).sum()),CFP_only=int((take&f&~o).sum()),OCT_only=int((take&~f&o).sum()),both_wrong=int((take&~f&~o).sum()),
            fusion_correct=int((take&good).sum()),fusion_errors_global_weight_possible=int((take&~good&possible).sum()),
            fusion_errors_global_weight_impossible=int((take&~good&~possible).sum()),
            qualification='Existence upper bound only, no weights selected or new rule fitted; n(dry)=4'))
    for i,rid in enumerate(z['ids']):
        row=dict(record_id=str(rid),true_class=CLASS_NAMES[int(y[i])],OCT_count=int(z['counts'][i]),
            CFP_prediction=CLASS_NAMES[int(pf[i])],OCT_prediction=CLASS_NAMES[int(po[i])],
            CFP_route=float(z['route'][i,0]),OCT_route=float(z['route'][i,1]))
        for condition in p['diagnostic_conditions']:
            prob=np.exp(z[condition][i].astype(float)-z[condition][i].max());prob/=prob.sum()
            row[condition+'_prediction']=CLASS_NAMES[int(prob.argmax())]
            for c,name in enumerate(CLASS_NAMES):row[condition+'_p_'+name]=float(prob[c])
        preds.append(row)
    csvsave('诊断总体指标.csv',metrics);csvsave('诊断逐类指标.csv',perclass)
    csvsave('训练外分支可纠错空间.csv',source);csvsave('逐记录诊断.csv',preds)
    save(HERE/'export_completed.json',dict(state='COMPLETE_FROZEN_HELDOUT_DIAGNOSTIC',records=122,
        output_SHA256=sha(HERE/'heldout122_outputs.npz'),frozen_state_unchanged=True,checks=checks,
        metrics=summary,seconds=time.monotonic()-started,Test=False,development79=False,parameter_updates=0,
        scope='Historically reused record-level holdout, upstream-excluded in this new chain; not patient-independent or fresh final validation',
        no_M3_fit=True,old_M3_loaded=False))
    verify_sources();emit(dict(state='DIAGNOSTIC_COMPLETE_STOP',metrics=metrics,source=source))

if __name__=='__main__':
    try:main()
    except Exception:
        save(HERE/f'FAILED_export_{time.time_ns()}.json',dict(state='STOP_NO_AUTO_RETRY',traceback=traceback.format_exc()));raise
