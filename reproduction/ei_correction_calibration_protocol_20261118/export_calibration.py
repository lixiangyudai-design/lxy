"""Export new upstream-excluded calibration97 only; no correction-head fitting."""
from pathlib import Path
import os,sys,json,time,csv,copy,traceback
os.environ.setdefault('EI_USE_SDPA','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(HERE))
from run_chain import verify_sources,read,save,emit,sha,seed,checkpoint,config,state_hash
def table(name,records):
    with (HERE/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)

def main():
    import torch,numpy as np
    from data import build_dataloader
    from data.dataset import read_rgb_image
    from nets import build_model
    from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate,CLASS_NAMES
    sys.path.insert(0,str(ROOT/'reproduction/ei_dsmil_patch_interface_20261108'))
    from integration_helpers import controlled_readout,frozen_forward
    p,lock,runtime=verify_sources();seed();start=time.monotonic()
    assert all((HERE/'stages'/stage/'completed.json').is_file() for stage in ['CFP','OCT','EI'])
    cfg=config('EI',runtime);tp=copy.deepcopy(cfg['training_params']);tp['num_workers']=0
    split=read(HERE/'split_execution.json')
    loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'calibration97',str(HERE/'mapping.json'),False)
    assert [r for r,c in loader.dataset.lst]==split['calibration_ids'] and len(loader.dataset)==97
    assert not set(split['calibration_ids'])&set(split['upstream_ids']+split['development_ids']+split['quarantine_ids'])
    proc=build_model(tp['net'],tp,False,'mmc',0);model=proc.model;assert not hasattr(model,'smsa_adapters')
    cp=checkpoint('EI');receipt=read(HERE/'stages/EI/completed.json');assert sha(cp)==receipt['checkpoint_SHA256']
    state=torch.load(cp,map_location='cpu',weights_only=True);model.load_state_dict(state,strict=True);del state
    model.cuda().eval().requires_grad_(False);before=state_hash(model);assert before==receipt['final_state_SHA256']
    save('calibration_export_started.json',dict(time_unix=time.time(),records=97,model_checkpoint_SHA256=sha(cp),training=False))
    data={k:[] for k in ['ids','labels','counts','paths','single','mean','CFP','OCT_mean','route','CFP_CLS','OCT_mean_CLS','features','per_image_scores']}
    offsets=[0];checks=[]
    with torch.inference_mode(),controlled_readout(model) as ctx:
        for ids,xs,y in loader:
            assert set(ids)<=set(split['calibration_ids'])
            x={k:v.float().contiguous().cuda() for k,v in xs.items()}
            if not data['ids']:
                with torch.autocast('cuda',dtype=torch.bfloat16):direct=model(x)
            base,firstcls,prompts=frozen_forward(model,x,ctx)
            if not data['ids']:
                assert torch.equal(direct[0],base[0]) and torch.equal(direct[3],base[3])
                assert all(torch.equal(direct[2][k],base[2][k]) for k in [0,1])
            paths=[sorted(r.split(',')[1].split()) for r in ids]
            features=[[firstcls['1'][i].clone()] for i in range(len(ids))]
            scores=[[base[2][1][i].float().clone()] for i in range(len(ids))]
            for slot in range(1,max(map(len,paths))):
                views=[loader.dataset.aug_img(read_rgb_image(Path(loader.dataset.img_root)/(v[slot] if slot<len(v) else v[0])),1)[None] for v in paths]
                view=torch.from_numpy(np.stack(views)).float().contiguous().cuda();assert view.stride()==x[1].stride()
                extra,cls,pr=frozen_forward(model,{0:x[0],1:view},ctx,anchor=x[1])
                assert torch.equal(cls['0'],firstcls['0']) and torch.equal(extra[2][0],base[2][0])
                assert all(torch.equal(pr[k],prompts[k]) for k in pr) and all(torch.equal(extra[1][k],base[1][k]) for k in [0,1])
                for i,v in enumerate(paths):
                    if slot<len(v):features[i].append(cls['1'][i].clone());scores[i].append(extra[2][1][i].float().clone())
            pooled=torch.stack([torch.stack(v).mean(0) for v in features])
            mean,cls,pr=frozen_forward(model,x,ctx,pooled=pooled)
            assert torch.equal(cls['1'],pooled) and torch.equal(cls['0'],firstcls['0']) and torch.equal(mean[2][0],base[2][0])
            assert all(torch.equal(pr[k],prompts[k]) for k in pr)
            for i,v in enumerate(paths):
                if len(v)==1:assert torch.equal(mean[0][i],base[0][i])
                data['features'].extend(torch.stack(features[i]).float().cpu().numpy())
                data['per_image_scores'].extend(torch.stack(scores[i]).float().cpu().numpy())
                data['paths'].extend(v);offsets.append(offsets[-1]+len(v))
            data['ids'].extend(ids);data['labels'].extend(y.tolist());data['counts'].extend(map(len,paths))
            for k,v in [('single',base[0]),('mean',mean[0]),('CFP',mean[2][0]),('OCT_mean',mean[2][1]),('route',mean[3]),('CFP_CLS',cls['0']),('OCT_mean_CLS',pooled)]:data[k].extend(v.float().cpu().numpy())
            checks.append(dict(records=len(ids),CFP_INT_preserved=True,K1_exact=True))
            emit(dict(stage='calibration_export',records=len(data['ids']),seconds=time.monotonic()-start))
    z={k:np.asarray(v) for k,v in data.items()};z['offsets']=np.asarray(offsets,dtype=np.int64)
    assert z['ids'].tolist()==split['calibration_ids']
    assert all(np.isfinite(a).all() for a in z.values() if a.dtype.kind=='f')
    assert state_hash(model)==before and all(not m.training for m in model.modules()) and all(not q.requires_grad and q.grad is None for q in model.parameters())
    assert sha(cp)==receipt['checkpoint_SHA256'];verify_sources()
    with (HERE/'calibration97_outputs.npz').open('xb') as f:np.savez_compressed(f,**z)
    overall=[];perclass=[];perrecord=[];groups=[]
    for condition in ['single','mean']:
        m=evaluate(z[condition],z['labels'])['metrics']['softmax']
        overall.append(dict(condition=condition,N=97,correct=int((z[condition].argmax(1)==z['labels']).sum()),**{k:m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']}))
        for c,name in enumerate(CLASS_NAMES):perclass.append(dict(condition=condition,class_name=name,support=m['class_support'][c],Precision=m['class_precision'][c],Recall=m['recall'][c],F1=m['class_F1'][c],AP=m['class_AP'][c],AUC=m['class_AUC'][c],confusion_row=json.dumps(m['confusion_matrix'][c])))
    y=z['labels'];f=z['CFP'].argmax(1);o=z['OCT_mean'].argmax(1);b=z['mean'].argmax(1);a=z['single'].argmax(1)
    fc=f==y;oc=o==y
    masks={'CFP_only_correct':fc&~oc,'OCT_only_correct':~fc&oc,'both_correct':fc&oc,'both_wrong':~fc&~oc}
    for key,mask in masks.items():groups.append(dict(group=key,N=int(mask.sum()),fusion_wrong=int((mask&(b!=y)).sum()),**{name:int((mask&(y==c)).sum()) for c,name in enumerate(CLASS_NAMES)}))
    for i,rid in enumerate(z['ids']):perrecord.append(dict(record_id=rid,true_class=CLASS_NAMES[y[i]],K=int(z['counts'][i]),single=CLASS_NAMES[a[i]],mean=CLASS_NAMES[b[i]],CFP=CLASS_NAMES[f[i]],OCT=CLASS_NAMES[o[i]],group=next(key for key,mask in masks.items() if mask[i]),CFP_weight=float(z['route'][i,0]),OCT_weight=float(z['route'][i,1])))
    table('calibration_metrics.csv',overall);table('calibration_per_class.csv',perclass);table('calibration_branch_coverage.csv',groups);table('calibration_per_record.csv',perrecord)
    save('calibration_export_completed.json',dict(state='COMPLETE_DIAGNOSTIC_ONLY_STOPPED',N=97,checkpoint_SHA256=sha(cp),source_state_SHA256=before,
        model_parameters_and_buffers_unchanged=True,original_gradients_none=True,all_eval=True,checks=checks,outputs_SHA256={n:sha(HERE/n) for n in ['calibration97_outputs.npz','calibration_metrics.csv','calibration_per_class.csv','calibration_branch_coverage.csv','calibration_per_record.csv']},
        seconds=time.monotonic()-start,Test=False,development=False,new_module_fit=False,patient_independence='UNKNOWN'))

if __name__=='__main__':
    try:main()
    except Exception:
        save(f'FAILED_export_{time.time_ns()}.json',dict(traceback=traceback.format_exc(),no_automatic_retry=True));raise
