"""One fixed paired CPU comparison; no original model or DEV79 endpoint."""
from pathlib import Path
from datetime import datetime
import csv,hashlib,json,time,traceback,os
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
from model import ClassAwareCalibration,modulate,fuse
H=Path(__file__).resolve().parent;OLD=H.parent/'tmf_correctness_objective_control_20261105';START=time.monotonic();STAGE='lock';READS={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p):READS[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def ar(p):
 READS[str(p)]=sha(p)
 with np.load(p,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}
def save(n,v):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def prob(scores):
 z=scores.astype(float);p=np.exp(z-z.max(2,keepdims=True));return p/p.sum(2,keepdims=True)
def branches(z):
 med=[]
 for i in range(len(z['ids'])):
  b=z['native_per_view_OCT_logits'][z['offsets'][i]:z['offsets'][i+1]].astype(float);e=b-b.mean(1,keepdims=True);d=np.median(e,axis=0)-e.mean(0);med.append(z['OCT_mean_logits'][i]+d.astype(np.float32))
 return np.stack([z['CFP_logits'],np.stack(med)],1)
def descriptor(scores):
 p=torch.softmax(scores.double(),dim=2);sortedp=p.sort(dim=2,descending=True).values
 base=torch.stack([sortedp[:,:,0],sortedp[:,:,0]-sortedp[:,:,1],-(p*p.log()).sum(2)/np.log(4)],2).float()
 return base,p.float(),sortedp.float(),sortedp[:,:,0].float()
def main():
 global STAGE
 expected={str(Path(p).resolve()):h for h,p in [s.split('  ',1) for s in (OLD/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()]}
 oldmanifest=OLD/'input_manifest.json';assert sha(oldmanifest)==expected[str(oldmanifest.resolve())]
 for x,h in js(oldmanifest).items():
  x=str(Path(x).resolve())
  if x in expected:assert expected[x]==h
  expected[x]=h
 oldp=js(OLD/'protocol.json');oldv=js(OLD/'independent_verification.json');assert oldv['status']=='PASS'
 paths=dict(previous_predictions=str(OLD/'predictions_TRAIN_source_only.npz'),previous_protocol=str(OLD/'protocol.json'),previous_verification=str(OLD/'independent_verification.json'),split=str(OLD/'split_locked.json'),train_baseline=oldp['paths']['train_baseline'],val_baseline=oldp['paths']['val_baseline'])
 manifest={x:expected[str(Path(x).resolve())] for x in paths.values()};assert all(sha(x)==h for x,h in manifest.items())
 for x,h in manifest.items():READS[x]=h
 protocol=dict(created=datetime.now().astimezone().isoformat(),paths=paths,class_order=oldp['class_order'],arms=['ORDERED_CLASS','SORTED_CONTROL'],features='same3 confidence statistics +4 frozen branch probabilities; fixed class order versus descending value order only',parameters_per_arm=16,seed=0,optimizer=oldp['optimizer'],updates_per_arm=200,total_updates=400,fit_records=488,internal_development_records=122,target='same0/1 branch correctness',loss='same mean squared error (binary Brier)',initialization='same zero log-odds correction, pmax prior and neutral old route',criterion='ORDERED_CLASS must select strictly more correct branches than BOTH maximumSoftmax18/24 and same-parameter SORTED_CONTROL; both ORDERED branch Brier strictly lower than maximumSoftmax',checkpoint='end200 only, no best point or search',scope='one paired comparison, not multiple seeds or hyperparameter search',limits=['122 reused development records; upstream task-fitted, notOOF','No patient independence mapping','dry19 has no true-class branch errors','No automatic79 endpoint fusion evaluation','Borrowed correctness supervision, not original TMF replication'],no_test=True,no_gpu=True,no_original_model_forward=True,stop='Stop after pair; no additional configuration or formal fusion')
 save('protocol.json',protocol);save('input_manifest.json',manifest);save('payload_SHA256.json',{n:sha(H/n) for n in ['run.py','model.py','protocol.json','input_manifest.json']})
 save('started.json',dict(pid=os.getpid(),unix=time.time(),configuration_locked_before_fit=True))
 torch.manual_seed(0);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
 saved=ar(paths['previous_predictions']);split=js(paths['split']);tr=ar(paths['train_baseline']);va=ar(paths['val_baseline']);fit=np.asarray(split['fit_indices']);hold=np.asarray(split['holdout_indices'])
 assert len(fit)==488 and len(hold)==122 and not set(fit)&set(hold) and set(fit)|set(hold)==set(range(610))
 assert np.array_equal(saved['ids'],tr['ids']) and np.array_equal(saved['labels'],tr['labels']) and len(set(tr['ids']))==610 and not set(tr['ids'])&set(va['ids'])
 sc=branches(tr);vsc=branches(va);assert np.array_equal(sc,saved['branch_scores'])
 scores=torch.from_numpy(sc);vs=torch.from_numpy(vsc);route=torch.from_numpy(tr['route']);vr=torch.from_numpy(va['route']);base=torch.from_numpy(tr['baseline_logits']);vb=torch.from_numpy(va['baseline_logits'])
 assert torch.equal(fuse(scores,route),base) and torch.equal(fuse(vs,vr),vb)
 desc,p,sortp,maximum=descriptor(scores);vd,vp,vsort,vm=descriptor(vs)
 assert np.array_equal(desc.numpy(),saved['features']) and np.array_equal(maximum.numpy(),saved['maximum_Softmax'])
 target=(scores.argmax(2)==torch.from_numpy(tr['labels'])[:,None]).float();assert np.array_equal(target.numpy(),saved['target_correctness'])
 inputs=dict(ORDERED_CLASS=torch.cat([desc,p],2),SORTED_CONTROL=torch.cat([desc,sortp],2));vinputs=dict(ORDERED_CLASS=torch.cat([vd,vp],2),SORTED_CONTROL=torch.cat([vd,vsort],2))
 assert torch.equal(inputs['ORDERED_CLASS'][:,:,:3],inputs['SORTED_CONTROL'][:,:,:3]) and torch.equal(inputs['ORDERED_CLASS'][:,:,3:].sort(2).values,inputs['SORTED_CONTROL'][:,:,3:].sort(2).values)
 models={};identity={};history=[];predictions={};states={};fit_seconds={};gradient_check=[]
 for arm in protocol['arms']:
  model=ClassAwareCalibration().cpu();assert sum(x.numel() for x in model.parameters())==16
  with torch.no_grad():
   q=model(inputs[arm],maximum);vg=model(vinputs[arm],vm);gr=modulate(route,q,maximum);vgr=modulate(vr,vg,vm)
   assert torch.equal(q,maximum) and torch.equal(gr,route) and torch.equal(fuse(scores,gr),base) and torch.equal(vg,vm) and torch.equal(vgr,vr) and torch.equal(fuse(vs,vgr),vb)
  identity[arm]=dict(parameters=16,train610_bitwise_equal=True,dev79_bitwise_equal=True,max_logits_difference=0.)
  models[arm]=model
 save('initialization.json',identity)
 del vinputs,va,vd,vp,vsort,vm,vs,vr,vb
 STAGE='fixed_pair_CPU_fits'
 for arm in protocol['arms']:
  model=models[arm];opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=0.);t0=time.monotonic()
  for step in range(1,201):
   opt.zero_grad(set_to_none=True);q=model(inputs[arm][fit],maximum[fit]);loss=F.mse_loss(q,target[fit]);assert torch.isfinite(loss);loss.backward()
   for name,param in model.named_parameters():
    assert param.grad is not None and torch.isfinite(param.grad).all()
    if step==1:assert param.grad.norm()>0;gradient_check.append(dict(arm=arm,parameter=name,initial_MSE_gradient_norm=float(param.grad.norm())))
   norm=float(torch.sqrt(sum(x.grad.square().sum() for x in model.parameters())));opt.step();history.append(dict(arm=arm,step=step,training_binary_Brier=float(loss.detach()),gradient_norm=norm))
  opt.zero_grad(set_to_none=True)
  with torch.no_grad():predictions[arm]=model(inputs[arm],maximum).numpy()
  states[arm]={k:v.detach().clone() for k,v in model.state_dict().items()};fit_seconds[arm]=time.monotonic()-t0
 reference=dict(MAX_SOFTMAX=maximum.numpy(),PREVIOUS_8_CORRECTNESS=saved['predicted_correctness'],**predictions);metrics=[];select={};targetn=target.numpy();details=[]
 for splitname,ix in [('fit488',fit),('internal_development122',hold)]:
  one=ix[targetn[ix,0]!=targetn[ix,1]];select[splitname]={}
  for name,q in reference.items():
   for j,branch in enumerate(['CFP','OCT_ROBUST']):metrics.append(dict(split=splitname,model=name,branch=branch,N=len(ix),binary_Brier=float(np.mean((q[ix,j]-targetn[ix,j])**2)),correctness_AUROC=float(roc_auc_score(targetn[ix,j],q[ix,j]))))
   choice=(q[one,0]<=q[one,1]).astype(int);basechoice=(reference['MAX_SOFTMAX'][one,0]<=reference['MAX_SOFTMAX'][one,1]).astype(int);good=targetn[one,choice].astype(bool);basegood=targetn[one,basechoice].astype(bool)
   select[splitname][name]=dict(N=len(one),correct=int(good.sum()),improves_vs_maximum=int((good&~basegood).sum()),harms_vs_maximum=int((~good&basegood).sum()))
  if splitname=='internal_development122':
   for i in ix:
    row=dict(id=str(tr['ids'][i]),true_class=protocol['class_order'][tr['labels'][i]],CFP_correct=int(targetn[i,0]),OCT_correct=int(targetn[i,1]),exactly_one_correct=bool(targetn[i,0]!=targetn[i,1]))
    for name,q in reference.items():row[name+'_CFP']=float(q[i,0]);row[name+'_OCT']=float(q[i,1]);c=0 if q[i,0]>q[i,1] else 1;row[name+'_selection_correct']=bool(targetn[i,c])
    details.append(row)
 assert select['internal_development122']['MAX_SOFTMAX']['correct']==18 and select['internal_development122']['PREVIOUS_8_CORRECTNESS']['correct']==18
 chosen=select['internal_development122'];ordered=next(r for r in metrics if r['split']=='internal_development122' and r['model']=='ORDERED_CLASS' and r['branch']=='CFP')
 brier_pass=all(next(r['binary_Brier'] for r in metrics if r['split']=='internal_development122' and r['model']=='ORDERED_CLASS' and r['branch']==b)<next(r['binary_Brier'] for r in metrics if r['split']=='internal_development122' and r['model']=='MAX_SOFTMAX' and r['branch']==b) for b in ['CFP','OCT_ROBUST'])
 choice_pass=chosen['ORDERED_CLASS']['correct']>max(chosen['SORTED_CONTROL']['correct'],chosen['MAX_SOFTMAX']['correct'],chosen['PREVIOUS_8_CORRECTNESS']['correct'])
 ck=H/'paired_endpoint0200.pt';assert not ck.exists();torch.save(dict(states=states,steps_per_arm=200,parameters_per_arm=16,protocol_sha256=sha(H/'protocol.json'),input_sha256=sha(H/'input_manifest.json')),ck)
 with (H/'predictions_TRAIN_source_only.npz').open('xb') as f:np.savez_compressed(f,ids=tr['ids'],labels=tr['labels'],fit_indices=fit,holdout_indices=hold,target_correctness=targetn,branch_scores=sc,maximum_Softmax=maximum.numpy(),features_ORDERED_CLASS=inputs['ORDERED_CLASS'].numpy(),features_SORTED_CONTROL=inputs['SORTED_CONTROL'].numpy(),pred_ORDERED_CLASS=predictions['ORDERED_CLASS'],pred_SORTED_CONTROL=predictions['SORTED_CONTROL'],previous_8_correctness=saved['predicted_correctness'])
 table('paired_training_loss.csv',history);table('metrics_comparison.csv',metrics);table('internal122_predictions.csv',details);table('initial_gradient.csv',gradient_check)
 assert all(sha(x)==h for x,h in READS.items()) and not torch.cuda.is_initialized()
 save('completed.json',dict(state='completed',parameters_per_arm=16,fit_runs=2,updates_per_arm=200,total_updates=400,one_matched_pair=True,classification_model_updates=0,model_original_forward=0,trained_DEV79_calls=0,identity=identity,selection=select,metrics=metrics,ORDERED_brier_pass=brier_pass,ORDERED_selection_pass=choice_pass,qualified=brier_pass and choice_pass,checkpoint_sha256=sha(ck),fit_seconds=fit_seconds,elapsed_seconds=time.monotonic()-START,completed_unix=time.time(),input_hashes_unchanged=True,GPU=False,Test=False,next='STOP_NO_ADDITIONAL_ARMS_OR_FULL_FUSION'))
 print(json.dumps(dict(state='completed',internal=select['internal_development122'],metrics=[r for r in metrics if r['split']=='internal_development122'],brier_pass=brier_pass,selection_pass=choice_pass,seconds=time.monotonic()-START)))
if __name__=='__main__':
 try:main()
 except Exception as e:
  save('failed.json',dict(stage=STAGE,type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),next='STOP_NO_AUTO_RETRY'));raise
