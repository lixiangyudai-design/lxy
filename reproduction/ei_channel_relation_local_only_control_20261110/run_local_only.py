"""One fixed two-arm CPU experiment. Original/global models never optimized."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json,csv,hashlib,traceback,time,importlib.util
import numpy as np,torch
from torch.nn import functional as F
H=Path(__file__).resolve().parent;R=H.parent;S=R/'ei_patch_channel_relation_control_20261110';READ={};START=time.monotonic();ARM=None;STEP=0
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):READ[str(p)]=sha(p);return json.loads(p.read_text(encoding='utf-8-sig'))
def arr(p):
 READ[str(p)]=sha(p)
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rs):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def tensor_hash(t):return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()
def main():
 global ARM,STEP
 torch.set_num_threads(4);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
 p=load(H/'protocol.json');pins=load(H/'source_pins.json')
 for n,w in pins.items():assert sha(Path(n))==w,n
 previous=load(S/'completed_fit.json');assert previous['state']=='completed'
 for n,w in previous['inputs'].items():assert sha(Path(n))==w,n;READ[n]=w
 cp=S/'heads_step0050.pt';assert sha(cp)==previous['checkpoint_SHA256'];READ[str(cp)]=sha(cp)
 old=torch.load(cp,map_location='cpu',weights_only=True)
 data=arr(S/'verified_download/train_relation_descriptors.npz');outputs=arr(S/'outputs_step0050.npz')
 globaldata=arr(R/'ei_oct_detail_information_control_20261109/verified_download/train_features.npz')
 for obj in [outputs,globaldata]:
  for k in ['ids','labels','baseline_logits']:assert np.array_equal(obj[k],data[k]),k
 split=load(S/'split_locked.json');schedule=load(S/'fixed_batch_schedule.json');fit=np.array(split['fit_indices']);hold=np.array(split['holdout_indices'])
 assert len(fit)==488 and len(hold)==122 and not set(fit)&set(hold)
 assert data['ids'][fit].tolist()==split['fit_ids'] and data['ids'][hold].tolist()==split['holdout_ids']
 batches=[sum(schedule['batches'][j:j+4],[]) for j in range(0,200,4)]
 assert len(batches)==50 and all(len(b)==32 and set(b)<=set(fit) for b in batches)
 gx=np.concatenate([globaldata['global_CFP'],globaldata['global_OCT'],np.zeros((610,28),np.float32)],1).astype(np.float64)
 gn=old['normalization']['GLOBAL'];gst=old['states']['GLOBAL'];assert not gst['weight'][:,1536:].count_nonzero()
 assert all(not t.requires_grad for t in list(gst.values())+list(gn.values()))
 global_hash={k:tensor_hash(v) for k,v in gst.items()}
 with torch.inference_mode():
  xx=torch.from_numpy(((gx-gn['mean'].numpy())/gn['std'].numpy()).astype(np.float32))
  frozen=(torch.from_numpy(data['baseline_logits'])+F.linear(xx,gst['weight'],gst['bias'])).clone()
 assert np.array_equal(frozen.numpy(),outputs['GLOBAL'])
 frozen_hash=tensor_hash(frozen);original=torch.from_numpy(data['baseline_logits']);y=torch.from_numpy(data['labels'])
 counts=np.bincount(data['labels'][fit],minlength=4);assert counts.tolist()==[124,15,115,234];cw=1/torch.tensor(counts,dtype=torch.float32)
 features={};norms={};heads={};initial={}
 for a in p['arms']:
  raw=data[a].astype(np.float64);mu=raw[fit].mean(0);sd=raw[fit].std(0);sd=np.where(sd>=1e-8,sd,1.)
  assert np.array_equal(mu,old['normalization'][a]['mean'][1536:].numpy())
  assert np.array_equal(sd,old['normalization'][a]['std'][1536:].numpy())
  norms[a]=dict(mean=torch.from_numpy(mu),std=torch.from_numpy(sd));features[a]=torch.from_numpy(((raw-mu)/sd).astype(np.float32))
  head=torch.nn.Linear(28,4);torch.nn.init.zeros_(head.weight);torch.nn.init.zeros_(head.bias)
  assert sum(v.numel() for v in head.parameters())==116
  with torch.no_grad():assert torch.equal(frozen+head(features[a]),frozen)
  heads[a]=head;initial[a]={k:tensor_hash(v) for k,v in head.state_dict().items()}
 assert initial['CROSS']==initial['SHUFFLED_CROSS']
 save('preflight.json',dict(state='PASS',fixed_global_all610_exact=True,initial_outputs_all610_exact=True,
  local_parameters_each=116,frozen_global_tensors_require_grad=False,old_auxiliary_normalization_exact=True,
  fit_class_counts=counts.tolist(),initial_head_state=initial,frozen_global_state=global_hash,frozen_logits_SHA256=frozen_hash))
 spec=importlib.util.spec_from_file_location('metrics',S/'single_label_metrics.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);READ[str(S/'single_label_metrics.py')]=sha(S/'single_label_metrics.py')
 save('started.json',dict(unix=time.time(),steps_each=50,arms=p['arms'],CPU_only=True,original_model_updates=0))
 zall={};losses=[];gradients=[]
 for ARM,head in heads.items():
  opt=torch.optim.Adam(head.parameters(),lr=.001,weight_decay=0)
  assert {id(v) for g in opt.param_groups for v in g['params']}=={id(v) for v in head.parameters()}
  assert not {id(v) for v in gst.values()}&{id(v) for g in opt.param_groups for v in g['params']}
  for STEP,ix in enumerate(batches,1):
   opt.zero_grad(set_to_none=True);z=frozen[ix]+head(features[ARM][ix]);loss=.5*F.cross_entropy(z,y[ix],weight=cw)
   assert torch.isfinite(loss);loss.backward()
   assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in head.parameters())
   gnorm=float(torch.sqrt(sum(v.grad.square().sum() for v in head.parameters())));assert gnorm>0
   if STEP==1:gradients.append(dict(arm=ARM,first_loss=float(loss.detach()),gradient_norm=gnorm,weight_gradient=float(head.weight.grad.norm()),bias_gradient=float(head.bias.grad.norm())))
   losses.append(dict(arm=ARM,step=STEP,loss=float(loss.detach()),gradient_norm=gnorm));opt.step()
  opt.zero_grad(set_to_none=True)
  with torch.no_grad():zall[ARM]=(frozen+head(features[ARM])).numpy()
  assert tensor_hash(frozen)==frozen_hash and all(tensor_hash(gst[k])==w for k,w in global_hash.items())
  assert all(v.grad is None for v in gst.values())
 assert gradients[0]['first_loss']==gradients[1]['first_loss']
 metricrows=[];classrows=[];changes=[];allmetrics={};correct={}
 for tag,ix in [('fit488',fit),('internal122',hold)]:
  allmetrics[tag]={};correct[tag]={};truth=data['labels'][ix];bp=data['baseline_logits'][ix].argmax(1);gp=frozen.numpy()[ix].argmax(1)
  for a,z in {'TWO_MODULE_BASELINE':data['baseline_logits'],'FIXED_GLOBAL':frozen.numpy(),**zall}.items():
   m=mod.evaluate(z[ix],truth)['metrics']['softmax'];allmetrics[tag][a]=m;pr=z[ix].argmax(1);correct[tag][a]=int((pr==truth).sum())
   metricrows.append(dict(split=tag,arm=a,N=len(ix),correct=correct[tag][a],**{k:100*m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},fixes_vs_original=int(((pr==truth)&(bp!=truth)).sum()),new_errors_vs_original=int(((pr!=truth)&(bp==truth)).sum()),fixes_vs_global=int(((pr==truth)&(gp!=truth)).sum()),new_errors_vs_global=int(((pr!=truth)&(gp==truth)).sum())))
   for c,name in enumerate(mod.CLASS_NAMES):classrows.append(dict(split=tag,arm=a,class_name=name,N=m['class_support'][c],AP=100*m['class_AP'][c],AUC=100*m['class_AUC'][c],Precision=100*m['class_precision'][c],Recall=100*m['recall'][c],F1=100*m['class_F1'][c],confusion_row=json.dumps(m['confusion_matrix'][c])))
   for j,pos in enumerate(ix):changes.append(dict(split=tag,arm=a,record_id=str(data['ids'][pos]),label=int(truth[j]),original_prediction=int(bp[j]),global_prediction=int(gp[j]),prediction=int(pr[j]),fix_vs_original=bool(pr[j]==truth[j] and bp[j]!=truth[j]),new_error_vs_original=bool(pr[j]!=truth[j] and bp[j]==truth[j]),fix_vs_global=bool(pr[j]==truth[j] and gp[j]!=truth[j]),new_error_vs_global=bool(pr[j]!=truth[j] and gp[j]==truth[j])))
 m=allmetrics['internal122'];c=correct['internal122'];references=['TWO_MODULE_BASELINE','FIXED_GLOBAL']
 checks=dict(correct_strictly_above_fixed_global_and_shuffle=c['CROSS']>max(c['FIXED_GLOBAL'],c['SHUFFLED_CROSS']),
  F1_strictly_above_fixed_global_and_shuffle=m['CROSS']['F1']>max(m['FIXED_GLOBAL']['F1'],m['SHUFFLED_CROSS']['F1']),
  mAP_protected=all(m['CROSS']['mAP']>=m[a]['mAP']-1e-12 for a in references),mS2_protected=all(m['CROSS']['mS2']>=m[a]['mS2']-1e-12 for a in references),
  recalls_protected=all(all(v>=b-1e-12 for v,b in zip(m['CROSS']['recall'],m[a]['recall'])) for a in references))
 cpout=H/'local_heads_step0050.pt';assert not cpout.exists()
 torch.save(dict(states={a:v.state_dict() for a,v in heads.items()},normalization=norms,frozen_global_source_SHA256=sha(cp),protocol_SHA256=sha(H/'protocol.json'),steps=50,parameters_each=116),cpout)
 loaded=torch.load(cpout,map_location='cpu',weights_only=True)
 with torch.inference_mode():
  for a,st in loaded['states'].items():assert np.array_equal((frozen+F.linear(features[a],st['weight'],st['bias'])).numpy(),zall[a])
 with (H/'outputs_step0050.npz').open('xb') as f:np.savez_compressed(f,ids=data['ids'],labels=data['labels'],original_baseline=data['baseline_logits'],fixed_global=frozen.numpy(),fit_indices=fit,holdout_indices=hold,**zall)
 table('metrics.csv',metricrows);table('per_class_metrics.csv',classrows);table('per_sample_changes.csv',changes);table('training_loss.csv',losses);table('initial_gradients.csv',gradients);save('full_metrics.json',allmetrics)
 save('gate.json',dict(passed=all(checks.values()),checks=checks,correct=correct['internal122'],new79evaluation=False,next='STOP_REVIEW_NO_AUTOMATIC_NEXT'))
 assert all(sha(Path(n))==w for n,w in READ.items()) and tensor_hash(frozen)==frozen_hash
 save('frozen_global_verification.json',dict(state='PASS',before=global_hash,after={k:tensor_hash(v) for k,v in gst.items()},fixed_logits_before=frozen_hash,fixed_logits_after=tensor_hash(frozen),optimizer_covered_only116parameters=True,global_gradients_all_None=True,original_EI_loaded=False))
 save('completed.json',dict(state='completed',steps_each=50,total_updates=100,parameters_each=116,inputs=READ,checkpoint_SHA256=sha(cpout),fixed_global_unchanged=True,saved_heads_reconstruction_exact=True,gate_passed=all(checks.values()),correct=correct,original_model_forward=0,original_model_updates=0,GPU_used=False,new79evaluation=False,Test=False,unix=time.time(),elapsed_seconds=time.monotonic()-START))
 print(json.dumps(dict(correct=correct,checks=checks)))
if __name__=='__main__':
 try:main()
 except Exception as e:save('failed.json',dict(error=str(e),traceback=traceback.format_exc(),arm=ARM,step=STEP,next='STOP_NO_RETRY'));raise
