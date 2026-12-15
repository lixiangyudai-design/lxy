"""One fixed3-arm CPU readout diagnostic. Exactly50updates/arm; no79features.

SOURCE vsDEGRADED is the primary capacity-matched information contrast.
GLOBAL uses zero padding: same tensor count but lower active input capacity.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json,csv,hashlib,time,traceback,importlib.util
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

H=Path(__file__).resolve().parent;D=H/'verified_download';R=H.parent;READ={};START=time.monotonic()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):READ[str(p)]=sha(p);return json.loads(p.read_text(encoding='utf-8-sig'))
def arr(p):
 READ[str(p)]=sha(p)
 with np.load(p,allow_pickle=False) as a:return {k:a[k].copy() for k in a.files}
def save(n,d):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
def csvsave(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def npz(n,**a):
 with (H/n).open('xb') as f:np.savez_compressed(f,**a)
def state(m):
 h=hashlib.sha256()
 for n,t in sorted(m.state_dict().items()):
  h.update(n.encode());h.update(str(t.shape).encode());h.update(t.detach().contiguous().numpy().tobytes())
 return h.hexdigest()


def main():
 torch.set_num_threads(4);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
 p=load(H/'protocol.json');tp=load(H/'training_source_pins_v2.json')
 for n,w in tp.items():assert sha(H/n)==w,n
 receipt=load(D/'completed.json');exit_=load(D/'extract_exit.json');fr=load(D/'frozen_state.json')
 assert receipt['state']=='completed' and fr['before']==fr['after']==p['frozen']['state']
 audit=load(D/'post_completion_artifact_audit.json')
 assert exit_['exit_code']==1 and (D/'failed.json').exists()
 assert audit['state']=='VERIFIED_COMPLETED_OUTPUTS_WITH_POST_COMPLETION_CLEANUP_ERROR' and audit['raw_pipeline_exit']==1
 assert audit['error_only_after_completed_output_and_hash_checks'] and audit['all4074pairs_and952image_and610record_means_reconstructed_exact'] and audit['all_input_output_SHA256_verified_now']
 assert receipt['all610baseline_exact'] and receipt['partial76_exact']
 for n in ['train_features.npz','train_image_features.npz']:
  assert sha(D/n)==receipt['outputs'][n]['sha256'],n
 data=arr(D/'train_features.npz');image=arr(D/'train_image_features.npz')
 assert data['ids'].shape==(610,) and np.array_equal(data['ids'],image['record_ids'])
 split=load(H/'split_locked.json');fit=np.array(split['fit_indices']);hold=np.array(split['holdout_indices'])
 assert len(fit)==488 and len(hold)==122 and not set(fit)&set(hold)
 assert data['ids'][fit].tolist()==split['fit_ids'] and data['ids'][hold].tolist()==split['holdout_ids']
 assert set(fit)|set(hold)==set(range(610))
 schedule=load(H/'fixed_batch_schedule.json');batches=[sum(schedule['batches'][i:i+4],[]) for i in range(0,200,4)]
 assert len(batches)==50 and all(len(b)==32 and set(b)<=set(fit) for b in batches)
 # Independently verify the crop->image->record hierarchy from saved image means.
 ro=image['record_offsets'];co=image['crop_offsets']
 assert ro.shape==(611,) and ro[0]==co[0]==0 and ro[-1]==952 and co[-1]==4074
 assert np.all(np.diff(ro)>0) and np.all(np.diff(co)>0)
 for field,key in [('SOURCE_DETAIL','source_image_CLS'),('DEGRADED448_DETAIL','degraded_image_CLS')]:
  recon=np.stack([image[key][ro[i]:ro[i+1]].astype(np.float64).mean(0).astype(np.float32) for i in range(610)])
  assert np.array_equal(recon,data[field]),field
 # Baseline consistency against independent prior actual outputs, not justreceipt.
 refs={}
 for tag in ['fit488','internal122']:
  z=arr(R/f'ei_three_module_ablation_20261109_fp32/verified_download/M110_{tag}.npz')
  for rid,label,logits in zip(z['ids'],z['labels'],z['logits']):refs[str(rid)]=(int(label),logits)
 assert all(refs[str(rid)][0]==int(y) and np.array_equal(refs[str(rid)][1],z) for rid,y,z in zip(data['ids'],data['labels'],data['baseline_logits']))
 counts=np.bincount(data['labels'][fit],minlength=4);assert counts.tolist()==[124,15,115,234]
 metrics_spec=importlib.util.spec_from_file_location('metrics',H/'single_label_metrics.py');metrics_mod=importlib.util.module_from_spec(metrics_spec);metrics_spec.loader.exec_module(metrics_mod)
 READ[str(H/'single_label_metrics.py')]=sha(H/'single_label_metrics.py')
 cls=np.concatenate([data['global_CFP'],data['global_OCT']],1)
 assert cls.shape==(610,1536)
 raw={arm:np.concatenate([cls,np.zeros((610,768),np.float32) if arm=='GLOBAL_ONLY_PAD' else data[arm]],1).astype(np.float64) for arm in p['arms']}
 norms={};features={};heads={};initials={};effective={}
 for arm,x in raw.items():
  assert x.shape==(610,2304) and np.isfinite(x).all()
  mu=x[fit].mean(0);sd=x[fit].std(0);active=sd>=1e-8;sd=np.where(active,sd,1.)
  norms[arm]={'mean':torch.from_numpy(mu),'std':torch.from_numpy(sd)}
  features[arm]=torch.from_numpy(((x-mu)/sd).astype(np.float32))
  head=nn.Linear(2304,4);nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
  assert sum(v.numel() for v in head.parameters())==9220
  heads[arm]=head;initials[arm]=state(head);effective[arm]=int(active.sum())*4+4
 assert len(set(initials.values()))==1
 for arm in p['arms'][1:]:
  assert torch.equal(norms[arm]['mean'][:1536],norms['GLOBAL_ONLY_PAD']['mean'][:1536])
  assert torch.equal(norms[arm]['std'][:1536],norms['GLOBAL_ONLY_PAD']['std'][:1536])
 base=torch.from_numpy(data['baseline_logits']);y=torch.from_numpy(data['labels']);cw=1/torch.tensor(counts,dtype=torch.float32)
 with torch.no_grad():assert all(torch.equal(base+head(features[arm]),base) for arm,head in heads.items())
 save('training_preflight.json',dict(state='PASS',parameters_each=9220,initial_state_sha256=initials,
      effective_input_parameters=effective,all610zero_outputs_exact=True,normalization_fit_only=True,
      same_global_stats=True,same50batches=True,hierarchical_image_means_exact=True,original_baseline_independent_match=True))
 save('started_fit.json',dict(unix=time.time(),arms=p['arms'],steps_each=50,batch=32,parameters_each=9220,fit_only=True))
 losses=[];grads=[];outputs={};first_losses=[]
 for arm,head in heads.items():
  opt=torch.optim.Adam(head.parameters(),lr=.001,weight_decay=0)
  for step,ix in enumerate(batches,1):
   opt.zero_grad(set_to_none=True);z=base[ix]+head(features[arm][ix]);loss=.5*F.cross_entropy(z,y[ix],weight=cw)
   assert torch.isfinite(loss);loss.backward()
   assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in head.parameters())
   norm=float(torch.sqrt(sum(v.grad.square().sum() for v in head.parameters())))
   assert norm>0
   if step==1:
    first_losses.append(float(loss.detach()));grads.append(dict(arm=arm,first_gradient_norm=norm,
       auxiliary_gradient_norm=float(head.weight.grad[:,1536:].norm()),auxiliary_zeros_expected=arm=='GLOBAL_ONLY_PAD'))
   losses.append(dict(arm=arm,step=step,half_weighted_CE=float(loss.detach()),gradient_norm=norm))
   opt.step()
  opt.zero_grad(set_to_none=True)
  assert state(head)!=initials[arm]
  with torch.no_grad():outputs[arm]=(base+head(features[arm])).numpy()
 assert len(set(first_losses))==1
 assert all(g['auxiliary_gradient_norm']>0 for g in grads if not g['auxiliary_zeros_expected'])
 assert next(g['auxiliary_gradient_norm'] for g in grads if g['auxiliary_zeros_expected'])==0
 rows=[];classrows=[];changes=[];ms={};correct={}
 for splitname,ix in [('fit488',fit),('internal122',hold)]:
  ms[splitname]={};correct[splitname]={}
  for arm,z in {'FROZEN_BASELINE':data['baseline_logits'],**outputs}.items():
   m=metrics_mod.evaluate(z[ix],data['labels'][ix])['metrics']['softmax'];ms[splitname][arm]=m
   pred=z[ix].argmax(1);bp=data['baseline_logits'][ix].argmax(1);truth=data['labels'][ix];n=int((pred==truth).sum());correct[splitname][arm]=n
   rows.append(dict(split=splitname,arm=arm,N=len(ix),correct=n,**{k:100*m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},fixes=int(((pred==truth)&(bp!=truth)).sum()),new_errors=int(((pred!=truth)&(bp==truth)).sum())))
   for c,name in enumerate(metrics_mod.CLASS_NAMES):classrows.append(dict(split=splitname,arm=arm,class_name=name,N=m['class_support'][c],AP=100*m['class_AP'][c],AUC=100*m['class_AUC'][c],Precision=100*m['class_precision'][c],Recall=100*m['recall'][c],F1=100*m['class_F1'][c],confusion_row=json.dumps(m['confusion_matrix'][c])))
   for j,pos in enumerate(ix):changes.append(dict(split=splitname,arm=arm,record_id=str(data['ids'][pos]),label=int(truth[j]),baseline_prediction=int(bp[j]),prediction=int(pred[j]),fixed=bool(pred[j]==truth[j] and bp[j]!=truth[j]),new_error=bool(pred[j]!=truth[j] and bp[j]==truth[j])))
 m=ms['internal122'];c=correct['internal122'];source=m['SOURCE_DETAIL'];baseline=m['FROZEN_BASELINE'];comparators=['FROZEN_BASELINE','GLOBAL_ONLY_PAD','DEGRADED448_DETAIL']
 checks=dict(correct_strictly_above_all=all(c['SOURCE_DETAIL']>c[x] for x in comparators),
     MacroF1_strictly_above_all=all(source['F1']>m[x]['F1'] for x in comparators),
     mAP_protected=source['mAP']>=baseline['mAP']-1e-12,mS2_protected=source['mS2']>=baseline['mS2']-1e-12,
     all_recalls_protected=all(a>=b-1e-12 for a,b in zip(source['recall'],baseline['recall'])))
 gate=all(checks.values())
 cp=H/'heads_step0050.pt'
 assert not cp.exists();torch.save(dict(models={k:v.state_dict() for k,v in heads.items()},normalization=norms,
      protocol_SHA256=sha(H/'protocol.json'),steps=50,initial_state_sha256=initials,parameters_each=9220),cp)
 npz('train_control_outputs.npz',ids=data['ids'],labels=data['labels'],fit_indices=fit,holdout_indices=hold,FROZEN_BASELINE=data['baseline_logits'],**outputs)
 csvsave('metrics.csv',rows);csvsave('per_class_metrics.csv',classrows);csvsave('per_sample_changes.csv',changes);csvsave('training_loss.csv',losses);csvsave('initial_gradients.csv',grads)
 save('full_metrics.json',ms)
 save('internal_gate.json',dict(passed=gate,checks=checks,correct_counts=c,development79_evaluated=False,
       action='ONE_FIXED79EVALUATION_ALLOWED_AFTEREXTRACTION' if gate else 'STOP_NO79EXTRACTION_OR_EVALUATION'))
 # Saved-head reconstruction is inference only, no extra fitting.
 loaded=torch.load(cp,map_location='cpu',weights_only=True)
 with torch.no_grad():
  for arm,st in loaded['models'].items():assert np.array_equal((base+F.linear(features[arm],st['weight'],st['bias'])).numpy(),outputs[arm])
 assert all(sha(Path(k))==v for k,v in READ.items())
 save('completed_fit.json',dict(state='completed',fit_updates_each=50,total_updates=150,parameters_each=9220,
     correct_internal122=c,internal_gate_passed=gate,development79_evaluated=False,source_checkpoint_sha256=sha(cp),
     original_model_updates=0,Test=False,elapsed_seconds=time.monotonic()-START,completed_unix=time.time(),
     inputs=READ,saved_head_reconstruction_exact=True,next='REVIEW_GATE_ONLY_NOAUTOMATICNEXT'))
 print(json.dumps(dict(correct_internal122=c,internal_gate=gate,checks=checks,development79_evaluated=False)))


if __name__=='__main__':
 try:main()
 except Exception as e:
  save('failed_fit.json',dict(error=str(e),traceback=traceback.format_exc(),next='STOP_NO_RETRY'));raise
