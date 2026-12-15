"""Three fixed CPU raw-feature diagnostic fits; no original model imported."""
from pathlib import Path
import csv,hashlib,importlib.util,json,time,traceback
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
H=Path(__file__).resolve().parent;R=H.parent.parent;OLD=R/'reproduction/ei_local_response_probe_20261106';START=time.monotonic()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def arr(p):
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def controls(d,fit,hold):
 raw=d['raw_regions'];assert raw.shape==(len(raw),6144)
 mean=np.repeat(raw.reshape(-1,2,4,768).astype(np.float64).mean(2,keepdims=True),4,2).reshape(-1,6144).astype(np.float32)
 rng=np.random.default_rng(20261108);perm=np.arange(len(raw))
 for ix in [fit,hold]:
  if len(ix):perm[ix]=rng.permutation(ix)
 return dict(REGIONS=raw,GLOBAL_MEAN_REPEATED=mean,RECORD_SHUFFLED_REGIONS=raw[perm]),perm

def main():
 torch.set_num_threads(4);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
 p=read(H/'protocol.json');receipt=read(H/'verified_download/completed.json');fr=read(H/'verified_download/frozen_state.json')
 assert receipt['state']=='completed' and read(H/'verified_download/pipeline_exit.json')['exit_code']==0 and fr['before']==fr['after']==p['original_model_state']
 data={s:arr(H/f'verified_download/{s}_raw_regions.npz') for s in ['train','val']}
 for s in data:
  assert sha(H/f'verified_download/{s}_raw_regions.npz')==receipt['outputs'][s]['sha256']
  ref=arr(H/f'{s}_baseline_reference.npz');assert all(np.array_equal(data[s][k],ref[k]) for k in ref)
 tr,va=data['train'],data['val'];split=read(H/'split_locked.json');fit=np.array(split['fit_indices']);hold=np.array(split['holdout_indices']);assert len(fit)==488 and len(hold)==122 and not set(fit)&set(hold)
 assert tr['ids'][fit].tolist()==split['fit_ids'] and tr['ids'][hold].tolist()==split['holdout_ids']
 old=p['reuse'];assert sha(old['checkpoint'])==old['sha256'] and sha(old['outputs'])==old['output_sha256']
 oldck=torch.load(old['checkpoint'],map_location='cpu',weights_only=True);oldout=arr(old['outputs']);assert np.array_equal(oldout['ids'],tr['ids'])
 paired={s:arr(R/f'reproduction/lmf_integration_zero_train_20261104/verified_download/paired_{s}_CLS.npz') for s in ['train','val']}
 for s in data:assert all(np.array_equal(data[s][k],paired[s][k]) for k in ['ids','labels'])
 cls={s:np.concatenate([paired[s]['cfp'],paired[s]['oct_mean']],1) for s in ['train','val']}
 spec=importlib.util.spec_from_file_location('metrics',R/'reproduction/demo_metric_audit_20261022/single_label_metrics.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 def metrics(z,labels):return mod.evaluate(z,labels)['metrics']['softmax']
 local,perm=controls(tr,fit,hold);features={};norms={};heads={};pred={};losses=[];grad=[]
 for arm,raw in local.items():
  x=np.concatenate([cls['train'],raw],1).astype(np.float64);mu=x[fit].mean(0);sd=x[fit].std(0);sd=np.where(sd<1e-8,1.,sd);features[arm]=((x-mu)/sd).astype(np.float32);norms[arm]=dict(mean=torch.from_numpy(mu),std=torch.from_numpy(sd))
  head=nn.Linear(7680,4);nn.init.zeros_(head.weight);nn.init.zeros_(head.bias);assert sum(v.numel() for v in head.parameters())==30724
  with torch.no_grad():assert torch.equal(torch.from_numpy(tr['baseline_logits'])+head(torch.from_numpy(features[arm])),torch.from_numpy(tr['baseline_logits']))
  heads[arm]=head
 save('started_probe.json',dict(protocol_sha256=sha(H/'protocol.json'),arms=3,steps_each=200,fit488_only=True,original_model_updates=0))
 y=torch.from_numpy(tr['labels']);base=torch.from_numpy(tr['baseline_logits']);counts=np.bincount(tr['labels'][fit],minlength=4);assert counts.tolist()==[124,15,115,234];cw=torch.tensor(488/(4*counts),dtype=torch.float32)
 for arm,head in heads.items():
  x=torch.from_numpy(features[arm]);opt=torch.optim.Adam(head.parameters(),lr=.001,weight_decay=0.)
  for step in range(1,201):
   opt.zero_grad(set_to_none=True);loss=F.cross_entropy(base[fit]+head(x[fit]),y[fit],weight=cw);assert torch.isfinite(loss);loss.backward();assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in head.parameters())
   gn=float(torch.sqrt(sum(v.grad.square().sum() for v in head.parameters())))
   if step==1:grad.append(dict(arm=arm,initial_loss=float(loss.detach()),gradient_norm=gn,zero_initialization_exact=True))
   opt.step();losses.append(dict(arm=arm,step=step,balanced_CE=float(loss.detach()),gradient_norm=gn))
  opt.zero_grad(set_to_none=True)
  with torch.no_grad():pred[arm]=(base+head(x)).numpy()
 assert len(set(r['initial_loss'] for r in grad))==1
 refs=dict(CURRENT_BASELINE=tr['baseline_logits'],PREVIOUS_CLS=oldout['CLS'],**pred);allm={};rows=[];perclass=[]
 for splitname,ix in [('fit488',fit),('internal122',hold)]:
  allm[splitname]={}
  for arm,z in refs.items():
   m=metrics(z[ix],tr['labels'][ix]);allm[splitname][arm]=m;a=z[ix].argmax(1);b=base.numpy()[ix].argmax(1);truth=tr['labels'][ix]
   rows.append(dict(split=splitname,arm=arm,N=len(ix),correct=int((a==truth).sum()),mAP=m['mAP'],mAUC=m['mAUC'],mS2=m['mS2'],Precision=m['Precision'],Recall=m['Recall'],F1=m['F1'],Accuracy=m['accuracy'],fixes=int(((a==truth)&(b!=truth)).sum()),new_errors=int(((a!=truth)&(b==truth)).sum())))
   for c,name in enumerate(mod.CLASS_NAMES):perclass.append(dict(split=splitname,arm=arm,category=name,N=m['class_support'][c],AP=m['class_AP'][c],AUC=m['class_AUC'][c],Precision=m['class_precision'][c],Recall=m['recall'][c],F1=m['class_F1'][c]))
 m=allm['internal122'];comp=[k for k in refs if k!='REGIONS'];correct={k:int((z[hold].argmax(1)==tr['labels'][hold]).sum()) for k,z in refs.items()}
 checks=dict(correct_above_all=all(correct['REGIONS']>correct[k] for k in comp),F1_above_all=all(m['REGIONS']['F1']>m[k]['F1'] for k in comp),mAP_protected=m['REGIONS']['mAP']>=m['CURRENT_BASELINE']['mAP'],mS2_protected=m['REGIONS']['mS2']>=m['CURRENT_BASELINE']['mS2'],all_recalls_protected=all(a>=b for a,b in zip(m['REGIONS']['recall'],m['CURRENT_BASELINE']['recall'])))
 gate=all(checks.values());dev={}
 if gate:
  vl,_=controls(va,np.arange(79),np.array([],dtype=int));dev['CURRENT_BASELINE']=va['baseline_logits'];cn=oldck['normalization'];cx=((cls['val'].astype(np.float64)-cn['CLS_mean'].numpy())/cn['CLS_std'].numpy()).astype(np.float32);st=oldck['models']['CLS']
  with torch.no_grad():
   dev['PREVIOUS_CLS']=(torch.from_numpy(va['baseline_logits'])+F.linear(torch.from_numpy(cx),st['weight'],st['bias'])).numpy()
   for arm,head in heads.items():
    x=np.concatenate([cls['val'],vl[arm]],1).astype(np.float64);x=((x-norms[arm]['mean'].numpy())/norms[arm]['std'].numpy()).astype(np.float32);dev[arm]=(torch.from_numpy(va['baseline_logits'])+head(torch.from_numpy(x))).numpy()
  allm['development79']={k:metrics(z,va['labels']) for k,z in dev.items()}
  with (H/'dev79_outputs.npz').open('xb') as f:np.savez_compressed(f,ids=va['ids'],labels=va['labels'],**dev)
 with (H/'heads0200.pt').open('xb') as f:torch.save(dict(models={k:v.state_dict() for k,v in heads.items()},norms=norms,protocol_sha256=sha(H/'protocol.json'),steps=200),f)
 with (H/'train_outputs.npz').open('xb') as f:np.savez_compressed(f,ids=tr['ids'],labels=tr['labels'],fit_indices=fit,holdout_indices=hold,permutation=perm,**refs)
 table('metrics.csv',rows);table('per_class.csv',perclass);table('training_loss.csv',losses);table('initial_gradients.csv',grad)
 save('full_metrics.json',allm);save('gate.json',dict(passed=gate,checks=checks,correct_counts=correct,candidate79_evaluated=gate))
 # Independent saved-weight reconstruction, no additional fitting.
 loaded=torch.load(H/'heads0200.pt',map_location='cpu',weights_only=True)
 with torch.no_grad():
  for arm,st in loaded['models'].items():
   out=base+F.linear(torch.from_numpy(features[arm]),st['weight'],st['bias']);assert np.array_equal(out.numpy(),pred[arm])
 save('completed_probe.json',dict(state='completed',correct_counts=correct,gate_passed=gate,candidate79_evaluated=gate,seconds=time.monotonic()-START,original_model_updates=0,new_heads=3,steps_each=200,endpoint_reconstruction='PASS',Test=False,next='STOP_NO_EXTENSION'))
 print(json.dumps(dict(correct_counts=correct,gate_passed=gate,candidate79_evaluated=gate)))
if __name__=='__main__':
 try:main()
 except Exception as e:
  save('failed_probe.json',dict(error=str(e),traceback=traceback.format_exc(),next='STOP_NO_RETRY'));raise
