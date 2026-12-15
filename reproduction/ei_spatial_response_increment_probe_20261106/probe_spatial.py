"""Fixed two-head CPU probe. Default is status only; --fit needs real maps."""
from pathlib import Path
import argparse,csv,hashlib,importlib.util,json,time,traceback
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from spatial_response import record_descriptors
H=Path(__file__).resolve().parent;ROOT=H.parent.parent;P=ROOT/'reproduction/ei_local_response_probe_20261106'
START=time.monotonic();STAGE='dependency_gate'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def arr(p):
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,obj):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def required():return [H/f'verified_download/{s}' for s in ['completed.json','pipeline_exit.json','frozen_state.json','train_spatial_maps.npz','val_spatial_maps.npz']]
def standardize(x,ix):
 x=np.asarray(x,dtype=np.float64);mean=x[ix].mean(0);std=x[ix].std(0);std=np.where(std<1e-8,1.,std)
 return ((x-mean)/std).astype(np.float32),mean,std

def main():
 global STAGE
 missing=[str(p) for p in required() if not p.is_file()]
 if missing:raise FileNotFoundError('NOT_RUN: real frozen maps/receipts missing: '+', '.join(missing))
 assert not (H/'probe_started.json').exists(),'Prior probe exists; no automatic restart'
 p=read(H/'fixed_probe_protocol.json');old=p['reuse_CLS_and_local_controls']
 assert sha(old['path'])==old['sha256'] and sha(old['predictions'])==old['predictions_sha256']
 assert sha(P/'probe_protocol.json')==old['protocol_sha256']
 receipt=read(H/'verified_download/completed.json');exitcode=read(H/'verified_download/pipeline_exit.json');frozen=read(H/'verified_download/frozen_state.json')
 assert receipt['state']=='completed' and exitcode['exit_code']==0 and frozen['before']==frozen['after']==p['original_model_state']
 data={s:arr(H/f'verified_download/{s}_spatial_maps.npz') for s in ['train','val']}
 for s in data:
  assert sha(H/f'verified_download/{s}_spatial_maps.npz')==receipt['outputs'][s]['sha256']
  previous=arr(H/f'{s}_previous_local.npz')
  assert all(np.array_equal(data[s][k],previous[k]) for k in previous)
  assert data[s]['CFP_maps'].shape==(len(previous['ids']),4,32,32)
  assert data[s]['OCT_maps'].shape==(len(previous['native_per_view_OCT_logits']),4,32,32)
 tr,va=data['train'],data['val'];split=read(H/'split_locked.json');fit=np.array(split['fit_indices']);hold=np.array(split['holdout_indices'])
 assert tr['ids'][fit].tolist()==split['fit_ids'] and tr['ids'][hold].tolist()==split['holdout_ids']
 assert not set(fit)&set(hold) and len(fit)==488 and len(hold)==122 and not set(tr['ids'])&set(va['ids'])
 ck=torch.load(old['path'],map_location='cpu',weights_only=True);saved=arr(old['predictions'])
 assert np.array_equal(saved['ids'],tr['ids']) and np.array_equal(saved['labels'],tr['labels'])
 paired={s:arr(ROOT/f'reproduction/lmf_integration_zero_train_20261104/verified_download/paired_{s}_CLS.npz') for s in ['train','val']}
 for s in data:assert all(np.array_equal(paired[s][k],data[s][k]) for k in ['ids','labels'])
 norm=ck['normalization'];raw=np.concatenate([paired['train']['cfp'],paired['train']['oct_mean']],1).astype(np.float64)
 cls=((raw-norm['CLS_mean'].numpy())/norm['CLS_std'].numpy()).astype(np.float32)
 loc=((tr['local_response'].astype(np.float64)-norm['local_mean'].numpy())/norm['local_std'].numpy()).astype(np.float32)
 constant=np.concatenate([cls,loc],1);assert constant.shape==(610,1564)
 torch.set_num_threads(4);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
 with torch.no_grad():
  for name,x in [('CLS',cls),('CLS_LOCAL',constant)]:
   st=ck['models'][name];z=torch.from_numpy(tr['baseline_logits'])+F.linear(torch.from_numpy(x),st['weight'],st['bias'])
   assert np.array_equal(z.numpy(),saved[name]),'Reused control cannot be reproduced'
 descriptor={};features={};new_norm={}
 for name,shuffled in [('ADJACENCY',False),('SHUFFLED_ADJACENCY',True)]:
  descriptor[name]=record_descriptors(tr['CFP_maps'],tr['OCT_maps'],tr['offsets'],split='train',shuffled=shuffled)
  normalized,mean,std=standardize(descriptor[name],fit);features[name]=np.concatenate([constant,normalized],1)
  new_norm[name]=dict(mean=torch.from_numpy(mean),std=torch.from_numpy(std))
  assert features[name].shape==(610,1628) and np.isfinite(features[name]).all()
 metric_source=ROOT/'reproduction/demo_metric_audit_20261022/single_label_metrics.py'
 assert sha(metric_source)=='8a6baefa2336f7f9cdc4b78c1660c428c7ebc598ae289d5882de61ca415fad37'
 spec=importlib.util.spec_from_file_location('unified_metrics',metric_source);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 def metric(z,ix):return mod.evaluate(z[ix],tr['labels'][ix])['metrics']['softmax']
 base=torch.from_numpy(tr['baseline_logits']);y=torch.from_numpy(tr['labels']);models={};history=[];initial=[];endpoints={}
 counts=np.bincount(tr['labels'][fit],minlength=4);assert counts.tolist()==[124,15,115,234]
 weights=torch.tensor(len(fit)/(4*counts),dtype=torch.float32)
 save('probe_started.json',dict(protocol_sha256=sha(H/'fixed_probe_protocol.json'),scope='Only two fixed CPU linear diagnostic heads; no old control retraining',steps_each=200,counts=counts.tolist()))
 STAGE='two_CPU_fits'
 for name in ['ADJACENCY','SHUFFLED_ADJACENCY']:
  head=nn.Linear(1628,4);nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
  assert sum(v.numel() for v in head.parameters())==6516
  x=torch.from_numpy(features[name])
  with torch.no_grad():assert torch.equal(base+head(x),base)
  opt=torch.optim.Adam(head.parameters(),lr=.001,weight_decay=0.)
  for step in range(1,201):
   opt.zero_grad(set_to_none=True);out=base[fit]+head(x[fit]);loss=F.cross_entropy(out,y[fit],weight=weights);assert torch.isfinite(loss);loss.backward()
   assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in head.parameters())
   gn=float(torch.sqrt(sum(v.grad.square().sum() for v in head.parameters())));assert gn>0
   if step==1:initial.append(dict(arm=name,loss=float(loss.detach()),gradient_norm=gn,initial_baseline_exact=True))
   opt.step();history.append(dict(arm=name,step=step,balanced_CE=float(loss.detach()),gradient_norm=gn))
  opt.zero_grad(set_to_none=True)
  with torch.no_grad():endpoints[name]=(base+head(x)).numpy()
  models[name]=head
 assert initial[0]['loss']==initial[1]['loss']
 refs=dict(CURRENT_BASELINE=tr['baseline_logits'],PREVIOUS_CLS=saved['CLS'],PREVIOUS_CLS_LOCAL=saved['CLS_LOCAL'],**endpoints)
 metrics={};rows=[];changes=[]
 for splitname,ix in [('fit488',fit),('internal_development122',hold)]:
  metrics[splitname]={}
  for name,z in refs.items():
   m=metric(z,ix);metrics[splitname][name]=m;pred=z[ix].argmax(1);oldpred=tr['baseline_logits'][ix].argmax(1);truth=tr['labels'][ix]
   rows.append(dict(arm=name,split=splitname,N=len(ix),correct=int((pred==truth).sum()),mAP=m['mAP'],mAUC=m['mAUC'],mS2=m['mS2'],MacroPrecision=m['Precision'],MacroRecall=m['Recall'],MacroF1=m['F1'],Accuracy=m['accuracy'],fixes=int(((pred==truth)&(oldpred!=truth)).sum()),new_errors=int(((pred!=truth)&(oldpred==truth)).sum()),recall_no_amd=m['recall'][0],recall_dry=m['recall'][1],recall_pcv=m['recall'][2],recall_wet=m['recall'][3]))
 m=metrics['internal_development122'];good=m['ADJACENCY'];comparators=['CURRENT_BASELINE','PREVIOUS_CLS','PREVIOUS_CLS_LOCAL','SHUFFLED_ADJACENCY']
 correct={k:int((z[hold].argmax(1)==tr['labels'][hold]).sum()) for k,z in refs.items()}
 checks=dict(correct_strictly_above_all=all(correct['ADJACENCY']>correct[k] for k in comparators),F1_strictly_above_all=all(good['F1']>m[k]['F1'] for k in comparators),mAP_protected=good['mAP']>=m['CURRENT_BASELINE']['mAP'],mS2_protected=good['mS2']>=m['CURRENT_BASELINE']['mS2'],all_recalls_protected=all(a>=b for a,b in zip(good['recall'],m['CURRENT_BASELINE']['recall'])))
 gate=all(checks.values());dev={};dev_checks=None
 if gate:
  STAGE='one_fixed_development79_evaluation'
  c=((np.concatenate([paired['val']['cfp'],paired['val']['oct_mean']],1).astype(np.float64)-norm['CLS_mean'].numpy())/norm['CLS_std'].numpy()).astype(np.float32)
  l=((va['local_response'].astype(np.float64)-norm['local_mean'].numpy())/norm['local_std'].numpy()).astype(np.float32);vconst=np.concatenate([c,l],1)
  dev['CURRENT_BASELINE']=va['baseline_logits']
  with torch.no_grad():
   for name,x in [('CLS',c),('CLS_LOCAL',vconst)]:
    st=ck['models'][name];dev['PREVIOUS_'+name]=(torch.from_numpy(va['baseline_logits'])+F.linear(torch.from_numpy(x),st['weight'],st['bias'])).numpy()
  for name,shuffled in [('ADJACENCY',False),('SHUFFLED_ADJACENCY',True)]:
   d=record_descriptors(va['CFP_maps'],va['OCT_maps'],va['offsets'],split='val',shuffled=shuffled)
   d=((d.astype(np.float64)-new_norm[name]['mean'].numpy())/new_norm[name]['std'].numpy()).astype(np.float32)
   with torch.no_grad():dev[name]=(torch.from_numpy(va['baseline_logits'])+models[name](torch.from_numpy(np.concatenate([vconst,d],1)))).numpy()
  metrics['development79']={name:mod.evaluate(z,va['labels'])['metrics']['softmax'] for name,z in dev.items()}
  dm=metrics['development79'];dc={name:int((z.argmax(1)==va['labels']).sum()) for name,z in dev.items()}
  dev_checks=dict(correct_strictly_above_all=all(dc['ADJACENCY']>dc[k] for k in comparators),
   F1_strictly_above_all=all(dm['ADJACENCY']['F1']>dm[k]['F1'] for k in comparators),
   mAP_protected=dm['ADJACENCY']['mAP']>=dm['CURRENT_BASELINE']['mAP'],mS2_protected=dm['ADJACENCY']['mS2']>=dm['CURRENT_BASELINE']['mS2'],
   all_recalls_protected=all(a>=b for a,b in zip(dm['ADJACENCY']['recall'],dm['CURRENT_BASELINE']['recall'])))
 for i in hold:
  r=dict(record_id=str(tr['ids'][i]),true_class=mod.CLASS_NAMES[int(tr['labels'][i])],OCT_count=int(tr['counts'][i]))
  for name,z in refs.items():r[name+'_prediction']=mod.CLASS_NAMES[int(z[i].argmax())]
  changes.append(r)
 with (H/'diagnostic_heads0200.pt').open('xb') as f:torch.save(dict(models={k:v.state_dict() for k,v in models.items()},spatial_norm=new_norm,protocol_sha256=sha(H/'fixed_probe_protocol.json'),steps=200),f)
 with (H/'train_source_outputs.npz').open('xb') as f:np.savez_compressed(f,ids=tr['ids'],labels=tr['labels'],fit_indices=fit,holdout_indices=hold,**refs)
 if dev:
  with (H/'dev79_outputs.npz').open('xb') as f:np.savez_compressed(f,ids=va['ids'],labels=va['labels'],**dev)
 table('metrics.csv',rows);table('training_loss.csv',history);table('initial_gradient.csv',initial);table('internal122_changes.csv',changes)
 save('full_metrics.json',metrics);save('gate.json',dict(passed=gate,checks=checks,correct_counts=correct,candidate79_evaluated=gate,development79_checks=dev_checks if gate else 'NOT_RUN'))
 save('probe_completed.json',dict(state='completed',seconds=time.monotonic()-START,original_model_updates=0,new_CPU_head_updates_each=200,new_arms=2,old_control_updates=0,gate_passed=gate,candidate79_evaluated=gate,development79_qualified=all(dev_checks.values()) if gate else 'NOT_RUN',no_Test=True,next='STOP_NO_EXTENSION'))
 print(json.dumps(dict(state='completed',correct_counts=correct,gate_passed=gate,candidate79_evaluated=gate)))

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--fit',action='store_true');args=parser.parse_args()
 if not args.fit:
  missing=[str(p) for p in required() if not p.is_file()]
  print(json.dumps(dict(status='WAITING_FOR_REAL_FROZEN_MAPS' if missing else 'INPUTS_PRESENT_FIT_NOT_STARTED',missing=missing,parameter_updates=0,model_forwards=0)))
 else:
  try:main()
  except Exception as e:
   if (H/'probe_started.json').exists():save('probe_failed.json',dict(stage=STAGE,error=str(e),traceback=traceback.format_exc(),next='STOP_NO_AUTOMATIC_RETRY'))
   raise
