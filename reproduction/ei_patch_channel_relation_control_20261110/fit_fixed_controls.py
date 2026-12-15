"""Five locked diagnostic CPU heads, exactly50updates each; never load79/Test."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np,torch,json,hashlib,csv,traceback,time,importlib.util
from torch.nn import functional as F
H=Path(__file__).resolve().parent;R=H.parent;D=H/'verified_download';READ={};START=time.monotonic()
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
def main():
 torch.set_num_threads(4);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
 p=load(H/'protocol.json');pins=load(H/'source_pins.json')
 for n,w in pins.items():assert sha(H/n)==w,n
 completed=load(D/'completed_summary.json');assert completed['state']=='completed' and not (D/'failed_summary.json').exists()
 for n,w in completed['outputs'].items():assert sha(D/n)==w,n
 data=arr(D/'train_relation_descriptors.npz');split=load(H/'split_locked.json');schedule=load(H/'fixed_batch_schedule.json')
 fit=np.array(split['fit_indices']);hold=np.array(split['holdout_indices'])
 assert len(fit)==488 and len(hold)==122 and not set(fit)&set(hold)
 assert data['ids'][fit].tolist()==split['fit_ids'] and data['ids'][hold].tolist()==split['holdout_ids']
 prior=R/'ei_oct_detail_information_control_20261109/verified_download/train_features.npz'
 assert sha(prior)==p['global_reference_SHA256'];g=arr(prior)
 for k in ['ids','labels','baseline_logits']:assert np.array_equal(data[k],g[k]),k
 old=R/'ei_local_response_probe_20261106/verified_download/train_local_response.npz'
 assert sha(old)==p['old_local_SHA256'];o=arr(old)
 assert np.array_equal(data['OLD4'],o['local_response']) and np.array_equal(data['ids'],o['ids'])
 batches=[sum(schedule['batches'][j:j+4],[]) for j in range(0,200,4)]
 assert len(batches)==50 and all(len(b)==32 and set(b)<=set(fit) for b in batches)
 globalx=np.concatenate([g['global_CFP'],g['global_OCT']],1)
 base=torch.from_numpy(data['baseline_logits']);y=torch.from_numpy(data['labels']);counts=np.bincount(data['labels'][fit],minlength=4)
 assert counts.tolist()==[124,15,115,234];cw=1/torch.tensor(counts,dtype=torch.float32)
 features={};norms={};heads={};rank={}
 for arm in p['arms']:
  aux=np.zeros((610,28),np.float32) if arm=='GLOBAL' else data[arm]
  raw=np.concatenate([globalx,aux],1).astype(np.float64);assert raw.shape==(610,1564)
  mu=raw[fit].mean(0);sd=raw[fit].std(0);active=sd>=1e-8;sd=np.where(active,sd,1.)
  x=((raw-mu)/sd).astype(np.float32);features[arm]=torch.from_numpy(x)
  norms[arm]=dict(mean=torch.from_numpy(mu),std=torch.from_numpy(sd))
  rank[arm]=dict(nominal_parameters=6260,nonconstant_auxiliary_columns=int(active[1536:].sum()),auxiliary_rank=int(np.linalg.matrix_rank(x[fit,1536:].astype(np.float64),tol=1e-5)))
  head=torch.nn.Linear(1564,4);torch.nn.init.zeros_(head.weight);torch.nn.init.zeros_(head.bias)
  assert sum(t.numel() for t in head.parameters())==6260
  with torch.no_grad():assert torch.equal(base+head(features[arm]),base)
  heads[arm]=head
 spec=importlib.util.spec_from_file_location('metrics',H/'single_label_metrics.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 save('preflight_fit.json',dict(state='PASS',all610initial_exact=True,same_global_features=True,rank_and_capacity=rank,fit_only_standardization=True))
 save('started_fit.json',dict(unix=time.time(),steps_each=50,arms=p['arms'],CPU_only=True))
 losses=[];outputs={};grads=[]
 for arm,head in heads.items():
  opt=torch.optim.Adam(head.parameters(),lr=.001,weight_decay=0)
  for step,ix in enumerate(batches,1):
   opt.zero_grad(set_to_none=True);z=base[ix]+head(features[arm][ix]);loss=.5*F.cross_entropy(z,y[ix],weight=cw)
   assert torch.isfinite(loss);loss.backward();assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in head.parameters())
   gn=float(torch.sqrt(sum(t.grad.square().sum() for t in head.parameters())));assert gn>0
   if step==1:grads.append(dict(arm=arm,total_gradient=gn,auxiliary_gradient=float(head.weight.grad[:,1536:].norm())))
   losses.append(dict(arm=arm,step=step,loss=float(loss.detach()),gradient_norm=gn));opt.step()
  opt.zero_grad(set_to_none=True)
  with torch.no_grad():outputs[arm]=(base+head(features[arm])).numpy()
 rows=[];classes=[];cases=[];allmetrics={}
 for tag,ix in [('fit488',fit),('internal122',hold)]:
  allmetrics[tag]={};truth=data['labels'][ix];bp=data['baseline_logits'][ix].argmax(1)
  for arm,z in {'FROZEN_BASELINE':data['baseline_logits'],**outputs}.items():
   m=mod.evaluate(z[ix],truth)['metrics']['softmax'];allmetrics[tag][arm]=m;pred=z[ix].argmax(1)
   rows.append(dict(split=tag,arm=arm,N=len(ix),correct=int((pred==truth).sum()),**{k:100*m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},fixes=int(((pred==truth)&(bp!=truth)).sum()),new_errors=int(((pred!=truth)&(bp==truth)).sum())))
   for c,name in enumerate(mod.CLASS_NAMES):classes.append(dict(split=tag,arm=arm,class_name=name,N=m['class_support'][c],AP=100*m['class_AP'][c],AUC=100*m['class_AUC'][c],Precision=100*m['class_precision'][c],Recall=100*m['recall'][c],F1=100*m['class_F1'][c],confusion_row=json.dumps(m['confusion_matrix'][c])))
   for j,pos in enumerate(ix):cases.append(dict(split=tag,arm=arm,record_id=str(data['ids'][pos]),label=int(truth[j]),baseline_prediction=int(bp[j]),prediction=int(pred[j]),fixed=bool(pred[j]==truth[j] and bp[j]!=truth[j]),new_error=bool(pred[j]!=truth[j] and bp[j]==truth[j])))
 m=allmetrics['internal122'];truth=data['labels'][hold];correct={a:int((z[hold].argmax(1)==truth).sum()) for a,z in {'FROZEN_BASELINE':data['baseline_logits'],**outputs}.items()}
 references=['FROZEN_BASELINE','GLOBAL','MEANVAR','OLD4','SHUFFLED_CROSS']
 checks=dict(correct_strictly_above_all=all(correct['CROSS']>correct[a] for a in references),MacroF1_strictly_above_all=all(m['CROSS']['F1']>m[a]['F1'] for a in references),mAP_protected=m['CROSS']['mAP']>=m['FROZEN_BASELINE']['mAP']-1e-12,mS2_protected=m['CROSS']['mS2']>=m['FROZEN_BASELINE']['mS2']-1e-12,recalls_protected=all(a>=b-1e-12 for a,b in zip(m['CROSS']['recall'],m['FROZEN_BASELINE']['recall'])))
 with (H/'outputs_step0050.npz').open('xb') as f:np.savez_compressed(f,ids=data['ids'],labels=data['labels'],baseline_logits=data['baseline_logits'],fit_indices=fit,holdout_indices=hold,**outputs)
 cp=H/'heads_step0050.pt';assert not cp.exists();torch.save(dict(states={k:v.state_dict() for k,v in heads.items()},normalization=norms,steps=50,protocol_SHA256=sha(H/'protocol.json')),cp)
 loaded=torch.load(cp,map_location='cpu',weights_only=True)
 with torch.no_grad():
  for a,st in loaded['states'].items():assert np.array_equal((base+F.linear(features[a],st['weight'],st['bias'])).numpy(),outputs[a])
 table('metrics.csv',rows);table('per_class_metrics.csv',classes);table('per_sample_changes.csv',cases);table('training_loss.csv',losses);table('initial_gradients.csv',grads)
 save('full_metrics.json',allmetrics);save('internal_gate.json',dict(passed=all(checks.values()),checks=checks,correct=correct,new79evaluation=False,next='STOP_REVIEW_ONLY_NO_AUTOMATIC79'))
 assert all(sha(Path(n))==w for n,w in READ.items())
 save('completed_fit.json',dict(state='completed',steps_each=50,total_steps=250,parameters_each=6260,inputs=READ,checkpoint_SHA256=sha(cp),saved_heads_reconstruction_exact=True,internal_gate_passed=all(checks.values()),original_model_updates=0,new79evaluation=False,Test=False,elapsed_seconds=time.monotonic()-START,unix=time.time()))
 print(json.dumps(dict(correct=correct,checks=checks)),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:save('failed_fit.json',dict(error=str(e),traceback=traceback.format_exc(),action='STOP_NO_RETRY'));raise
