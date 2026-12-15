"""Reconstruct frozen-map diagnostic endpoints and metrics without refitting."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import csv,hashlib,importlib.util,json,sys
import numpy as np
import torch
H=Path(__file__).resolve().parent.parent;ROOT=H.parent.parent;P=ROOT/'reproduction/ei_local_response_probe_20261106';sys.path.insert(0,str(H))
from spatial_response import record_descriptors
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def arr(p):
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,v):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)

def main():
 torch.set_num_threads(4)
 receipt=read(H/'verified_download/completed.json');frozen=read(H/'verified_download/frozen_state.json')
 assert read(H/'verified_download/pipeline_exit.json')['exit_code']==0 and receipt['state']=='completed'
 p=read(H/'fixed_probe_protocol.json');assert frozen['before']==frozen['after']==p['original_model_state']
 tr=arr(H/'verified_download/train_spatial_maps.npz');assert sha(H/'verified_download/train_spatial_maps.npz')==receipt['outputs']['train']['sha256']
 old=torch.load(p['reuse_CLS_and_local_controls']['path'],map_location='cpu',weights_only=True)
 ck=torch.load(H/'diagnostic_heads0200.pt',map_location='cpu',weights_only=True);assert ck['steps']==200 and ck['protocol_sha256']==sha(H/'fixed_probe_protocol.json')
 paired=arr(ROOT/'reproduction/lmf_integration_zero_train_20261104/verified_download/paired_train_CLS.npz')
 output=arr(H/'train_source_outputs.npz');fit=output['fit_indices'];hold=output['holdout_indices']
 assert len(fit)==488 and len(hold)==122 and not set(fit)&set(hold)
 assert np.array_equal(output['ids'],tr['ids']) and np.array_equal(output['labels'],tr['labels'])
 raw=np.concatenate([paired['cfp'],paired['oct_mean']],1).astype(np.float64);norm=old['normalization']
 cls=((raw-norm['CLS_mean'].numpy())/norm['CLS_std'].numpy()).astype(np.float32)
 local=((tr['local_response'].astype(np.float64)-norm['local_mean'].numpy())/norm['local_std'].numpy()).astype(np.float32)
 fixed=np.concatenate([cls,local],1);base=torch.from_numpy(tr['baseline_logits']);verified={}
 with torch.no_grad():
  for arm,x in [('PREVIOUS_CLS',cls),('PREVIOUS_CLS_LOCAL',fixed)]:
   st=old['models'][arm.replace('PREVIOUS_','')];actual=base+torch.nn.functional.linear(torch.from_numpy(x),st['weight'],st['bias'])
   assert np.array_equal(actual.numpy(),output[arm]);verified[arm]='Reused logits bitwise exact;no refit'
  for arm,shuffled in [('ADJACENCY',False),('SHUFFLED_ADJACENCY',True)]:
   d=record_descriptors(tr['CFP_maps'],tr['OCT_maps'],tr['offsets'],split='train',shuffled=shuffled)
   mu=d[fit].astype(np.float64).mean(0);sd=d[fit].astype(np.float64).std(0);sd=np.where(sd<1e-8,1.,sd)
   assert np.array_equal(mu,ck['spatial_norm'][arm]['mean'].numpy()) and np.array_equal(sd,ck['spatial_norm'][arm]['std'].numpy())
   x=np.concatenate([fixed,((d.astype(np.float64)-mu)/sd).astype(np.float32)],1);st=ck['models'][arm]
   assert sum(v.numel() for v in st.values())==6516
   z=base+torch.nn.functional.linear(torch.from_numpy(x),st['weight'],st['bias'])
   assert np.array_equal(z.numpy(),output[arm]);verified[arm]='All610 endpoint logits bitwise reconstructed;fit-only stats verified'
 spec=importlib.util.spec_from_file_location('metrics',ROOT/'reproduction/demo_metric_audit_20261022/single_label_metrics.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 metrics=read(H/'full_metrics.json');refs=['CURRENT_BASELINE','PREVIOUS_CLS','PREVIOUS_CLS_LOCAL','ADJACENCY','SHUFFLED_ADJACENCY']
 for split,ix in [('fit488',fit),('internal_development122',hold)]:
  for arm in refs:
   z=tr['baseline_logits'] if arm=='CURRENT_BASELINE' else output[arm]
   m=mod.evaluate(z[ix],tr['labels'][ix])['metrics']['softmax']
   for k in m:assert np.array_equal(np.asarray(m[k]),np.asarray(metrics[split][arm][k])),(split,arm,k)
 gate=read(H/'gate.json');m=metrics['internal_development122'];comparators=[r for r in refs if r!='ADJACENCY']
 correct={r:int(((tr['baseline_logits'] if r=='CURRENT_BASELINE' else output[r])[hold].argmax(1)==tr['labels'][hold]).sum()) for r in refs}
 checks=dict(correct_strictly_above_all=all(correct['ADJACENCY']>correct[k] for k in comparators),F1_strictly_above_all=all(m['ADJACENCY']['F1']>m[k]['F1'] for k in comparators),mAP_protected=m['ADJACENCY']['mAP']>=m['CURRENT_BASELINE']['mAP'],mS2_protected=m['ADJACENCY']['mS2']>=m['CURRENT_BASELINE']['mS2'],all_recalls_protected=all(a>=b for a,b in zip(m['ADJACENCY']['recall'],m['CURRENT_BASELINE']['recall'])))
 assert gate['checks']==checks and gate['passed']==all(checks.values()) and gate['correct_counts']==correct
 if not gate['passed']:assert not (H/'dev79_outputs.npz').exists() and not gate['candidate79_evaluated']
 comparisons=[]
 for ref in comparators:
  a=output['ADJACENCY'][hold].argmax(1);b=(tr['baseline_logits'] if ref=='CURRENT_BASELINE' else output[ref])[hold].argmax(1);y=tr['labels'][hold]
  comparisons.append(dict(reference=ref,prediction_changes=int((a!=b).sum()),corrections=int(((a==y)&(b!=y)).sum()),new_errors=int(((a!=y)&(b==y)).sum())))
 save('independent_verification_20261108.json',dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(),source_review='PASS:receiptSHA,state,exact original outputs and previous statistics',logic_review='PASS:endpoint predictions and all softmaxmetrics independently recomputed;gate independently verified',unsupported_claim_review='PASS:internal development only;no lesion,generalization or innovation claim',endpoints=verified,correct_counts=correct,comparisons=comparisons,internal_gate=gate,original_model_updates=0,refit_updates=0,no_Test=True))
 print(json.dumps(dict(verified=True,correct_counts=correct,comparisons=comparisons,internal_gate_passed=gate['passed'])))

if __name__=='__main__':main()
