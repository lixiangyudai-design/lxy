"""Saved-output arithmetic diagnosis only. No fitting or backbone forward."""
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np
import torch
H=Path(__file__).resolve().parent.parent;ROOT=H.parent.parent;D=H/'failure_analysis_20261108';D.mkdir(exist_ok=False)
sys.path.insert(0,str(H));from spatial_response import record_descriptors
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def arr(p):
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,v):
 with (D/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
 with (D/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def summarize(z,y):
 z=z.astype(np.float64);s=z-z.max(1,keepdims=True);p=np.exp(s);p/=p.sum(1,keepdims=True);pred=z.argmax(1);good=pred==y
 return dict(N=len(y),correct=int(good.sum()),CE=float(-np.log(p[np.arange(len(y)),y]).mean()),mean_max_probability=float(p.max(1).mean()),mean_max_probability_on_errors=float(p.max(1)[~good].mean()) if (~good).any() else None)

def main():
 torch.set_num_threads(4);out=arr(H/'train_source_outputs.npz');maps=arr(H/'verified_download/train_spatial_maps.npz');fit=out['fit_indices'];hold=out['holdout_indices'];truth=out['labels']
 arms=['CURRENT_BASELINE','PREVIOUS_CLS','PREVIOUS_CLS_LOCAL','ADJACENCY','SHUFFLED_ADJACENCY'];counts={};cali=[]
 for s,ix in [('fit488',fit),('internal122',hold)]:
  counts[s]={}
  for a in arms:
   d=summarize(out[a][ix],truth[ix]);counts[s][a]=d;cali.append(dict(split=s,arm=a,**d))
 table('loss_confidence_diagnostics.csv',cali)
 changed=[]
 for i in hold:
  ap=int(out['ADJACENCY'][i].argmax());cp=int(out['PREVIOUS_CLS'][i].argmax());sp=int(out['SHUFFLED_ADJACENCY'][i].argmax());y=int(truth[i])
  if ap!=cp or ap!=sp:
   changed.append(dict(record_id=str(out['ids'][i]),true_class=y,baseline_prediction=int(out['CURRENT_BASELINE'][i].argmax()),CLS_prediction=cp,ADJ_prediction=ap,SHUFFLED_prediction=sp,ADJ_correct=ap==y,CLS_correct=cp==y,SHUFFLED_correct=sp==y))
 table('key_prediction_differences.csv',changed)
 protocol=read(H/'fixed_probe_protocol.json');ck=torch.load(H/'diagnostic_heads0200.pt',map_location='cpu',weights_only=True);old=torch.load(protocol['reuse_CLS_and_local_controls']['path'],map_location='cpu',weights_only=True)
 pair=arr(ROOT/'reproduction/lmf_integration_zero_train_20261104/verified_download/paired_train_CLS.npz');n=old['normalization']
 raw=np.concatenate([pair['cfp'],pair['oct_mean']],1).astype(np.float64)
 cls=((raw-n['CLS_mean'].numpy())/n['CLS_std'].numpy()).astype(np.float32)
 mom=((maps['local_response'].astype(np.float64)-n['local_mean'].numpy())/n['local_std'].numpy()).astype(np.float32)
 spatial=record_descriptors(maps['CFP_maps'],maps['OCT_maps'],maps['offsets'],split='train',shuffled=False)
 sn=ck['spatial_norm']['ADJACENCY'];spatial=((spatial.astype(np.float64)-sn['mean'].numpy())/sn['std'].numpy()).astype(np.float32)
 w=ck['models']['ADJACENCY']['weight'].numpy().astype(np.float64);b=ck['models']['ADJACENCY']['bias'].numpy().astype(np.float64)
 blocks={'CLS':cls.astype(np.float64)@w[:,:1536].T,'MOMENTS':mom.astype(np.float64)@w[:,1536:1564].T,'ADJACENCY':spatial.astype(np.float64)@w[:,1564:].T,'BIAS':np.tile(b,(610,1))}
 reconstructed=out['CURRENT_BASELINE'].astype(np.float64)+sum(blocks.values());maxerr=float(np.abs(reconstructed-out['ADJACENCY']).max());assert maxerr<1e-4
 decomposition=[]
 for i in hold:
  y=int(truth[i]);other=out['ADJACENCY'][i].copy();other[y]=-np.inf;competitor=int(other.argmax())
  row=dict(record_id=str(out['ids'][i]),true_class=y,competitor=competitor,baseline_true_margin=float(out['CURRENT_BASELINE'][i,y]-out['CURRENT_BASELINE'][i,competitor]),final_true_margin=float(out['ADJACENCY'][i,y]-out['ADJACENCY'][i,competitor]))
  for k,v in blocks.items():row[k+'_margin_contribution']=float(v[i,y]-v[i,competitor])
  decomposition.append(row)
 table('saved_score_term_decomposition.csv',decomposition)
 byclass=read(H/'full_metrics.json')['internal_development122'];ap_rows=[]
 for c,name in enumerate(['no_amd','dry_amd','pcv','wet_amd']):
  r=dict(category=name,support=byclass['CURRENT_BASELINE']['class_support'][c])
  for a in arms:r[a+'_AP']=byclass[a]['class_AP'][c]
  ap_rows.append(r)
 table('classwise_AP_diagnosis.csv',ap_rows)
 summary=dict(source='Saved endpoint weights, maps and predictions only; no optimizer/model created',counts=counts,changed_cases=changed,classwise_AP=ap_rows,
  decomposition_max_abs_float64_vs_saved_float32=maxerr,
  inference_limits=['Spatial projection has only4CLS-classifier directions and class centering rank<=3;not full768patch representation',
   'Native image orientation was averaged into only horizontal/vertical32crossproducts per modality;not full morphology',
   'Random permutation control better in one fixed run does not establish that randomization is a useful method',
   'Perfectfit with weaker heldout readout supports training-development gap,not a unique causal mechanism',
   'Classification analysis does not establish label errors,missing lesions or clinical image insufficiency'],training_updates=0,backbone_forwards=0,Test_access=False)
 save('failure_evidence.json',summary)
 with (D/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
  for p in sorted(D.iterdir()):
   if p.name!='SHA256SUMS.txt':f.write(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n')
 print(json.dumps(dict(counts=counts,changed_cases=changed,decomposition_error=maxerr),ensure_ascii=False))

if __name__=='__main__':main()
