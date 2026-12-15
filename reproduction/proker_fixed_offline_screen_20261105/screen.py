"""One pre-fixed TRAIN-only kernel solve, followed by one developer79 screen."""
from pathlib import Path
import csv,hashlib,importlib.util,json,math,os,time,traceback
import numpy as np
import torch
from torch.nn import functional as F
from kernel_core import EvidenceSolution,normalized_copy,kernel,solve_author_equation,readout
H=Path(__file__).resolve().parent;START=time.monotonic();STAGE='source';READS={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):READS[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def arr(p):
 READS[str(p)]=sha(p)
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,v):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def write(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 global STAGE
 save('started.json',dict(pid=os.getpid(),unix=time.time(),scope='single closed form fit, no neural training',candidate_fits_allowed=1))
 p=read(H/'protocol.json');expected=read(H/'input_manifest.json')
 for path,want in expected.items():assert sha(path)==want,path;READS[path]=want
 for n,want in read(H/'payload_SHA256.json').items():assert sha(H/n)==want,n;READS[str(H/n)]=want
 assert p['author_lambda']==1. and p['no_Test'] and p['no_GPU'] and p['no_grid'];torch.set_num_threads(4)
 interface=read(p['paths']['interface_verification']);receipt=read(p['paths']['cache_receipt']);delivery=read(p['paths']['cache_delivery']);provenance=read(p['paths']['feature_provenance']);feature_expected=read(p['paths']['feature_expected'])
 assert interface['status']=='PASS' and receipt['state']=='completed' and receipt['all_train_val_CLS_exact'] and receipt['original_state_unchanged']
 assert provenance['model_state_sha256']=='277f569862b5e079fd1a30dd8a56e43e0881f03149339fd3ce5fadc780e6f8dc'
 for split in ['train','val']:
  name=f'{split}_baseline_readout.npz';assert sha(p['paths'][split+'_baseline'])==delivery['files'][name]['sha256']
  matches=[v for k,v in feature_expected.items() if k.endswith(f'/paired_{split}_CLS.npz')];assert matches==[sha(p['paths'][split+'_features'])]
 # No validation arrays or labels are loaded until the fit checkpoint is complete.
 STAGE='fit_TRAIN_only';t=arr(p['paths']['train_features']);base=arr(p['paths']['train_baseline'])
 assert len(t['ids'])==610 and len(set(t['ids']))==610 and all(np.array_equal(t[k],base[k]) for k in ['ids','labels']) and np.array_equal(t['candidate_counts'],base['counts'])
 assert np.bincount(t['labels'],minlength=4).tolist()==[155,19,144,292]
 x=torch.from_numpy(np.concatenate([t['cfp'],t['oct_mean']],1));s=normalized_copy(x)
 y=F.one_hot(torch.from_numpy(t['labels']),num_classes=4).double();z=torch.from_numpy(base['baseline_logits']).double();center=z-z.mean(1,keepdim=True)
 # Numpy-style even median: torch.median would silently choose the lower middle.
 ordered=center.norm(dim=1).sort().values;median_norm=(ordered[304]+ordered[305])/2;scale=float(median_norm/math.sqrt(.75));assert math.isfinite(scale) and scale>0
 cosine=s@s.T;distances=(1-cosine)[torch.triu_indices(610,610,offset=1).unbind()];d=distances.sort().values;n=len(d);median_distance=float(d[n//2] if n%2 else (d[n//2-1]+d[n//2])/2)
 assert math.isfinite(median_distance) and median_distance>0;beta=1./median_distance
 scaled_base=center/scale+.25;sol,data=solve_author_equation(x,y,scaled_base,beta=beta,author_lambda=1.)
 a=data['matrix'];rhs=data['residual'];relative_residual=float(torch.linalg.vector_norm(a@sol.coefficients-rhs)/torch.linalg.vector_norm(rhs));assert relative_residual<1e-10
 assert torch.isfinite(sol.coefficients).all();base_input_hash=sha(p['paths']['train_baseline'])
 fit_receipt=dict(training_records=610,features=1536,classes=4,coefficient_shape=list(sol.coefficients.shape),beta=beta,median_train_cosine_distance=median_distance,author_lambda=1.,scale=scale,median_train_centered_L2=float(median_norm),scale_estimated_from='TRAIN_BASELINE_LOGITS_ONLY',beta_estimated_from='TRAIN_FEATURES_ONLY',linear_system_relative_residual=relative_residual,condition_number=float(torch.linalg.cond(a)),coefficient_norm=float(sol.coefficients.norm()),training_baseline_sha256=base_input_hash,validation_arrays_loaded=False,validation_labels_used=False,number_of_real_fits=1)
 save('fit_receipt.json',fit_receipt)
 checkpoint=H/'kernel_solution.pt';assert not checkpoint.exists()
 torch.save(dict(coefficients=sol.coefficients.cpu(),beta=beta,author_lambda=1.,scale=scale,feature_mode='concat_raw_CLS_L2',support_ids=t['ids'].tolist(),support_feature_sha256=sha(p['paths']['train_features']),baseline_train_sha256=base_input_hash,protocol_sha256=sha(H/'protocol.json'),class_order=p['class_order']),checkpoint)
 checkpoint_sha=sha(checkpoint);save('fit_locked_before_validation.json',dict(checkpoint_sha256=checkpoint_sha,fit_receipt_sha256=sha(H/'fit_receipt.json'),time_unix=time.time(),candidate_fits=1))
 # Only now load VAL and existing baseline references for one fixed evaluation.
 STAGE='one_DEV79_evaluation';v=arr(p['paths']['val_features']);vb=arr(p['paths']['val_baseline']);ref=arr(p['paths']['reference'])
 assert all(np.array_equal(v[k],vb[k]) and np.array_equal(v[k],ref[k]) for k in ['ids','labels']) and np.array_equal(v['candidate_counts'],ref['counts']) and np.array_equal(vb['baseline_logits'],ref['median'])
 assert not set(t['ids'])&set(v['ids'])
 q=torch.from_numpy(np.concatenate([v['cfp'],v['oct_mean']],1));b=torch.from_numpy(vb['baseline_logits']);zero=EvidenceSolution(sol.support,torch.zeros_like(sol.coefficients),beta,1.)
 zero_correction=readout(zero,q,torch.zeros(79,4,dtype=torch.float64));identity=(b.double()+scale*zero_correction).to(b.dtype);assert torch.equal(identity,b)
 correction=readout(sol,q,torch.zeros(79,4,dtype=torch.float64));out=(b.double()+scale*correction).to(b.dtype);assert out.shape==(79,4) and torch.isfinite(out).all()
 labels=v['labels'];scores=out.numpy();zbase=vb['baseline_logits'];before=zbase.argmax(1);after=scores.argmax(1)
 with (H/'candidate_predictions.npz').open('xb') as f:np.savez_compressed(f,ids=v['ids'],labels=labels,counts=v['candidate_counts'],baseline_logits=zbase,candidate_logits=scores,correction_native_scale=(scale*correction).numpy())
 spec=importlib.util.spec_from_file_location('audited_metrics',p['paths']['metrics_source']);mm=importlib.util.module_from_spec(spec);spec.loader.exec_module(mm)
 comparisons={'EI_MSRA_SINGLE':ref['single'],'EI_MSRA_MEAN':ref['mean'],'CURRENT_MEDIAN':ref['median'],'PROKER_FIXED':scores};metrics={};overall=[];pc=[]
 for name,logits in comparisons.items():
  m=mm.evaluate(logits,labels)['metrics']['softmax'];metrics[name]=m;pred=logits.argmax(1)
  overall.append(dict(model=name,**{k:100*m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},correct=int((pred==labels).sum()),N=79,corrected_vs_current=int(((before!=labels)&(pred==labels)).sum()),new_errors_vs_current=int(((before==labels)&(pred!=labels)).sum())))
  for k,c in enumerate(p['class_order']):pc.append(dict(model=name,**{'class':c},support=m['class_support'][k],AP=100*m['class_AP'][k],AUC=100*m['class_AUC'][k],Precision=100*m['class_precision'][k],Recall=100*m['recall'][k],F1=100*m['class_F1'][k]))
 a0=metrics['CURRENT_MEDIAN'];a1=metrics['PROKER_FIXED'];correct=int((after==labels).sum());fixed=int(((before!=labels)&(after==labels)).sum());harms=int(((before==labels)&(after!=labels)).sum())
 rules=dict(correct_ge71=correct>=71,mAP_gt_baseline=a1['mAP']>a0['mAP'],mS2_ge_baseline=a1['mS2']>=a0['mS2'],MacroF1_ge_baseline=a1['F1']>=a0['F1'],all_class_recalls_ge_baseline=all(x>=y for x,y in zip(a1['recall'],a0['recall'])))
 write('完整指标对比.csv',overall);write('逐类指标.csv',pc);save('confusion_matrices.json',{n:m['confusion_matrix'] for n,m in metrics.items()});save('all_metrics.json',metrics)
 details=[]
 for i,rid in enumerate(v['ids']):
  row=dict(id=str(rid),true_class=p['class_order'][int(labels[i])],OCT_count=int(v['candidate_counts'][i]),baseline_prediction=p['class_order'][int(before[i])],candidate_prediction=p['class_order'][int(after[i])],corrected=bool(before[i]!=labels[i] and after[i]==labels[i]),new_error=bool(before[i]==labels[i] and after[i]!=labels[i]),changed=bool(before[i]!=after[i]))
  for k,c in enumerate(p['class_order']):row['baseline_'+c+'_logit']=float(zbase[i,k]);row['new_'+c+'_logit']=float(scores[i,k]);row[c+'_correction']=float(scale*correction[i,k])
  details.append(row)
 write('逐样本纠错与新增错误.csv',details)
 assert sha(checkpoint)==checkpoint_sha and all(sha(p)==s for p,s in READS.items()) and not torch.cuda.is_initialized()
 save('completed.json',dict(state='completed',candidate_fits=1,validation_evaluations=1,accepted=all(rules.values()),rules=rules,correct=correct,corrected=fixed,new_errors=harms,fit=fit_receipt,checkpoint_sha256=checkpoint_sha,metrics=a1,baseline_metrics=a0,zero_correction_max_difference=0.,training_updates=0,optimizer_instances=0,backward=0,model_forward=0,GPU=False,Test=False,no_search=True,elapsed_seconds=time.monotonic()-START,completed_unix=time.time(),inputs=READS,next='STOP_NO_SEARCH_OR_FURTHER_EXPERIMENT'))
 print(json.dumps(dict(state='completed',accepted=all(rules.values()),correct=correct,corrected=fixed,new_errors=harms,rules=rules,fit=fit_receipt,metrics=a1,seconds=time.monotonic()-START)))
if __name__=='__main__':
 try:main()
 except Exception as e:
  save('failed.json',dict(state='failed',stage=STAGE,error_type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),seconds=time.monotonic()-START,next='STOP_NO_RETRY'));raise
