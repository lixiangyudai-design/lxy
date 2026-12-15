"""One correctness-objective control. No original model/DEV endpoint."""
from pathlib import Path
import csv,hashlib,json,time,traceback,os
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
from calibration import ConfidenceCalibration,confidence_features,calibration_route,fuse
H=Path(__file__).resolve().parent;START=time.monotonic();READS={};STAGE='source'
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
def robust(z):
 med=[]
 for i in range(len(z['ids'])):
  bag=z['native_per_view_OCT_logits'][z['offsets'][i]:z['offsets'][i+1]].astype(np.float64);e=bag-bag.mean(1,keepdims=True);adj=np.median(e,axis=0)-e.mean(0);med.append(z['OCT_mean_logits'][i]+adj.astype(np.float32))
 scores=torch.from_numpy(np.stack([z['CFP_logits'],np.stack(med)],1));g=torch.from_numpy(z['route']);baseline=torch.from_numpy(z['baseline_logits']);assert torch.equal(fuse(scores,g),baseline)
 return scores,g,baseline
def statehash(m):
 h=hashlib.sha256()
 for n,t in m.state_dict().items():h.update(n.encode());h.update(t.detach().numpy().tobytes())
 return h.hexdigest()
def summarize(name,pred,target,prior,scores,y,fit,ix,previous):
 base=target[fit].mean(0);correct=scores.argmax(2)==y[:,None];summary=[]
 for j,branch in enumerate(['CFP','OCT_ROBUST']):
  good=correct[ix,j];summary.append(dict(split=name,branch=branch,N=len(ix),calibrated_MSE=float(np.mean((pred[ix,j]-target[ix,j])**2)),maximum_Softmax_MSE=float(np.mean((prior[ix,j]-target[ix,j])**2)),constant_MSE=float(np.mean((base[j]-target[ix,j])**2)),previous_CLS_estimator_MSE=float(np.mean((previous[ix,j]-target[ix,j])**2)),calibrated_MAE=float(np.mean(np.abs(pred[ix,j]-target[ix,j]))),correctness_AUROC=None if len(set(good))<2 else float(roc_auc_score(good,pred[ix,j]))))
 single=ix[correct[ix,0]!=correct[ix,1]];pick=(pred[single,0]<=pred[single,1]).astype(int);naive=(prior[single,0]<=prior[single,1]).astype(int);old=(previous[single,0]<=previous[single,1]).astype(int)
 selection=dict(N=len(single),calibrated_correct=int(correct[single,pick].sum()),maximum_Softmax_correct=int(correct[single,naive].sum()),previous_CLS_estimator_correct=int(correct[single,old].sum()),always_OCT_correct=int(correct[single,1].sum()),improves_over_maximum=int((correct[single,pick]&~correct[single,naive]).sum()),harms_vs_maximum=int((~correct[single,pick]&correct[single,naive]).sum()))
 return summary,selection
def main():
 global STAGE
 save('started.json',dict(pid=os.getpid(),unix=time.time(),scope='one CPU8-parameter correctness-objective control'))
 p=js(H/'protocol.json');split=js(H/'split_locked.json');manifest=js(H/'input_manifest.json');payload=js(H/'payload_SHA256.json')
 assert all(sha(x)==v for x,v in manifest.items()) and all(sha(H/x)==v for x,v in payload.items())
 for x,v in manifest.items():READS[x]=v
 torch.set_num_threads(4);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
 tr=ar(p['paths']['train_baseline']);va=ar(p['paths']['val_baseline']);prior_run=ar(p['paths']['previous_predictions']);prior_done=js(p['paths']['previous_completed']);provenance=js(p['paths']['feature_provenance'])
 assert provenance['model_state_sha256']=='277f569862b5e079fd1a30dd8a56e43e0881f03149339fd3ce5fadc780e6f8dc'
 assert len(tr['ids'])==610 and len(set(tr['ids']))==610 and len(va['ids'])==79 and not set(tr['ids'])&set(va['ids'])
 assert all(np.array_equal(tr[k],prior_run[k]) for k in ['ids','labels'])
 fit=np.asarray(split['fit_indices']);hold=np.asarray(split['holdout_indices']);assert len(fit)==488 and len(hold)==122 and not set(fit)&set(hold) and set(fit)|set(hold)==set(range(610))
 assert tr['ids'][fit].tolist()==split['fit_ids'] and tr['ids'][hold].tolist()==split['holdout_ids']
 scores,route,base=robust(tr);vs,vr,vbase=robust(va);assert np.array_equal(scores.numpy(),prior_run['branch_scores'])
 features,maximum=confidence_features(scores);vf,vm=confidence_features(vs);model=ConfidenceCalibration().cpu();assert sum(t.numel() for t in model.parameters())==8
 original_state=statehash(model);STAGE='zero_update_precheck';identity={}
 for name,feat,mx,ss,rr,bb,cnt in [('train610',features,maximum,scores,route,base,tr['counts']),('dev79',vf,vm,vs,vr,vbase,va['counts'])]:
  with torch.no_grad():pred=model(feat,mx);g=calibration_route(rr,pred,mx);out=fuse(ss,g)
  assert torch.equal(pred,mx) and torch.equal(g,rr) and torch.equal(out,bb)
  assert torch.equal(torch.softmax(out,1),torch.softmax(bb,1))
  identity[name]=dict(N=len(bb),predictor_equals_pmax_bitwise=True,route_bitwise_equal=True,logits_bitwise_equal=True,max_logits_difference=float((out-bb).abs().max()),max_probability_difference=0.,single_OCT=int((cnt==1).sum()),multi_OCT=int((cnt>1).sum()))
 y=torch.from_numpy(tr['labels']);tcp_reference=F.softmax(scores.double(),dim=2).gather(2,y[:,None,None].expand(-1,2,1)).squeeze(2).float().detach();assert np.array_equal(tcp_reference.numpy(),prior_run['target_TCP']);target=(scores.argmax(2)==y[:,None]).float().detach()
 params=list(model.parameters());grads=[]
 for objective in ['TCP_MSE','cached_fusion_CE_DIAGNOSTIC_ONLY']:
  pred=model(features[fit],maximum[fit]);loss=F.mse_loss(pred,target[fit]) if objective=='TCP_MSE' else F.cross_entropy(fuse(scores[fit],calibration_route(route[fit],pred,maximum[fit])),y[fit]);gg=torch.autograd.grad(loss,params)
  for (name,t),g in zip(model.named_parameters(),gg):
   assert torch.isfinite(g).all() and g.norm()>0;grads.append(dict(objective=objective,parameter=name,gradient_norm=float(g.norm()),finite=True,nonzero=True))
 assert statehash(model)==original_state and all(t.grad is None for t in params)
 save('initialization_equivalence.json',identity);table('零更新梯度检查.csv',grads);save('precheck_passed_before_fit.json',dict(state='PASS',initial_state_sha256=original_state,parameters=8,precheck_updates=0,unix=time.time()))
 del va,vf,vm,vs,vr,vbase
 tcp_control=ar(p['paths']['TCP_control_predictions']);assert all(np.array_equal(tcp_control[k],tr[k]) for k in ['ids','labels']);assert np.array_equal(features.numpy(),tcp_control['features']) and np.array_equal(maximum.numpy(),tcp_control['maximum_Softmax']) and np.array_equal(tcp_reference.numpy(),tcp_control['target_TCP']);STAGE='one_CPU_fit';opt=torch.optim.Adam(params,lr=.001,weight_decay=0.);history=[]
 for step in range(1,201):
  opt.zero_grad(set_to_none=True);pr=model(features[fit],maximum[fit]);loss=F.mse_loss(pr,target[fit]);assert torch.isfinite(loss);loss.backward();norm=float(torch.sqrt(sum(t.grad.square().sum() for t in params)));assert np.isfinite(norm) and norm>0;opt.step();history.append(dict(step=step,training_MSE=float(loss.detach()),gradient_norm=norm))
 opt.zero_grad(set_to_none=True)
 with torch.no_grad():pred=model(features,maximum).numpy()
 records=[];selection={}
 for name,ix in [('fit488',fit),('internal_development122',hold)]:
  rec,sel=summarize(name,pred,target.numpy(),maximum.numpy(),scores.numpy(),tr['labels'],fit,ix,prior_run['predicted_TCP']);records+=rec;selection[name]=sel
 for rec in records:
  ix=fit if rec['split']=='fit488' else hold;j=['CFP','OCT_ROBUST'].index(rec['branch']);rec['previous_8parameter_TCP_MSE']=float(np.mean((tcp_control['calibrated_TCP'][ix,j]-target.numpy()[ix,j])**2))
 for name,ix in [('fit488',fit),('internal_development122',hold)]:
  correct=scores.argmax(2).numpy()==tr['labels'][:,None];ids=ix[correct[ix,0]!=correct[ix,1]];pick=(tcp_control['calibrated_TCP'][ids,0]<=tcp_control['calibrated_TCP'][ids,1]).astype(int);selection[name]['previous_8parameter_TCP_correct']=int(correct[ids,pick].sum())
 selected=[r for r in records if r['split']=='internal_development122'];sel=selection['internal_development122'];targetpass=all(r['calibrated_MSE']<r['maximum_Softmax_MSE'] for r in selected);relativepass=sel['calibrated_correct']>max(sel['maximum_Softmax_correct'],sel['previous_CLS_estimator_correct'],sel['always_OCT_correct'],sel['previous_8parameter_TCP_correct'])
 assert sel['maximum_Softmax_correct']==18 and sel['previous_CLS_estimator_correct']==15 and sel['always_OCT_correct']==13
 with (H/'predictions_TRAIN_source_only.npz').open('xb') as f:np.savez_compressed(f,ids=tr['ids'],labels=tr['labels'],fit_indices=fit,holdout_indices=hold,features=features.numpy(),maximum_Softmax=maximum.numpy(),target_correctness=target.numpy(),reference_true_class_probability=tcp_reference.numpy(),predicted_correctness=pred,previous_CLS_TCP=prior_run['predicted_TCP'],branch_scores=scores.numpy())
 ck=H/'calibration_endpoint0200.pt';assert not ck.exists();torch.save(dict(state_dict=model.state_dict(),steps=200,parameters=8,protocol_sha256=sha(H/'protocol.json'),split_sha256=sha(H/'split_locked.json'),scope='correctness-objective control only; not final fused model'),ck)
 table('训练损失.csv',history);table('可靠性完整对照.csv',records)
 details=[];correct=scores.argmax(2).numpy()==tr['labels'][:,None]
 for i in hold:
  a=0 if pred[i,0]>pred[i,1] else 1;b=0 if maximum[i,0]>maximum[i,1] else 1;c=0 if prior_run['predicted_TCP'][i,0]>prior_run['predicted_TCP'][i,1] else 1
  details.append(dict(id=str(tr['ids'][i]),true_class=p['class_order'][tr['labels'][i]],CFP_correct=bool(correct[i,0]),OCT_correct=bool(correct[i,1]),exactly_one_correct=bool(correct[i,0]!=correct[i,1]),CFP_pmax=float(maximum[i,0]),OCT_pmax=float(maximum[i,1]),CFP_predicted_correctness=float(pred[i,0]),OCT_predicted_correctness=float(pred[i,1]),calibrated_selected_branch=['CFP','OCT'][a],calibrated_selection_correct=bool(correct[i,a]),max_Softmax_selection_correct=bool(correct[i,b]),previous_CLS_selection_correct=bool(correct[i,c])))
 table('内部开发122条分支选择.csv',details)
 assert all(sha(x)==h for x,h in READS.items()) and not torch.cuda.is_initialized() and all(t.grad is None for t in params)
 save('completed.json',dict(state='completed',target='branch_correctness_0_or_1',fit_runs=1,updates=200,parameters=8,identity_pass=True,gradient_pass=True,target_increment_pass=targetpass,relative_increment_pass=relativepass,qualification_pass=targetpass and relativepass,metrics=records,selection=selection,checkpoint_sha256=sha(ck),elapsed_seconds=time.monotonic()-START,completed_unix=time.time(),source_hashes_unchanged=True,original_parameter_updates=0,original_model_forward=0,trained_head_DEV79_evaluations=0,GPU=False,Test=False,next='STOP_NO_EXTRA_CONFIGURATION_OR_FORMAL_FUSION'))
 print(json.dumps(dict(state='completed',identity_pass=True,target_increment_pass=targetpass,relative_increment_pass=relativepass,holdout=selected,selection=sel,seconds=time.monotonic()-START)))
if __name__=='__main__':
 try:main()
 except Exception as e:
  save('failed.json',dict(stage=STAGE,type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),next='STOP_NO_AUTO_RETRY'));raise
