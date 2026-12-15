"""Independent checkpoint norm and stored prediction metric review; no new forward."""
from pathlib import Path
import json,csv,hashlib,time
import numpy as np
import torch
from sklearn.metrics import average_precision_score,roc_auc_score,precision_recall_fscore_support
P=Path(__file__).resolve().parent;START=time.monotonic();READS={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mark(p):READS[str(p)]=sha(p);return p
def js(p):return json.loads(mark(p).read_text(encoding='utf-8'))
p=js(P/'protocol.json');r=js(P/'execution_receipt.json');norms=js(P/'parameter_norm_match_receipt.json');full=js(P/'metrics_full.json');S=Path(p['source_run'])
states={}
for name in ['B_COMMON_DIRECTION','C_COMMON_DIRECTION_PROTECTED']:
    ck=torch.load(mark(S/'run'/name/'terminal.pt'),map_location='cpu',weights_only=True)['state_dict']
    states[name]=np.r_[ck['output.weight'].numpy().reshape(-1),ck['output.bias'].numpy()].astype(np.float64)
b=states['B_COMMON_DIRECTION'];c=states['C_COMMON_DIRECTION_PROTECTED'];k=np.sqrt(np.sum(c*c)/np.sum(b*b))
matched=(k*b).astype(np.float32).astype(np.float64)
assert abs(k-r['kappa'])<1e-15 and abs(np.linalg.norm(matched)-r['matched_B_parameter_L2'])<1e-14
maxerr=0.;stats={};changed={}
for subset in ['fit488','internal122']:
    with np.load(mark(P/(subset+'_comparison_NOT_WEIGHTS.npz')),allow_pickle=False) as z:
        ids=z['record_ids'];y=z['labels'];base=z['BASELINE_logits'];old=base.argmax(1);ok=old==y;stats[subset]={}
        c_pred=z['C_COMMON_DIRECTION_PROTECTED_logits'].argmax(1);m_pred=z['B_L2_MATCHED_TO_C_logits'].argmax(1)
        changed[subset]=ids[c_pred!=m_pred].tolist()
        for method,ref in full[subset].items():
            logits=z[method+'_logits'].astype(np.float64);prob=np.exp(logits-logits.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True);pred=prob.argmax(1)
            cm=np.zeros((4,4),int);np.add.at(cm,(y,pred),1);tp=cm.diagonal().astype(float);support=cm.sum(1)
            recall=tp/support;tn=len(y)-cm.sum(0)-support+tp;specificity=tn/(len(y)-support)
            s2=np.divide(2*recall*specificity,recall+specificity,out=np.zeros(4),where=recall+specificity>0)
            pr,re,fi,_=precision_recall_fscore_support(y,pred,labels=[0,1,2,3],average=None,zero_division=0)
            met=dict(mAP=float(np.mean([average_precision_score(y==j,prob[:,j]) for j in range(4)])),mAUC=float(np.mean([roc_auc_score(y==j,prob[:,j]) for j in range(4)])),mS2=float(s2.mean()),Precision=float(pr.mean()),Recall=float(re.mean()),F1=float(fi.mean()),accuracy=float((pred==y).mean()))
            assert cm.tolist()==ref['confusion_matrix']
            for key,val in met.items():err=abs(val-ref[key]);maxerr=max(maxerr,err);assert err<1e-12
            st=dict(correct_count=int((pred==y).sum()),corrections=int(((~ok)&(pred==y)).sum()),new_errors=int((ok&(pred!=y)).sum()),dry_to_wet=int(((y==1)&(pred==3)).sum()),pcv_to_wet=int(((y==2)&(pred==3)).sum()))
            assert st==r['stats'][subset][method];stats[subset][method]=st
assert len(changed['fit488'])==0 and len(changed['internal122'])==1
for path,h in r['source_SHA256'].items():assert sha(Path(path))==h
out=dict(state='PASS_INDEPENDENT_NORM_AND_METRIC_CHECK',source_SHA256=READS,kappa_recomputed=float(k),max_metric_difference=maxerr,changed_records_vs_C=changed,guard_specific_innovation='NOT_ESTABLISHED',model_forward_calls=0,gradient_calls=0,training_updates=0,additional_scaling_candidates=0,DEV79=False,Test=False,elapsed_seconds=time.monotonic()-START)
with (P/'independent_review_receipt.json').open('x',encoding='utf-8') as q:json.dump(out,q,ensure_ascii=False,indent=2,allow_nan=False)
print(json.dumps({key:v for key,v in out.items() if key!='source_SHA256'},ensure_ascii=False,indent=2))
