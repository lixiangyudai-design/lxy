"""Read-only independent endpoint review. Never calls a fit routine."""
from pathlib import Path
import json,csv,hashlib,time,datetime
import numpy as np
import torch
from sklearn.metrics import average_precision_score,roc_auc_score
from run_closeout import Head,calibrated

P=Path(__file__).resolve().parent
O=P/'final_review'
START=time.monotonic()
READS={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    READS[str(p)]=sha(p)
    return json.loads(p.read_text(encoding='utf-8'))
def mark(p):READS[str(p)]=sha(p);return p
def save(p,x):
    with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def tab(p,rows):
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def metric(z,y):
    z=z.astype(np.float64);q=np.exp(z-z.max(1,keepdims=True));q/=q.sum(1,keepdims=True)
    pred=z.argmax(1);cm=np.zeros((4,4),dtype=int);np.add.at(cm,(y,pred),1)
    tp=cm.diagonal().astype(float);support=cm.sum(1);cols=cm.sum(0)
    recall=tp/support;precision=np.divide(tp,cols,out=np.zeros(4),where=cols>0)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(4),where=precision+recall>0)
    tn=len(y)-support-cols+tp;spec=tn/(len(y)-support)
    s2=np.divide(2*recall*spec,recall+spec,out=np.zeros(4),where=recall+spec>0)
    ap=[average_precision_score(y==c,q[:,c]) for c in range(4)]
    auc=[roc_auc_score(y==c,q[:,c]) for c in range(4)]
    return dict(mAP=float(np.mean(ap)),mAUC=float(np.mean(auc)),mS2=float(s2.mean()),Precision=float(precision.mean()),Recall=float(recall.mean()),F1=float(f1.mean()),accuracy=float((pred==y).mean()),recall=recall.tolist(),class_AP=ap,class_AUC=auc,confusion_matrix=cm.tolist())

def main():
    torch.set_num_threads(4);O.mkdir(exist_ok=False)
    protocol=read(P/'protocol.json');comp=read(P/'completion/completed.json');gates=read(P/'completion/gates_and_decision.json')
    metrics=read(P/'completion/metrics_full.json');split=read(Path(protocol['sources']['split']))
    for name,h in {**protocol['source_SHA256'],**comp['source_SHA256']}.items():assert sha(mark(Path(name)))==h,name
    assert comp['protocol_SHA256']==sha(P/'protocol.json')
    source=Path(protocol['sources']['cache']);mark(source)
    with np.load(source,allow_pickle=False) as z:cache={k:z[k].copy() for k in ['ids','labels','steps','CFP','corrected','route','prediction']}
    assert cache['steps'][0]==0
    heads={};checks=[]
    for arm in protocol['new_fits']:
        name=arm['name'];cp=P/'completion'/name/'terminal_raw.pt';mark(cp)
        assert sha(cp)==comp['terminals'][name]['checkpoint_SHA256']
        ck=torch.load(cp,map_location='cpu',weights_only=True);m=Head(arm['activation'],arm['hidden_seed']).eval()
        initial={n:t.clone() for n,t in m.state_dict().items()};m.load_state_dict(ck['state_dict'])
        assert all(torch.equal(initial[n],t) for n,t in m.state_dict().items() if n.startswith('hidden.'))
        assert any(not torch.equal(initial[n],t) for n,t in m.state_dict().items() if n.startswith('output.'))
        assert sum(v.numel() for v in m.parameters())==97
        assert sum(v.numel() for v in m.parameters() if v.requires_grad)==9
        assert all(torch.isfinite(v).all() for v in m.state_dict().values())
        heads[name]=(m,ck['calibration_kappa'])
        checks.append(dict(model=name,hidden_exactly_unchanged=True,output_changed=True,total_parameters=97,trainable_parameters=9,checkpoint_SHA256=sha(cp)))
    old=Path(protocol['sources']['reference_run'])/'run/B_COMMON_DIRECTION/terminal.pt';mark(old)
    ck=torch.load(old,map_location='cpu',weights_only=True);m=Head('GELU',0).eval();m.load_state_dict(ck['state_dict'])
    k=read(Path(protocol['sources']['reference_evidence'])/'train_only_scale_receipt.json')['kappa'];heads['MLP_SEED0_REFERENCE']=(m,k)
    original=P/'run/AFFINE_CONTROL_SEED0/failed_state_DIAGNOSTIC_ONLY.pt';mark(original)
    old_aff=torch.load(original,map_location='cpu',weights_only=True)['state_dict']
    assert all(torch.equal(v,heads['AFFINE_CONTROL_SEED0'][0].state_dict()[n]) for n,v in old_aff.items())
    # Count actual updates in separate original and completion traces, no fitting.
    counts={}
    for path in [P/'run/steps.jsonl',P/'completion/steps.jsonl']:
        mark(path)
        for line in path.read_text().splitlines():
            r=json.loads(line);c=counts.setdefault(r['arm'],dict(accepted=0,attempts=0))
            c['attempts']+=1;c['accepted']+=int('accepted_update' in r)
    assert counts=={'AFFINE_CONTROL_SEED0':{'accepted':100,'attempts':101},'MLP_REPEAT_SEED1':{'accepted':108,'attempts':109},'MLP_REPEAT_SEED2':{'accepted':200,'attempts':200}}
    rows=[];stats={};computed={};cases=[];bitwise={}
    for sub,idxkey,idkey in [('fit488','fit_indices','fit_ids'),('internal122','holdout_indices','holdout_ids')]:
        idx=np.asarray(split[idxkey]);ids=cache['ids'][idx];y=cache['labels'][idx]
        assert ids.tolist()==split[idkey];inputs=tuple(torch.from_numpy(cache[k][0,idx].copy()) for k in ['CFP','corrected','route'])
        path=P/'completion'/f'{sub}_terminal_predictions.npz';mark(path)
        with np.load(path,allow_pickle=False) as z:
            assert np.array_equal(ids,z['record_ids']) and np.array_equal(y,z['labels'])
            arrays={k[:-7]:z[k].copy() for k in z.files if k.endswith('_logits')}
        assert np.array_equal(arrays['BASELINE'],cache['prediction'][0,idx])
        for n,(head,scale) in heads.items():
            logits,_=calibrated(head,inputs,scale);assert np.array_equal(logits,arrays[n]),(sub,n)
            bitwise[sub+'/'+n]=True
        constpath=Path(protocol['sources']['constant_control'])/f'{sub}_comparison_NOT_WEIGHTS.npz';mark(constpath)
        with np.load(constpath,allow_pickle=False) as z:assert np.array_equal(arrays['GLOBAL_CONSTANT_REFERENCE'],z['GLOBAL_CONSTANT_SAFE_logits'])
        base=arrays['BASELINE'].argmax(1);keep=base==y;computed[sub]={};stats[sub]={}
        for n,z in arrays.items():
            mt=metric(z,y);computed[sub][n]=mt
            for key,v in mt.items():assert np.allclose(v,metrics[sub][n][key],rtol=0,atol=1e-14),(sub,n,key)
            pred=z.argmax(1);st=dict(correct_count=int((pred==y).sum()),corrections=int(((~keep)&(pred==y)).sum()),new_errors=int((keep&(pred!=y)).sum()))
            stats[sub][n]=st;rows.append(dict(subset=sub,model=n,**{k:mt[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},**st))
            for j in np.where(pred!=base)[0]:cases.append(dict(subset=sub,model=n,record_id=str(ids[j]),label=int(y[j]),baseline=int(base[j]),prediction=int(pred[j]),corrected=bool(pred[j]==y[j]),new_error=bool(keep[j])))
        if sub=='internal122':
            assert np.array_equal(arrays['AFFINE_CONTROL_SEED0'].argmax(1),arrays['MLP_SEED0_REFERENCE'].argmax(1))
    bm=computed['internal122']['BASELINE'];co=computed['internal122']['GLOBAL_CONSTANT_REFERENCE'];cs=stats['internal122']['GLOBAL_CONSTANT_REFERENCE'];reconstructed={}
    for n in heads:
        mt=computed['internal122'][n];st=stats['internal122'][n];fs=stats['fit488'][n]
        candidate=fs['corrections']>=2 and fs['new_errors']==0 and st['corrections']>=1 and st['new_errors']==0 and all(mt[k]>=bm[k] for k in ['mAP','mAUC','mS2','F1']) and all(a>=b for a,b in zip(mt['recall'],bm['recall']))
        above=st['correct_count']>=cs['correct_count'] and st['new_errors']<=cs['new_errors'] and mt['F1']>co['F1'] and mt['mAP']>=co['mAP']
        reconstructed[n]=dict(base_candidate=candidate,above_constant=above)
    assert reconstructed==gates['per_model']
    assert gates['decision']=='NO_GO_CONFIRMING_CURRENT_THIRD_VERSION'
    assert not all(r['base_candidate'] and r['above_constant'] for n,r in reconstructed.items() if n.startswith('MLP'))
    assert all(sha(Path(p))==h for p,h in READS.items())
    tab(O/'independently_recomputed_metrics.csv',rows);tab(O/'changed_cases.csv',cases)
    receipt=dict(state='PASS_ENDPOINT_AND_DECISION_REVIEW',completed_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),original_source_hashes_unchanged=True,exact_saved_head_predictions=bitwise,parameter_checks=checks,affine_state_recovered_exactly_without_refit=True,updates=counts,total_new_updates=408,recomputed_gates=reconstructed,decision=gates['decision'],fold_original_check_remains_failed=True,folded_implementation_used=False,new_training=False,EI_model_forward=False,cache_head_replay_only=True,DEV79_access=False,Test_access=False,elapsed_seconds=time.monotonic()-START,source_hashes=READS)
    save(O/'independent_review_receipt.json',receipt)
    print(json.dumps({k:receipt[k] for k in ['state','decision','total_new_updates','elapsed_seconds']},ensure_ascii=False))
if __name__=='__main__':main()
