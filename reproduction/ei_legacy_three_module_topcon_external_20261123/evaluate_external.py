"""Score existing TOPCON frozen logits after source verification; no estimator fitting."""
import csv,json, hashlib,sys
from pathlib import Path
from itertools import product
import numpy as np
from scipy.special import softmax
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support

H=Path(__file__).resolve().parent
ORIG=H.parent/'ei_formal_Test_fixed8_20261116'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rj(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save_csv(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def metrics(logits,y):
    assert logits.shape==(len(y),4) and np.isfinite(logits).all()
    p=softmax(logits.astype(np.float64),axis=1);pred=p.argmax(1)
    cp,cr,cf,n=precision_recall_fscore_support(y,pred,labels=[0,1,3],zero_division=0)
    details=[]
    for i,c in enumerate((0,1,3)):
        available=0<n[i]<len(y)
        details.append(dict(class_index=c,support=int(n[i]),Precision=float(cp[i]),Recall=float(cr[i]),MacroF1=float(cf[i]),
            AP=float(average_precision_score(y==c,p[:,c])) if available else None,
            AUC=float(roc_auc_score(y==c,p[:,c])) if available else None,
            **{f'pred_{k}':int(((y==c)&(pred==k)).sum()) for k in range(4)}))
    def macro(key):
        x=[d[key] for d in details];return float(np.mean(x)) if all(i is not None for i in x) else None
    return pred,dict(N=len(y),correct=int((pred==y).sum()),Accuracy=float((pred==y).mean()),MacroF1=macro('MacroF1'),
                     mAP=macro('AP'),mAUC=macro('AUC'),MacroRecall=macro('Recall'),PCV_output=int((pred==2).sum())),details
def main():
    import torch
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.set_grad_enabled(False)
    plan=rj(H/'external_protocol.json')
    for s,d in plan['local_original_assets'].items():assert sha(ORIG/s)==d,s
    sys.path.insert(0,str(ORIG))
    from frozen_readout import infer,load_npz
    q=H/'frozen_upstream';meta=rj(q/'completed.json')
    assert meta['state']=='COMPLETE_EXTERNAL_FROZEN_EXPORT' and meta['all_frozen'] and not meta['old_EI_Test_opened'] and meta['training_updates']==0
    z={}
    for tag in ['MSRA_ON','MSRA_OFF']:
        f=q/(tag+'.npz');assert sha(f)==meta['outputs'][tag]['SHA256']
        z[tag]=load_npz(f)
    on,off=z['MSRA_ON'],z['MSRA_OFF']
    cohort=rj(H/'cohort.json');assert sha(H/'cohort.json')==plan['cohort_SHA256']
    ids=[r['cfp']+','+' '.join(r['oct']) for r in cohort]
    y=np.array([plan['class_order'].index(r['truth']) for r in cohort])
    counts=np.array([len(r['oct']) for r in cohort])
    assert on['ids'].tolist()==off['ids'].tolist()==ids and np.array_equal(on['labels'],y) and np.array_equal(off['labels'],y)
    assert np.array_equal(on['counts'],counts) and np.array_equal(off['counts'],counts)
    output,other=infer(on,off);arms=['M'+''.join(bits) for bits in product('01',repeat=3)]
    assert set(output)==set(arms)
    O=H/'results';O.mkdir()
    with (O/'pre_metric_frozen_logits.npz').open('xb') as f:np.savez_compressed(f,ids=ids,truth=y,**output)
    overall=[];classes=[];edges=[]
    patients=np.array([r['patient'] for r in cohort])
    for group,sel in [('all',np.ones(len(y),dtype=bool)),('multi_OCT',counts>1),('single_OCT',counts==1)]:
        pred={};score={};lab=y[sel];pats=patients[sel];unq,lookup=np.unique(pats,return_inverse=True)
        draws=np.random.default_rng(20261123).integers(0,len(unq),size=(2000,len(unq)))
        sizes=np.bincount(lookup)
        count_draw=sizes[draws].sum(1)
        for arm in arms:
            pred[arm],score[arm],pc=metrics(output[arm][sel],lab)
            overall.append(dict(group=group,arm=arm,**score[arm]))
            classes.extend(dict(group=group,arm=arm,**p) for p in pc)
        for arm in arms:
            for bit in range(1,4):
                if arm[bit]=='1':continue
                after=arm[:bit]+'1'+arm[bit+1:]
                a,b=pred[arm]==lab,pred[after]==lab
                dt=np.bincount(lookup,weights=b.astype(int)-a.astype(int))[draws].sum(1)/count_draw
                lo,hi=np.quantile(dt,[.025,.975])
                edges.append(dict(group=group,before=arm,after=after,added=f'M{bit}',
                                  corrected=int((~a&b).sum()),new_errors=int((a&~b).sum()),net=int(b.sum()-a.sum()),
                                  accuracy_delta_CI_low=float(lo),accuracy_delta_CI_high=float(hi),
                                  MacroF1_delta=score[after]['MacroF1']-score[arm]['MacroF1'],
                                  mAP_delta=score[after]['mAP']-score[arm]['mAP']))
    save_csv(O/'eight_arms.csv',overall);save_csv(O/'class_metrics_and_confusion.csv',classes);save_csv(O/'module_edges.csv',edges)
    records=[dict(id=x['id'],truth=x['truth'],K=len(x['oct']),**{a:plan['class_order'][int(output[a][i].argmax())] for a in arms}) for i,x in enumerate(cohort)]
    save_csv(O/'predictions.csv',records)
    print(json.dumps([r for r in overall if r['group']=='all'],indent=2))
if __name__=='__main__':main()