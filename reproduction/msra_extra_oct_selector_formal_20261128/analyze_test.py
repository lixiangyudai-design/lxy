"""Verify and report the paired formal Test outputs, without fitting."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
REMOTE=HERE/'verified_remote'
sys.path.insert(0,str(ROOT))
from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate,CLASS_NAMES


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tab(name,rows):
    with (HERE/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)


def main():
    for n,h in read(REMOTE/'remote_SHA256.json').items():
        assert sha(REMOTE/n)==h
    receipt=read(REMOTE/'completed.json')
    assert receipt['state']=='COMPLETE_FROZEN_FORMAL_TEST'
    assert receipt['method_selected_before_Test'] and receipt['original_model_unchanged']
    assert receipt['Test_parameter_updates']==0 and read(REMOTE/'dev_online_gate.json')['pass_all']
    assert sha(REMOTE/'test_outputs.npz')==receipt['output_SHA256']
    with np.load(REMOTE/'test_outputs.npz',allow_pickle=False) as f:
        data=dict(f)
    y=data['labels'];assert len(y)==len(set(data['ids']))==receipt['records']==79
    base,alt,new=[data[k] for k in ('single','rank','selector')]
    sw=data['switched'];eligible=data['eligible']
    assert np.array_equal(eligible,(data['counts']>=2)&(base.argmax(1)==2)&(alt.argmax(1)==3))
    assert np.array_equal(sw,eligible&(data['selector_scores']>0))
    assert np.array_equal(new[~sw],base[~sw]) and np.array_equal(new[sw],alt[sw])
    r0=base.argmax(1);r1=new.argmax(1)
    assert np.array_equal(r0!=r1,sw)
    comparisons=[]; classes=[]; named={}
    names=('原MSRA','额外切片补充分支')
    for m,z in zip(names,(base,new)):
        e=evaluate(z,y)['metrics']['softmax']; named[m]=e
        cm=np.asarray(e['confusion_matrix']);group=y>=2
        delta=(z[:,3]-z[:,2]).astype(float)
        comparisons.append(dict(model=m,n=len(y),correct=int(cm.trace()),accuracy=e['accuracy'],
            mAP=e['mAP'],mAUC=e['mAUC'],mS2=e['mS2'],Macro_Precision=e['Precision'],
            Macro_Recall=e['Recall'],Macro_F1=e['F1'],PCV_to_wet=int(cm[2,3]),
            wet_to_PCV=int(cm[3,2]),PCV_wet_AUC=float(roc_auc_score(y[group]==3,delta[group]))))
        for i,c in enumerate(CLASS_NAMES):
            classes.append(dict(model=m,true_class=c,n=e['class_support'][i],
                correct=int(cm[i,i]),precision=e['class_precision'][i],recall=e['recall'][i],
                F1=e['class_F1'][i],AP=e['class_AP'][i],AUC=e['class_AUC'][i],
                specificity=e['specificity'][i]))
    right=(r0!=y)&(r1==y);wrong=(r0==y)&(r1!=y)
    per_row=[]
    for i,rid in enumerate(data['ids']):
        signed=data['selector_scores'][i]
        row=dict(record_id=rid,truth=CLASS_NAMES[y[i]],OCT_count=int(data['counts'][i]),
                 original=CLASS_NAMES[r0[i]],alternate=CLASS_NAMES[alt[i].argmax()],
                 final=CLASS_NAMES[r1[i]],eligible=bool(eligible[i]),switch=bool(sw[i]),
                 selector_score=float(signed) if np.isfinite(signed) else '',
                 corrected=bool(right[i]),harmed=bool(wrong[i]))
        for name,z in [('original',base),('alternative',alt),('final',new)]:
            for j,c in enumerate(CLASS_NAMES):row[f'{name}_{c}']=float(z[i,j])
        per_row.append(row)
    tab('正式Test总体指标.csv',comparisons)
    tab('正式Test逐类指标.csv',classes)
    tab('正式Test逐记录决策.csv',per_row)
    with (HERE/'comparison.json').open('x',encoding='utf-8') as f:
        out=dict(overall=comparisons,metrics=named,eligible=int(eligible.sum()),switched=int(sw.sum()),
                 corrected=int(right.sum()),harmed=int(wrong.sum()),
                 wrong_to_wrong=int((sw&~right&~wrong).sum()),
                 multi_OCT_records=int((data['counts']>=2).sum()),
                 metrics_use_locked_four_logits=True,patient_independence='UNKNOWN')
        json.dump(out,f,ensure_ascii=False,indent=2)
    print(json.dumps(dict(overall=comparisons,
        eligible=int(eligible.sum()),switched=int(sw.sum()),corrected=int(right.sum()),
        harmed=int(wrong.sum()),multi_OCT_records=int((data['counts']>=2).sum()),
        flips=[(x['truth'],x['original'],x['final']) for x in per_row if x['switch']]),
        ensure_ascii=False,indent=2))


if __name__=='__main__':main()
