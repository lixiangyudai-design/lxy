"""Verify each ablation's seven metrics, confusion matrix and paired effects from CSV logits."""

from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score

from run_factorial import HERE, CLASSES, SEVEN, read_csv, write_json


def main():
    rows = read_csv(HERE/'metrics.csv')
    scores = read_csv(HERE/'per_record.csv')
    classes = {(r['cohort'] if 'cohort' in r else r['split'],r['combination'],r['label']):r
               for r in read_csv(HERE/'per_class_and_confusion.csv')}
    assert len(rows)==16 and len(scores)==79*16 and len(classes)==64
    checks, predictions = [], {}
    for row in rows:
        cohort,arm=row['cohort'],row['combination']
        selected=[record for record in scores if record['cohort']==cohort and record['combination']==arm]
        ids=[r['record_id'] for r in selected]
        assert len(set(ids))==len(ids)==79
        y=np.array([CLASSES.index(r['truth']) for r in selected])
        z=np.array([[float(r[label]) for label in CLASSES] for r in selected])
        prob=softmax(z,axis=1)
        pred=prob.argmax(1)
        np.testing.assert_array_equal(pred,[CLASSES.index(r['predicted']) for r in selected])
        cm=confusion_matrix(y,pred,labels=np.arange(4))
        p,r,f1,_=precision_recall_fscore_support(y,pred,labels=np.arange(4),zero_division=0)
        specificity=1-(cm.sum(0)-cm.diagonal())/(len(y)-cm.sum(1))
        s2=np.divide(2*r*specificity,r+specificity,out=np.zeros_like(r),where=(r+specificity)>0)
        target=np.eye(4)[y]
        values=[np.mean(pred==y),p.mean(),r.mean(),f1.mean(),average_precision_score(target,prob),roc_auc_score(target,prob),s2.mean()]
        max_error=max(abs(float(row[key])-v) for key,v in zip(SEVEN,values))
        assert max_error<1e-12 and int(row['correct'])==cm.trace()
        for i,label in enumerate(CLASSES):
            np.testing.assert_array_equal(cm[i],[int(classes[cohort,arm,label][f'pred_{c}']) for c in CLASSES])
        predictions[(cohort,arm)]=(ids,y,pred==y)
        checks.append(dict(cohort=cohort,combination=arm,maximum_metric_difference=float(max_error)))
    effects=read_csv(HERE/'module_effects.csv')
    assert len(effects)==24
    for row in effects:
        a=predictions[row['cohort'],row['without']]
        b=predictions[row['cohort'],row['with_module']]
        assert a[0]==b[0]
        np.testing.assert_array_equal(a[1],b[1])
        assert int(row['repaired'])==np.sum(~a[2]&b[2]) and int(row['harmed'])==np.sum(a[2]&~b[2])
        assert int(row['correct_net'])==np.sum(b[2])-np.sum(a[2])
    write_json(HERE/'verification.json',dict(arms=checks,paired_comparisons_verified=len(effects)))
    print('Verified 16 result rows and 24 paired comparisons.',max(c['maximum_metric_difference'] for c in checks))


if __name__=='__main__':
    main()
