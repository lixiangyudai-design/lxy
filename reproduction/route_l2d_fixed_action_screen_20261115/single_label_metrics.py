"""Explicit four-class probability evaluation; preserve raw-score compatibility."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score,
    confusion_matrix, precision_recall_fscore_support, roc_auc_score)

CLASS_NAMES = ('no_amd', 'dry_amd', 'pcv', 'wet_amd')

def evaluate(logits, labels):
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels)
    assert y.ndim == 1 and np.issubdtype(y.dtype, np.integer)
    assert z.shape == (len(y), 4) and np.isfinite(z).all()
    assert set(y.tolist()) == {0, 1, 2, 3}
    shifted = z - z.max(axis=1, keepdims=True)
    prob = np.exp(shifted)
    prob /= prob.sum(axis=1, keepdims=True)
    pred = z.argmax(axis=1)
    assert np.array_equal(pred, prob.argmax(axis=1))
    assert np.allclose(prob.sum(axis=1), 1, rtol=0, atol=1e-14)
    cm = confusion_matrix(y, pred, labels=[0, 1, 2, 3])
    tp = cm.diagonal().astype(float)
    recall = tp / cm.sum(axis=1)
    tn = cm.sum() - cm.sum(axis=0) - cm.sum(axis=1) + tp
    specificity = tn / (cm.sum() - cm.sum(axis=1))
    s2 = np.divide(2*recall*specificity, recall+specificity,
        out=np.zeros(4), where=recall+specificity > 0)
    precision, r, f1, support = precision_recall_fscore_support(
        y, pred, labels=[0, 1, 2, 3], average=None, zero_division=0)
    common = dict(mS2=float(s2.mean()), Precision=float(precision.mean()),
        Recall=float(r.mean()), F1=float(f1.mean()), accuracy=float(accuracy_score(y, pred)),
        confusion_matrix=cm.tolist(), recall=recall.tolist(), specificity=specificity.tolist(),
        class_S2=s2.tolist(), class_precision=precision.tolist(), class_F1=f1.tolist(),
        class_support=support.tolist())
    averaging = {}
    for mode in ['macro', 'micro', 'weighted']:
        p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2, 3],
            average=mode, zero_division=0)
        averaging[mode] = dict(Precision=float(p), Recall=float(r), F1=float(f))
    assert all(abs(v-common['accuracy']) < 1e-12 for v in averaging['micro'].values())
    results = {}
    for convention, scores in [('raw', z), ('softmax', prob)]:
        ap = [float(average_precision_score(y == c, scores[:, c])) for c in range(4)]
        auc = [float(roc_auc_score(y == c, scores[:, c])) for c in range(4)]
        results[convention] = dict(common, mAP=float(np.mean(ap)), mAUC=float(np.mean(auc)),
            class_AP=ap, class_AUC=auc)
    multiclass_auc = roc_auc_score(y, prob, labels=[0, 1, 2, 3], multi_class='ovr', average='macro')
    assert abs(results['softmax']['mAUC']-multiclass_auc) < 1e-12
    return dict(metrics=results, averaging=averaging,
        argmax_unchanged_by_softmax=True, class_order=list(CLASS_NAMES))
