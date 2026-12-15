"""Same audited single-label semantics, direct probabilities; no Softmax."""
import numpy as np
from sklearn.metrics import average_precision_score,confusion_matrix,precision_recall_fscore_support,roc_auc_score,accuracy_score
def evaluate_probabilities(probabilities,labels):
 p=np.asarray(probabilities,dtype=np.float64);y=np.asarray(labels)
 assert y.ndim==1 and np.issubdtype(y.dtype,np.integer) and p.shape==(len(y),4)
 assert np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
 assert np.allclose(p.sum(1),1,rtol=0,atol=1e-14) and set(y.tolist())=={0,1,2,3}
 pred=p.argmax(1);cm=confusion_matrix(y,pred,labels=[0,1,2,3]);tp=cm.diagonal().astype(float)
 recall=tp/cm.sum(1);tn=cm.sum()-cm.sum(0)-cm.sum(1)+tp;specificity=tn/(cm.sum()-cm.sum(1))
 s2=np.divide(2*recall*specificity,recall+specificity,out=np.zeros(4),where=recall+specificity>0)
 precision,r,f1,support=precision_recall_fscore_support(y,pred,labels=[0,1,2,3],average=None,zero_division=0)
 ap=[float(average_precision_score(y==c,p[:,c])) for c in range(4)];auc=[float(roc_auc_score(y==c,p[:,c])) for c in range(4)]
 return dict(mS2=float(s2.mean()),Precision=float(precision.mean()),Recall=float(r.mean()),F1=float(f1.mean()),accuracy=float(accuracy_score(y,pred)),
  confusion_matrix=cm.tolist(),recall=recall.tolist(),specificity=specificity.tolist(),class_S2=s2.tolist(),class_precision=precision.tolist(),class_F1=f1.tolist(),class_support=support.tolist(),mAP=float(np.mean(ap)),mAUC=float(np.mean(auc)),class_AP=ap,class_AUC=auc)
