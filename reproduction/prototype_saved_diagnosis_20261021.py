"""Saved-feature CPU diagnosis and a prespecified direct-head remedy.

No image/encoder forward, GPU, Test, new prototypes, new seeds or residual.
Old head: convex training optimum within its original positive same-class hull.
Primary remedy: train-standardized signed all-class prototype response classifier.
No regularization scan. No validation-based temperature/checkpoint selection.
"""
from pathlib import Path
import json
import hashlib
import datetime
import warnings
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import softmax,logsumexp
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score,roc_auc_score,confusion_matrix,
                             precision_recall_fscore_support)

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'reproduction/nonresidual_module_selection_20261021/verified_small'
OUT=ROOT/'reproduction/prototype_diagnosis_20261021'


def stamp():return datetime.datetime.now().astimezone().isoformat()
def write(name,data):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(data,f,ensure_ascii=False,indent=2)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def metrics(s,y):
    cm=confusion_matrix(y,s.argmax(1),labels=list(range(4)))
    tp=cm.diagonal().astype(float);rec=tp/cm.sum(1)
    tn=cm.sum()-cm.sum(0)-cm.sum(1)+tp;spec=tn/(cm.sum()-cm.sum(1))
    s2=np.divide(2*rec*spec,rec+spec,out=np.zeros(4),where=(rec+spec)>0)
    p,r,f,_=precision_recall_fscore_support(y,s.argmax(1),labels=list(range(4)),zero_division=0)
    return {'mAP':float(average_precision_score(np.eye(4)[y],s,average='macro')),
        'mAUC':float(roc_auc_score(np.eye(4)[y],s,average='macro')),'mS2':float(s2.mean()),
        'Precision':float(p.mean()),'Recall':float(r.mean()),'F1':float(f.mean()),
        'accuracy':float(tp.sum()/cm.sum()),'confusion_matrix':cm.tolist(),'recall':rec.tolist(),
        'class_AP':average_precision_score(np.eye(4)[y],s,average=None).tolist()}


def main():
    assert not OUT.exists(),'No repeat, overwrite or parameter search'
    OUT.mkdir()
    torch.set_num_threads(4)
    # Protocol is written before fitting either model or reading any new val score.
    protocol={'time':stamp(),'primary':'signed_all_class_response_logistic_C1',
        'diagnostic_control':'training_convex_optimum_within_old_24_weight_simplexes',
        'features':'same unchanged train-only K3 prototype responses as old screen',
        'train_preprocessing':'weighted StandardScaler fit on training rows only',
        'train_weights':'exact multiplicities from original balanced train annotations',
        'regularization_C':1.,'solver':'lbfgs','max_iter':1000,'tolerance':1e-8,
        'fit_intercept':True,'parameters':100,'no_val_selection_or_parameter_scan':True,
        'no_original_logits_or_CLS_input':True,'no_residual_connection':True,
        'bank_repair_not_performed':True,'no_GPU_or_encoder_inference':True,'no_Test':True,
        'acceptance':{'mAP_gt':.8816974573858529,'same_fixed_model_mS2_ge':.8926492241223802}}
    write('repair_protocol.json',protocol)
    inputs=[Path(__file__),OLD/'cached_head_features.pt',OLD/'prototype_banks.pt',
            OLD/'best_prototype_K3.pt',ROOT/'datasplit/mmc-amd_train_balance/anno.txt']
    source={str(p):sha(p) for p in inputs}
    f=torch.load(OLD/'cached_head_features.pt',map_location='cpu',weights_only=True)
    x=f['train_features'][3].numpy().astype(np.float64);y=f['train_labels'].numpy()
    # Match annotation multiplicities by full case/image identifier, not class only.
    from collections import Counter
    lines=(ROOT/'datasplit/mmc-amd_train_balance/anno.txt').read_text().splitlines()
    counts=Counter(line.split('\t')[0] for line in lines)
    assert set(counts)==set(f['train_ids'])
    weight=np.array([counts[i] for i in f['train_ids']],dtype=np.float64)
    assert weight.sum()==1168
    for c in range(4):assert weight[y==c].sum()==292
    a=x.transpose(0,2,1,3).reshape(len(x),4,6)/.2
    normal=weight/weight.sum();onehot=np.eye(4)[y]
    checkpoint=torch.load(OLD/'best_prototype_K3.pt',map_location='cpu',weights_only=True)
    old_w=softmax(checkpoint['state_dict']['weights'].numpy().astype(np.float64),axis=-1)
    def loss_grad(flat):
        w=flat.reshape(4,6);z=(a*w).sum(-1)
        loss=float(np.sum(normal*(logsumexp(z,axis=1)-z[np.arange(len(y)),y])))
        grad=np.einsum('nc,nck,n->ck',softmax(z,axis=1)-onehot,a,normal)
        return loss,grad.ravel()
    initial_loss,grad=loss_grad(old_w.ravel())
    # Finite difference on the objective (not necessarily a feasible perturbation).
    delta=np.zeros(24);delta[7]=1e-6
    fd=(loss_grad(old_w.ravel()+delta)[0]-loss_grad(old_w.ravel()-delta)[0])/2e-6
    assert abs(fd-grad[7])<1e-7
    jac=np.zeros((4,24))
    for c in range(4):jac[c,c*6:(c+1)*6]=1
    optimum=minimize(loss_grad,old_w.ravel(),jac=True,method='SLSQP',bounds=[(0,1)]*24,
        constraints={'type':'eq','fun':lambda w:w.reshape(4,6).sum(-1)-1,'jac':lambda w:jac},
        options={'maxiter':1000,'ftol':1e-12})
    assert optimum.success and np.max(np.abs(optimum.x.reshape(4,6).sum(-1)-1))<1e-8
    optimum_w=optimum.x.reshape(4,6)
    flat=x.reshape(len(x),-1)
    scaler=StandardScaler().fit(flat,sample_weight=weight)
    train_z=scaler.transform(flat)
    model=LogisticRegression(C=1.,solver='lbfgs',max_iter=1000,tol=1e-8,fit_intercept=True,random_state=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always');model.fit(train_z,y,sample_weight=weight)
    assert not caught, [str(w.message) for w in caught]
    assert np.array_equal(model.classes_,np.arange(4)) and np.isfinite(model.coef_).all()
    # Analytic score reconstruction independent of sklearn's prediction API.
    pred=train_z@model.coef_.T+model.intercept_
    assert np.allclose(pred,model.decision_function(train_z),atol=1e-12)
    updates=np.zeros(4,dtype=int)
    for start in range(0,len(y),8):updates[np.unique(y[start:start+8])]+=1
    upper=a.max(-1);lower=a.min(-1)
    required=lower.copy();required[np.arange(len(y)),y]=-np.inf
    impossible=upper[np.arange(len(y)),y]<required.max(-1)
    diagnosis={'time':stamp(),'class_support':np.bincount(y,minlength=4).tolist(),
        'prototype_updates_per_class_in10_passes':(updates*10).tolist(),
        'old_head_train_weighted_CE':initial_loss,'old_head_train_accuracy':float(((a*old_w).sum(-1).argmax(1)==y).mean()),
        'old_family_convex_minimum_train_CE':float(optimum.fun),
        'old_family_convex_optimum_train_accuracy':float(((a*optimum_w).sum(-1).argmax(1)==y).mean()),
        'casewise_convex_hull_impossible_correct_train_cases':int(impossible.sum()),
        'linear_remedy_train_accuracy':float((pred.argmax(1)==y).mean()),
        'linear_remedy_train_weighted_CE':float(np.sum(normal*(logsumexp(pred,1)-pred[np.arange(len(y)),y]))),
        'new_head_has_negative_competitor_weights':bool((model.coef_<0).any()),
        'solver_iterations':model.n_iter_.tolist(),'train_only_fit':True}
    write('training_only_diagnosis.json',diagnosis)
    np.savez_compressed(OUT/'repair_head.npz',coef=model.coef_,intercept=model.intercept_,
        mean=scaler.mean_,scale=scaler.scale_,old_family_optimum_weights=optimum_w,
        classes=model.classes_,prototype_sha256=sha(OLD/'prototype_banks.pt'))
    # Only now evaluate the single prespecified remedy and one mechanism control.
    vx=f['val_features'][3].numpy().astype(np.float64);vy=f['val_labels'].numpy()
    val_pred=((vx.reshape(len(vx),-1)-scaler.mean_)/scaler.scale_)@model.coef_.T+model.intercept_
    original_family=(vx.transpose(0,2,1,3).reshape(len(vx),4,6)/.2*optimum_w).sum(-1)
    for name,scores in [('repair',val_pred),('old_family_optimum_control',original_family)]:
        np.savez_compressed(OUT/f'{name}_validation.npz',ids=np.array(f['val_ids']),labels=vy,scores=scores)
    m=metrics(val_pred,vy)
    result={'state':'completed','time':stamp(),'protocol':protocol,'diagnosis':diagnosis,
        'repair_validation':m,'old_family_optimum_control_validation':metrics(original_family,vy),
        'accepted':bool(m['mAP']>.8816974573858529+1e-10 and m['mS2']>=.8926492241223802-1e-10),
        'source_inputs_unchanged':all(sha(p)==h for p,h in source.items()),'source_sha256':source,
        'checkpoint_sha256':sha(OUT/'repair_head.npz'),'original_model_not_loaded_or_modified':True,
        'no_GPU_or_Test':True}
    assert result['source_inputs_unchanged']
    write('completed.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
