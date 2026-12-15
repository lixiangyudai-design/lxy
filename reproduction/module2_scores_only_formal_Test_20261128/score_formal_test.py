"""Score the two frozen formal-Test conditions, with no model access or selection."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np
from scipy.special import softmax
from sklearn.metrics import roc_auc_score, cohen_kappa_score, confusion_matrix

H=Path(__file__).resolve().parent
D=H/"verified_remote"
sys.path.insert(0,str(H.parent/"ei_formal_Test_fixed8_20261116"))
from single_label_metrics import evaluate,CLASS_NAMES

def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(name,rows):
    with (H/name).open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main():
    receipt=read(D/"completed.json")
    plan=read(H/"locked_protocol.json")
    assert receipt["state"]=="COMPLETE_FIXED_FORMAL_TEST" and receipt["official_test_read"]
    assert receipt["train_updates"]==0 and receipt["source_state_unchanged"]==plan["frozen_state_sha256"]
    assert receipt["protocol_SHA256"]==sha(H/"locked_protocol.json")
    assert receipt["readout_SHA256"]==plan["readout_sha256"]==sha(H/"scores_readout.py")
    assert receipt["annotation_SHA256"]==plan["test_annotation_sha256"]
    assert receipt["fixed_head_SHA256"]==plan["fixed_head_sha256"]==sha(H/"fixed_heads.json")
    assert receipt["nonTest_preflight_exact"] and receipt["nonTest_preflight_records"]==24
    for name,h in read(D/"remote_SHA256.json").items():assert sha(D/name)==h
    f=D/"formal_test_paired_outputs.npz"
    assert sha(f)==receipt["output_SHA256"]
    with np.load(f,allow_pickle=False) as z:
        a,b,y,proposed,flipped,ids,counts=(z[k] for k in ("baseline_logits","candidate_logits","labels","proposed","committed","ids","counts"))
    assert len(set(ids))==len(y)==plan["expected_N"]==receipt["records"]
    assert plan["labels"]==list(CLASS_NAMES) and np.bincount(y,minlength=4).tolist()==plan["expected_counts"]
    assert a.dtype==b.dtype==np.float32 and np.array_equal(a[~flipped],b[~flipped])
    assert np.array_equal(a[:,:2],b[:,:2]) and np.array_equal(a.argmax(1)!=b.argmax(1),flipped)
    assert (counts[proposed]==2).all() and (proposed|~flipped).all()

    previous=H.parent/"module2_dual_oct_flip_only_formal_Test_20261128/verified_remote"
    reference_file=previous/"formal_test_paired_outputs.npz"
    reference_receipt=read(previous/"completed.json")
    assert sha(reference_file)==reference_receipt["output_SHA256"]
    assert reference_receipt["source_state_unchanged"]==receipt["source_state_unchanged"]
    with np.load(reference_file,allow_pickle=False) as prior:
        assert np.array_equal(a,prior["baseline_logits"]) and np.array_equal(ids,prior["ids"])
        assert np.array_equal(y,prior["labels"]) and np.array_equal(counts,prior["counts"])
    a0=a.argmax(1)
    summary,classes,details,confusion = [],[],[],{}
    for key,scores in (("original_module2",a),("scores_only_revision",b)):
        m=evaluate(scores,y)["metrics"]["softmax"]
        z=scores.argmax(1)
        probability=softmax(scores.astype(float),axis=1)
        cm=np.array(m["confusion_matrix"])
        assert np.array_equal(cm,confusion_matrix(y,z,labels=np.arange(4)))
        confusion[key]=m["confusion_matrix"]
        t=np.isin(y,(2,3))
        pair=roc_auc_score(y[t]==2,scores[t,2].astype(float)-scores[t,3].astype(float))
        summary.append(dict(condition=key,N=len(y),correct=int((y==z).sum()),accuracy=m["accuracy"],
            macro_F1=m["F1"],mAP=m["mAP"],mAUC=m["mAUC"],mS2=m["mS2"],
            macro_precision=m["Precision"],macro_recall=m["Recall"],macro_specificity=float(np.mean(m["specificity"])),
            kappa=float(cohen_kappa_score(y,z)),PCV_wet_AUC=pair,PCV_to_wet=int(cm[2,3]),wet_to_PCV=int(cm[3,2]),
            PCV_AP=m["class_AP"][2],wet_AP=m["class_AP"][3],
            corrected=int(((a0!=y)&(z==y)).sum()),new_errors=int(((a0==y)&(z!=y)).sum())))
        for j,label in enumerate(CLASS_NAMES):
            classes.append(dict(condition=key,label=label,support=m["class_support"][j],correct=int(cm[j,j]),
                precision=m["class_precision"][j],recall=m["recall"][j],f1=m["class_F1"][j],ap=m["class_AP"][j],
                auc=m["class_AUC"][j],specificity=m["specificity"][j],s2=m["class_S2"][j]))
        for i in range(len(ids)):
            label=CLASS_NAMES[y[i]]
            if key=="original_module2":
                details.append(dict(record_id=ids[i],true_label=label,OCT_count=int(counts[i]),
                    rule_proposed=bool(proposed[i]),rule_committed=bool(flipped[i]),
                    change="correction" if a0[i]!=y[i] and b[i].argmax()==y[i] else
                    "new_error" if a0[i]==y[i] and b[i].argmax()!=y[i] else "changed_wrong" if flipped[i] else "unchanged"))
            details[i].update({key+"_prediction":CLASS_NAMES[z[i]],
                **{key+"_"+c+"_logit":float(scores[i,j]) for j,c in enumerate(CLASS_NAMES)},
                **{key+"_"+c+"_softmax":float(probability[i,j]) for j,c in enumerate(CLASS_NAMES)}})
    original,candidate=summary
    passed=(candidate["corrected"]>0 and candidate["new_errors"]==0 and all(candidate[k]<=original[k] for k in ("PCV_to_wet","wet_to_PCV"))
            and all(candidate[k]>=original[k] for k in ("PCV_AP","wet_AP")))
    verdict="PASS_FIXED_FORMAL_SCREEN" if passed else "NO_OBSERVED_CHANGE" if not flipped.any() else "FAIL_FIXED_FORMAL_SCREEN"
    save("overall_metrics.csv",summary)
    save("per_class_metrics.csv",classes)
    save("per_record_scores.csv",details)
    with (H/"test_decision.json").open("x",encoding="utf-8") as h:
        json.dump(dict(status=verdict,cohort="mmc-amd_test",summary=summary,confusion=confusion,
            dual_OCT=int((counts==2).sum()),num_proposed=int(proposed.sum()),num_committed=int(flipped.sum()),
            prior_test_history=True,patient_independence="UNKNOWN",exact_unchanged_rows=int((~flipped).sum()),
            no_further_tuning=True,input_SHA256=sha(f)),h,indent=2,ensure_ascii=False)
    print(json.dumps(dict(status=verdict,dual_OCT=int((counts==2).sum()),
        proposed=int(proposed.sum()),committed=int(flipped.sum()),summary=summary),ensure_ascii=False))
if __name__=="__main__":
    main()
