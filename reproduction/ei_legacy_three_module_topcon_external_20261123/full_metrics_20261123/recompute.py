"""Recompute complete TOPCON metrics from immutable four-class logits; no model."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
from scipy.special import softmax
from sklearn.metrics import average_precision_score,roc_auc_score,cohen_kappa_score

H=Path(__file__).resolve().parent
R=H.parent
LABELS=("no_amd","dry_amd","pcv","wet_amd")
CLASSES=(0,1,3)
ARMS=tuple(f"M{i:03b}" for i in range(8))
ECE_BINS=15
def hashfile(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def write(n,rows):
    with (H/n).open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load(name):return json.loads((R/name).read_text(encoding="utf-8-sig"))
receipt=load("external_protocol.json")
archive=R/"results/pre_metric_frozen_logits.npz"
old=R/"results/eight_arms.csv"
old_cls=R/"results/class_metrics_and_confusion.csv"
inputs=[archive,old,old_cls,R/"results/predictions.csv",R/"cohort.json",R/"external_protocol.json",R/"frozen_upstream/completed.json"]
original_hashes={str(f.relative_to(R)):hashfile(f) for f in inputs}
for line in (R/"results_SHA256SUMS.txt").read_text().splitlines():
    digest,name=line.split("  ",1)
    if name in original_hashes:assert original_hashes[name]==digest,name
assert original_hashes["cohort.json"]==receipt["cohort_SHA256"]
cohort=load("cohort.json")
assert len(cohort)==229 and len(set(r["patient"] for r in cohort))==129
prev={(r["group"],r["arm"]):r for r in read(old)}
prev_cls={(r["group"],r["arm"],int(r["class_index"])):r for r in read(old_cls)}
saved=read(R/"results/predictions.csv"); assert len(saved)==len(cohort)
def div(a,b):return float(a/b) if b else 0.
def macro(rows,k):
    a=[r[k] for r in rows];return float(np.mean(a)) if None not in a else None
overall=[];classes=[];confusions=[]
with np.load(archive,allow_pickle=False) as z:
    assert set(z.files)=={"ids","truth",*ARMS}
    ids=[r["cfp"]+","+" ".join(r["oct"]) for r in cohort]
    y=np.array([LABELS.index(r["truth"]) for r in cohort])
    k=np.array([len(r["oct"]) for r in cohort])
    assert z["ids"].tolist()==ids and np.array_equal(z["truth"],y)
    assert all((r["id"],r["truth"],int(r["K"]))==(s["id"],s["truth"],n) for r,s,n in zip(saved,cohort,k,strict=True))
    for group,mask in [("all",np.ones(len(y),dtype=bool)),("multi_OCT",k>1),("single_OCT",k==1)]:
        truth=y[mask];n=len(truth); base=z["M000"][mask].argmax(1)
        for arm in ARMS:
            logits=z[arm];assert logits.shape==(229,4) and np.isfinite(logits).all()
            assert [LABELS[i] for i in logits.argmax(1)]==[r[arm] for r in saved]
            p=softmax(logits[mask].astype(np.float64),axis=1);pred=p.argmax(1)
            conf=p.max(1); correct=(pred==truth); base_correct=(base==truth)
            idx=np.minimum((conf*ECE_BINS).astype(int),ECE_BINS-1)
            cnt=np.bincount(idx,minlength=ECE_BINS)
            ece=float(np.abs(np.bincount(idx,weights=correct,minlength=ECE_BINS)-
                             np.bincount(idx,weights=conf,minlength=ECE_BINS)).sum()/n)
            assert cnt.sum()==n
            cm=np.bincount(truth*4+pred,minlength=16).reshape(4,4)
            cc=[]
            for c in CLASSES:
                tp=int(cm[c,c]);fp=int(cm[:,c].sum()-tp);fn=int(cm[c,:].sum()-tp);tn=n-tp-fp-fn
                prec=div(tp,tp+fp);rec=div(tp,tp+fn);spec=div(tn,tn+fp)
                valid=0<tp+fn<n
                row=dict(group=group,arm=arm,class_id=c,category=LABELS[c],support=tp+fn,
                         TP=tp,FP=fp,FN=fn,TN=tn,Precision=prec,Recall=rec,F1=div(2*tp,2*tp+fp+fn),
                         Specificity=spec,S2=div(2*rec*spec,rec+spec),
                         AP=float(average_precision_score(truth==c,p[:,c])) if valid else None,
                         AUC=float(roc_auc_score(truth==c,p[:,c])) if valid else None)
                ref=prev_cls[group,arm,c]
                assert all(abs(row[a]-float(ref[b]))<1e-14 for a,b in
                           (("Precision","Precision"),("Recall","Recall"),("F1","MacroF1"),("AP","AP"),("AUC","AUC")))
                classes.append(row);cc.append(row)
                confusions.append(dict(group=group,arm=arm,truth=LABELS[c],**{LABELS[j]:int(cm[c,j]) for j in range(4)}))
            row=dict(group=group,arm=arm,N=n,correct=int(correct.sum()),Accuracy=float(correct.mean()),
                     MacroPrecision=macro(cc,"Precision"),MacroRecall=macro(cc,"Recall"),MacroF1=macro(cc,"F1"),
                     mAP=macro(cc,"AP"),mAUC=macro(cc,"AUC"),mS2=macro(cc,"S2"),
                     MacroSpecificity=macro(cc,"Specificity"),Kappa=float(cohen_kappa_score(truth,pred,labels=range(4))),
                     ECE_15=ece,PCV_output=int((pred==2).sum()),corrected_vs_EI=int((correct&~base_correct).sum()),
                     new_errors_vs_EI=int((~correct&base_correct).sum()))
            ref=prev[group,arm]
            assert all(abs(row[q]-float(ref[q]))<1e-14 for q in ("Accuracy","MacroRecall","MacroF1","mAP","mAUC","correct","PCV_output"))
            overall.append(row)
write("overall_all_metrics.csv",overall)
write("per_class_all_metrics.csv",classes)
write("confusion_matrices.csv",confusions)
arms=("原 EI","仅模块三","仅模块二","模块二＋三","仅模块一","模块一＋三","模块一＋二","完整方案")
cols=("Accuracy","MacroPrecision","MacroRecall","MacroF1","mAP","mAUC","mS2","MacroSpecificity","Kappa","ECE_15","PCV_output")
lines=["# TOPCON-MM 八组完整指标", "",
       "使用历史保存的四类 logits 和 Softmax 概率，未重跑网络、未重新训练、未访问 MMC-AMD Test。",
       "预测始终在四类中取 argmax；PCV 出现时在共同类别子集中计为错误。Macro P/R/F1、mAP、mAUC、mS2 和宏特异度均对三类有真值类别平均。Kappa 使用包含 PCV 预测的四选项列联表。mS2 为逐类召回与特异度的调和均值再宏平均。ECE 按原四类最高概率做 15 个等宽区间，越低越好。PCV 没有真值，PCV 召回、AP、AUC 不可定义。",
       "参考输出所有已有指标、逐类指标和样本预测均已重新核对。","",
       "|组合|方案|正确数|Accuracy|Macro-P|Macro-R|Macro-F1|mAP|mAUC|mS2|宏特异度|Kappa|ECE|PCV预测|",
       "|---|---|"+"---:|"*12]
for label,row in zip(arms,[r for r in overall if r["group"]=="all"],strict=True):
    nums=[f"{row[k]:.4f}" if k=="Kappa" else str(row[k]) if k=="PCV_output" else f"{100*row[k]:.2f}%" for k in cols]
    lines.append("|"+"|".join([row["arm"],label,f"{row['correct']}/{row['N']}",*nums])+"|")
lines+=["","逐类指标、混淆矩阵和单 OCT/多 OCT 分组均见同目录 CSV。",
        "历史 GPU 冻结导出共 128.28 秒、峰值已分配显存 2.68 GiB，覆盖开/关 MSRA 的两套导出；这不是八组各自的 FPS、峰值显存或部署耗时。本次未新增参数量、FPS 或训练时间测量。"]
with (H/"TOPCON完整指标.md").open("x",encoding="utf-8") as f:f.write("\n".join(lines)+"\n")
assert all(hashfile(R/n)==digest for n,digest in original_hashes.items())
with (H/"execution.json").open("x",encoding="utf-8") as f:json.dump(
    dict(status="VERIFIED",rows=len(overall),per_class_rows=len(classes),ECE_bins=ECE_BINS,inputs=original_hashes,model_forwards=0),f,indent=2)
with (H/"SHA256SUMS.txt").open("x",encoding="utf-8") as f:
    for p in sorted(H.iterdir()):
        if p.is_file() and p.name!="SHA256SUMS.txt":f.write(hashfile(p)+"  "+p.name+"\n")
print("\n".join(lines[6:]))