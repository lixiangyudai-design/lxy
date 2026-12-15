"""Fit and compare two matched residual heads on verified frozen EI arrays."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score

NAMES = ("no_amd", "dry_amd", "pcv", "wet_amd")


def probabilities(data, residual=None):
    baseline = data["EI_mean"].astype(np.float64)
    if residual is not None:
        baseline = baseline + data["route"][:, 1:2].astype(np.float64) * residual
    return (softmax(baseline, axis=1) + softmax(data["OCT_first"].astype(np.float64), axis=1)) * .5


def fit_readout(train, key):
    raw = train[key].astype(np.float64)
    center = raw.mean(0)
    scale = np.maximum(raw.std(0), 1e-6)
    x = (raw - center) / scale
    y = train["labels"]
    route = train["route"][:, 1:2].astype(np.float64)
    fixed_logits = train["EI_mean"].astype(np.float64)
    log_first = train["OCT_first"].astype(np.float64)
    index = np.arange(len(y))
    log_first = log_first[index, y] - logsumexp(log_first, axis=1)
    target = np.eye(4)[y]
    penalty = .01

    def objective(params):
        weights, bias = params[:-4].reshape(x.shape[1], 4), params[-4:]
        logits = fixed_logits + route * (x @ weights + bias)
        log_early = logits[index, y] - logsumexp(logits, axis=1)
        log_sum = np.logaddexp(log_early, log_first)
        scale_by_branch = np.exp(log_early - log_sum)[:, None]
        derivative = (softmax(logits, axis=1) - target) * scale_by_branch * route / len(y)
        loss = -log_sum.mean() + np.log(2) + .5 * penalty * np.square(weights).sum()
        gradient = np.r_[(x.T @ derivative + penalty * weights).ravel(), derivative.sum(0)]
        return loss, gradient

    start = np.zeros(x.shape[1] * 4 + 4)
    assert len(start) == 3076 and np.isfinite(objective(start)[1]).all()
    result = minimize(objective, start, method="L-BFGS-B", jac=True,
                      options={"maxiter": 200, "ftol": 1e-11, "gtol": 1e-6})
    if not result.success:
        raise RuntimeError(f"{key}: optimization did not converge within the fixed budget: {result.message}")
    assert np.isfinite(result.x).all() and result.fun <= objective(start)[0]
    return dict(center=center, scale=scale, weights=result.x[:-4].reshape(x.shape[1], 4),
                bias=result.x[-4:]), dict(iterations=int(result.nit), loss=float(result.fun),
                                          initial_loss=float(objective(start)[0]), success=True)


def metrics(probs, labels, base):
    pred = probs.argmax(1)
    ok, base_ok = pred == labels, base == labels
    cm = confusion_matrix(labels, pred, labels=range(4))
    precision, recall, f1, counts = precision_recall_fscore_support(
        labels, pred, labels=range(4), zero_division=0)
    specificity = 1 - (cm.sum(0) - np.diag(cm)) / (len(labels) - counts)
    s2 = np.divide(2 * recall * specificity, recall + specificity,
                   out=np.zeros(4), where=recall + specificity > 0)
    ap = [average_precision_score(labels == k, probs[:, k]) for k in range(4)]
    auc = [roc_auc_score(labels == k, probs[:, k]) for k in range(4)]
    summary = dict(N=len(labels), correct=int(ok.sum()), Accuracy=float(ok.mean()),
                   mAP=float(np.mean(ap)), mAUC=float(np.mean(auc)), mS2=float(s2.mean()),
                   Macro_Precision=float(precision.mean()), Macro_Recall=float(recall.mean()),
                   Macro_F1=float(f1.mean()), corrected=int((ok & ~base_ok).sum()),
                   new_errors=int((~ok & base_ok).sum()), PCV_to_wet=int(cm[2, 3]),
                   wet_to_PCV=int(cm[3, 2]), dry_to_wet=int(cm[1, 3]))
    classes = [dict(class_name=name, support=int(counts[k]), Precision=precision[k],
                    Recall=recall[k], F1=f1[k], AP=ap[k], AUC=auc[k],
                    **{f"pred_{n}": int(cm[k, j]) for j, n in enumerate(NAMES)})
               for k, name in enumerate(NAMES)]
    return summary, classes


def save_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def screen(train, held, out):
    base = probabilities(held)
    assert np.array_equal(probabilities(held, np.zeros_like(base)), base)
    models = {"MODULE1": base}
    log = {}
    for arm, key in (("A_FINAL", "final_cls"), ("B_CROSS", "cross_cls")):
        state, log[arm] = fit_readout(train, key)
        delta = (held[key] - state["center"]) / state["scale"] @ state["weights"] + state["bias"]
        models[arm] = probabilities(held, delta)
        with (Path(out) / (arm + ".npz")).open("xb") as file:
            np.savez_compressed(file, **state)
    totals, details, cases = [], [], []
    for arm, prob in models.items():
        summary, classes = metrics(prob, held["labels"], base.argmax(1))
        totals.append(dict(arm=arm, **summary))
        details.extend(dict(arm=arm, **row) for row in classes)
    for i, (record, label) in enumerate(zip(held["ids"], held["labels"])):
        row = dict(record=record, truth=NAMES[label])
        for arm, probs in models.items():
            row[f"{arm}_pred"] = NAMES[probs[i].argmax()]
            row.update({f"{arm}_{name}": probs[i, k] for k, name in enumerate(NAMES)})
        cases.append(row)
    save_csv(Path(out) / "metrics.csv", totals)
    save_csv(Path(out) / "class_metrics.csv", details)
    save_csv(Path(out) / "per_record.csv", cases)
    with (Path(out) / "optimizer.json").open("x", encoding="utf-8") as file:
        json.dump(log, file, indent=2)
