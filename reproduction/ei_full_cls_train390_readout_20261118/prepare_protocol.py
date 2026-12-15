"""Freeze a single full-CLS versus score readout protocol before new fitting."""
from pathlib import Path
import json,hashlib
H=Path(__file__).resolve().parent
S=H.parent/'ei_correction_calibration_protocol_20261118'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
protocol=dict(date='2026-11-18',source='new390 original EI; no MSRA or correction module',
    checkpoint_SHA256='6d2c61ceaeadece3743fc4fd97eca78b909cb30c93878d438bf26fff7d213bee',
    state_SHA256='95796dd7addd00bc0148238f8a2e29d8a6c160f056a607decc4f9881854ea52d',
    source_split_SHA256=sha(S/'split_execution.json'),
    train_unique_annotation_SHA256=sha(S/'collections/upstream_unique/anno.txt'),
    calibration_cache_SHA256=sha(S/'verified_download/calibration97_outputs.npz'),
    fit_records=390,evaluate_records=97,fit_labels_from='upstream_unique only',
    class_order=['no_amd','dry_amd','pcv','wet_amd'],
    conditions=['original_mean_reference','SCORE8_RIDGE','FULL_CLS1536_RIDGE'],
    features='same anchored stage1, per-image postnorm CLS, original all-OCT mean and native heads/router; eval transforms only',
    score_input='concatenate CFP and OCT_mean logits, 8D',
    cls_input='concatenate CFP and OCT_mean CLS, 1536D; no PCA or feature selection',
    normalization='coordinate mean and population standard deviation from 390 fitting records only',
    objective='sum squared error to four-class one-hot targets + 1.0 * squared Frobenius norm of W; free intercept',
    algorithm='closed-form ridge; alpha=1.0 unchanged from prior diagnostic; no optimizer or iterative budget',
    weighting='equal unique records, no resampling or added class weights',
    parameter_counts={'SCORE8_RIDGE':36,'FULL_CLS1536_RIDGE':6148},
    matching_limit='same loss, regularizer, normalization rule and data, but different supervised capacity; not a capacity-matched causal information test',
    checkpoints='one closed-form solution per condition; no intermediate selection',
    metrics='existing single_label_metrics.evaluate, Softmax exactly once on scores',
    protocol_role='readout feasibility diagnostic, not a new module or independent validation',
    decision='no deployment candidate if original correct count, mAP, Macro-F1 or any class recall is harmed; no search if failed',
    statistical_limit='97 repeatedly inspected calibration; only 3 dry; patient independence UNKNOWN',
    forbidden=['122 development arrays or model runs','Test','old488 feature mixing','original-model updates','PCA','hyperparameter search'],
    storage='/root/ei_full_cls_train390_readout_20261118; system disk only')
with (H/'protocol_locked.json').open('x',encoding='utf-8') as f:json.dump(protocol,f,ensure_ascii=False,indent=2)
print(json.dumps(protocol,ensure_ascii=True))
