"""Copy frozen assets; replay TRAIN-source arrays exactly before any Test read."""
from pathlib import Path
import json,shutil,hashlib,sys,time
sys.dont_write_bytecode=True
import numpy as np
import torch
O=Path(__file__).resolve().parent;R=O.parent;S=R/'ei_current_three_module_factorial_batchfixed_20261116';READ={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def reg(p):READ[str(p)]=sha(p);return Path(p)
def rj(p):return json.loads(reg(p).read_text(encoding='utf-8-sig'))
def npz(p):
    with np.load(reg(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def wj(name,d):
    with (O/name).open('x',encoding='utf-8') as f:json.dump(d,f,indent=2,ensure_ascii=False,allow_nan=False)
def copy(p,d):
    assert not d.exists();shutil.copyfile(reg(p),d);assert sha(p)==sha(d)
start=time.perf_counter();torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.set_grad_enabled(False)
for name in ['route_residual.py','stable_route_kernel.py','matched_readout.py','selector.py','candidate_input.py','single_label_metrics.py']:copy(S/name,O/name)
(O/'bundles').mkdir(exist_ok=False)
for arm in ['M001','M101','M011','M111']:
    out=O/'bundles'/arm;out.mkdir()
    if arm!='M111':
        p=S/'readouts'/arm
        for st,key in [('anchor','anchor.pt'),('RAW','RAW.pt'),('selector','selector.pt')]:copy(p/st/'terminal.pt',out/key)
        copy(p/'anchor/safe_scale.json',out/'safe_scale.json');copy(p/'frozen_transforms.npz',out/'transforms.npz')
    else:
        p=S/'canonical_M111'
        for key,new in [('anchor_terminal.pt','anchor.pt'),('RAW_terminal.pt','RAW.pt'),('R2_terminal0200.pt','selector.pt'),('anchor_safe_scale.json','safe_scale.json')]:copy(p/key,out/new)
        tr=npz(R/'route_score_cls_matched_preparation_20261115/prepared/fixed_preprocessing_NOT_TRAINED_WEIGHTS.npz')
        se=npz(R/'route_l2d_candidate_conditioned_preparation_20261115/prepared/fixed_scaling_NOT_TRAINED_WEIGHTS.npz')
        tr.update(selector_mean=se['fit_mean'],selector_scale=se['fit_scale'])
        with (out/'transforms.npz').open('xb') as f:np.savez_compressed(f,**tr)
from frozen_readout import infer
d=R/'ei_current_three_module_ablation_sdpa_fixed_20261116/verified_download'
on=npz(d/'MSRA_ON_train610.npz');off=npz(d/'MSRA_OFF_train610.npz');sp=rj(R/'trust4conflict_prior_anchor_repair_20261114/split_locked.json')
parts=[np.array(sp['fit_indices']),np.array(sp['holdout_indices'])]
out,details=infer(on,off,parts);checks=[]
for sub,ix in zip(['fit488','internal122'],parts):
    ref=npz(S/f'{sub}_all8_predictions.npz');assert np.array_equal(ref['record_ids'],on['ids'][ix])
    for arm,z in out.items():
        diff=float(np.max(np.abs(z[ix]-ref[arm+'_logits'])));assert diff==0,(arm,sub,diff)
        checks.append(dict(subset=sub,arm=arm,records=len(ix),max_logits_difference=diff,exact=True))
# Export generic upstream gate selection before reading any Test annotation.
first_multi=np.flatnonzero(on['counts']>=3);blocks=[0]
if len(first_multi):blocks.append(int(first_multi[0])//8)
indices=np.unique(np.concatenate([np.arange(b*8,min((b+1)*8,610)) for b in sorted(set(blocks))]))
pins=rj(R/'ei_current_three_module_ablation_sdpa_fixed_20261116/source_pins.json');wj('source_pins.json',pins)
old=rj(R/'remote_logs/data_integrity_remote.json')
protocol=dict(state='FIXED_BEFORE_TEST_ANNOTATION_ACCESS',created=time.time(),authorization='User explicitly continued formal Test evaluation after history audit',
    hypotheses=['M111 versus M110','M111 versus M000'],all8_required=True,primary=['Macro-F1','Softmax mAP'],
    auxiliary=['mAUC','mS2','Macro Precision','Macro Recall','Accuracy','correct count','four-class AP/AUC/P/R/F1','confusion matrix'],
    all_pairwise_module_edges_reported=True,corrected_and_new_errors_reported=True,class_order=['no_amd','dry_amd','pcv','wet_amd'],
    evaluation='All8 terminals locked; report all, no checkpoint or method replacement based on Test scores',
    upstream='Original CUDA BF16 SDPA=1, batch8, all.eval, inference_mode, existing first-stage sorted-first OCT and second-stage mean/median',
    downstream='Original CPU torch2.12.1 FP32, frozen heads/transforms; one complete Test partition, no Test-derived normalization',
    history='Test previously evaluated on original EI runs0,1,2; current directly checked module lineage used dev79/fit488/internal122; not a never-evaluated confirmation set',
    patient_independence='UNKNOWN',new_training_updates=0,no_optimizer=True,no_search=True,no_followup_after_results=True,
    gpu_nonTest_gate_indices=indices.tolist(),nonTest_gate_source=str(d/'MSRA_ON_train610.npz'),
    expected_annotation_SHA256={k:v['sha256'] for k,v in old['manifests'].items()},
    original_training_input_pins=READ.copy(),input_dataset_choice='Original formal mmc-amd_test, no repartition',
    inference_resource_metrics='Report measured stage durations and GPU allocation; do not claim these equal deployment FPS or patient-level significance')
wj('protocol.json',protocol)
wj('readout_preflight_passed.json',dict(state='PASS_ALL8_EXACT_TRAIN_SOURCE_REPLAY',checks=checks,records=610,parameter_updates=0,Test_data_access=False,elapsed_seconds=time.perf_counter()-start))
wj('local_asset_manifest.json',{str(p.relative_to(O)):sha(p) for p in O.rglob('*') if p.is_file()})
print(json.dumps(dict(state='PASS_ALL8_FROZEN_READOUT',comparisons=len(checks),max_difference=0.,GPU_gate_records=len(indices),Test_access=False),indent=2))
