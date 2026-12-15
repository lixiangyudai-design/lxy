"""Freeze four offline contrasts before calculating outcomes; no model creation."""
from pathlib import Path
import hashlib,json,datetime
import numpy as np
H=Path(__file__).resolve().parent; R=H.parent; ROOT=R.parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
paths={
 'CLS':R/'ei_oct_multi_instance_zero_train_20261025/layout_consistent_run/val_per_OCT_CLS.npz',
 'state':R/'ei_oct_deep_evidence_audit_20261025/readout_state.npz',
 'native':R/'ei_oct_deep_evidence_audit_20261025/native_val_components.npz',
 'components':R/'ei_ce_drift_component_diagnostic_20261101/verified_download/BASELINE_components.npz',
 'live':R/'ei_oct_centered_median_live_verify_20261104/verified_download/live_outputs.npz',
 'centered':R/'ei_oct_centered_median_offline_20261104/median_offline_outputs.npz',
 'metrics':R/'demo_metric_audit_20261022/single_label_metrics.py',
 'val_annotation':ROOT/'datasplit/mmc-amd_val/anno.txt'}
expected={'CLS':'e51606a7078c3002d72a89f15a29a852b416da10a42d20750c05f892c058cfcd','state':'82e0aae4d0ce79c53fbbcb8c837e195d73cc0a7e7adf622409af243f94f33b35','native':'3df09fd721e9b99bc0434c8b7ff7418a9f0d8bfb4a061c8a8369b1c87cc10d1b','components':'82d2e9bff6ac95076fbbad2bd6224bc5ab1d30966460e0642ad6e3775b0e9968','centered':'d01419d944aa501a2b26df246f4d1091afeb6f0a8237916f7f2676cb04503392'}
manifest={k:{'path':str(p),'sha256':sha(p)} for k,p in paths.items()}
for k,v in expected.items():assert manifest[k]['sha256']==v,k
a=load(paths['CLS']);n=load(paths['native']);c=load(paths['components']);l=load(paths['live']);ref=load(paths['centered']);s=load(paths['state'])
for z in [n,c,l,ref]:
 assert np.array_equal(z['ids'],a['ids']) and np.array_equal(z['labels'],a['labels'])
assert a['features'].shape==(134,768) and len(a['ids'])==len(set(a['ids']))==79
assert np.array_equal(np.diff(a['offsets']),a['candidate_counts'])
assert np.array_equal(n['mean_final'],a['mean_logits']) and np.array_equal(n['mean_final'],l['mean'])
assert np.array_equal(l['median'],ref['median'])
assert np.array_equal(c['score_0'],n['mean_cfp']) and np.array_equal(c['route'],n['mean_route'])
classes=['no_amd','dry_amd','pcv','wet_amd']; ann=[]
for line in paths['val_annotation'].read_text(encoding='utf-8-sig').splitlines():
 if line.strip():rid,label=line.rsplit('\t',1);ann.append((rid,classes.index(label)))
assert [x[0] for x in ann]==a['ids'].tolist() and np.array_equal([x[1] for x in ann],a['labels'])
protocol=dict(created=datetime.datetime.now().astimezone().isoformat(),conditions={
 'MEAN':'Original native BF16 OCT classifier on arithmetic CLS mean; frozen original mean-CLS route and CFP scores',
 'RAW_SCORE_MEDIAN':'d=median_i(o_i)-mean_i(o_i); OCT=original_native_mean_OCT+FP32(d)',
 'FEATURE_MEDIAN':'Coordinatewise median of cached CLS, original frozen OCT classifier only in original CUDA BF16 batch8. For K<=2 preserve original mean OCT scores, since median equals mean mathematically; no learned changes.',
 'CENTERED_SCORE_MEDIAN':'e_i=o_i-mean_classes(o_i); d=median_i(e_i)-mean_i(e_i); OCT=original_native_mean_OCT+FP32(d)'},
 fixed=['same79 records and class order','all original CFP scores','all original mean-CLS router weights','all original model and classifier parameters','no rerouting from median feature'],
 even_median='arithmetic average of both middle sorted values; never lower-middle torch.median',
 score_math='FP64 reductions and median; cast correction once toFP32; FP32 multiply-add fusion, matching current audited method',
 feature_math='FP32 cached CLS; sort and mean of central pair inFP32; original GPU BF16 F.linear classifier. Replay mean and single baseline exactly first. No encoder/model forward.',
 reason_native_replay='CPU full-precision head arithmetic does not exactly reproduce original BF16 logits; do not confound aggregation placement with numeric backend',
 stop_if=['source/ID/label/hash mismatch','native original single/mean replay not bitwise exact','current centered variant not bitwise equal previous live reference','any original input changes'],
 no_training=True,no_backbone_forward=True,no_images=True,no_Test=True,no_search=True,no_fitting=True,
 interpretation='These fixed contrasts explain previously proposed method, not a new selection or search. Report all outcomes and harms, even if simpler method matches or exceeds centered method. No independent generalization or novelty proof from79 reused records.')
save('fixed_protocol.json',protocol);save('input_manifest.json',manifest)
pack=dict(ids=a['ids'],labels=a['labels'],offsets=a['offsets'],counts=a['candidate_counts'],features=a['features'],cfp_cls=c['cls_0'],native_per_view_OCT_scores=l['native_per_view_OCT_scores'],centered_reference=l['median'])
pack.update({k:v for k,v in n.items() if k not in ['ids','labels']});pack.update({'weight_'+k:v for k,v in s.items()})
with (H/'input_pack.npz').open('xb') as f:np.savez_compressed(f,**pack)
save('preparation_receipt.json',dict(state='FIXED_BEFORE_COMPARISON',input_pack_sha256=sha(H/'input_pack.npz'),n=79,views=134,inputs_aligned=True,Test=False))
print(json.dumps({'state':'PREPARED','pack_sha256':sha(H/'input_pack.npz')},ensure_ascii=False))
