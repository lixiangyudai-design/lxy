from pathlib import Path
import json, hashlib
H=Path(__file__).resolve().parent
O=H.parent/'ei_legacy_three_module_topcon_external_20261123'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(n,d):
    with (H/n).open('x',encoding='utf-8') as f:json.dump(d,f,indent=2)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
r=read(H/'split_receipt.json')
plan=read(O/'external_protocol.json')
routed=dict(mode='frozen representation, train new heads on TOPCON', source='fixed historical EI and M1 checkpoints',
  anchors='unchanged original EI INT and router, identical 448 pipeline', label_order=r['labels'],
  M1='historical MSRA on vs off, same frozen upstream',M2='sorted first OCT off; on mean CLS plus centered median of per-slice 11-logit deviations',
  M3='adapted trainable route anchor, CLS+score residual candidate and per-record adopt/keep action, use multi-label BCE and 11 independent sigmoid outputs; not original four-class weights',
  split=r['split'],threshold_selection='predefined grid 0.05 to 0.95 step 0.05 per label on validation, maximize F1; ties closest to .50 then smaller; no Test tuning',
  compare='all eight arms, shared frozen source and protocol. Report all 11 labels on untouched test patients.',
  feature_sha256=sha(H/'images.json'), patient_disjoint=True, across_source_cohorts_patient_identity='UNKNOWN')
save('experiment_protocol.json',routed)
plan.update(annotation_SHA256=r['dummy_annotation_sha256'],cohort_SHA256=r['cohort_sha256'],image_manifest_SHA256=r['images_sha256'])
save('external_protocol.json',plan)
src=(O/'export_external.py').read_text(encoding='utf-8')
for a,b in (('topcon_external','topcon_frozen_export'),('==229','==798'),(" and y==record['truth']"," and y=='no_amd'"),
            ("v['SHA256'] for p,v in image_hashes.items()","v['sha256'] for p,v in image_hashes.items()")):
    assert a in src,(a,b)
    src=src.replace(a,b)
compile(src,'export_external.py','exec')
with (H/'export_external.py').open('x',encoding='utf-8') as f:f.write(src)