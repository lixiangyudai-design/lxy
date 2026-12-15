"""Stage 1 only: source audit of existing caches. No model imports/forward/backward."""
from pathlib import Path
from datetime import datetime
from collections import Counter
import os,re,json,csv,hashlib
import numpy as np
import torch
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
G=ROOT/'reproduction/demo_gate_readout_adaptation_20261022';D=G/'verified_download'
E=ROOT/'reproduction/demo_paired_screen_20261022';V=E/'verified_download'
F=ROOT/'reproduction/demo_EI_D2_offline_parallel_fusion_20261023'
READS={}
def sha(p):
    p=Path(p);h=hashlib.sha256(p.read_bytes()).hexdigest();READS[str(p)]=h;return h
def js(p):sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def text(p):sha(p);return Path(p).read_text(encoding='utf-8-sig')
def npz(p):sha(p);return np.load(p,allow_pickle=False)
def pt(p):sha(p);return torch.load(p,map_location='cpu',weights_only=True)
def save(n,x):
    with (P/n).open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def cs(n,rows):
    with (P/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
sha(__file__)
existence=[dict(path=str(p),exists=p.exists(),is_directory=p.is_dir()) for p in [ROOT,G,E,F]]
assert all(x['is_directory'] for x in existence)

# Filename inventory only. Prune before descent so no Test/image assets are opened.
inventory=[];fold_names=[]
for current,dirs,files in os.walk(ROOT,topdown=True,followlinks=False):
    dirs[:]=[n for n in dirs if 'test' not in n.lower() and n.lower() not in ['imagedata','images','imgdata','.git','venv','node_modules','__pycache__'] and not (Path(current)/n).is_symlink() and (Path(current)/n)!=P]
    for name in files:
        if 'test' in name.lower():continue
        path=Path(current)/name;rel=str(path.relative_to(ROOT));low=rel.lower()
        if re.search(r'(^|[\\/_\-.])(oof|fold\d*|out.of.fold)([\\/_\-.]|$)',low):fold_names.append(rel)
        if path.suffix.lower() in ['.npz','.npy','.pt','.json','.jsonl','.csv','.md'] and (re.search(r'train|oof|fold|predict|score|cache',low)):
            inventory.append(dict(relative_path=rel,bytes=path.stat().st_size,content_read=False,
                search_clue='fold_named_candidate' if re.search(r'oof|fold',low) else 'training_or_cache_or_prediction_name_only',
                qualifies_as_OOF='NOT_ESTABLISHED_BY_NAME'))
cs('prediction_resource_name_inventory.csv',inventory)

export=js(D/'export_manifest.json');source=js(D/'audit/source_manifest.json');paired_source=js(V/'prepare/source_manifest.json')
for rel in ['experiment.py','protocol.json','prepare/train_intermediates.npz','prepare/val_intermediates.npz',
            'prepare/cache_manifest.json','run/D2/best_mAP.pt','run/D2/initialization.json','run/D2/training.jsonl']:
    assert sha(D/rel)==export[rel],rel
code=text(G/'experiment.py');assert sha(G/'experiment.py')==export['experiment.py']
screen=text(E/'screen.py')
assert sha(E/'screen.py')==next(h for p,h in source.items() if p.endswith('/demo_paired_screen_20261022/screen.py'))
smsa=text(ROOT/'reproduction/smsa_frozen_seed0_20261019.py')
headcode=text(ROOT/'reproduction/demo_bimodal_interface_20261021/bimodal_demo.py')
protocol=js(E/'protocol.json');adapt_protocol=js(G/'protocol.json')
base_ref=js(ROOT/'reproduction/fusion_gradient_preparation_20261021/baseline_msra_reference.json')
assert protocol['starting_checkpoint_sha256']==base_ref['checkpoint_sha256']
ck=pt(D/'run/D2/best_mAP.pt');assert ck['arm']=='D2' and ck['iteration']==735
oldhead=pt(V/'run/demo/best_head.pt');assert oldhead['iteration']==441
assert sha(V/'run/demo/best_head.pt')=='fba0351d5bde4084e15090ba0804192afbf936c773f521d7ba53d036c58bed8b'
init=js(D/'run/D2/initialization.json')
tr=npz(D/'prepare/train_intermediates.npz');va=npz(D/'prepare/val_intermediates.npz')
d2val=npz(D/'run/D2/validation_step0735.npz');d0val=npz(D/'run/D0/validation_step0000.npz')
ei=npz(V/'prepare/baseline_validation.npz');meta=pt(V/'cache/metadata.pt')
mapping=js(ROOT/'datasplit/mapping_mmc-amd.json')
assert mapping=={'no_amd':0,'dry_amd':1,'pcv':2,'wet_amd':3}
annos={}
for split,folder in [('train','mmc-amd_train_balance'),('val','mmc-amd_val')]:
    rows=[l.split('\t') for l in text(ROOT/'datasplit'/folder/'anno.txt').splitlines() if l.strip()]
    uq=dict(rows);annos[split]=uq
    z=tr if split=='train' else va
    assert len(set(z['ids'].tolist()))==len(z['ids']) and set(z['ids'])==set(uq)
    assert np.array_equal(z['ids'],np.array(meta[split]['ids'])) and np.array_equal(z['labels'],meta[split]['labels'].numpy())
    assert all(mapping[uq[str(i)]]==int(y) for i,y in zip(z['ids'],z['labels']))
assert not set(tr['ids'])&set(va['ids'])
assert np.array_equal(va['scores'],d0val['scores'])
assert all(np.array_equal(va['ids'],z['ids']) and np.array_equal(va['labels'],z['labels']) for z in [d2val,ei])
assert len(tr['ids'])==610 and len(va['ids'])==79
assert np.bincount(tr['labels'],minlength=4).tolist()==[155,19,144,292]
assert len(meta['balanced_index'])==1168

# Audit actual optimizer sample exposure up to the selected D2 step, not merely the word "train".
log=[json.loads(x) for x in text(D/'run/D2/training.jsonl').splitlines() if x.strip()]
assert [r['iteration'] for r in log]==list(range(1,1471))
seen=Counter();seen_first_epoch=set()
for row in log:
    ix=row['indices'];assert all(0<=i<610 for i in ix)
    assert [int(tr['labels'][i]) for i in ix]==row['labels']
    if row['iteration']<=735:seen.update(ix)
    if row['iteration']<=147:seen_first_epoch.update(ix)
assert set(seen)==set(range(610)) and len(seen_first_epoch)==610
exposure=[dict(record_id=str(tr['ids'][i]),class_name=next(k for k,v in mapping.items() if v==int(tr['labels'][i])),
    D2_updates_using_record_by_step735=seen[i],D2_record_held_out=False,
    EI_base_relation='same formal training collection; no held-out fold demonstrated',
    verified_patient_id='NOT_AVAILABLE',out_of_fold_eligible=False) for i in range(610)]
cs('D2_step735_training_record_exposure.csv',exposure)

resources=[
 dict(resource=str(D/'prepare/train_intermediates.npz'),model='original independent DeMo head441 (D0), not D2 step735',
    checkpoint_sha256=sha(V/'run/demo/best_head.pt'),split='train',n=610,score_shape=str(tr['scores'].shape),
    stored_kind='float32 logits plus groups/experts/gates/fused',alignment='IDs/labels agree with unique formal train and metadata.pt',
    training_exposure='Original head optimized on this training collection; not held out; D2 later also optimizes on these groups/experts',
    fold_id='MISSING',excluded_training_ID_manifest='MISSING',eligible=False,why='wrong requested checkpoint and in-sample outputs'),
 dict(resource=str(V/'cache/metadata.pt'),model='EI+MSRA frozen feature cache metadata',checkpoint_sha256=protocol['starting_checkpoint_sha256'],
    split='train_and_val_metadata',n=689,score_shape='NO CLASS SCORES',stored_kind='ids/labels/row_sha256; balanced_index',
    alignment='610 train IDs and 79 val IDs match annotations; class order verified',training_exposure='EI+MSRA fitted on the same formal training collection',
    fold_id='MISSING',excluded_training_ID_manifest='MISSING',eligible=False,why='metadata is not branch predictions and no OOF model provenance'),
 dict(resource='EI training logits accumulated transiently in screen.py:prepare; no baseline_training.npz save branch',model='accepted EI+MSRA',
    checkpoint_sha256=protocol['starting_checkpoint_sha256'],split='train',n=610,score_shape='NOT PERSISTED AS PREDICTION CACHE',stored_kind='token cache is features, not 4-class probabilities',
    alignment='training collection tied to610 records; no held-out model',training_exposure='same training collection; freezing/eval/deterministic extraction does not remove prior fitting',
    fold_id='MISSING',excluded_training_ID_manifest='MISSING',eligible=False,why='missing persisted train outputs; any same-checkpoint replay remains in-sample'),
 dict(resource=str(D/'run/D2/training.jsonl'),model='D2 training run whose selected checkpoint is735',checkpoint_sha256=sha(D/'run/D2/best_mAP.pt'),
    split='train',n=610,score_shape='NO PER-RECORD CLASS SCORES',stored_kind='iteration/indices/labels/lr/CE',alignment='all indices/labels resolve to original unique train cache',
    training_exposure='all610 records used by first147 updates, all still represented by735; verified actual indices',
    fold_id='MISSING',excluded_training_ID_manifest='MISSING',eligible=False,why='log is not predictions; selected D2 is in-sample for all610'),
 dict(resource=str(V/'prepare/baseline_validation.npz'),model='accepted EI+MSRA',checkpoint_sha256=protocol['starting_checkpoint_sha256'],
    split='val',n=79,score_shape=str(ei['scores'].shape),stored_kind='float32 logits',alignment='same79 IDs/labels as D2',
    training_exposure='development validation repeatedly used for selection; not a training-internal OOF fitting resource',
    fold_id='NOT_OOF',excluded_training_ID_manifest='MISSING',eligible=False,why='user prohibits fitting on these79 validation labels'),
 dict(resource=str(D/'run/D2/validation_step0735.npz'),model='D2 step735',checkpoint_sha256=sha(D/'run/D2/best_mAP.pt'),
    split='val',n=79,score_shape=str(d2val['scores'].shape),stored_kind='float32 logits',alignment='same79 IDs/labels as EI',
    training_exposure='highest mAP checkpoint selected using these79 labels; cannot repurpose as OOF train data',
    fold_id='NOT_OOF',excluded_training_ID_manifest='MISSING',eligible=False,why='validation-selected predictions; not eligible fitting data')]
cs('prediction_cache_eligibility.csv',resources)
schemas=[]
for name,z in [('DeMo441_train_intermediates',tr),('DeMo441_val_intermediates',va),('EI_val',ei),('D2_735_val',d2val)]:
    schemas.append(dict(name=name,fields={k:dict(shape=list(z[k].shape),dtype=str(z[k].dtype)) for k in z.files},
        contains_fold_metadata=any('fold' in k.lower() or 'heldout' in k.lower() for k in z.files)))
identity=js(ROOT/'reproduction/demo_patient_independence_followup_20261023/final_conclusion.json')
assert not identity['verified_record_to_patient_mapping']
save('source_audit_result.json',dict(time=datetime.now().astimezone().isoformat(),state='STOP_STAGE1_NO_ELIGIBLE_PAIRED_OOF',
    paths=existence,scan_scope='local project filenames with Test/image directories pruned; known sources/cache IDs/labels and D2 update log content verified',
    filename_candidates=len(inventory),fold_named_candidates=fold_names,schemas=schemas,
    train_unique=610,val_unique=79,balanced_rows=1168,train_class_unique=[155,19,144,292],
    D2_log_iterations=1470,D2_selected_step=735,D2_unique_records_used_by147=len(seen_first_epoch),
    D2_unique_records_used_by735=len(seen),D2_sample_uses_by735=sum(seen.values()),D2_exposure_min=min(seen.values()),D2_exposure_max=max(seen.values()),
    D2_checkpoint_sha256=sha(D/'run/D2/best_mAP.pt'),D0_checkpoint_sha256=sha(V/'run/demo/best_head.pt'),
    EI_checkpoint_sha256_recorded=protocol['starting_checkpoint_sha256'],EI_original_weight_rehashed_now=False,
    training_scores_present_are_D0_not_D2=True,no_paired_OOF_resource_verified=True,
    raw_images_rescanned=False,patient_independence_confirmed=False,
    local_only=True,server_current_inventory_verified=False,archives_unpacked=False,
    stage2_executed=False,stage3_executed=False,stage4_executed=False,weights_fit=False,
    no_validation_label_fitting=True,no_training=True,no_model_forward=True,no_Test=True))
save('input_sha256.json',READS)
print(json.dumps({'state':'STOP_STAGE1_NO_ELIGIBLE_PAIRED_OOF','fold_named_candidates':fold_names,'D2_records_used_by735':len(seen),
    'D2_uses_by735':sum(seen.values()),'exposure_min':min(seen.values()),'exposure_max':max(seen.values()),'train_cache_checkpoint':'D0_441_not_D2_735',
    'schemas':schemas},ensure_ascii=False,indent=2))
