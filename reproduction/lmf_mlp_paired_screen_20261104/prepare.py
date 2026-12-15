from pathlib import Path
import ast,hashlib,json
H=Path(__file__).resolve().parent;P=H.parent/'lmf_integration_zero_train_20261104';REMOTE='/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
with (H/'bimodal_lmf.py').open('xb') as f:f.write((P/'bimodal_lmf.py').read_bytes())
manifest=json.loads((P/'input_manifest.json').read_text(encoding='utf-8-sig'))
for n in ['paired_train_CLS.npz','paired_val_CLS.npz','baseline_reproduction.npz','completed.json','feature_provenance.json','frozen_state_check.json']:
 manifest[REMOTE+'lmf_integration_zero_train_20261104/'+n]=sha(P/'verified_download'/n)
save('input_manifest.json',manifest)
save('run_config.json',dict(seed=0,groups=['LMF','MLP'],max_updates_per_group=1470,validation_steps=list(range(0,1471,147)),batch_size=8,
 class_order=['no_amd','dry_amd','pcv','wet_amd'],parameter_counts={'LMF':24616,'MLP':24660},rank=4,MLP_hidden=16,
 feature_directory=REMOTE+'lmf_integration_zero_train_20261104',loss='CE(new_head_logits,y) only; no original EI losses or additional objectives',
 optimizer={'optimizer':'SGD','lr':0.001,'momentum':0.95,'weight_decay':0.0001,'lr_schedule':'CosineWithWarmup','schedule_params':{'warmup_epochs':1,'total_epochs':10,'eta_min':1e-7},'inter_val':147},
 schedule_note='Fixed147-step warmup then cosine over this1470-step head-only budget. Explicitly differs from original7350-total schedule; not chosen using new validation outcomes.',
 sampling='Same official1168 balanced rows,292/class, seed0 shuffle independently recreated for each group; identical ordered batch indices verified by SHA',
 initialization='Existing rank4 LMF and hidden16 MLP initializers, seed0. New random classifiers do not reproduce original baseline at step0.',
 precision='Cached postnorm FP32 features from audited BF16 backbone; both new heads and losses trainedFP32 without autocast',
 checkpoint_selection='Maximum unrounded softmax valmAP among0,147,...1470; earliest step on exact tie. Final1470 separately reported. No per-group metric switching.',
 baseline_protection={'correct_min':70,'mAP':'strictly above exact mean baseline','mS2':'at least exact mean baseline','Macro_F1':'at least exact mean baseline','class_recalls':'each at least exact mean baseline (100/80/85/84.21052631578947%)'},
 structure_test={'mAP':'LMF selected mAP strictly above MLP selected mAP','correct':'LMF selected correct at least MLP selected correct'},
 limitations=['TRAIN features are task-fitted, not OOF','79development records repeatedly used; no independent generalization','seed0only, no significance or seed variance','new readout can lose original EI correct predictions','fixed bounded screen does not prove convergence'],
 no_Test=True,no_backbone_forward=True,no_extra_seeds=True,no_search=True,no_extension=True,keep_server_on=True))
save('launch_review.json',dict(serial_root_only=True,source_review='Reuse pinned paired610/79 caches; SHA and official annotations checked. Current original EI/base/MSRA/source files protected before/after. No original model instantiated.',
 logic_review='Only new LMF or MLP is in optimizer. Same batches, FP32, objective, LR, updates and valmAP selection; group order serialLMF thenMLP. Head parameter-count difference44 reported. No residual or probability fusion.',
 unverified_information_review='Single exploration, not OOF, not patient-independent. Neither training start nor nonzero gradients proves benefit. All validation timepoints and correct/new-error cases disclosed; no budget extension on failure.',
 fixed_before_execution=True,scope='One controlled LMF versus matchedMLP experiment; two groups required to distinguish multiplicative structure from extra parameters'))
for p in H.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
print(json.dumps({'state':'PREPARED','directory':str(H),'syntax':'PASS'}))
