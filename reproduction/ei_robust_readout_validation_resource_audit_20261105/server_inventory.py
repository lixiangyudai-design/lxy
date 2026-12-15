"""Bounded training-checkpoint metadata inventory. Standard library only."""
from pathlib import Path
import json,hashlib,datetime,time
H=Path(__file__).resolve().parent;ROOT=Path('/root/autodl-tmp/ei_reproduction_20261017');R=ROOT/'code/reproduction';start=time.monotonic()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def info(p,hash_it=False):
 d=dict(path=str(p),exists=p.is_file(),read_mode='stat_and_streaming_SHA256' if hash_it else 'stat_only')
 if d['exists']:
  d.update(bytes=p.stat().st_size,modified_unix=p.stat().st_mtime)
  if hash_it:d['sha256']=sha(p)
 return d
models=[]
for seed in [0,1,2]:
 for typ,config in [('EI','mmc_dinov2_b_ei_modal01_all_sgd_ft_448.json'),('CFP_task','mmc_dinov2_b_modal0_sgd_mor3_448.json'),('OCT_task','mmc_dinov2_b_modal1_sgd_mor3_448.json')]:
  p=ROOT/'out/mmc-amd_train_balance/Models/mmc-amd_val'/config/f'runs_{seed}/best_model.pkl'
  models.append(dict(model=typ,run_label=seed,actual_random_seed='requires_source_provenance; checkpoint not deserialized',**info(p,typ=='EI')))
for typ,rel in [('current_MSRA_adapter','msra_scale_condition_control_20261031/A_MSRA/endpoint147_adapter.pt'),('historical_full_MSRA_seed0','innovation_seed0_smsa_frozen_repair_20261019/outputs/mmc-amd_train_balance/Models/mmc-amd_val/fusion_seed0_smsa_patch.json/runs_0/best_model.pkl')]:models.append(dict(model=typ,run_label=0,**info(R/rel,True)))
# Directory names only, one known level. No arbitrary recursive checkpoint hunt.
names=sorted(p.name for p in R.iterdir() if p.is_dir() and any(t in p.name.lower() for t in ['msra','smsa']))
metadata=[];allowed={'seed','run_id','run','state','iterations','updates_per_arm','checkpoint','checkpoint_sha256','checkpoint_SHA256','best_iteration','best_step','selected_iteration','best_val_iteration','best_validation_iteration','selected_step','base_checkpoint','base_checkpoint_sha256','base_state_sha256','frozen_state_unchanged','source_inputs_unchanged','adapter_parameters_changed'}
targets=[R/'msra_scale_condition_control_20261031/protocol.json',R/'innovation_seed0_smsa_frozen_repair_20261019/screen/started.json',R/'innovation_seed0_smsa_frozen_repair_20261019/screen/completed.json',R/'innovation_seed0_smsa_frozen_repair_20261019/screen/initialization.json']
for name in names:
 if 'seed1' in name.lower() or 'seed2' in name.lower():targets += [R/name/'screen/started.json',R/name/'screen/completed.json']
for p in targets:
 d=info(p,True)
 if d['exists']:
  obj=json.loads(p.read_text());d['selected_training_metadata']={k:v for k,v in obj.items() if k in allowed};d['unselected_fields_not_exported']=True
 metadata.append(d)
result=dict(state='completed',time=datetime.datetime.now().astimezone().isoformat(),seconds=time.monotonic()-start,checkpoints=models,MSRA_SMSA_directory_names=names,training_metadata=metadata,
 scope='Only exact known train/val checkpoint paths and one-level MSRA/SMSA directory names. No checkpoint deserialization, cache/labels/images/Test reads; no torch import, GPU command, model forward or training.',
 checkpoint_sha_is_file_integrity_not_training_provenance=True,server_kept_on=True)
with (H/'server_inventory.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
