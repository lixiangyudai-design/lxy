from pathlib import Path
import json,hashlib
root=Path('/root/autodl-tmp/ei_reproduction_20261017/code')
expected=[('M1','reproduction/msra_scale_condition_control_20261031/protocol.json'),('M1','reproduction/msra_scale_condition_control_20261031/run_trial.py'),('M1','reproduction/msra_scale_condition_control_20261031/A_MSRA/completed.json'),('M2','reproduction/ei_oct_centered_median_live_verify_20261104/protocol.json'),('M2','reproduction/ei_oct_centered_median_live_verify_20261104/probe.py'),('M2','reproduction/ei_oct_centered_median_live_verify_20261104/completed.json'),('current8','reproduction/ei_current_three_module_ablation_sdpa_fixed_20261116/export_completed.json')]
items=[]
for phase,rel in expected:
 p=root/rel;r=dict(phase=phase,path=str(p),exists=p.is_file())
 if p.is_file():
  r['SHA256']=hashlib.sha256(p.read_bytes()).hexdigest()
  if p.suffix=='.json':
   d=json.loads(p.read_text());r['metadata']={k:d[k] for k in ['state','arm','seed','iterations','checkpoint_sha256','base_state_unchanged','source_inputs_unchanged','no_test','no_Test','no_DEV79','records','train_records','development79','parameter_updates'] if k in d}
 items.append(r)
print(json.dumps(dict(scope='Hash exact current-lineage source/protocol files; completion metadata whitelist only; no Test data/predictions or GPU',items=items,completion_receipt_names=[p.name for p in sorted((root/'reproduction/completed').glob('*.json'))])))
