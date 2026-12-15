"""Correct only this task's unpublished cost draft after checking the real training loop."""
from pathlib import Path
from datetime import datetime
import json,hashlib
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
trainer=(ROOT/'trainer.py').read_text(encoding='utf8')
optimizer=(ROOT/'nets/optimizer.py').read_text(encoding='utf8')
assert 'for epoch in range(200)' in trainer and "schedule_params['total_epochs'] * inter_val" in optimizer
e=json.loads((P/'collected_cost_evidence.json').read_text(encoding='utf8'))
old=e['cost_model']['historical_full_data_reference']['high_GPU_hours']
for d in e['stage_summary'].values():
    schedule_epochs=d.pop('existing_total_epochs',d.get('existing_schedule_total_epochs',50))
    d.pop('existing_update_cap_at_full_data',None)
    d.update(existing_schedule_total_epochs=schedule_epochs,schedule_total_steps_at_full_data=50*147,
        outer_loop_epochs=200,loader_batches_per_epoch=1168//8,hard_loop_update_limit_at_full_data=200*(1168//8))
    d['high_reference_seconds']=d['initial_validation_seconds']+d['validation_cycle_seconds_per_update_max']*d['hard_loop_update_limit_at_full_data']
high=sum(d['high_reference_seconds'] for d in e['stage_summary'].values())+sum(e['smaller_stage_seconds'].values())
e['cost_model']['historical_full_data_reference'].update(high_seconds=high,high_GPU_hours=high/3600)
e['cost_model']['schedule_length_50_epoch_reference_hours_not_training_cap']=old
e['cost_model']['high_assumption']='Actual Trainer200 loader epochs *146batches=29200update loop limit per CFP/OCT/EI, at slowest observed validation-cycle rate; same measured smaller-stage budgets. Scenario, not time upper bound.'
e['pre_delivery_correction']='50epochs only sets the LR schedule; Trainer.train outer loop is200 dataloader epochs, with patience10 early stop. Corrected before final reports; no historical input modified.'
(P/'collected_cost_evidence.json').write_text(json.dumps(e,ensure_ascii=False,indent=2),encoding='utf8')
reads=json.loads((P/'input_sha256.json').read_text(encoding='utf8'))
for q in [P/'collect_runtime_and_dependencies.py',P/'correct_unreviewed_cap_interpretation.py',ROOT/'trainer.py',ROOT/'nets/optimizer.py']:reads[str(q)]=sha(q)
(P/'input_sha256.json').write_text(json.dumps(reads,ensure_ascii=False,indent=2),encoding='utf8')
with (P/'cap_interpretation_correction.json').open('x',encoding='utf8') as f:
    json.dump(dict(time=datetime.now().astimezone().isoformat(),changed_only_current_unpublished_outputs=True,
        old_50schedule_reference_hours=old,corrected_200loop_scenario_hours=high/3600,
        schedule_length_updates=7350,actual_full_data_loop_updates=29200,
        stop_logic='no_improve>=10 OR outer range(200) exhausted; scheduler clamps LR after its total_steps',
        historical_files_modified=False),f,ensure_ascii=False,indent=2)
print(json.dumps({'middle_GPU_hours':e['cost_model']['historical_full_data_reference']['middle_GPU_hours'],'corrected_high_GPU_hours':high/3600},ensure_ascii=False))
