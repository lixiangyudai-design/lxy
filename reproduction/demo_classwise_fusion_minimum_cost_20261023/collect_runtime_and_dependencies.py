"""Read selected training-only logs and source. No scans, models, GPU, or Test access."""
from pathlib import Path
from datetime import datetime
import csv,json,hashlib,statistics

P=Path(__file__).resolve().parent;R=P.parents[1];REP=R/'reproduction';READS={}
EVID=[];GIB=1024**3
def sha(p):
    p=Path(p);v=hashlib.sha256(p.read_bytes()).hexdigest();READS[str(p)]=v;return v
def js(p):sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def txt(p):sha(p);return Path(p).read_text(encoding='utf-8-sig')
def save(n,d):
    with (P/n).open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
def cs(n,rs):
    with (P/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def dt(s):return datetime.fromisoformat(s)
def evidence(stage,seconds,path,method,updates='UNKNOWN',qualification=''):
    EVID.append(dict(stage=stage,observed_seconds=seconds,observed_GPU_hours=seconds/3600,
        updates=updates,source=str(path),source_sha256=READS.get(str(path),'see input manifest'),method=method,qualification=qualification))
def interval(stage,startpath,endpath,updates,qualification):
    start=js(startpath);end=js(endpath);seconds=(dt(end['time'])-dt(start['time'])).total_seconds()
    assert seconds>0
    evidence(stage,seconds,endpath,'ISO timestamp difference: '+str(startpath)+' -> '+str(endpath),updates,qualification)
    return seconds

sha(__file__)
# Fixed, documented input allowlist only; do not expand project filename or image searches.
source_names=['nets/models.py','nets/base_net.py','nets/ei_fusion.py','nets/processor.py','nets/optimizer.py','trainer.py',
 'reproduction/smsa_patch_adapter.py','reproduction/smsa_frozen_repair.py','reproduction/smsa_frozen_seed0_20261019.py',
 'reproduction/demo_bimodal_interface_20261021/bimodal_demo.py','reproduction/demo_paired_screen_20261022/screen.py',
 'reproduction/demo_gate_readout_adaptation_20261022/experiment.py','reproduction/demo_gate_readout_adaptation_20261022/adaptation.py']
code={name:txt(R/name) for name in source_names}
assert 'param.requires_grad = False' in code['nets/base_net.py']
assert 'model.requires_grad_(False)' in code['reproduction/smsa_frozen_repair.py']
assert "p.requires_grad == n.startswith('smsa_adapters.')" in code['reproduction/smsa_frozen_repair.py']
assert "D2=('reduce.0.weight','reduce.0.bias','gate_q.weight','gate_k.weight')" in code['reproduction/demo_gate_readout_adaptation_20261022/adaptation.py']

base=REP/'remote_logs/completed_artifacts'
stages=[('CFP_MoR','mmc_dinov2_b_modal0_sgd_mor3_448.json'),('OCT_MoR','mmc_dinov2_b_modal1_sgd_mor3_448.json'),('EI_fusion','mmc_dinov2_b_ei_modal01_all_sgd_ft_448.json')]
stage_summary={}
for stage,name in stages:
    path=base/'out/mmc-amd_train_balance/Models/mmc-amd_val'/name/'runs_0/log.csv';sha(path)
    with path.open(encoding='utf8',newline='') as f:rows=list(csv.DictReader(f))
    assert 'total_time' in rows[0] and all('test' not in k.lower() for k in rows[0])
    times=[float(x['total_time']) for x in rows];assert all(b>=a for a,b in zip(times,times[1:]))
    validations=[(int(x['iteration']),float(x['total_time'])) for x in rows if x['valid/ap']!='']
    rates=[(tb-ta)/(ib-ia) for (ia,ta),(ib,tb) in zip(validations,validations[1:]) if ib>ia]
    updates=int(rows[-1]['iteration']);seconds=times[-1]
    cfg=js(base/'code/runtime_configs'/name)
    cap_epochs=cfg['training_params']['schedule_params']['total_epochs']
    # Existing Trainer uses floor(N/batch)+1; no new fold or schedule selected.
    interval_steps=validations[1][0]-validations[0][0]
    assert interval_steps==147
    schedule_steps=cap_epochs*interval_steps
    assert 'for epoch in range(200)' in code['trainer.py']
    batches_per_epoch=1168//8  # exact historic balanced rows, divisible by batch8
    cap=200*batches_per_epoch  # actual loop bound, NOT scheduler total_steps
    stage_summary[stage]=dict(observed_updates=updates,total_time_seconds=seconds,initial_validation_seconds=validations[0][1],
        validation_cycle_seconds_per_update_min=min(rates),validation_cycle_seconds_per_update_median=statistics.median(rates),
        validation_cycle_seconds_per_update_max=max(rates),existing_schedule_total_epochs=cap_epochs,
        schedule_total_steps_at_full_data=schedule_steps,outer_loop_epochs=200,loader_batches_per_epoch=batches_per_epoch,
        hard_loop_update_limit_at_full_data=cap,
        low_reference_seconds=validations[0][1]+min(rates)*updates,
        high_reference_seconds=validations[0][1]+max(rates)*cap,
        precision='FP32' if stage!='EI_fusion' else 'BF16',
        limitation='Historical full-data training+validation cumulative time; not full launch overhead or prediction of new fold stopping time')
    evidence(stage,seconds,path,'last monotonic log.csv total_time; timer initialization verified in trainer.py',updates,
        'Train+validation with checkpoint/IO between logged rows; excludes model build and final unlogged save/launch overhead')

S=REP/'smsa_root_cause_preparation_20261019/frozen_verified_small/screen'
msra=interval('MSRA_frozen_adapter_run',S/'started.json',S/'completed.json',1470,
    'Complete1470-update formal interval, not only selected147 step; includes initialization/validation/save within receipt interval')
msra_complete=js(S/'completed.json')
msra_selected=js(S/'validation_step0147.json')
msra_selected_elapsed=(dt(msra_selected['time'])-dt(js(S/'started.json')['time'])).total_seconds()
evidence('MSRA_selected147_elapsed_not_retraining_budget',msra_selected_elapsed,S/'validation_step0147.json','selected validation timestamp minus started',147,
    'Historical best selected on79; do not use this retrospectively short interval as a future valid training budget')

D=REP/'demo_paired_screen_20261022/verified_download'
cache=interval('EI_MSRA_cache_plus_head_preflight',D/'prepare/started.json',D/'prepare/passed.json','689 records',
    'Includes cache extraction and short connectivity checks; pure extraction time not separately identified')
paired=interval('DeMo_plus_plain_paired_head_run',D/'run/started.json',D/'run/completed.json','1470 per arm',
    'Two heads interleaved; single DeMo-only time UNKNOWN; use whole paired run as a conservative observed proxy, do not divide by2')
G=REP/'demo_gate_readout_adaptation_20261022/verified_download'
pregate=interval('DeMo441_pregate_cache_plus_preflight',G/'prepare/started.json',G/'prepare/passed.json','610+79 records',
    'Groups/experts extraction with existingDeMo and smoke checks; no need to repeat old two failed readout arms in minimal future chain')
gate=interval('D2_gate_run_through_last_validation',G/'run/D2/initialization.json',G/'run/D2/validation_step1470.json',1470,
    'From D2 initialization receipt to final1470 validation; tiny subsequent final checkpoint save is not timed separately')
gate735=(dt(js(G/'run/D2/validation_step0735.json')['time'])-dt(js(G/'run/D2/initialization.json')['time'])).total_seconds()
evidence('D2_selected735_elapsed_not_retraining_budget',gate735,G/'run/D2/validation_step0735.json','selected validation timestamp minus D2 initialization',735,
    'Not a new fixed training budget; selected with old79 labels')

env=js(REP/'remote_logs/environment_checked.json')
mem={}
for stage,name in [('CFP_MoR','preflight_cfp_gpu.json'),('OCT_MoR','preflight_oct_gpu.json'),('EI_fusion','preflight_fusion_gpu.json')]:
    d=js(REP/'remote_logs'/name);mem[stage]=dict(peak_cuda_bytes=d['peak_cuda_bytes'],peak_cuda_GiB=d['peak_cuda_bytes']/GIB,
        label='historical preflight measured peak, future formal-fold peak UNKNOWN')
d=js(REP/'smsa_root_cause_preparation_20261019/frozen_preflight_passed.json')['batch8_memory_probe']
mem['MSRA']=dict(max_allocated_bytes=d['max_allocated_bytes'],max_reserved_bytes=d['max_reserved_bytes'],reserved_GiB=d['max_reserved_bytes']/GIB,label='historical repeated4-case batch8 short backward probe')
d=js(REP/'demo_bimodal_interface_20261021/real_verified_20261022/real_preflight/passed.json')['memory']
mem['DeMo']=dict(peak_allocated_bytes=d['peak_allocated_bytes'],peak_reserved_bytes=d['peak_reserved_bytes'],reserved_GiB=d['peak_reserved_bytes']/GIB,label='historical real preflight, not whole run maximum')
mem['D2']=dict(formal_peak='UNKNOWN',label='No separately verified long-run peak receipt used')

disk=js(base/'checkpoint_manifest.json')['checkpoint_locations_and_sizes']
one_seed=[x for x in disk if '/runs_0/' in x['path']]
assert len(one_seed)==3
checkpoint_known=sum(x['bytes'] for x in one_seed)
token_bytes=js(D/'prepare/passed.json')['cache_bytes']
disk_info=dict(known_three_checkpoint_bytes=checkpoint_known,token_cache_689_records_bytes=token_bytes,
    known_lower_bound_checkpoint_plus_token_bytes=checkpoint_known+token_bytes,
    known_lower_bound_GiB=(checkpoint_known+token_bytes)/GIB,
    MSRA_checkpoint_serialized_bytes='UNKNOWN',external_pretrain_disk='shared once; actual current allocation UNKNOWN',
    additional_checkpoint_logs_optimizer_tmp_bytes='UNKNOWN',
    new_raw_image_disk='shared existing immutable source; not rescanned or recounted',
    per_record_token_bytes=2*1025*768*4,
    pregate_cache_bytes=(G/'prepare/train_intermediates.npz').stat().st_size+(G/'prepare/val_intermediates.npz').stat().st_size)

old_audit=js(REP/'demo_classwise_fusion_feasibility_audit_20261023/source_audit_result.json')
prior_reason=txt(REP/'demo_classwise_fusion_feasibility_audit_20261023/prediction_source_audit.md')
error_summary=js(REP/'demo_EI_D2_parallel_error_mechanism_20261023/分析摘要.json')
old_fusion=js(REP/'demo_EI_D2_offline_parallel_fusion_20261023/筛选结论.json')
prior_cases=txt(REP/'demo_EI_D2_parallel_error_mechanism_20261023/并联融合错误机制分析报告.md')
head_protocol=js(REP/'demo_paired_screen_20261022/protocol.json')
gate_protocol=js(REP/'demo_gate_readout_adaptation_20261022/protocol.json')
base_ref=js(REP/'fusion_gradient_preparation_20261021/baseline_msra_reference.json')
assert base_ref['checkpoint_sha256']==msra_complete['checkpoint_sha256']==head_protocol['starting_checkpoint_sha256']

small=sum([msra,cache,paired,pregate,gate])
low=sum(x['low_reference_seconds'] for x in stage_summary.values())+small
middle=sum(x['total_time_seconds'] for x in stage_summary.values())+small
high=sum(x['high_reference_seconds'] for x in stage_summary.values())+small
model=dict(historical_full_data_reference=dict(low_seconds=low,middle_seconds=middle,high_seconds=high,
    low_GPU_hours=low/3600,middle_GPU_hours=middle/3600,high_GPU_hours=high/3600),
    low_assumption='Historical fastest complete validation-cycle rate * each historically observed update count, plus observed smaller-stage intervals; not a new chosen schedule',
    middle_assumption='Sum of actual historical full-data stage times including whole paired plain+DeMo proxy; excludes new holdout/inner selection and setup overhead',
    high_assumption='Actual Trainer200 loader epochs *146batches=29200update loop limit per CFP/OCT/EI, at slowest observed validation-cycle rate; same measured smaller-stage1470-update budgets. Scenario, not time upper bound. Scheduler50epochs is not a stop limit',
    honest_holdout_exact='UNKNOWN until heldout counts, inner selection, stage budgets and hardware fixed',
    OOF_exact='UNKNOWN; K not chosen; first-order sequential full-data reference = K * middle_GPU_hours + UNKNOWN overhead',
    GPU_hour_price='UNKNOWN',rent_formula='GPU_hours * actual_hourly_price_P + storage/idle charges UNKNOWN',
    fitting_CPU_time='UNKNOWN; no G0/C1 fit executed',
    general_caveat='Full689-record historical proxy, not a forecast of future folds; observed stopping points must not be reused as val-informed future selections')
cs('historical_runtime_evidence.csv',EVID)
save('collected_cost_evidence.json',dict(time=datetime.now().astimezone().isoformat(),gpu=env['gpu'],stage_summary=stage_summary,
    smaller_stage_seconds=dict(MSRA=msra,cache_and_preflight=cache,DeMo_plus_plain=paired,pregate_and_preflight=pregate,D2=gate),
    memory=mem,disk=disk_info,cost_model=model,prior_OOF_resource_gate=old_audit['state'],
    classes=dict(no_amd=155,dry_amd=19,pcv=144,wet_amd=292),validation_classes=dict(no_amd=20,dry_amd=20,pcv=20,wet_amd=19),
    independent_patient_counts='UNKNOWN',heldout_class_counts='UNKNOWN_UNASSIGNED',K='UNKNOWN_NOT_SELECTED',
    selection_chain=dict(single_modals='79 val; best validation mAP',EI='79val; selected441; full run1911',MSRA='79val; selected147; full run1470',
        DeMo='79val; selected441; full run1470',D2='79val; selected735; full run1470',fusion='same79 repeatedly used development'),
    no_training=True,no_inference=True,no_backward=True,no_Test=True,no_new_full_project_scan=True,no_raw_image_scan=True,no_server_connection=True))
save('input_sha256.json',READS)
print(json.dumps({'gpu':env['gpu'],'stages':stage_summary,'smaller_stages':dict(MSRA=msra,cache=cache,paired=paired,pregate=pregate,gate=gate),
    'cost_model':model,'memory':mem,'disk':disk_info},ensure_ascii=False,indent=2))
