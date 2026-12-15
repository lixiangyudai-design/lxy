"""Independent NumPy recount and integrity audit, not a model/gradient test."""
from pathlib import Path
import csv, datetime, hashlib, json, sys
import numpy as np

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
summary=load(OUT/'audit_summary.json')
inputs=list(csv.DictReader((OUT/'input_SHA256.csv').open(encoding='utf-8-sig',newline='')))
for row in inputs:assert digest(Path(row['path']))==row['sha256_before']==row['sha256_after']
trace_path=ROOT/'reproduction/msra_scale_condition_control_20261031/verified_download/A_MSRA/training_batch_trace.json'
trace=load(trace_path)
total=dict(anchors=0,no_same_class_other_row=0,no_distinct_record_positive=0,
    only_duplicate_positives=0,directed_positive_edges=0,directed_duplicate_positive_edges=0,
    duplicate_rows=0,duplicate_batches=0,batches=len(trace))
no_negative_batches=0
for b in trace:
    ids=np.array(b['ids']);labels=np.array(b['labels']);n=len(ids)
    positive=(labels[:,None]==labels[None,:]) & ~np.eye(n,dtype=bool)
    distinct=positive & (ids[:,None]!=ids[None,:])
    total['anchors']+=n
    total['no_same_class_other_row']+=int((~positive.any(1)).sum())
    total['no_distinct_record_positive']+=int((~distinct.any(1)).sum())
    total['only_duplicate_positives']+=int((positive.any(1) & ~distinct.any(1)).sum())
    total['directed_positive_edges']+=int(positive.sum())
    total['directed_duplicate_positive_edges']+=int((positive & ~distinct).sum())
    total['duplicate_rows']+=n-len(set(ids))
    total['duplicate_batches']+=n!=len(set(ids))
    no_negative_batches+=len(set(labels))==1
for k,v in total.items():assert summary['pair_summary'][k]==v,(k,v)
assert total['anchors']-total['no_distinct_record_positive']==1019
for split in ['train','val']:
    cp=ROOT/f'reproduction/ei_oct_multi_instance_zero_train_20261025/layout_consistent_run/{split}_per_OCT_CLS.npz'
    with np.load(cp,allow_pickle=False) as z:
        assert z['features'].ndim==2 and z['features'].shape[1]==768
        assert len(z['ids'])==len(z['labels'])
        assert np.array_equal(np.diff(z['offsets']),z['candidate_counts'])
for r in csv.DictReader((OUT/'official_reference_sources.csv').open(encoding='utf-8-sig',newline='')):
    assert digest(Path(r['saved_as']))==r['sha256']
report=(OUT/'监督对比约束与MSRA原分类路径适配审查.md').read_text(encoding='utf-8')
assert 'NOT_RUN' in report and '不批准直接训练' in report
assert all(v==0 for v in summary['scope'].values())
additional=[]
for rel in [
 'reproduction/ei_oct_deep_evidence_audit_20261025/EI多OCT均值池化深层瓶颈审计报告.md',
 'reproduction/ei_next_innovation_discovery_20261025/最终推荐与停止条件.md',
 'reproduction/msra_scale_condition_control_20261031/verified_download/verification/研究判断与未获收益原因边界.md',
 'reproduction/ei_oct_deep_evidence_audit_20261025/evidence_summary.json']:
    p=ROOT/rel
    additional.append(dict(path=str(p),sha256=digest(p),role='PREVIOUS_REPORT_READ_AS_CONTEXT_NOT_NEW_EFFICACY_PROOF'))
with (OUT/'context_report_SHA256.csv').open('x',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(additional[0]));writer.writeheader();writer.writerows(additional)
completion=dict(state='COMPLETED_READ_ONLY_AUDIT',time=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
    source_review=dict(status='PASS',pinned_official_commit=summary['official_reference_commit'],historical_input_hashes='PASS',
        no_new_server_checkpoint_tensor_verification=True),
    logic_review=dict(status='PASS',independent_numpy_pair_recount=total,
        no_negative_batches=no_negative_batches,
        distinctions=['autograd path versus observed nonzero gradient versus beneficial gradient',
                      'fixed parameter values versus gradients through operations',
                      'online CLS versus downstream graphless cache',
                      'training labels for supervised loss versus independent evaluation',
                      'two independent modality losses versus forced cross-modal alignment']),
    unverified_information_review=dict(status='PASS_WITH_EXPLICIT_UNKNOWN',
        SupCon_gradient_runtime='NOT_RUN',CE_SupCon_gradient_cosine='NOT_MEASURED',
        classification_benefit='UNKNOWN',patient_independence='UNKNOWN',time_and_memory='UNKNOWN',
        loss_weight_temperature_budget='NOT_FIXED',novelty='NOT_ESTABLISHED'),
    decision=summary['decision'],scope=summary['scope'],
    commands=[['audit',str(OUT/'audit_sources_and_pairs.py')],['independent_finalize',str(Path(__file__).resolve())]],
    stopped=True,no_followup_training_created=True)
with (OUT/'完成状态与自审.json').open('x',encoding='utf-8') as f:json.dump(completion,f,ensure_ascii=False,indent=2)
all_hashes=[f"{row['sha256_before']}  {row['path']}" for row in inputs]
all_hashes += [f"{row['sha256']}  {row['path']}" for row in additional]
for p in sorted(OUT.rglob('*')):
    if p.is_file() and p.name!='SHA256SUMS.txt':all_hashes.append(f'{digest(p)}  {p.relative_to(OUT)}')
with (OUT/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:f.write('\n'.join(all_hashes)+'\n')
print(json.dumps(dict(state=completion['state'],independent_recount_pass=True,
    no_negative_batches=no_negative_batches,scope=completion['scope'],output=str(OUT)),ensure_ascii=False))
