"""Separate arithmetic implementation; no training or model dependencies."""
from pathlib import Path
from collections import Counter
import csv, hashlib, json, time
import numpy as np

O=Path(__file__).resolve().parent
B=O.parent
t=time.perf_counter()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def savej(n,d):
    with (O/n).open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)

rr=rows(O/'action_supervision_per_record.csv')
assert len(rr)==610 and len({r['record_id'] for r in rr})==610
counts={}
for subset in ['fit488','internal122']:
    rs=[r for r in rr if r['subset']==subset]
    c=Counter()
    for r in rs:
        y=r['true_class']
        names=['no_amd','dry_amd','pcv','wet_amd']
        predictions=[]
        for tag in ['action0','action1','safe']:
            ls=[float(r[f'{tag}_logit_{s}']) for s in names]
            pred=names[max(range(4),key=ls.__getitem__)]
            assert pred==r[f'{tag}_pred']
            assert abs(sum(float(r[f'{tag}_prob_{s}']) for s in names)-1)<1e-14
            predictions.append(pred)
        b0=int(predictions[0]==y);b1=int(predictions[1]==y)
        assert b0==int(r['action0_correct']) and b1==int(r['action1_correct'])
        assert b1-b0==int(r['action_gain'])
        expected='1' if b1>b0 else '0' if b0>b1 else 'NO_UNIQUE_0_1_WINNER'
        assert r['target_action']==expected
        assert predictions[2]==predictions[0]
        c[b0,b1]+=1
    counts[subset]={str(k):v for k,v in sorted(c.items())}
    with np.load(B/f'route_score_cls_matched_screen_20261115/run/{subset}_predictions.npz',allow_pickle=False) as z:
        assert [r['record_id'] for r in rs]==z['record_ids'].tolist()
        assert [int(r['true_label']) for r in rs]==z['labels'].tolist()
        for tag,key in [('action0','PROTECTED_ANCHOR_logits'),('action1','SCORES_PLUS_CLS_RAW_logits'),('safe','SCORES_PLUS_CLS_SAFE_logits')]:
            exported=np.array([[float(r[f'{tag}_logit_{s}']) for s in names] for r in rs])
            assert np.array_equal(exported,z[key])
assert counts['fit488']=={'(0, 0)':25,'(0, 1)':12,'(1, 0)':14,'(1, 1)':437}
assert counts['internal122']=={'(0, 0)':5,'(0, 1)':6,'(1, 0)':6,'(1, 1)':105}

for r in rows(O/'action_outcome_by_class.csv'):
    rs=[s for s in rr if s['subset']==r['subset'] and s['true_class']==r['true_class']]
    assert len(rs)==int(r['n'])
    assert sum(int(s['action_gain'])==1 for s in rs)==int(r['adopt_helpful'])
    assert sum(int(s['action_gain'])==-1 for s in rs)==int(r['adopt_harmful'])

mf=rows(O/'source_manifest.csv')
for r in mf:assert digest(Path(r['path']))==r['SHA256_before']==r['SHA256_after']
supp=[]
for rel in ['route_preserved_gain_boundary_audit_20261115/results/protected_correct_records.csv',
            'tmf_relative_ranking_control_20261106/verification_and_review.json']:
    p=B/rel;h=digest(p);supp.append(dict(path=str(p),SHA256_before=h,SHA256_after=digest(p),unchanged=True,role='supplemental protected action coverage / prior loss evidence'))
    assert supp[-1]['SHA256_before']==supp[-1]['SHA256_after']
with (O/'supplemental_source_manifest.csv').open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(supp[0]));w.writeheader();w.writerows(supp)

cov=json.loads((O/'protected_action_coverage.json').read_text())
assert cov['fit488']['either_action_covers']==454 and cov['internal122']['either_action_covers']==111
assert not cov['uncovered']
assert digest(Path(cov['source']))==cov['source_SHA256']
savej('review_receipt.json',dict(
    state='PASS_SAVED_ACTION_LOSS_DATA_AUDIT',
    mode='serial second arithmetic implementation, not external independent research review',
    result_counts=counts,
    action_csv_raw_logits_exact_to_sources=True,
    IDs_labels_exact=True,classwise_counts_checked=True,
    input_hashes_unchanged=True,
    softmax_probability_rows_valid=True,
    source_qualified_not_OOF=True,
    protected_either_action_coverage={'fit488':454,'internal122':111},
    no_selector_implemented=True,original_author_code_executed=False,
    model_forward=0,autograd=0,optimizers=0,training_updates=0,
    no_DEV79=True,no_Test=True,
    verdict='Action supervision definable; selector generalization INCONCLUSIVE; no automatic training',
    elapsed_seconds=time.perf_counter()-t))
savej('literature_source_manifest.json',dict(
    paper_title='Learning to Defer to Multiple Experts: Consistent Surrogate Losses, Confidence Calibration, and Conformal Ensembles',
    year=2023,venue='AISTATS / PMLR206',
    paper='https://proceedings.mlr.press/v206/verma23a.html',
    pdf='https://proceedings.mlr.press/v206/verma23a/verma23a.pdf',
    checked_equations=[1,2,4,5,6,8,9],
    repository='https://github.com/rajevv/Multi_L2D',
    commit='3f2ad6bc93afdfd250faac21225f6b55074b6cf8',
    branch='AISTATS2023',
    source_paths=['lib/losses.py','CIFAR-10/main_increase_experts_prob.py'],
    retrieval='paper read with web tool; GitHub API/raw snapshots in sources, never executed',
    scope='one concrete representative L2D formulation, not all L2D literature'))

# Exclude the checksum file itself; include all other new files and every key input.
allfiles={p.resolve() for p in O.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'}
allfiles.update(Path(r['path']).resolve() for r in mf+supp)
with (O/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
    for p in sorted(allfiles,key=str):f.write(f'{digest(p)}  {p}\n')
print(json.dumps({'review':'PASS','counts':counts,'checksummed_files':len(allfiles),'report':str(O/'L2D动作选择损失与数据要求审查.md')},ensure_ascii=True))
