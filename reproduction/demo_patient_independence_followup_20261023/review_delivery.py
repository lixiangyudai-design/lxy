"""Serial source/logic/uncertainty review of metadata-only audit."""
from pathlib import Path
from datetime import datetime
import hashlib,json,csv
P=Path(__file__).resolve().parent
def read(n): return json.loads((P/n).read_text(encoding='utf8'))
def h(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(n):
    with (P/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
reviews=[]
L=read('local_audit.json');S=read('server_audit.json');R=read('raw_metadata_inspection.json')
for p,sha in L['read_SHA_manifest'].items(): assert h(p)==sha,p
for x in R['inventory']: assert h(x['path'])==x['sha256'],x['path']
assert L['summary']==S['summary']
for rel in ['datasplit/mapping_mmc-amd.json','datasplit/mmc-amd_train_balance/anno.txt','datasplit/mmc-amd_val/anno.txt']:
    local=[v for k,v in L['read_SHA_manifest'].items() if k.replace('\\','/').endswith(rel)]
    remote=[v for k,v in S['read_SHA_manifest'].items() if k.endswith(rel)]
    assert local==remote and len(local)==1
reviews.append(dict(stage='1_source',passed=True,time=datetime.now().astimezone().isoformat(),
    evidence='Rehashed all local source/config/train-val metadata inputs and six raw catalogues; local/server annotations, label mapping and cache metadata agree.',
    qualification='Server source rehash before final sync recorded separately. Global catalogues exist; no confirmed row-level crosswalk. No old report absence claim promoted to global absence.'))

coverage=rows('训练验证身份字段覆盖情况.csv');status=rows('交叉核查可执行性状态.csv')
assert len(coverage)==12
for r in coverage:
    n=610 if r['split']=='train' else 79
    assert int(r['unique_records'])==n
    assert int(r['verified_record_linkage'])+int(r['missing_or_unverified'])==n
    assert int(r['verified_record_linkage'])==(n if r['field']=='record_id' else 0)
assert all(x['overlap_count']=='UNKNOWN' and x['status']=='NOT_PERFORMED' for x in status[:3])
assert len(rows('local_record_identity_missing.csv'))==len(rows('server_record_identity_missing.csv'))==689
assert L['summary']['train']['class_unique']['dry_amd']==19 and L['summary']['train']['class_rows']['dry_amd']==292
report=(P/'数据独立性审计报告.md').read_text(encoding='utf8')
plan=(P/'后续独立评价预注册式设计草案.md').read_text(encoding='utf8')
assert '全局单列ID清单' in report and '未知，不是0' in report
assert '每折需从合规起点重新训练' in plan and '不能照搬' in plan
reviews.append(dict(stage='2_logic',passed=True,time=datetime.now().astimezone().isoformat(),
    evidence='Coverage denominators 610/79, 689 row-level missing-link records, 19-to-292 dry resampling and UNKNOWN patient/eye/visit checks verified.',
    qualification='Record/path nonoverlap does not prove patient nonoverlap. Do not zip unequal global lists. Proposed future fold models must exclude held-out patients in every fitted stage.'))

conclusion=read('final_conclusion.json')
assert not conclusion['verified_record_to_patient_mapping'] and not conclusion['patient_independent_generalization_supported']
assert conclusion['stop_after_audit'] and conclusion['no_training'] and conclusion['no_model_inference'] and conclusion['no_Test_assets']
for text in ['不能确认有泄漏，也不能确认无泄漏','未参与开发','不声称全电脑','未执行']:
    assert text in report,text
assert '没有联系' not in report # report uses exact scoped "未联系提供者" instead
reviews.append(dict(stage='3_unconfirmed_claims',passed=True,time=datetime.now().astimezone().isoformat(),
    evidence='Report separates direct metadata facts, possible filename/pairing explanations and unresolved identity. No new metric or causal claim. Future study remains a draft, no training command.',
    qualification='Public splitAP statement is not current EI verification; global ID counts are catalogue entries, not inferred current patient counts. Current 79 cases remain development data.'))
with (P/'三级串行自审.json').open('x',encoding='utf8') as f:json.dump({'reviews':reviews,'model_operations':False,'final_decision':'stop_wait_for_provider_mapping'},f,ensure_ascii=False,indent=2)
print(json.dumps({'reviews_passed':len(reviews),'decision':'stop_no_new_experiment'},ensure_ascii=False))
