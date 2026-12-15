from pathlib import Path
import hashlib
import json
import numpy as np
here=Path(r'C:/Users/USER/Documents/MultiEYE/experiments/ei_reproduction_20261016/reproduction/module2_dual_oct_fixed_independent_readiness_20261128')
root=here.parent
project=root.parent
def j(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    result={}
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            rid,label=line.rsplit(maxsplit=1)
            assert result.get(rid,label)==label
            result[rid]=label
    return result
fit=project/'datasplit/mmc-amd_train_balance/anno.txt'
val=project/'datasplit/mmc-amd_val/anno.txt'
split=root/'ei_correction_calibration_protocol_20261118/split_execution.json'
entry=root/'module2_dual_oct_flip_only_entry_20261128'
legacy=root/'module2_oct_brightness_stability_20261128/protocol.json'
existing=j(entry/'live_entry_verified.json')
remote=j(entry/'verified_remote/completed.json')
assert existing["state"]=="VERIFIED" and remote["state"]=="PASS_LIVE_FROZEN_ENTRY"
assert sha(entry/"conflict_readout.py")==existing["readout_file_sha256"]
assert sha(entry/"verified_remote/live_entry_outputs.npz")==existing["input_sha256"]
members=j(split)
assert sha(split.parent/"split_locked.json")==members["original_split_SHA256"]
assert sha(split)==j(root/'ei_m3_calibration97_pair_build_20261123/server_results/precheck.json')["source_split_SHA256"]
fit_rows,val_rows=rows(fit),rows(val)
require={"upstream_ids":390,"calibration_ids":97,"development_ids":122,"quarantine_ids":1}
seen=set()
for key,n in require.items():
    role=set(members[key]);assert len(role)==n and role.isdisjoint(seen)
    seen.update(role)
assert seen==set(fit_rows) and len(val_rows)==79 and not seen.intersection(val_rows)
for role,key in (("upstream_unique","upstream_ids"),("calibration97","calibration_ids"),("development122","development_ids")):
    labels=rows(split.parent/"collections"/role/"anno.txt")
    assert set(labels)==set(members[key]) and all(fit_rows[rid]==label for rid,label in labels.items())
paths=lambda ids:{path for rid in ids for mod in rid.split(",") for path in mod.split()}
assert not paths(fit_rows)&paths(val_rows)
path=root/j(legacy)["source_caches"]["dev79"]["path"]
assert sha(path)==j(legacy)["source_caches"]["dev79"]["sha256"]
with np.load(path,allow_pickle=False) as f:
    assert set(f["ids"])==set(val_rows)
with np.load(entry/"verified_remote/live_entry_outputs.npz",allow_pickle=False) as f:
    assert f["calibration97_ids"].tolist()==members["calibration_ids"]
    assert f["development122_ids"].tolist()==members["development_ids"]
top_report=root/'ei_legacy_three_module_topcon_multilabel_20261123/TOPCON全部11标签泛化报告.md'
assert "PCV 不属于 TOPCON 标签" in top_report.read_text(encoding='utf-8-sig')
readiness=root/'ei_m3_confirmed_flip_independent_readiness_20261123/逐图确认版与新评价数据核查.md'
history=root/'ei_independent_holdout_eligibility_20261116/verified_followup/final_decision.json'
assert j(history)["original_EI_Test_runs_completed"]
apt=root/'ei_aptos_oct_biomarker_screen_20261118/APTOS申请与最小验证方案.md'
listed=[p.name for p in Path("D:/桌面文件/复现实验/数据集").iterdir() if p.is_dir()]
sha_paths=[fit,val,split,split.parent/"split_locked.json",path,entry/'conflict_readout.py',entry/'verified_remote/completed.json',
           entry/'live_entry_verified.json',entry/'locked_protocol.json',top_report,readiness,history,apt]
result=dict(status="STEP_2_NOT_RUN_NO_VERIFIED_UNUSED_COMPATIBLE_COHORT",
    local_data_root_subdirs=listed,mmc_known_non_test_unique_train=len(fit_rows),train_roles=require,
    original_development=len(val_rows),unallocated_train_records=len(set(fit_rows)-seen),
    history_of_MMC_formal_Test="previously evaluated, not read in current step",
    official_test_access=False,external_images_accessed=False,training=False,inference=False,
    patient_independence="UNKNOWN",qualification_scope="targeted project and local prepared assets, not a claim about all third-party datasets",
    candidate=dict(checkpoint_SHA256=remote["checkpoint_SHA256"],adapter_SHA256=remote["adapter_SHA256"],
                   module2_file_sha256=existing["readout_file_sha256"],new_thresholds=False),
    input_sha256={str(p):sha(p) for p in sha_paths})
with (here/'eligibility.json').open('x',encoding='utf-8') as f:
    json.dump(result,f,indent=2,ensure_ascii=False)
print(json.dumps({k:result[k] for k in ("status","local_data_root_subdirs","mmc_known_non_test_unique_train","train_roles","original_development","unallocated_train_records")},ensure_ascii=False,indent=2))
