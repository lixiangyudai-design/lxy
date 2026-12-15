"""Package this completed run and queue read-only remote verification/archive."""
from pathlib import Path
import json,hashlib,shutil,zipfile,shlex,sys
sys.dont_write_bytecode=True
import torch
O=Path(__file__).resolve().parent;B=O.parent;R=O/'final_review'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def wj(p,x):
    with p.open('x',encoding='utf-8') as f:json.dump(x,f,indent=2,ensure_ascii=False)
canonical=O/'canonical_M111';canonical.mkdir(exist_ok=False)
refs={'anchor_terminal.pt':B/'route_decision_protected_control_stable_run_20261114/run/B_COMMON_DIRECTION/terminal.pt',
 'anchor_safe_scale.json':B/'route_guard_evidence_audit_20261114/train_only_scale_receipt.json',
 'RAW_terminal.pt':B/'route_score_cls_matched_screen_20261115/run/SCORES_PLUS_CLS/terminal_raw.pt',
 'R2_terminal0200.pt':B/'route_l2d_candidate_conditioned_screen_20261115/run/R2_terminal0200.pt',
 'split_locked.json':B/'trust4conflict_prior_anchor_repair_20261114/split_locked.json'}
for name,p in refs.items():
    shutil.copyfile(p,canonical/name);assert sha(p)==sha(canonical/name)
wj(canonical/'copy_manifest.json',{name:dict(source=str(p),SHA256=sha(p)) for name,p in refs.items()})
params={}
for name in ['anchor_terminal.pt','RAW_terminal.pt','R2_terminal0200.pt']:
    s=torch.load(canonical/name,map_location='cpu',weights_only=True)['state_dict']
    params[name]={k:v.numel() for k,v in s.items()};params[name]['TOTAL']=sum(v.numel() for v in s.values())
total=sum(s['TOTAL'] for s in params.values());assert total==115
wj(R/'complete_M3_parameter_accounting.json',dict(state_tensor_parameters=params,total_neural_parameters=total,
    historically_optimized_parameters=27,frozen_hidden_parameters=88,score_projection_coefficients=80,CLS_projection_coefficients=12288,
    projection_coefficients_are_not_trainable=True,EI_and_MSRA_parameters_excluded=True,
    end_to_end_FPS='UNKNOWN',end_to_end_inference_peak_memory='UNKNOWN',GPU_rental_price='UNKNOWN',GPU_rental_cost='UNKNOWN'))
with (R/'参数与资源核算.md').open('x',encoding='utf-8') as f:
    f.write('''# 完整第三模块参数及资源核算

从保存的三个state_dict实际计数：锚点97个参数（隐藏层88、输出层9），候选生成头9，动作选择头9，合计115个神经网络参数。其中隐藏层88个固定，历史各阶段分别拟合9个、合计27个；不能把整个第三模块说成只有末端9个参数。

此外有固定分数投影80个系数、CLS投影12,288个系数，以及标准化统计、安全缩放系数等；这些参与存储与推理但不是训练参数。该计数不包含原EI及MSRA参数。

成功GPU导出187.828秒只是本次冻结上游导出耗时，不含MSRA历史训练，也不代表完整方案训练耗时。此前失败尝试的完整GPU占用时长未精确记录，故总GPU计费时长UNKNOWN。小头新增671次接受更新，成功CPU计算11.340秒。

端到端FPS、部署峰值显存、GPU单价及实际租用费用本次未测量，均为UNKNOWN；不得用小头CPU执行秒数或缓存导出显存替代完整推理资源指标。原有模型和缓存没有删除，服务器没有关机。
''')
# Regenerate this run's new delivery manifest after final packaging inputs are added.
manifest=R/'SHA256SUMS.txt'
manifest.write_text(''.join(sha(p)+'  '+p.relative_to(O).as_posix()+'\n' for p in sorted(O.rglob('*')) if p.is_file() and p!=manifest),encoding='utf-8')
bundle=B/'ei_current_three_module_factorial_batchfixed_20261116_delivery.zip'
with zipfile.ZipFile(bundle,'x',compression=zipfile.ZIP_DEFLATED) as z:
    for p in sorted(O.rglob('*')):
        if p.is_file():z.write(p,p.relative_to(O))
bridge=B/'ei_current_three_module_ablation_execution_20261116'
server='/root/autodl-tmp/ei_reproduction_20261017/code'
remote=server+'/reproduction/ei_current_three_module_factorial_batchfixed_20261116'
code="""from pathlib import Path
import json,hashlib,subprocess
root=Path('/root/autodl-tmp/ei_reproduction_20261017/code')
src=root/'reproduction/ei_current_three_module_ablation_sdpa_fixed_20261116/export_protocol.json'
d=json.loads(src.read_text());checks=[]
for name,h in d['source_hashes'].items():
 p=Path(name);q=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(8*1024*1024):q.update(b)
 checks.append(dict(path=name,SHA256=q.hexdigest(),unchanged=q.hexdigest()==h))
assert all(t['unchanged'] for t in checks)
out=root/'reproduction/ei_current_three_module_factorial_batchfixed_20261116'
out.mkdir(exist_ok=False)
gpu=subprocess.run(['nvidia-smi','--query-gpu=name,memory.used,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True)
r=dict(state='POST_RUN_ORIGINAL_INPUTS_UNCHANGED',checks=checks,GPU=gpu.stdout.strip(),GPU_query_exit=gpu.returncode,no_new_training=True)
with (out/'server_final_source_verification.json').open('x') as f:json.dump(r,f,indent=2)
print(json.dumps(r))
"""
def queue(name,x):wj(bridge/'commands'/name,x)
queue('0028_final_server_input_verification.json',dict(op='exec',command='/root/miniconda3/bin/python -c '+shlex.quote(code),timeout=120))
queue('0029_upload_delivery_bundle.json',dict(op='put',local=str(bundle),remote=remote+'/delivery_bundle.zip'))
queue('0030_upload_final_report.json',dict(op='put',local=str(R/'当前三模块八组合消融报告.md'),remote=remote+'/ablation_report_zh.md'))
queue('0031_upload_complete_metrics.json',dict(op='put',local=str(O/'complete_metrics.csv'),remote=remote+'/complete_metrics.csv'))
queue('0032_download_server_final_verification.json',dict(op='get',remote=remote+'/server_final_source_verification.json',local=str(R/'server_final_source_verification.json')))
wj(R/'delivery_queued.json',dict(bundle=str(bundle),SHA256=sha(bundle),server_directory=remote,server_verification_pending=True))
print(json.dumps(dict(bundle=str(bundle),bytes=bundle.stat().st_size,SHA256=sha(bundle),queued_commands=5)))
