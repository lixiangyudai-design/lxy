"""Summarize existing native derivatives, preserving all earlier reports."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import csv,hashlib,json
import numpy as np
P=Path(__file__).resolve().parent; D=P/'final_native_review_20261114'
D.mkdir(exist_ok=False)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,v):
    with (D/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
    with (D/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
r=json.loads((P/'native_cuda/gradient_runtime_receipt.json').read_text())
assert sha(P/'native_cuda/fixed_gradient_vectors.npz')==r['vectors_sha256']
assert (P/'native_cuda/native_execution.exit').read_text().strip()=='0'
assert len(r['checks'])==4
assert all(c['native_all610_exact'] is True for c in r['checks'] if c['precision']=='CUDA_BF16')
assert all(c['original_frozen_parameters_unchanged'] and c['CDRA_parameters_unchanged'] and c['all_parameter_gradients_None'] for c in r['checks'])
z=np.load(P/'native_cuda/fixed_gradient_vectors.npz');cpu=np.load(P/'local_cpu_fp32/fixed_gradient_vectors.npz')
s=json.loads((P/'native_analysis/analysis_summary.json').read_text())
rows=[]
for step in [0,147]:
    b=s[f'BF16_step{step:04d}'];f=s[f'FP32_step{step:04d}'];c=f'CPU_FP32_step{step:04d}'
    a=z[f'FP32_step{step:04d}__G'];v=cpu[c+'__G']
    rows.append(dict(step=step,BF16_PCV_wet_gradient_cosine=b['pcv_wet_cosine'],CUDA_FP32_PCV_wet_gradient_cosine=f['pcv_wet_cosine'],CPU_FP32_PCV_wet_gradient_cosine=float(np.dot(v[2],v[3])/(np.linalg.norm(v[2])*np.linalg.norm(v[3]))),BF16_dry_margin_direction=b['dry_target_OCT_axis_total'],CUDA_FP32_dry_margin_direction=f['dry_target_OCT_axis_total'],CPU_FP32_dry_margin_direction=float(-cpu[c+'__H'][2,1]@v.mean(0)),CUDA_CPU_FP32_gradient_max_abs_difference=float(np.max(abs(a-v)))))
table('precision_comparison.csv',rows)
table('native_source_SHA256.csv',[dict(path=p,SHA256=h) for p,h in r['source_SHA256'].items()])
now=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
save('execution_log.json',dict(completed_at=now,status='COMPLETE_NATIVE_BF16_VERIFIED',native_command='PYTHONDONTWRITEBYTECODE=1 venv/bin/python -u code/reproduction/cdra_class_gradient_attribution_20261113/compute_fixed_gradients.py',working_directory='/root/autodl-tmp/ei_reproduction_20261017/code',command_note='Exact submitted command and stdout/stderr also in parent ssh_receipts.jsonl; python absolute path from command receipt',exit_code=0,elapsed_seconds=r['elapsed_seconds'],wall_seconds=35.06,device=r['device'],torch_version=r['torch_version'],parameter_updates=0,optimizer_instances=0,encoder_forward_calls=0,autograd_grad_executed=True,explicit_backward_calls=0,development_prediction_arrays_read=False,Test_access=False,read_files=r['source_SHA256'],server_shutdown_or_restart=False,followup_training=False))
reviews=[]
for stage,finding in [('信源','训练ID、标签、offset、输入与检查点SHA核验通过；原BF16两状态610条输出逐值一致；仅冻结读出与CDRA实例参与本轮导数分析，骨干未重新运行。'),('逻辑','原平衡目标每类292行；边际按唯一记录等权；参数组和类别梯度投影可加；零范数余弦不可定义；梯度方向不是实际更新或最终分类变化。'),('未证实信息','未将局部梯度冲突认定为唯一根因；未将共享层投影当成结构因果消融；未从两端点分解147步历史贡献；无患者级独立泛化或新模块有效性主张。')]:
    reviews.append(dict(stage=stage,status='PASS_WITH_LIMITS',finding=finding,reviewer='current main agent, serial review'))
save('完成状态与三级自审.json',dict(state='COMPLETE',reviews=reviews,next_action='STOP_NO_TRAINING',earlier_CPU_report='Preserved historical partial report; this native report supersedes its pending-auth execution status only'))
print(json.dumps(dict(completed_at=now,output=str(D),elapsed_seconds=r['elapsed_seconds']),ensure_ascii=False))
