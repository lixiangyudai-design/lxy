"""Correct reviewer assumption only; never rerun diagnostic computations or train."""
from pathlib import Path
import runpy
P=Path(__file__).resolve().parent
s=(P/'review_and_report.py').read_text(encoding='utf-8')
s=s.replace("if scale=='SAME_SAFE_K':assert", "if scale=='SAME_SAFE_K' and sub=='internal122':assert")
s=s.replace('safe_all_class_predictions_equal_anchor=True,','safe_internal_class_predictions_equal_anchor=True,safe_fit_REMOVE_SCORE_TERM_new_errors=1,')
s=s.replace('训练输出仍不是OOF；内部122条也被反复用于开发，上游模型见过610条。', '拟合集中，去掉分数项后沿用原安全k仍新增1例错误，正确数从451降至450，说明原安全系数不能自动保护改变后的分量结构；本轮未重新校准来消除此反例。训练输出仍不是OOF；内部122条也被反复用于开发，上游模型见过610条。')
s=s.replace('独立NumPy AP/AUC、混淆矩阵与Macro指标复算全部12个分组条件，误差≤1e-14；', '首版独立复核错误地要求所有集合的分量删除在安全k下类别不变，触发断言。实际仅内部三组均保持111例，拟合去分数项出现1例新增错误。原脚本及review_attempt1_failure.json保留；v2修正这个范围假设，不更改任何原数组、不重算干预、不训练。独立NumPy AP/AUC、混淆矩阵与Macro指标复算全部12个分组条件，误差≤1e-14；')
p=P/'review_and_report_v2.py'
with p.open('x',encoding='utf-8') as f:f.write(s)
runpy.run_path(str(p),run_name='__main__')
