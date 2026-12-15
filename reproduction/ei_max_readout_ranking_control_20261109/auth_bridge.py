"""Authorized masked SSH bridge only; preserves pinned host verification."""
from pathlib import Path
H=Path(__file__).resolve().parent
prior=H.parent/'msra_spatial_uniform_control_20261031/connect_bridge_port24498.py'
code=prior.read_text(encoding='utf-8').replace('24498','33346')
code=code.replace('HERE=Path(__file__).resolve().parent',f'HERE=Path({str(prior.parent)!r})')
code=code.replace("ns['RECEIPTS']=HERE/'ssh_receipts.jsonl'",f"ns['RECEIPTS']=Path({str(H/'ssh_receipts.jsonl')!r})")
code=code.replace('EI 空间均匀权重对照：SSH认证','EI 最大值读出受控验证：SSH认证')
exec(compile(code,str(prior),'exec'),{'__file__':str(prior),'__name__':'__main__'})
