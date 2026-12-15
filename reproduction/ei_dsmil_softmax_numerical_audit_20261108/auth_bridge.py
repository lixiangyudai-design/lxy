"""Authorized masked SSH reconnect; retain host pinning and task-local receipts."""
from pathlib import Path
H=Path(__file__).resolve().parent
prior=H.parent/'msra_spatial_uniform_control_20261031/connect_bridge_port24498.py'
code=prior.read_text(encoding='utf-8').replace('24498','33346')
code=code.replace('HERE=Path(__file__).resolve().parent',f'HERE=Path({str(prior.parent)!r})')
code=code.replace("ns['RECEIPTS']=HERE/'ssh_receipts.jsonl'",f"ns['RECEIPTS']=Path({str(H/'ssh_receipts.jsonl')!r})")
code=code.replace('EI 空间均匀权重对照：SSH认证','EI DSMIL数值定位：SSH认证')
exec(compile(code,str(prior),'exec'),{'__file__':str(prior),'__name__':'__main__'})
