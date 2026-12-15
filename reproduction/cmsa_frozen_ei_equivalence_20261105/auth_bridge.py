"""Hidden authentication only after user restores a reachable authorized SSH endpoint."""
from pathlib import Path
import sys
H=Path(__file__).resolve().parent
port=int(sys.argv[1]);assert 1<=port<=65535
prior=H.parent/'msra_spatial_uniform_control_20261031/connect_bridge_port24498.py'
code=prior.read_text(encoding='utf-8').replace('24498',str(port))
code=code.replace('EI 空间均匀权重对照：SSH认证','EI CMSA冻结等价性核验：SSH认证')
code=code.replace('HERE=Path(__file__).resolve().parent',f'HERE=Path({str(prior.parent)!r})')
code=code.replace("ns['RECEIPTS']=HERE/'ssh_receipts.jsonl'",f"ns['RECEIPTS']=Path({str(H/'ssh_receipts.jsonl')!r})")
exec(compile(code,str(prior),'exec'),{'__file__':str(prior),'__name__':'__main__'})
