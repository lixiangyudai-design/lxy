"""Masked in-memory SSH authentication, pinned host verification retained."""
from pathlib import Path
H=Path(__file__).resolve().parent
prior=H.parent.parent/'ei_local_evidence_feasibility_20261106/auth_bridge33346.py'
code=prior.read_text(encoding='utf-8')
code=code.replace('H = Path(__file__).resolve().parent',f'H = Path({str(H)!r})')
code=code.replace("prior = H.parent / 'msra_spatial_uniform_control_20261031/connect_bridge_port24498.py'",f"prior = Path({str(H.parent.parent/'msra_spatial_uniform_control_20261031/connect_bridge_port24498.py')!r})")
code=code.replace('EI 局部判别信息：只读资源核查','EI 空间邻接对照：SSH认证')
exec(compile(code,str(prior),'exec'),{'__file__':str(prior),'__name__':'__main__'})
