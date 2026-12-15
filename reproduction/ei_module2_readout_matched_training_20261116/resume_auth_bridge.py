from pathlib import Path
p=Path('C:\\Users\\USER\\Documents\\MultiEYE\\experiments\\ei_reproduction_20261016\\reproduction\\ei_upstream_excluded_single_chain_20261116\\persistent_auth_bridge.py')
s=p.read_text(encoding='utf-8').replace('EI 训练外留出单组实验：SSH认证','EI 模块二匹配训练：SSH认证')
exec(compile(s,str(p),'exec'),{'__file__':str(p),'__name__':'__main__'})
