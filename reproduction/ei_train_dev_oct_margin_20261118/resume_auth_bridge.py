from pathlib import Path
p=Path(r"C:/Users/USER/Documents/MultiEYE/experiments/ei_reproduction_20261016/reproduction/ei_upstream_excluded_single_chain_20261116/persistent_auth_bridge.py")
s=p.read_text(encoding="utf-8").replace("EI 训练外留出单组实验：SSH认证","EI 训练与开发边际核查：SSH认证")
s=s.replace("HERE=Path(__file__).resolve().parent", "HERE=Path(r'C:/Users/USER/Documents/MultiEYE/experiments/ei_reproduction_20261016/reproduction/ei_train_dev_oct_margin_20261118')",1)
exec(compile(s,str(p),"exec"),{"__file__":str(p),"__name__":"__main__"})
