from pathlib import Path
import json,sys
H=Path.cwd()
sys.path.insert(0,str(H.parent/"ei_module2_pretrain_final_audit_20261119"))
import transport as t
r=t.remote;r.transport.HERE=H;r.transport.BRIDGE=H.parent/"ei_module2_b1_margin_replay_20261119"
s=r.execute("""
from pathlib import Path
import json,re
targets=['/root/autodl-tmp/ei_reproduction_20261017/weights','/root/ei_module1_oct_geometry_20261118',
'/root/ei_correction_calibration_protocol_20261118_checkpoints']
safe=lambda p: not re.search(r'(^|[-_])test($|[-_.])',p.name,re.I)
rows=[]
for x in targets:
 p=Path(x)
 rows.append(dict(path=x,exists=p.is_dir(),entries=[{'name':f.name,'bytes':f.stat().st_size if f.is_file() else None} for f in p.iterdir() if safe(f)] if p.is_dir() else []))
print(json.dumps(rows))
""")
with (H/"server_additional_inventory.json").open("x",encoding="utf-8") as f:f.write(s)
print(s)