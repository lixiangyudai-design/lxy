from pathlib import Path
import json,sys
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'ei_module2_pretrain_final_audit_20261119'))
import transport as t
r=t.remote;r.transport.HERE=H;r.transport.BRIDGE=H.parent/'ei_module2_b1_margin_replay_20261119'
snippet = (H/'check_access.py').read_text(encoding='utf-8').split('if __name__==',1)[0]
s = r.execute(snippet + "\nprint(json.dumps(inspect(Path('/root/autodl-tmp'))))")
data = json.loads(s)
with (H/'server_access.json').open('x',encoding='utf-8') as f:json.dump(data,f,indent=2)
print(s)