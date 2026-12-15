from pathlib import Path
import hashlib,json,csv,time
import numpy as np
H=Path(__file__).resolve().parent
R=H.parent
ROOT=R.parent
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(name,value):
 with (H/name).open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def arrays(p):
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def csvsave(name,rows):
 assert rows
 with (H/name).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def state(model):
 import torch
 h=hashlib.sha256()
 for n,t in sorted(model.state_dict().items()):
  v=t.detach().cpu().contiguous();h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
def check_payload():
 pins=load(H/'payload_SHA256.json')
 for n,w in pins.items():assert sha(H/n)==w,n
 return {str(H/n):w for n,w in pins.items()}
def initialize():
 import os,torch
 assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
 torch.manual_seed(0);np.random.seed(0);torch.set_num_threads(4)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.use_deterministic_algorithms(True)
 assert torch.cuda.is_available()
