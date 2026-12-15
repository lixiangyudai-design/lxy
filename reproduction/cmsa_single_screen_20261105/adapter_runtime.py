from pathlib import Path
import hashlib,importlib.util,sys
sys.dont_write_bytecode=True
import torch
from torch import nn
from torch.nn import functional as F
P=Path(__file__).resolve().parent/'author_attention_modules.py'
assert hashlib.sha256(P.read_bytes()).hexdigest()=='8b999b2fabf9522165f206ee690c6e6940fb00c20652069ae6d622a8ba24b7fe'
spec=importlib.util.spec_from_file_location('audited_CMSA_author_runtime',P);am=importlib.util.module_from_spec(spec);spec.loader.exec_module(am)
class IsolatedBottleneckCMSA(nn.Module):
 """Interface-only adaptation, not the author full model and not installed in EI."""
 def __init__(self):
  super().__init__()
  with torch.random.fork_rng(devices=[]):
   torch.random.default_generator.manual_seed(20261105)
   self.down=nn.ModuleDict({k:nn.Linear(768,64,bias=True) for k in ['O','F']})
   self.core=am.DualModalNonLocal(64,reduction=2,cross_modal_ratio=0.3)
   self.up=nn.ModuleDict({k:nn.Linear(64,768,bias=True) for k in ['O','F']})
   for m in self.up.values():nn.init.zeros_(m.weight);nn.init.zeros_(m.bias)
 def forward(self,oct_tokens,cfp_tokens,grid=(32,32)):
  prefix=5;count=grid[0]*grid[1]
  assert oct_tokens.shape==cfp_tokens.shape and oct_tokens.shape[1]==prefix+count+1
  original={'O':oct_tokens,'F':cfp_tokens};low={}
  for k,x in original.items():
   v=self.down[k](F.layer_norm(x[:,prefix:prefix+count],(768,),eps=1e-6))
   low[k]=v.transpose(1,2).reshape(len(x),64,*grid)
  co,cf=self.core(low['O'],low['F']);updated={}
  for k,c in [('O',co),('F',cf)]:
   delta=self.up[k]((c-low[k]).flatten(2).transpose(1,2));x=original[k]
   updated[k]=torch.cat([x[:,:prefix],x[:,prefix:prefix+count]+delta.to(x.dtype),x[:,prefix+count:]],1)
  return updated['O'],updated['F']
