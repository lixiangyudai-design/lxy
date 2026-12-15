"""Isolated CPU synthetic CMSA interface audit. Never builds EI or reads images."""
from pathlib import Path
import ast,datetime,hashlib,importlib.util,json,sys,time
sys.dont_write_bytecode=True
import torch
from torch import nn
from torch.nn import functional as F
H=Path(__file__).resolve().parent;ROOT=H.parent.parent;R=ROOT/'reproduction';START=time.monotonic()
AUTHOR=R/'ei_remaining_errors_module_search_20261105/author_sources/FGDL__models__attention_modules.py'
EXPECTED_AUTHOR='8b999b2fabf9522165f206ee690c6e6940fb00c20652069ae6d622a8ba24b7fe'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
paths=[AUTHOR,ROOT/'nets/ei_fusion.py',ROOT/'nets/models.py',ROOT/'nets/backbones/backbones.py',ROOT/'nets/dinov2/layers/patch_embed.py',ROOT/'nets/dinov2/models/vision_transformer.py',R/'smsa_patch_adapter.py',R/'ei_oct_centered_median_live_verify_20261104/integration_helpers.py',R/'ei_oct_centered_median_live_verify_20261104/median_readout.py',R/'ei_remaining_errors_module_search_20261105/author_sources/FGDL__models__attention_comparison.py']
before={str(p):sha(p) for p in paths};assert before[str(AUTHOR)]==EXPECTED_AUTHOR
save('protocol.json',dict(created=datetime.datetime.now().astimezone().isoformat(),scope='Static EI/author code + isolated CPU FP32 synthetic author CMSA and one64-channel bottleneck wrapper, no original-model integration',
 original=dict(C=768,reduction=2,grid=[32,32],batch=1,default_cross_modal_ratio=0.3),
 one_adapter_probe=dict(input_dim=768,hidden=64,selection='Fixed engineering reuse of existing MSRA width; not chosen on labels/results, no width search',formula='r_m=Down_m(LN_nonaffine(patch_m)); c_O,c_F=author_CMSA(r_O,r_F); patch_new_m=patch_m+zero_initialized_Up_m(c_m-r_m)',bias=True,initialization='Both Up weights and biases zero, RNG preserved',special_tokens='CLS+4register prefix and1INT suffix excluded from maps and returned unchanged'),
 tests=['Actual author parameter count/shape/finite outputs','Author identity failure at init measured, not fixed silently','One64-channel wrapper parameter count and exact identity','Deterministic sameCFP/differentOCT dependency with original nonzero module','Token-map roundtrip and preservation of excluded tokens','All new probe parameters/buffers unchanged, gradsNone, eval, no optimizer'],
 no_training=True,no_backward=True,no_optimizer=True,no_EI_forward=True,no_images=True,no_labels=True,no_Test=True,no_metrics=True,no_GPU=True,no_new_dependencies=True,no_saved_model_weights=True,no_search=True,
 stop='Record integration barriers; do not invent a multiOCT CFP aggregation rule or launch full model/training'))
module_ast=ast.parse(AUTHOR.read_text(encoding='utf-8-sig'))
assert all(isinstance(x,(ast.Import,ast.ImportFrom,ast.ClassDef,ast.FunctionDef)) for x in module_ast.body)
spec=importlib.util.spec_from_file_location('isolated_audited_CMSA_author',AUTHOR);am=importlib.util.module_from_spec(spec);spec.loader.exec_module(am)
torch.set_num_threads(2)
def state(m):
 h=hashlib.sha256()
 for n,t in sorted(m.state_dict().items()):
  v=t.detach().cpu().contiguous();h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
def params(m):return sum(p.numel() for p in m.parameters())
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
rng=torch.get_rng_state().clone()
with torch.random.fork_rng(devices=[]):
 torch.random.default_generator.manual_seed(731)
 native=am.DualModalNonLocal(768,reduction=2,cross_modal_ratio=0.3).eval()
assert torch.equal(rng,torch.get_rng_state())
adapter=IsolatedBottleneckCMSA().eval();assert torch.equal(rng,torch.get_rng_state())
assert params(native)==5319937 and params(adapter)==236097
part={k:params(v) for k,v in native.named_children()};part['cross_modal_weight']=native.cross_modal_weight.numel();assert sum(part.values())==params(native)
aparts=dict(down=params(adapter.down),core=params(adapter.core),up=params(adapter.up));assert sum(aparts.values())==236097
native.requires_grad_(False);adapter.requires_grad_(False);s0={'native':state(native),'adapter':state(adapter)}
g=torch.Generator().manual_seed(1105)
xo=torch.randn(1,768,32,32,generator=g);xf=torch.randn(1,768,32,32,generator=g);xo2=torch.randn(1,768,32,32,generator=g)
with torch.inference_mode():
 t=time.monotonic();oo,ff=native(xo,xf);single_seconds=time.monotonic()-t
 oo2,ff2=native(xo2,xf)
 assert oo.shape==xo.shape and ff.shape==xf.shape and all(torch.isfinite(v).all() for v in [oo,ff,oo2,ff2])
 native_nonidentity=dict(OCT_max_abs=float((oo-xo).abs().max()),CFP_max_abs=float((ff-xf).abs().max()),OCT_exact=bool(torch.equal(oo,xo)),CFP_exact=bool(torch.equal(ff,xf)))
 dependency=dict(fixed_CFP_input_exact=True,different_synthetic_OCT_inputs=True,CFP_outputs_equal=bool(torch.equal(ff,ff2)),CFP_max_abs=float((ff-ff2).abs().max()),CFP_relative_L2=float((ff-ff2).norm()/ff.norm()))
 assert not native_nonidentity['OCT_exact'] and not native_nonidentity['CFP_exact'] and not dependency['CFP_outputs_equal']
 # Full token-layout fixture:5 prefix +1024patches +1prompt. No real patient tokens.
 to=torch.randn(1,1030,768,generator=g);tf=torch.randn(1,1030,768,generator=g)
 patch=to[:,5:1029];spatial=patch.transpose(1,2).reshape(1,768,32,32);roundtrip=spatial.flatten(2).transpose(1,2)
 assert torch.equal(patch,roundtrip)
 t=time.monotonic();ao,af=adapter(to,tf);adapter_seconds=time.monotonic()-t
 assert torch.equal(ao,to) and torch.equal(af,tf) and torch.isfinite(ao).all() and torch.isfinite(af).all()
 identity=dict(OCT_exact=True,CFP_exact=True,max_abs_error=0.,CLS_register_prefix_exact=True,INT_suffix_exact=True,patch_map_roundtrip_exact=True)
 # Output reconstruction with active author CMSA maps still leaves CLS unchanged.
 active_tokens=torch.cat([to[:,:5],oo.flatten(2).transpose(1,2),to[:,1029:]],1)
 assert torch.equal(active_tokens[:,0],to[:,0])
s1={'native':state(native),'adapter':state(adapter)};assert s0==s1
assert all(p.grad is None for m in [native,adapter] for p in m.parameters()) and all(not x.training for m in [native,adapter] for x in m.modules())
assert torch.equal(rng,torch.get_rng_state())
after={str(p):sha(p) for p in paths};assert before==after
result=dict(state='ISOLATED_CPU_INTERFACE_PASS_FULL_EI_INTEGRATION_NOT_RUN',time=datetime.datetime.now().astimezone().isoformat(),torch=torch.__version__,device='CPU',dtype='float32',synthetic_only=True,input_shapes=dict(spatial=[1,768,32,32],tokens=[1,1030,768],prefix=5,patches=1024,prompt=1),
 author_module=dict(actual_params=params(native),submodules=part,constructor_cross_modal_value=0.3,actual_sigmoid_weight=float(torch.sigmoid(native.cross_modal_weight)),attention_heads=native.cross_attention.num_heads,attention_embed_dim=native.cross_attention.embed_dim,shape_finite_pass=True,initialization=native_nonidentity,one_forward_seconds=single_seconds),
 adapter_prototype=dict(actual_params=params(adapter),submodules=aparts,core_heads=adapter.core.cross_attention.num_heads,core_embed_dim=adapter.core.cross_attention.embed_dim,identity=identity,one_forward_seconds=adapter_seconds,not_installed_in_EI=True,author_method_adaptation_not_original_full_CMSA=True,identity_via_zero_up_is_not_effectiveness_evidence=True,gradients='NOT_TESTED; zero-up implies inner gradients initially zero; no backward this turn'),
 multi_OCT_dependency=dependency,post_final_block_patch_only=dict(CLS_unchanged=True,source_consequence='Original fc reads CLS only; modifying post-block patches alone cannot influence its output without another token mixing path'),
 frozen_new_probe_states=dict(before=s0,after=s1,all_unchanged=True,all_grads_None=True,all_eval=True),source_hashes_unchanged=True,RNG_unchanged=True,
 not_run=['Full EI staging and synchronization equivalence','Real model/real samples','CUDA/BF16','MultiOCT integration policy','Classification metrics','Gradient/backward checks','Training and efficacy'],
 original_model_added_parameters=0,original_EI_forwards=0,optimizer_instances=0,training_updates=0,Test_access=False,total_seconds=time.monotonic()-START,next='STOP: joint-stage and multiOCT semantic contract remain unresolved; no training')
save('probe_result.json',result);save('source_manifest.json',{p:dict(before=v,after=after[p]) for p,v in before.items()});print(json.dumps(result,ensure_ascii=False))
