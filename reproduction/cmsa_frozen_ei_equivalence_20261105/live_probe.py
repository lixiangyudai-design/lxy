"""Strict real frozen EI final-block replay equivalence. No training/backward."""
from pathlib import Path
import hashlib,json,os,sys,time,traceback
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent.parent;sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
import torch
from adapter_runtime import IsolatedBottleneckCMSA
from median_readout import CenteredMedianEvidence
sys.path.insert(0,str(ROOT/'reproduction/ei_oct_centered_median_live_verify_20261104'))
from integration_helpers import controlled_readout,frozen_forward
STAGE='provenance';START=time.monotonic();READS={}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):READS[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def arr(p):
 READS[str(p)]=sha(p)
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def state(m):
 h=hashlib.sha256()
 for n,t in sorted(m.state_dict().items()):
  v=t.detach().cpu().contiguous();h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
def exact(x,y,what):
 if not torch.equal(x,y):raise AssertionError(f'{what}:max_abs={float((x.float()-y.float()).abs().max())}')
def main():
 global STAGE
 from reproduce import seed_all
 from data import build_dataloader
 from data.dataset import read_rgb_image
 from reproduction.msra_scale_condition_control_20261031.model_control import build_control
 save('started.json',dict(pid=os.getpid(),time_unix=time.time(),scope='All79frozen final-block replay',training_updates=0))
 p=read(H/'protocol.json');expected=read(H/'expected_inputs.json');extra=read(H/'strict_extra_inputs.json');expected.update(extra['paths'])
 for path,digest in expected.items():assert sha(path)==digest,path;READS[path]=digest
 local_expected=read(H/'payload_SHA256.json')
 for name,digest in local_expected.items():assert sha(H/name)==digest,name;READS[str(H/name)]=digest
 q=read(p['resume_reference']);cfg=read(p['configuration_reference']);tp=dict(cfg['training_params']);tp['num_workers']=0
 assert tp['batch_size']==8 and tp['img_size']==448 and os.environ.get('EI_USE_SDPA')=='1'
 assert torch.cuda.is_available() and torch.cuda.is_bf16_supported() and torch.cuda.mem_get_info()[0]>=5*1024**3
 os.chdir(ROOT);seed_all(0);torch.set_num_threads(4);os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt']
 refpath=Path(p['prior_live_outputs'])
 if not refpath.is_file():refpath=Path(p['fallback_prior_live_outputs'])
 assert sha(refpath)==extra['prior_live_outputs_sha256'],str(refpath)
 ref=arr(refpath);small=arr(p['components']);features=arr(p['features'])
 assert all(np.array_equal(ref[k],small[k]) for k in ['ids','labels','single']) and np.array_equal(ref['mean'],small['fused'])
 assert all(np.array_equal(features[k],ref[k]) for k in ['ids','labels']) and np.array_equal(features['candidate_counts'],ref['counts'])
 loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_val',cfg['paths']['mapping_path'],False)
 assert len(loader.dataset)==79 and [rid for rid,_ in loader.dataset.lst]==ref['ids'].tolist()
 STAGE='load_frozen_same_state'
 proc=build_control('A_MSRA',tp['net'],tp,False,'mmc',0);assert not hasattr(proc,'opt');model=proc.model.cuda().eval();model.requires_grad_(False)
 ckpt=torch.load(q['current_adapter_reference']['path'],map_location='cpu',weights_only=True);assert ckpt['base_checkpoint_sha256']==q['base_checkpoint_sha256'];model.smsa_adapters.load_state_dict(ckpt['adapter_state'],strict=True)
 model.zero_grad(set_to_none=True);model_before=state(model);assert model_before==p['original_model_state']
 op=IsolatedBottleneckCMSA().cuda().eval();op.requires_grad_(False);op_before=state(op);assert sum(v.numel() for v in op.parameters())==236097
 median=CenteredMedianEvidence().cuda().eval();capture={'enabled':True,'tokens':{}};hooks=[]
 for key in ['0','1']:
  backbone=model.second_backbones[key].backbone
  assert backbone.num_register_tokens==4 and tuple(backbone.patch_embed.patch_size)==(14,14)
  assert tuple(backbone.patch_embed.proj.kernel_size)==(14,14) and tuple(backbone.patch_embed.proj.stride)==(14,14)
  def hook(module,args,key=key):
   if capture['enabled']:capture['tokens'][key]=args[0].detach().clone()
  hooks.append(backbone.blocks[-1].register_forward_pre_hook(hook))
 def replay(tokens,key):
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
   bb=model.second_backbones[key].backbone;out=bb.blocks[-1](tokens);norm=bb.norm(out)
   # Preserve original I=1 mean and classifier-input layout, not just numerical values.
   aggregate=norm.reshape(len(norm),1,*norm.shape[1:]).mean(1);cls=aggregate[:,0];scores=model.second_backbones[key].fc(cls)
  return cls,scores,norm
 def pooled_readout(hc,ho,cfp_norm,oct_norm):
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
   fc=cfp_norm.clone();oc=oct_norm.clone();fc[:,0]=hc.to(fc.dtype);oc[:,0]=ho.to(oc.dtype)
   fc=fc.reshape(len(fc),1,*fc.shape[1:]).mean(1);oc=oc.reshape(len(oc),1,*oc.shape[1:]).mean(1)
   cs=model.second_backbones['0'].fc(fc[:,0]);os_=model.second_backbones['1'].fc(oc[:,0]);rin=torch.cat([fc[:,:1].mean(1),oc[:,:1].mean(1)],1).detach();g=torch.softmax(model.route(rin),1)
   final=(torch.stack([cs,os_],1).detach()*g.unsqueeze(-1)).sum(1)
  return final,cs,os_,g
 batch_logs=[];outputs={n:[] for n in ['single','mean','median']};position=0;valid_views=0
 try:
  with controlled_readout(model) as ctx,torch.inference_mode():
   for ids,xs,labels in loader:
    STAGE='original_anchor_and_prefinal_capture';capture['enabled']=True;ctx.update(override=None,anchor=None)
    x={k:v.float().contiguous().cuda() for k,v in xs.items()};original,base_cls,base_prompts=frozen_forward(model,x,ctx);fixed_F=capture['tokens']['0'].clone();first_O=capture['tokens']['1'].clone()
    assert fixed_F.shape==(len(ids),1030,768) and first_O.shape==fixed_F.shape
    paths=[sorted(r.split(',')[1].split()) for r in ids];bags=[[] for _ in ids];scorebags=[[] for _ in ids];anchor_F_cls=None;anchor_F_norm=None;anchor_O_norm=None
    for slot in range(max(map(len,paths))):
     STAGE='original_per_view_capture';capture['enabled']=True;ctx.update(override=None,anchor=None)
     if slot==0:res=original;original_cls=base_cls;pr=base_prompts;Ftok=fixed_F;Otok=first_O
     else:
      views=[loader.dataset.aug_img(read_rgb_image(Path(loader.dataset.img_root)/(pv[slot] if slot<len(pv) else pv[0])),1)[None] for pv in paths];v=torch.from_numpy(np.stack(views)).float().contiguous().cuda();assert v.stride()==x[1].stride()
      res,original_cls,pr=frozen_forward(model,{0:x[0],1:v},ctx,anchor=x[1]);Ftok=capture['tokens']['0'].clone();Otok=capture['tokens']['1'].clone();exact(Ftok,fixed_F,'fixedCFPpre_final_across_candidates')
     assert all(torch.equal(pr[k],base_prompts[k]) for k in pr)
     capture['enabled']=False;ctx.update(override=None,anchor=None);STAGE='strict_bypass_replay'
     bf,bsf,bnf=replay(Ftok,'0');bo,bso,bno=replay(Otok,'1');exact(bf,original_cls['0'],'bypass_CFP_CLS');exact(bo,original_cls['1'],'bypass_OCT_CLS');exact(bsf,res[2][0],'bypass_CFP_head');exact(bso,res[2][1],'bypass_OCT_head')
     STAGE='zero_CMSA_replay'
     with torch.autocast('cuda',enabled=False):newO,newF=op(Otok.float(),fixed_F.float())
     newO=newO.to(Otok.dtype);newF=newF.to(fixed_F.dtype);exact(newO,Otok,'zero_CMSA_all_OCT_tokens');exact(newF,fixed_F,'zero_CMSA_all_CFP_tokens')
     nf,nsf,nnf=replay(newF,'0');no,nso,nno=replay(newO,'1');exact(nf,bf,'zero_CMSA_CFP_CLS');exact(no,bo,'zero_CMSA_OCT_CLS');exact(nsf,bsf,'zero_CMSA_CFP_head');exact(nso,bso,'zero_CMSA_OCT_head')
     if slot==0:anchor_F_cls=nf.clone();anchor_F_norm=nnf.clone();anchor_O_norm=nno.clone()
     else:exact(nf,anchor_F_cls,'zero_anchor_CFP_output_preserved')
     for j,pp in enumerate(paths):
      if slot<len(pp):
       bags[j].append(no[j].clone());scorebags[j].append(nso[j].float().clone());valid_views+=1
    STAGE='single_mean_median_readout'
    bags=[torch.stack(b) for b in bags];scorebags=[torch.stack(b) for b in scorebags];single=torch.stack([b[0] for b in bags]);mean=torch.stack([b.mean(0) for b in bags])
    sv,_,_,_=pooled_readout(anchor_F_cls,single,anchor_F_norm,anchor_O_norm);mv,cs,os_,g=pooled_readout(anchor_F_cls,mean,anchor_F_norm,anchor_O_norm)
    mo=median(os_,scorebags);med=(torch.stack([cs.float(),mo],1)*g.unsqueeze(-1)).sum(1)
    stop=position+len(ids);assert list(ids)==ref['ids'][position:stop].tolist() and np.array_equal(labels.numpy(),ref['labels'][position:stop])
    for name,out in [('single',sv),('mean',mv),('median',med)]:
     v=out.float().cpu().numpy();assert np.array_equal(v,ref[name][position:stop]),name;outputs[name].append(v)
    assert np.array_equal(cs.float().cpu().numpy(),small['score_0'][position:stop]) and np.array_equal(g.float().cpu().numpy(),small['route'][position:stop])
    for j,bag in enumerate(bags):
     i=position+j;lo,hi=map(int,features['offsets'][i:i+2]);assert np.array_equal(bag.float().cpu().numpy(),features['features'][lo:hi]);assert np.array_equal(scorebags[j].cpu().numpy(),ref['native_per_view_OCT_scores'][lo:hi])
    batch_logs.append(dict(records=list(ids),bypass_exact=True,zero_CMSA_tokens_CLS_heads_exact=True,first_stage_INT_unchanged=True,CFP_anchor_rule_preserved=True,all_three_final_logits_exact=True,original_route_exact=True,max_abs_error=0.));position=stop
    print(json.dumps(dict(stage=STAGE,records=position,valid_views=valid_views,seconds=time.monotonic()-START)),flush=True)
 finally:
  for hook in hooks:hook.remove()
 assert position==79 and valid_views==134 and all(p.grad is None for m in [model,op] for p in m.parameters()) and all(not b.training for m in [model,op] for b in m.modules())
 assert state(model)==model_before and state(op)==op_before and all(sha(k)==v for k,v in READS.items())
 with (H/'equivalence_outputs.npz').open('xb') as f:np.savez_compressed(f,ids=ref['ids'],labels=ref['labels'],**{k:np.concatenate(v) for k,v in outputs.items()})
 save('batch_equivalence.json',batch_logs);save('frozen_state.json',dict(original_before=model_before,original_after=state(model),new_before=op_before,new_after=state(op),all_parameters_buffers_unchanged=True,all_eval=True,all_grads_None=True))
 save('completed.json',dict(state='completed',records=79,OCT_views=134,all_three_final_logits_bitwise_exact=True,zero_operator_params=236097,model_state_unchanged=True,optimizer_instances=0,backward=0,training_updates=0,Test_access=False,seconds=time.monotonic()-START,peak_reserved_bytes=torch.cuda.max_memory_reserved(),torch=torch.__version__,CPU_interface_status='previously passed',gradient_checks='NOT_RUN',efficacy='NOT_TESTED',source_hashes=READS,next='STOP_NO_TRAINING'))
if __name__=='__main__':
 try:main()
 except Exception as exc:
  save('failed.json',dict(state='failed_equivalence_probe',stage=STAGE,error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),seconds=time.monotonic()-START,training_updates=0,Test_access=False,next='STOP_NO_RETRY'));raise
