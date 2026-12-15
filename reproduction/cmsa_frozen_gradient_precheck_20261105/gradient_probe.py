"""TRAIN-only CMSA initial loss-path probe. Never instantiate optimizer/update state."""
from pathlib import Path
import csv,hashlib,json,os,sys,time,traceback
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent.parent
sys.dont_write_bytecode=True;sys.path.insert(0,str(ROOT));sys.path.insert(0,str(H))
import torch
from torch.nn import functional as F
from adapter_runtime import IsolatedBottleneckCMSA
from integration_helpers import controlled_readout,frozen_forward
from median_readout import CenteredMedianEvidence
STAGE='provenance';START=time.monotonic();READS={}

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()

def read(p):READS[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)

def state(m):
 h=hashlib.sha256()
 for n,t in sorted(m.state_dict().items()):
  v=t.detach().cpu().contiguous();h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
 return h.hexdigest()

def exact(x,y,what):
 if not torch.equal(x,y):raise AssertionError(f'{what}: max_abs={float((x.float()-y.float()).abs().max())}')

def main():
 global STAGE
 from reproduce import seed_all
 from data import build_dataloader
 from data.dataset import read_rgb_image
 from torch.utils.data import DataLoader,Subset
 from reproduction.msra_scale_condition_control_20261031.model_control import build_control
 from nets.processor import route_supervision_loss
 save('started.json',dict(pid=os.getpid(),time_unix=time.time(),scope='one8 TRAIN-record batch, initial autograd only',updates=0))
 p=read(H/'protocol.json');expected=read(H/'input_manifest.json')
 for path,want in expected.items():assert sha(path)==want,path;READS[path]=want
 for name,want in read(H/'payload_SHA256.json').items():assert sha(H/name)==want,name;READS[str(H/name)]=want
 assert os.environ.get('EI_USE_SDPA')=='1' and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
 assert torch.cuda.mem_get_info()[0]>=6*1024**3,'Busy GPU: stop, never interrupt other jobs'
 prior=read(p['prior_completed']);assert prior['state']=='completed' and prior['all_three_final_logits_bitwise_exact'] and prior['model_state_unchanged']
 cfg=read(p['configuration']);q=read(p['resume_reference']);tp=dict(cfg['training_params']);tp['num_workers']=0
 assert tp['batch_size']==8 and tp['img_size']==448 and tp['first_single_loss_weight']==0.3 and tp['second_single_loss_weight']==1 and tp['mm_loss_weight']==1 and tp['route_sup_loss_weight']==0.1 and tp['prior_gaps']==[1,0.001]
 os.chdir(ROOT);seed_all(0);torch.set_num_threads(4);torch.set_grad_enabled(True);os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt']
 train=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],'mmc-amd_train_balance',cfg['paths']['mapping_path'],False)
 # Validation metadata only for disjointness: never construct a validation image iterator.
 ann=ROOT/'datasplit/mmc-amd_val/anno.txt';READS[str(ann)]=sha(ann)
 val_ids={s.split('\t')[0] for s in ann.read_text().splitlines() if s};train_ids={r for r,_ in train.dataset.lst}
 assert len(train_ids)==610 and len(val_ids)==79 and not train_ids&val_ids
 selected=[];seen=set()
 for cls in range(4):
  candidates=[]
  for i,(rid,label) in enumerate(train.dataset.lst):
   if rid not in seen and int(train.dataset.mappings[label])==cls:
    selected.append(i);seen.add(rid);candidates.append(rid)
    if len(candidates)==2:break
  assert len(candidates)==2
 batch=DataLoader(Subset(train.dataset,selected),batch_size=8,shuffle=False,num_workers=0)
 ids,xs,y=next(iter(batch));assert len(ids)==8 and len(set(ids))==8 and set(ids)<=train_ids and not set(ids)&val_ids
 assert y.tolist()==[0,0,1,1,2,2,3,3]
 paths=[sorted(rid.split(',')[1].split()) for rid in ids];assert max(map(len,paths))>1
 save('train_batch.json',dict(ids=list(ids),labels=y.tolist(),annotation_indices=selected,candidate_counts=list(map(len,paths)),selection='first2 unique annotation records per mapped class, no prediction-based selection',preprocessing='original deterministic eval preprocessing applied ONLY to training records; not a training augmentation test',disjoint_from_val=True,unique_training_records=610,Test_access=False))
 STAGE='frozen_model_load'
 proc=build_control('A_MSRA',tp['net'],tp,False,'mmc',0);assert not hasattr(proc,'opt')
 model=proc.model.cuda().eval();model.requires_grad_(False);model.zero_grad(set_to_none=True)
 ckpt=torch.load(q['current_adapter_reference']['path'],map_location='cpu',weights_only=True)
 assert ckpt['base_checkpoint_sha256']==q['base_checkpoint_sha256'];model.smsa_adapters.load_state_dict(ckpt['adapter_state'],strict=True)
 before=state(model);assert before==p['original_model_state']
 cpu_rng=torch.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state_all()
 op=IsolatedBottleneckCMSA().cuda().float().eval();op.requires_grad_(True)
 assert torch.equal(cpu_rng,torch.get_rng_state()) and all(torch.equal(a,b) for a,b in zip(cuda_rng,torch.cuda.get_rng_state_all()))
 op_before=state(op);params=list(op.named_parameters());assert sum(v.numel() for _,v in params)==236097
 cap={'enabled':True,'tokens':{},'norms':{}};hooks=[]
 for key in ['0','1']:
  bb=model.second_backbones[key].backbone
  def pre(m,args,key=key):
   if cap['enabled']:cap['tokens'][key]=args[0].detach().clone()
  def post(m,args,out,key=key):
   if cap['enabled']:cap['norms'][key]=out.detach().clone()
  hooks.extend([bb.blocks[-1].register_forward_pre_hook(pre),bb.norm.register_forward_hook(post)])
 try:
  STAGE='frozen_train_prefinal_capture';frozen=[]
  with controlled_readout(model) as ctx:
   x={k:v.float().contiguous().cuda() for k,v in xs.items()}
   base,basecls,prompts=frozen_forward(model,x,ctx)
   first_F=cap['tokens']['0'].clone()
   for slot in range(max(map(len,paths))):
    if slot==0:res,cls,pr=base,basecls,prompts
    else:
     views=[train.dataset.aug_img(read_rgb_image(Path(train.dataset.img_root)/(pv[slot] if slot<len(pv) else pv[0])),1)[None] for pv in paths]
     v=torch.from_numpy(np.stack(views)).float().contiguous().cuda();assert v.stride()==x[1].stride()
     res,cls,pr=frozen_forward(model,{0:x[0],1:v},ctx,anchor=x[1]);exact(cap['tokens']['0'],first_F,'fixed CFP prefinal')
    assert all(torch.equal(pr[k],prompts[k]) for k in pr)
    frozen.append(dict(F=cap['tokens']['0'],O=cap['tokens']['1'],norm_F=cap['norms']['0'],norm_O=cap['norms']['1'],cls_F=cls['0'],cls_O=cls['1'],score_F=res[2][0],score_O=res[2][1]))
  cap['enabled']=False
  # Clone outside inference mode: constant ordinary tensors can be saved for backward.
  frozen=[{k:v.detach().clone() for k,v in row.items()} for row in frozen]
  first_scores={k:v.detach().clone() for k,v in base[1].items()};del base,basecls,prompts
  torch.cuda.reset_peak_memory_stats();STAGE='zero_CMSA_grad_enabled_replay'
  def replay(tokens,key):
   with torch.autocast('cuda',dtype=torch.bfloat16):
    bb=model.second_backbones[key].backbone;norm=bb.norm(bb.blocks[-1](tokens));agg=norm.reshape(len(norm),1,*norm.shape[1:]).mean(1);cls=agg[:,0];score=model.second_backbones[key].fc(cls)
   return cls,score,norm
  bags=[[] for _ in ids];scorebags=[[] for _ in ids];nativebags=[[] for _ in ids];native_scorebags=[[] for _ in ids];Fcls=Fnorm=Onorm=None
  for slot,row in enumerate(frozen):
   with torch.autocast('cuda',enabled=False):newO,newF=op(row['O'].float(),frozen[0]['F'].float())
   newO=newO.to(row['O'].dtype);newF=newF.to(row['F'].dtype)
   exact(newO,row['O'],'zero-OCT token');exact(newF,row['F'],'zero-CFP token')
   # The CFP output for every non-anchor pair is intentionally discarded by the fixed policy.
   no,so,nn=replay(newO,'1');exact(no,row['cls_O'],'zero-OCT CLS');exact(so,row['score_O'],'zero-OCT native head')
   if slot==0:
    Fcls,fs,Fnorm=replay(newF,'0');Onorm=nn;exact(Fcls,row['cls_F'],'zero-CFP CLS');exact(fs,row['score_F'],'zero-CFP native head')
   for j,pv in enumerate(paths):
    if slot<len(pv):bags[j].append(no[j]);scorebags[j].append(so[j].float());nativebags[j].append(row['cls_O'][j]);native_scorebags[j].append(row['score_O'][j].float())
  def pooled(hf,ho,nf,no):
   with torch.autocast('cuda',dtype=torch.bfloat16):
    fc=nf.clone();oc=no.clone();fc[:,0]=hf.to(fc.dtype);oc[:,0]=ho.to(oc.dtype)
    fc=fc.reshape(len(fc),1,*fc.shape[1:]).mean(1);oc=oc.reshape(len(oc),1,*oc.shape[1:]).mean(1)
    sf=model.second_backbones['0'].fc(fc[:,0]);so=model.second_backbones['1'].fc(oc[:,0]);rin=torch.cat([fc[:,:1].mean(1),oc[:,:1].mean(1)],1).detach();g=torch.softmax(model.route(rin),1)
    mean=(torch.stack([sf,so],1).detach()*g.unsqueeze(-1)).sum(1)
   return sf,so,g,mean
  ho=torch.stack([torch.stack(b).mean(0) for b in bags]);scores=pooled(Fcls,ho,Fnorm,Onorm);sf,so,g,mean=scores
  with torch.no_grad():
   nh=torch.stack([torch.stack(b).mean(0) for b in nativebags]);nsf,nso,ng,nmean=pooled(frozen[0]['cls_F'],nh,frozen[0]['norm_F'],frozen[0]['norm_O'])
   for a,b,n in [(sf,nsf,'CFP score'),(so,nso,'mean OCT score'),(g,ng,'route'),(mean,nmean,'mean fusion')]:exact(a,b,n)
  median=CenteredMedianEvidence().cuda().eval();corrected=median(so,[torch.stack(b) for b in scorebags]);final=(torch.stack([sf.float(),corrected],1).detach()*g.unsqueeze(-1)).sum(1)
  with torch.no_grad():
   ncorrected=median(nso,[torch.stack(b) for b in native_scorebags]);nfinal=(torch.stack([nsf.float(),ncorrected],1).detach()*ng.unsqueeze(-1)).sum(1);exact(final,nfinal,'median final')
  labels=y.cuda()
  with torch.autocast('cuda',enabled=False):
   losses={'fusion_CE':F.cross_entropy(final.float(),labels),'CFP_aux_CE':F.cross_entropy(sf.float(),labels),'OCT_aux_CE':F.cross_entropy(so.float(),labels),'first_stage_aux_sum':sum(F.cross_entropy(v.float(),labels) for v in first_scores.values())}
   perf=torch.stack([F.cross_entropy(v.float(),labels,reduction='none') for v in [sf,so]],0)*torch.tensor(tp['prior_gaps'],device='cuda')[:,None]
   route_target=perf.argmin(0).detach();losses['router_supervision']=route_supervision_loss(g,route_target,tp.get('route_loss_impl','nll'))
   losses['configured_total']=tp['mm_loss_weight']*losses['fusion_CE']+tp['first_single_loss_weight']*losses['first_stage_aux_sum']+tp['second_single_loss_weight']*(losses['CFP_aux_CE']+losses['OCT_aux_CE'])+tp['route_sup_loss_weight']*losses['router_supervision']
  assert not losses['fusion_CE'].requires_grad and not losses['first_stage_aux_sum'].requires_grad and not losses['router_supervision'].requires_grad
  STAGE='autograd_no_update';rows=[];summary={};grads={}
  for name,loss in losses.items():
   assert torch.isfinite(loss)
   gs=torch.autograd.grad(loss,[v for _,v in params],allow_unused=True,retain_graph=True) if loss.requires_grad else [None]*len(params)
   grads[name]=gs;norm2=0.;active=[]
   for (pn,param),grad in zip(params,gs):
    finite=grad is None or bool(torch.isfinite(grad).all());assert finite,(name,pn)
    norm=float(torch.linalg.vector_norm(grad.float())) if grad is not None else 0.;norm2+=norm*norm
    if norm:active.append(pn)
    rows.append(dict(loss=name,parameter=pn,parameter_group=pn.split('.')[0],numel=param.numel(),connected=grad is not None,finite=finite,norm=norm,max_abs=float(grad.abs().max()) if grad is not None else None,nonzero_elements=int(torch.count_nonzero(grad)) if grad is not None else 0))
   summary[name]=dict(value=float(loss),requires_grad=bool(loss.requires_grad),CMSA_gradient_norm=norm2**0.5,nonzero_parameters=active)
  total=grads['configured_total'];assert all(v is not None for v in total),'some new parameters disconnected from total'
  assert all(float(g.abs().max())==0 for (n,_),g in zip(params,total) if not n.startswith('up.'))
  assert all(float(g.norm())>0 for (n,_),g in zip(params,total) if n in ['up.O.weight','up.F.weight'])
  assert summary['CFP_aux_CE']['CMSA_gradient_norm']>0 and summary['OCT_aux_CE']['CMSA_gradient_norm']>0 and summary['configured_total']['CMSA_gradient_norm']>0
  active_shared=[];dot=aa=bb=0.
  for (n,_),a,b in zip(params,grads['CFP_aux_CE'],grads['OCT_aux_CE']):
   if a is not None and b is not None and float(a.norm())>0 and float(b.norm())>0:
    active_shared.append(n);a=a.double();b=b.double();dot+=float((a*b).sum());aa+=float((a*a).sum());bb+=float((b*b).sum())
  cos=dot/(aa*bb)**0.5 if active_shared else None
  conflict=dict(shared_nonzero_parameters=active_shared,cosine=cos,status='DEFINED_ON_SHARED_ACTIVE_PARAMETERS' if active_shared else 'NOT_DEFINED_NO_SHARED_NONZERO_SUPPORT_AT_ZERO_UP',meaning='Zero-up leaves only separate per-branch up layers active. Not evidence of post-update agreement or absence of conflict.')
  with (H/'loss_parameter_gradients.csv').open('x',encoding='utf-8-sig',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
  save('loss_gradient_summary.json',dict(losses=summary,aux_conflict=conflict,initial_inner_zero_expected=True,inner_grad_after_update='NOT_RUN_NO_UPDATES_ALLOWED',new_parameters=236097,original_fusion_detach_preserved=True,original_frozen=True,BN_mode='eval for original and new; no running statistics updates',new_module_dropout='eval during fixed diagnostic; future train-mode behavior NOT_RUN'))
  with (H/'train_initial_outputs.npz').open('xb') as f:np.savez_compressed(f,ids=np.array(ids),labels=y.numpy(),counts=np.array(list(map(len,paths))),mean=mean.detach().float().cpu().numpy(),median=final.detach().float().cpu().numpy(),CFP=sf.detach().float().cpu().numpy(),OCT=so.detach().float().cpu().numpy(),route=g.detach().float().cpu().numpy())
  del grads,losses,scores,bags,scorebags,total
 finally:
  for hook in hooks:hook.remove()
 STAGE='immutability'
 model.zero_grad(set_to_none=True);op.zero_grad(set_to_none=True)
 assert state(model)==before and state(op)==op_before
 assert all(not m.training for obj in [model,op] for m in obj.modules()) and all(v.grad is None for obj in [model,op] for v in obj.parameters())
 assert all(sha(path)==s for path,s in READS.items())
 save('frozen_state.json',dict(original_before=before,original_after=state(model),new_before=op_before,new_after=state(op),all_eval=True,all_dot_grad_None=True,parameters_buffers_unchanged=True))
 save('completed.json',dict(state='completed',records=8,counts=list(map(len,paths)),all_train_not_val=True,zero_initial_equivalence=True,initial_gradient_path_pass=True,initial_inner_gradients='connected finite zero expected',post_update_inner_gradients='NOT_RUN',loss_conflict='only initial shared-active support checked',training_updates=0,optimizer_instances=0,Test_access=False,validation_image_access=False,classification_metrics_calculated=False,elapsed_seconds=time.monotonic()-START,peak_reserved_bytes=torch.cuda.max_memory_reserved(),torch=torch.__version__,source_hashes=READS,next='STOP_WAIT_USER_NO_TRAINING'))
 print('COMPLETED_CMSA_NO_UPDATE_INITIAL_GRADIENT_PROBE',flush=True)

if __name__=='__main__':
 try:main()
 except Exception as exc:
  save('failed.json',dict(state='failed',stage=STAGE,error_type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc(),seconds=time.monotonic()-START,updates=0,next='STOP_NO_RETRY'));raise
