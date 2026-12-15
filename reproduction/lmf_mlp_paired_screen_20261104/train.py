"""Fixed serial LMF and matched MLP screen on frozen audited cached features."""
from pathlib import Path
import csv,hashlib,importlib.util,json,os,sys,time,traceback
from collections import Counter
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parents[1];sys.path.insert(0,str(ROOT))
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from bimodal_lmf import BimodalLMF,comparison_mlp
START=time.monotonic();STAGE='source_checks';GROUP=None;STEP=0;READS={}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024*1024):h.update(b)
 return h.hexdigest()
def read(p):READS[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(path,x):
 with Path(path).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def state(model):
 h=hashlib.sha256()
 for n,t in sorted(model.state_dict().items()):
  v=t.detach().cpu().contiguous();h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.numpy().tobytes())
 return h.hexdigest()
def arr(p):
 READS[str(p)]=sha(p)
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def main():
 global STAGE,GROUP,STEP
 from nets.optimizer import Optimizer
 torch.set_num_threads(4);torch.manual_seed(0)
 p=read(H/'run_config.json');expected=read(H/'input_manifest.json')
 save(H/'started.json',dict(pid=os.getpid(),unix=time.time(),groups=p['groups'],max_updates_per_group=p['max_updates_per_group'],backbone_instantiated=False))
 for path,digest in expected.items():assert sha(path)==digest,path;READS[path]=digest
 for n in ['train.py','bimodal_lmf.py','launch_review.json']:READS[str(H/n)]=sha(H/n)
 assert p['max_updates_per_group']==1470 and p['validation_steps']==list(range(0,1471,147))
 assert p['groups']==['LMF','MLP'] and torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=1024**3
 pre=Path(p['feature_directory']);done=read(pre/'completed.json');assert done['state']=='completed' and done['original_state_unchanged'] and done['FP32_BF16_autocast_gradient_pass']
 data={s:arr(pre/f'paired_{s}_CLS.npz') for s in ['train','val']};baseline=arr(pre/'baseline_reproduction.npz')
 assert np.array_equal(data['val']['ids'],baseline['ids']) and np.array_equal(data['val']['labels'],baseline['labels'])
 assert not set(data['train']['ids'])&set(data['val']['ids'])
 mapping=read(ROOT/'datasplit/mapping_mmc-amd.json');assert [mapping[c] for c in p['class_order']]==[0,1,2,3]
 annotations=[]
 for line in (ROOT/'datasplit/mmc-amd_train_balance/anno.txt').read_text(encoding='utf-8-sig').splitlines():
  if line.strip():annotations.append(line.rsplit('\t',1))
 index={rid:i for i,rid in enumerate(data['train']['ids'])};rows=[index[rid] for rid,y in annotations]
 assert len(rows)==1168 and len(index)==610 and Counter(y for r,y in annotations)==Counter({c:292 for c in p['class_order']})
 assert all(int(data['train']['labels'][index[rid]])==mapping[y] for rid,y in annotations)
 for s,z in data.items():
  assert z['cfp'].shape==z['oct_mean'].shape==(610 if s=='train' else 79,768)
  for key in ['cfp','oct_mean']:assert np.isfinite(z[key]).all();z[key+'_gpu']=torch.from_numpy(z[key]).float().cuda()
  z['y_gpu']=torch.from_numpy(z['labels']).long().cuda()
 spec=importlib.util.spec_from_file_location('metrics',ROOT/'reproduction/demo_metric_audit_20261022/single_label_metrics.py');mm=importlib.util.module_from_spec(spec);spec.loader.exec_module(mm)
 b=mm.evaluate(baseline['mean'],baseline['labels'])['metrics']['softmax'];assert int((baseline['mean'].argmax(1)==baseline['labels']).sum())==69
 save(H/'baseline_metrics.json',b);summary={};torch.cuda.reset_peak_memory_stats()
 for GROUP in p['groups']:
  STEP=0;g=H/GROUP;g.mkdir(exist_ok=False);STAGE='initialize_'+GROUP
  with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
   torch.manual_seed(0);head=(BimodalLMF(rank=p['rank'],seed=0) if GROUP=='LMF' else comparison_mlp(hidden=p['MLP_hidden'])).float().cuda()
  assert sum(v.numel() for v in head.parameters())==p['parameter_counts'][GROUP]
  initial=state(head);opt=Optimizer([head],p['optimizer']);params={id(v) for pg in opt.optim.param_groups for v in pg['params']}
  assert params=={id(v) for v in head.parameters()} and all(v.requires_grad for v in head.parameters())
  sampler=DataLoader(rows,batch_size=8,shuffle=True,generator=torch.Generator().manual_seed(0),num_workers=0,drop_last=False);it=iter(sampler)
  sequence=hashlib.sha256();validations=[];first_change=None
  def forward(f,o):return head(f,o) if GROUP=='LMF' else head(torch.cat([f,o],1))
  def evaluate(step):
   head.eval()
   with torch.no_grad():
    z=data['val'];scores=forward(z['cfp_gpu'],z['oct_mean_gpu']);loss=float(F.cross_entropy(scores,z['y_gpu']));out=scores.cpu().numpy()
    zt=data['train'];ts=forward(zt['cfp_gpu'],zt['oct_mean_gpu']);trainloss=float(F.cross_entropy(ts,zt['y_gpu']));traincorrect=int((ts.argmax(1)==zt['y_gpu']).sum())
   assert np.isfinite(out).all();metrics=mm.evaluate(out,z['labels'])['metrics']['softmax'];correct=int((out.argmax(1)==z['labels']).sum())
   np.savez_compressed(g/f'validation_step{step:04d}.npz',ids=z['ids'],labels=z['labels'],scores=out)
   receipt=dict(step=step,metrics=metrics,correct=correct,val_loss=loss,train_unique_loss=trainloss,train_unique_correct=traincorrect)
   save(g/f'validation_step{step:04d}.json',receipt);validations.append(receipt)
   cp=g/f'checkpoint_step{step:04d}.pt';torch.save(dict(group=GROUP,step=step,seed=0,head_state={n:v.detach().cpu() for n,v in head.state_dict().items()},run_config_sha256=sha(H/'run_config.json'),train_features_sha256=READS[str(pre/'paired_train_CLS.npz')],val_features_sha256=READS[str(pre/'paired_val_CLS.npz')]),cp)
   print(json.dumps(dict(group=GROUP,validation_step=step,mAP=metrics['mAP'],correct=correct,train_loss=trainloss)),flush=True)
  evaluate(0);STAGE='train_'+GROUP
  with (g/'training.jsonl').open('x') as log:
   for STEP in range(1,1471):
    try:ix=next(it)
    except StopIteration:it=iter(sampler);ix=next(it)
    sequence.update(ix.numpy().astype('<i8').tobytes());ix=ix.cuda();head.train();opt.z_grad()
    z=data['train'];out=forward(z['cfp_gpu'][ix],z['oct_mean_gpu'][ix]);loss=F.cross_entropy(out,z['y_gpu'][ix]);assert torch.isfinite(loss)
    loss.backward();norms={n:float(v.grad.norm()) for n,v in head.named_parameters() if v.grad is not None}
    assert len(norms)==len(list(head.parameters())) and all(v.grad is not None and torch.isfinite(v.grad).all() for v in head.parameters())
    lr=opt.get_lr();opt.g_step();opt.update_lr();assert all(torch.isfinite(v).all() for v in head.parameters())
    if first_change is None and state(head)!=initial:first_change=STEP
    log.write(json.dumps(dict(step=STEP,loss=float(loss.detach()),lr_before=lr,lr_after=opt.get_lr(),indices=ix.cpu().tolist(),gradient_norms=norms))+'\n')
    if STEP%147==0:log.flush();evaluate(STEP)
  head.zero_grad(set_to_none=True);assert STEP==1470 and state(head)!=initial and first_change is not None
  best=max(validations,key=lambda r:r['metrics']['mAP']);end=validations[-1];m=best['metrics']
  protect=dict(correct_ge70=best['correct']>=70,mAP_gt_mean=m['mAP']>b['mAP'],mS2_ge_mean=m['mS2']>=b['mS2'],MacroF1_ge_mean=m['F1']>=b['F1'])
  protect.update({c+'_recall_ge_mean':m['recall'][i]>=b['recall'][i] for i,c in enumerate(p['class_order'])})
  selected=g/f"checkpoint_step{best['step']:04d}.pt"
  result=dict(state='completed',group=GROUP,updates=1470,selected_step=best['step'],best=best,endpoint=end,selected_checkpoint=str(selected),selected_checkpoint_sha256=sha(selected),initial_state_sha256=initial,endpoint_state_sha256=state(head),first_parameter_change=first_change,ordered_batch_indices_sha256=sequence.hexdigest(),baseline_protection=protect,baseline_candidate=all(protect.values()))
  save(g/'completed.json',result);summary[GROUP]=result
 assert summary['LMF']['ordered_batch_indices_sha256']==summary['MLP']['ordered_batch_indices_sha256']
 lm,ml=summary['LMF']['best'],summary['MLP']['best'];structure=dict(LMF_mAP_gt_MLP=lm['metrics']['mAP']>ml['metrics']['mAP'],LMF_correct_ge_MLP=lm['correct']>=ml['correct'])
 STAGE='protected_source_integrity';assert all(sha(path)==digest for path,digest in READS.items())
 save(H/'protected_inputs_final.json',dict(all_files_unchanged=True,hashes=READS,original_EI_instantiated=False,original_weights_modified=False))
 save(H/'completed.json',dict(state='completed',groups=summary,structure_test=structure,LMF_candidate=summary['LMF']['baseline_candidate'] and all(structure.values()),same_batch_order=True,updates_total=2940,no_Test=True,no_backbone_forward=True,no_search=True,no_extension=True,elapsed_seconds=time.monotonic()-START,peak_reserved_bytes=torch.cuda.max_memory_reserved(),completed_unix=time.time(),next='STOP; report both groups regardless of outcome; server stays on'))
 print('COMPLETED_FIXED_LMF_MLP_COMPARISON',flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  save(H/'failed.json',dict(state='failed',group=GROUP,step=STEP,stage=STAGE,type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),automatic_retry=False));raise
