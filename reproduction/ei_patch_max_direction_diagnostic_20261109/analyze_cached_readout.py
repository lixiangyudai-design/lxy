"""Frozen cached readout arithmetic only; no optimizer, training, or backbone."""
from pathlib import Path
import os,sys,time,json,csv,hashlib,traceback,gc
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import numpy as np
import torch
from max_readout import MaxReadout
from single_label_metrics import evaluate
H=Path(__file__).resolve().parent;R=H.parent
B=R/'ei_three_module_ablation_20261109_fp32';C=R/'ei_dsmil_patch_interface_20261108'
START=time.monotonic();READ={};STAGE='source'
NAMES=['no_amd','dry_amd','pcv','wet_amd']
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def track(p,w=None):
 h=sha(p)
 if w:assert h==w,str(p)
 READ[str(p)]=h;return p
def read(p):return json.loads(track(p).read_text(encoding='utf-8-sig'))
def arr(p):
 track(p)
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def csvsave(n,rows):
 assert rows
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def state(m):
 h=hashlib.sha256()
 for k,v in sorted(m.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
 return h.hexdigest()
def main():
 global STAGE
 save('started.json',dict(pid=os.getpid(),unix=time.time(),training=False,backbone_loaded=False,scope='Read existing Patch caches and freeze selectedM111 affine readout; deterministic arithmetic diagnosis only'))
 protocol=read(H/'protocol.json')
 for n,w in read(H/'payload_SHA256.json').items():track(H/n,w)
 pins=read(B/'cache_pins.json')
 for p,w in pins.items():
  if Path(p).parent==C:track(p,w)
 done=read(B/'completed.json');split=read(B/'split_locked.json')
 cp=B/done['arms']['M111']['checkpoint'];track(cp,done['arms']['M111']['sha256'])
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
 assert torch.cuda.is_available()
 model=MaxReadout().eval().requires_grad_(False);obj=torch.load(cp,map_location='cpu',weights_only=True);model.load_state_dict(obj['state_dict'],strict=True)
 assert sum(p.numel() for p in model.parameters())==6152
 original=state(model);model.cuda();torch.cuda.reset_peak_memory_stats()
 records=[];views=[];metrics=[];outs={};max_reconstruction_error=0.;mean_decomp_error=0.;fp_round_max=0.
 for source in ['val','train']:
  STAGE='cached_'+source
  m=arr(C/f'{source}_metadata.npz');cf=np.load(C/f'{source}_CFP_patches.npy',mmap_mode='r');oc=np.load(C/f'{source}_OCT_patches.npy',mmap_mode='r')
  assert cf.dtype==oc.dtype==np.float32 and cf.shape[1:]==oc.shape[1:]==(1024,768)
  N=len(m['ids']);assert N==(79 if source=='val' else 610)
  ref=np.zeros((N,4),dtype=np.float32);base=np.zeros_like(ref);tags=np.empty(N,dtype='<U16')
  selectors=[('development79',np.arange(79))] if source=='val' else [('fit488',np.asarray(split['fit_indices'])),('internal122',np.asarray(split['holdout_indices']))]
  for tag,idx in selectors:
   a=arr(B/f'M110_{tag}.npz');b=arr(B/f'M111_{tag}.npz')
   assert np.array_equal(m['ids'][idx],a['ids']) and np.array_equal(a['ids'],b['ids']) and np.array_equal(m['labels'][idx],a['labels']) and np.array_equal(a['labels'],b['labels'])
   ref[idx]=b['logits'];base[idx]=a['logits'];tags[idx]=tag
  assert np.array_equal(base,m['baseline_logits'])
  max_logits=[];mean_logits=[];deltas=[];mu_all=[];ext_all=[];bias_all=[];mean_nobias_all=[];roundoff_all=[];fm_all=[];om_all=[];Fmean=[];Omean=[];Fext=[];Oext=[]
  with torch.inference_mode():
   for i in range(N):
    scores={0:[],1:[]};means={0:[],1:[]}
    patches=[(0,-1,cf[i])]+[(1,int(j),oc[j]) for j in range(m['offsets'][i],m['offsets'][i+1])]
    for modality,view,x in patches:
     t=torch.from_numpy(np.array(x,copy=True)).cuda();a=model.branches[modality](t);assert a.shape==(1024,4) and torch.isfinite(a).all()
     top,ix=a.max(0);mu=a.double().mean(0);scores[modality].append(top);means[modality].append(mu)
     top2=a.topk(2,dim=0).values;quant=torch.quantile(a.double(),torch.tensor([.9,.99],dtype=torch.float64,device='cuda'),dim=0)
     avg=mu.cpu().numpy();mx=top.double().cpu().numpy();wi=ix.cpu().numpy();gap=(top2[0]-top2[1]).double().cpu().numpy();std=a.double().std(0,unbiased=False).cpu().numpy();pos=(a>0).double().mean(0).cpu().numpy();quant=quant.cpu().numpy()
     for c in range(4):views.append(dict(split=str(tags[i]),id=str(m['ids'][i]),true_class=NAMES[int(m['labels'][i])],modality='CFP' if modality==0 else 'OCT',view_index=view,class_name=NAMES[c],max_response=float(mx[c]),mean_response=float(avg[c]),max_minus_mean=float(mx[c]-avg[c]),std=float(std[c]),p90=float(quant[0,c]),p99=float(quant[1,c]),top1_top2_gap=float(gap[c]),positive_fraction=float(pos[c]),max_patch_index=int(wi[c]),row=int(wi[c]//32),column=int(wi[c]%32)))
    f=scores[0][0];o=torch.stack(scores[1]).mean(0);g=torch.from_numpy(m['route'][i].copy()).cuda();b=torch.from_numpy(base[i].copy()).cuda()
    df=g[0]*f;do=g[1]*o;delta=df+do;z=b+delta
    assert np.array_equal(z.cpu().numpy(),ref[i]),'Selected output not exact at '+source+'/'+str(i)
    # FP64 dissection of actual FP32 patch responses, with explicit FP32 rounding remainder.
    gm=g.double();fm=means[0][0];om=torch.stack(means[1]).mean(0)
    fmu=gm[0]*fm;omu=gm[1]*om;mu=fmu+omu
    fex=gm[0]*(f.double()-fm);oex=gm[1]*(torch.stack([q.double() for q in scores[1]]).mean(0)-om);ex=fex+oex
    bias=gm[0]*model.branches[0].bias.double()+gm[1]*model.branches[1].bias.double();nb=mu-bias;rounding=delta.double()-(bias+nb+ex)
    fp_round_max=max(fp_round_max,float(rounding.abs().max()))
    err=float((delta.double()-(bias+nb+ex+rounding)).abs().max());mean_decomp_error=max(mean_decomp_error,err);assert err<1e-12
    # One predeclared same-weight diagnostic: mean instead of max, no fitting or selection.
    zmean=(b.double()+mu).cpu().numpy()
    values=[(max_logits,z.cpu().numpy()),(mean_logits,zmean),(deltas,delta.cpu().numpy()),(mu_all,mu.cpu().numpy()),(ext_all,ex.cpu().numpy()),(bias_all,bias.cpu().numpy()),(mean_nobias_all,nb.cpu().numpy()),(roundoff_all,rounding.cpu().numpy()),(fm_all,df.cpu().numpy()),(om_all,do.cpu().numpy()),(Fmean,fmu.cpu().numpy()),(Omean,omu.cpu().numpy()),(Fext,fex.cpu().numpy()),(Oext,oex.cpu().numpy())]
    for collection,value in values:collection.append(value)
   result=dict(ids=m['ids'],labels=m['labels'],counts=m['counts'],route=m['route'],baseline_logits=base,max_logits=np.array(max_logits),sameweight_mean_logits=np.array(mean_logits),delta=np.array(deltas),mean_component=np.array(mu_all),extreme_component=np.array(ext_all),bias_component=np.array(bias_all),mean_no_bias_component=np.array(mean_nobias_all),roundoff=np.array(roundoff_all),CFP_max_component=np.array(fm_all),OCT_max_component=np.array(om_all),CFP_mean_component=np.array(Fmean),OCT_mean_component=np.array(Omean),CFP_extreme_component=np.array(Fext),OCT_extreme_component=np.array(Oext),split=tags)
  for tag,idx in selectors:
   part={k:v[idx] for k,v in result.items()};outs[tag]=part
   with (H/f'{tag}_decomposition.npz').open('xb') as f:np.savez_compressed(f,**part)
   for condition,key in [('BASE','baseline_logits'),('ACTUAL_MAX','max_logits'),('SAME_WEIGHTS_MEAN_DIAGNOSTIC','sameweight_mean_logits')]:
    ev=evaluate(part[key],part['labels'])['metrics']['softmax'];metrics.append(dict(split=tag,condition=condition,N=len(idx),correct=int((part[key].argmax(1)==part['labels']).sum()),**{k:100*ev[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},confusion_matrix=json.dumps(ev['confusion_matrix']),recall=json.dumps(ev['recall']),qualification='Frozen max-trained weights; pooling substitution is NOT independently trained mean control' if condition.startswith('SAME') else 'Existing endpoint reproduced'))
  del cf,oc
  print(json.dumps(dict(stage=STAGE,records=N,seconds=time.monotonic()-START)),flush=True)
 for tag,p in outs.items():
  for i,rid in enumerate(p['ids']):
   y=int(p['labels'][i]);base=p['baseline_logits'][i];z=p['max_logits'][i];mu=p['sameweight_mean_logits'][i];bp=int(base.argmax());zp=int(z.argmax());mp=int(mu.argmax());wrong=z.copy();wrong[y]=-np.inf;c=int(wrong.argmax())
   status='fixed' if bp!=y and zp==y else 'new_error' if bp==y and zp!=y else 'kept_correct' if bp==y else 'kept_wrong'
   row=dict(split=tag,id=str(rid),label=NAMES[y],OCT_count=int(p['counts'][i]),status=status,base_pred=NAMES[bp],max_pred=NAMES[zp],sameweight_mean_pred=NAMES[mp],competitor=NAMES[c],base_margin=float(base[y]-base[c]),max_margin=float(z[y]-z[c]),sameweight_mean_margin=float(mu[y]-mu[c]),route_CFP=float(p['route'][i,0]),route_OCT=float(p['route'][i,1]))
   for key in ['delta','mean_component','extreme_component','bias_component','mean_no_bias_component','roundoff','CFP_max_component','OCT_max_component','CFP_mean_component','OCT_mean_component','CFP_extreme_component','OCT_extreme_component']:
    a=p[key][i];row[key+'_margin']=float(a[y]-a[c])
    row[key+'_true_minus_wet']=float(a[y]-a[3])
    for cc in range(4):row[key+'_'+NAMES[cc]]=float(a[cc])
   for prefix,a in [('base',base),('max',z),('sameweight_mean',mu)]:
    exp=np.exp(a.astype(np.float64)-float(a.max()));prob=exp/exp.sum()
    for cc in range(4):row[prefix+'_logit_'+NAMES[cc]]=float(a[cc]);row[prefix+'_prob_'+NAMES[cc]]=float(prob[cc])
   records.append(row)
 csvsave('record_decomposition.csv',records);csvsave('patch_response_distribution.csv',views);csvsave('fixed_sameweight_diagnostic_metrics.csv',metrics)
 model.cpu();assert state(model)==original and all(not p.requires_grad and p.grad is None for p in model.parameters())
 assert all(sha(p)==w for p,w in READ.items())
 save('completed.json',dict(state='completed',inputs=READ,inputs_unchanged=True,checkpoint_state_before=original,checkpoint_state_after=state(model),old_predictions_exact=True,original_backbone_loaded=False,feature_extraction=False,optimizer_instances=0,backward_calls=0,parameter_updates=0,Test_access=False,mean_max_decomposition_max_error=mean_decomp_error,FP32_roundoff_max_abs=fp_round_max,elapsed_seconds=time.monotonic()-START,peak_reserved_bytes=torch.cuda.max_memory_reserved(),completed_unix=time.time(),next='Independent arithmetic verification and report only; STOP',keep_server_on=True))
if __name__=='__main__':
 try:main()
 except Exception as e:save('failed.json',dict(stage=STAGE,type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),next='STOP_NO_RETRY'));raise
