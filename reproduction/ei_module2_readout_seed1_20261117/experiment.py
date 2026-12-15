"""One paired200 readout experiment. Original EI stays frozen, no Test."""
from pathlib import Path
import os,sys,json,time,hashlib,csv,copy,random,subprocess,traceback,argparse
os.environ.setdefault('EI_USE_SDPA','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(HERE))
import numpy as np
import torch
from torch import nn
from bag_data import RecordOCTBags,collate_bags
from bag_forward import BagMeanForward,original_ei_loss_parts

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(n,z):
    with (HERE/n).open('x',encoding='utf-8') as f:json.dump(z,f,ensure_ascii=False,indent=2,allow_nan=False)
def csvsave(n,rows):
    with (HERE/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def npzsave(n,z):
    assert all(np.isfinite(v).all() for v in z.values() if v.dtype.kind=='f')
    with (HERE/n).open('xb') as f:np.savez_compressed(f,**z)
def arrays(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def statehash(state):
    h=hashlib.sha256()
    for n,v in sorted(state.items()):
        v=v.detach().cpu().contiguous();h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def seed():
    value=read(HERE/'protocol_locked.json')['seed']
    random.seed(value);np.random.seed(value);torch.manual_seed(value);torch.cuda.manual_seed_all(value)
def emit(z):print(json.dumps(z,ensure_ascii=True),flush=True)
def setup():
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),'GPU occupied'
    torch.set_num_threads(4);seed();torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
    p=read(HERE/'protocol_locked.json');src=ROOT/'reproduction'/p['upstream_run']
    for n,h in p['source_code_SHA256'].items():assert sha(ROOT/n)==h,n
    for n,h in p['metadata_SHA256'].items():assert sha(src/n)==h,n
    for n,h in p['engineering_sources'].items():assert sha(HERE/n)==h,n
    for name,key in [('fit_balance','train_annotation_SHA256'),('fit_unique','fit_unique_annotation_SHA256'),('heldout122','heldout_annotation_SHA256')]:assert sha(src/f'collections/{name}/anno.txt')==p[key]
    assert sha(src/'checkpoints/EI/runs_0/best_model.pkl')==p['EI_checkpoint_SHA256']
    assert sha(ROOT/p['reference_relative'])==p['reference_SHA256']
    return p,src
def config(src):
    c=read(src/'configs/EI.json');c['paths']['image_root']=read(src/'runtime_verified.json')['image_root'];c['training_params']['num_workers']=0;return c
def load_ei(p,src):
    from nets import build_model
    c=config(src);tp=c['training_params'];proc=build_model(tp['net'],tp,False,'mmc',0);ei=proc.model
    assert not hasattr(ei,'smsa_adapters')
    w=torch.load(src/'checkpoints/EI/runs_0/best_model.pkl',map_location='cpu',weights_only=True);assert statehash(w)==p['EI_state_SHA256'];ei.load_state_dict(w,strict=True);del w
    ei.cuda().eval().requires_grad_(False);assert statehash(ei.state_dict())==p['EI_state_SHA256'];return ei,c

class Readouts(nn.Module):
    def __init__(self,initial):
        super().__init__();self.cfp=nn.Linear(768,4);self.oct=nn.Linear(768,4);self.route=nn.Linear(1536,2)
        self.load_state_dict(initial,strict=True)
        assert sum(v.numel() for v in self.parameters())==9226
    def forward(self,hf,ho,first=None):
        sf=self.cfp(hf);so=self.oct(ho);w=self.route(torch.cat([hf,ho],1).detach()).softmax(1)
        fused=(torch.stack([sf,so],1).detach()*w[:,:,None]).sum(1)
        return fused,first,{0:sf,1:so},w
def initial_state(ei):
    return {f'{target}.{k}':v.detach().cpu().clone() for target,module in [('cfp',ei.second_backbones['0'].fc),('oct',ei.second_backbones['1'].fc),('route',ei.route)] for k,v in module.state_dict().items()}
def evaluate_readout(head,reference,key):
    vals={k:[] for k in ['fused','CFP','OCT','route']}
    hO='A_OCT_CLS' if key=='single' else 'B_OCT_CLS'
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for start in range(0,len(reference['ids']),8):
            hf=torch.from_numpy(reference['A_CFP_CLS'][start:start+8]).cuda();ho=torch.from_numpy(reference[hO][start:start+8]).cuda()
            out=head(hf,ho)
            for n,v in dict(fused=out[0],CFP=out[2][0],OCT=out[2][1],route=out[3]).items():vals[n].extend(v.float().cpu().numpy())
    return {k:np.asarray(v) for k,v in vals.items()}

def extract():
    from data import build_dataloader
    p,src=setup();t=time.monotonic();save('extract_started.json',dict(pid=os.getpid(),unix=time.time(),training_updates=0))
    ei,c=load_ei(p,src);initial=initial_state(ei)
    torch.save(initial,HERE/'initial_readouts.pt');head=Readouts(initial).cuda().eval().requires_grad_(False)
    ref=arrays(ROOT/p['reference_relative']);gates=[]
    for mode,pre in [('single','A'),('mean','B')]:
        z=evaluate_readout(head,ref,mode)
        expected={'fused':pre+('_single' if pre=='A' else '_mean'),'CFP':pre+'_CFP','OCT':pre+'_OCT','route':pre+'_route'}
        for k,rkey in expected.items():assert np.array_equal(z[k],ref[rkey]),('STOP_STEP0_READOUT',mode,k,float(abs(z[k]-ref[rkey]).max()))
        gates.append(dict(mode=mode,all122_fused_branch_route_exact=True,max_difference=0))
    save('step0_readout_equivalence.json',dict(status='PASS_BITWISE',gates=gates,initial_readouts_SHA256=sha(HERE/'initial_readouts.pt')))
    base=build_dataloader(c['paths'],c['training_params'],c['augmentation_params'],'fit_balance',str(src/'mapping.json'),True).dataset
    split=read(src/'split_locked.json');fit=set(split['fit_ids']);held=set(split['holdout_ids'])
    assert len(base)==936 and set(r for r,y in base.lst)==fit and len(fit)==488 and not(fit&held)
    seed();loader=torch.utils.data.DataLoader(RecordOCTBags(base),batch_size=8,shuffle=True,num_workers=0,collate_fn=collate_bags,generator=torch.Generator().manual_seed(p['seed']))
    wrapper=BagMeanForward(ei).eval().requires_grad_(False);data={};seen=set();steps=0;epoch=0;trace=[];flat_views=[];offsets=[0]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        while steps<p['updates_each']:
            epoch+=1
            for batch in loader:
                assert set(batch.record_ids)<=fit and not(set(batch.record_ids)&held)
                batch=batch.to('cuda');out,d=wrapper(batch,mode='mean',return_details=True)
                hs=torch.stack([bag[ix] for bag,ix in zip(d['OCT_CLS_bags'],batch.anchor_indices)])
                single=head(d['CFP_CLS'],hs);mean=head(d['CFP_CLS'],d['pooled_OCT_CLS'])
                assert torch.equal(mean[0],out[0]) and torch.equal(mean[3],out[3]) and all(torch.equal(mean[2][k],out[2][k]) for k in [0,1])
                if steps==0:
                    native=ei(batch.anchors)
                    assert torch.equal(native[0],single[0]) and torch.equal(native[3],single[3]) and all(torch.equal(native[2][k],single[2][k]) for k in [0,1])
                    save('training_first_batch_equivalence.json',dict(single_native_exact=True,mean_native_exact=True,train_random_anchor_preserved=True,no_updates=True))
                vals=dict(CFP_CLS=d['CFP_CLS'],OCT_single_CLS=hs,OCT_mean_CLS=d['pooled_OCT_CLS'],first_CFP=out[1][0],first_OCT=out[1][1],initial_single=single[0],initial_mean=mean[0])
                for k,v in vals.items():data.setdefault(k,[]).append(v.float().cpu().numpy())
                for k,v in dict(ids=np.asarray(batch.record_ids),labels=batch.labels.cpu().numpy(),counts=np.asarray(batch.counts),anchor_indices=np.asarray(batch.anchor_indices)).items():data.setdefault(k,[]).append(v)
                for bag in d['OCT_CLS_bags']:flat_views.extend(bag.float().cpu().numpy());offsets.append(offsets[-1]+len(bag))
                seen.update(batch.record_ids);steps+=1
                trace.append(dict(step=steps,epoch=epoch,record_ids=list(batch.record_ids),anchor_indices=list(batch.anchor_indices),OCT_counts=list(batch.counts)))
                if steps%20==0:emit(dict(phase='paired_feature_stream',step=steps,seconds=time.monotonic()-t))
                if steps>=p['updates_each']:break
    assert seen==fit and steps==200
    z={k:np.asarray(v) for k,v in data.items()};z['OCT_per_view_CLS']=np.asarray(flat_views);z['OCT_offsets']=np.asarray(offsets)
    npzsave('paired_training_features.npz',z);save('paired_batch_trace.json',trace)
    assert statehash(ei.state_dict())==p['EI_state_SHA256'] and all(v.grad is None and not v.requires_grad for v in ei.parameters())
    for n,h in p['source_code_SHA256'].items():assert sha(ROOT/n)==h,n
    save('extract_completed.json',dict(state='COMPLETE_200_PAIRED_AUGMENTED_BATCH_CACHE',steps=200,records_per_step=8,unique_seen=488,unique_source='formal fit488 only, in-sample training not OOF',cache_SHA256=sha(HERE/'paired_training_features.npz'),initial_readouts_SHA256=sha(HERE/'initial_readouts.pt'),batch_trace_SHA256=sha(HERE/'paired_batch_trace.json'),source_model_unchanged=True,seconds=time.monotonic()-t,peak_allocated_bytes=torch.cuda.max_memory_allocated(),parameter_updates=0,Test=False))
    emit(dict(phase='extract_complete',seconds=time.monotonic()-t))

def train():
    from nets.optimizer import Optimizer
    p,src=setup();t=time.monotonic();receipt=read(HERE/'extract_completed.json')
    assert sha(HERE/'paired_training_features.npz')==receipt['cache_SHA256'] and sha(HERE/'initial_readouts.pt')==receipt['initial_readouts_SHA256']
    z=arrays(HERE/'paired_training_features.npz');ref=arrays(ROOT/p['reference_relative']);initial=torch.load(HERE/'initial_readouts.pt',map_location='cpu',weights_only=True)
    assert z['labels'].shape==(200,8) and not(set(z['ids'].ravel())&set(ref['ids']))
    fixed={k:sha(HERE/k) for k in ['protocol_locked.json','paired_training_features.npz','initial_readouts.pt','paired_batch_trace.json']}
    save('training_started.json',dict(unix=time.time(),pid=os.getpid(),arms=p['arms'],updates_each=200))
    train_t={k:torch.from_numpy(v).cuda() for k,v in z.items() if k in ['CFP_CLS','OCT_single_CLS','OCT_mean_CLS','first_CFP','first_OCT','labels']}
    finals={};histories={}
    for arm,kind in [('S_SINGLE_READOUT','single'),('M_MEAN_READOUT','mean')]:
        folder=HERE/arm;folder.mkdir(exist_ok=False);seed();head=Readouts(initial).cuda().train();head.requires_grad_(True)
        assert statehash(head.state_dict())==statehash(initial)
        tp=copy.deepcopy(config(src)['training_params']);assert tp['optimizer']=='SGD' and tp['lr']==.001 and tp['momentum']==.95 and tp['weight_decay']==.0001 and tp['inter_val']==118
        opt=Optimizer([head],tp);rows=[];targets=[]
        for step in range(200):
            hf=train_t['CFP_CLS'][step];ho=train_t['OCT_single_CLS' if kind=='single' else 'OCT_mean_CLS'][step];y=train_t['labels'][step]
            first={0:train_t['first_CFP'][step],1:train_t['first_OCT'][step]};opt.z_grad();lr=opt.get_lr()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=head(hf,ho,first);parts=original_ei_loss_parts(out,y,tp);loss=sum(parts.values())
            assert torch.isfinite(loss).all()
            loss.backward();group_norm={}
            for name,param in head.named_parameters():assert param.grad is not None and torch.isfinite(param.grad).all(),name
            for name,module in [('CFP',head.cfp),('OCT',head.oct),('router',head.route)]:group_norm[name]=float(torch.sqrt(sum(v.grad.float().square().sum() for v in module.parameters())))
            assert sum(group_norm.values())>0
            opt.g_step();opt.update_lr();assert all(torch.isfinite(v).all() for v in head.parameters())
            rows.append(dict(step=step+1,lr_before=lr,total_loss=float(loss.detach()),**{k+'_loss':float(v.detach()) for k,v in parts.items()},**{k+'_gradient_norm':v for k,v in group_norm.items()}))
            if (step+1)%50==0:emit(dict(phase='training',arm=arm,step=step+1,loss=float(loss.detach()),seconds=time.monotonic()-t))
        head.zero_grad(set_to_none=True);head.eval();end=evaluate_readout(head,ref,kind)
        npzsave(arm+'/heldout_step0200.npz',dict(ids=ref['ids'],labels=ref['labels'],counts=ref['counts'],**end))
        state={n:v.detach().cpu().clone() for n,v in head.state_dict().items()}
        torch.save(dict(format='original_EI_readout_triplet_v1',state=state,arm=arm,updates=200,source_EI_checkpoint_SHA256=p['EI_checkpoint_SHA256'],protocol_SHA256=sha(HERE/'protocol_locked.json')),folder/'readouts_step0200.pt')
        csvsave(arm+'/training_loss.csv',rows)
        save(arm+'/completed.json',dict(state='COMPLETE_FIXED200',updates=200,trainable_existing_parameters=9226,new_parameters=0,checkpoint_SHA256=sha(folder/'readouts_step0200.pt'),output_SHA256=sha(folder/'heldout_step0200.npz'),batch_trace_SHA256=receipt['batch_trace_SHA256'],no_intermediate_validation=True,endpoint_heldout_records=122))
        finals[arm]=state;histories[arm]=rows
    assert all(torch.equal(finals['S_SINGLE_READOUT'][n],finals['M_MEAN_READOUT'][n]) for n in initial if n.startswith('cfp.')),'Matched CFP head unexpectedly diverged'
    for k,h in fixed.items():assert sha(HERE/k)==h,k
    save('training_completed.json',dict(state='COMPLETE_TWO_FIXED200_ARMS_STOPPED',updates_each=200,trainable_parameters_each=9226,CFP_heads_exact_between_arms=True,shared_paired_augmented_feature_cache=True,seconds=time.monotonic()-t,Test=False,dev79=False,median=False,no_more_training=True))

def replay():
    from data import build_dataloader
    p,src=setup();t=time.monotonic();assert (HERE/'training_completed.json').is_file()
    ei,c=load_ei(p,src);allowed=set(p['trainable_existing_names']);frozen_initial=statehash({n:v for n,v in ei.state_dict().items() if n not in allowed})
    original=build_dataloader(c['paths'],c['training_params'],c['augmentation_params'],'heldout122',str(src/'mapping.json'),False).dataset
    loader=torch.utils.data.DataLoader(RecordOCTBags(original),batch_size=8,shuffle=False,num_workers=0,collate_fn=collate_bags)
    wrapper=BagMeanForward(ei).eval().requires_grad_(False);proof=[]
    for arm,mode in [('S_SINGLE_READOUT','single'),('M_MEAN_READOUT','mean')]:
        cp=HERE/arm/'readouts_step0200.pt';record=read(HERE/arm/'completed.json');assert sha(cp)==record['checkpoint_SHA256']
        state=torch.load(cp,map_location='cpu',weights_only=True)['state']
        for target,module in [('cfp',ei.second_backbones['0'].fc),('oct',ei.second_backbones['1'].fc),('route',ei.route)]:module.load_state_dict({k:state[target+'.'+k] for k in ['weight','bias']},strict=True)
        assert statehash({n:v for n,v in ei.state_dict().items() if n not in allowed})==frozen_initial
        expected=arrays(HERE/arm/'heldout_step0200.npz');done=0
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for batch in loader:
                b=batch.to('cuda');out=wrapper(b,mode=mode);n=len(b.record_ids)
                for key,value in dict(fused=out[0],CFP=out[2][0],OCT=out[2][1],route=out[3]).items():
                    actual=value.float().cpu().numpy();assert np.array_equal(actual,expected[key][done:done+n]),('ENDPOINT_PRODUCTION_REPLAY_MISMATCH',arm,key,done)
                assert list(b.record_ids)==expected['ids'][done:done+n].tolist();done+=n
        assert done==122 and all(v.grad is None and not v.requires_grad for v in ei.parameters())
        proof.append(dict(arm=arm,records=done,all_fused_branch_route_exact=True,max_difference=0,only_six_trained_tensors_loaded_in_memory=True,source_checkpoint_unchanged=True))
        emit(dict(phase='production_replay',arm=arm,state='PASS_BITWISE',seconds=time.monotonic()-t))
    for n,h in p['source_code_SHA256'].items():assert sha(ROOT/n)==h,n
    assert sha(src/'checkpoints/EI/runs_0/best_model.pkl')==p['EI_checkpoint_SHA256']
    save('production_replay_completed.json',dict(state='PASS_BOTH_FIXED_ENDPOINTS_FULL_EI_BITWISE',proof=proof,frozen_nonreadout_state_unchanged=True,source_checkpoint_unchanged=True,seconds=time.monotonic()-t,parameter_updates=0,Test=False,no_automatic_followup=True))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['extract','train','replay']);phase=parser.parse_args().phase
    try:{'extract':extract,'train':train,'replay':replay}[phase]()
    except Exception:
        save(f'FAILED_{phase}_{time.time_ns()}.json',dict(state='STOP_NO_AUTO_RETRY',traceback=traceback.format_exc()));raise
