import os,sys,json,hashlib,math,copy,traceback,csv
from pathlib import Path
import numpy as np
import torch
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(P))
from adaptation import Adaptation,ALLOWED
from reproduction.branch_diagnostic_20261019 import sha,read,save,now
from reproduction.shared_gate_control_20261019 import tensor_hash
from reproduction.demo_bimodal_interface_20261021.bimodal_demo import BimodalDeMo,GROUPS
from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate
OLD=ROOT/'reproduction/demo_paired_screen_20261022';OWNED=P
def verify(s):assert all(sha(f)==h for f,h in s.items()),'source/cache hash drift'
def sources():return read(P/'audit/source_manifest.json')
def checkpoint():
    x=torch.load(OLD/'run/demo/best_head.pt',map_location='cpu',weights_only=True)
    assert x['iteration']==441;return x['state_dict']
def frozen(m):return tensor_hash([(n,t) for n,t in m.demo.state_dict().items() if n not in ALLOWED[m.arm]])
def audit():
    dest=P/'audit';dest.mkdir();s=read(ROOT/'reproduction/demo_class_conditioned_fusion_20261022/prepare/source_manifest.json')
    for name in ['demo_bimodal_interface_20261021/bimodal_demo.py','demo_residual_bimodal_20261022/residual_demo.py','demo_group_diagnostic_20261022/run_diagnostic_v2.py','demo_class_conditioned_fusion_20261022/experiment.py','demo_metric_audit_20261022/single_label_metrics.py']:
        f=ROOT/'reproduction'/name;s[str(f)]=sha(f)
    for f in P.glob('*.py'):s[str(f)]=sha(f)
    for f in P.glob('*config.json'):s[str(f)]=sha(f)
    s[str(P/'protocol.json')]=sha(P/'protocol.json');s[str(OLD/'run/demo/best_head.pt')]=sha(OLD/'run/demo/best_head.pt')
    verify(s);assert sha(OLD/'run/demo/best_head.pt')=='fba0351d5bde4084e15090ba0804192afbf936c773f521d7ba53d036c58bed8b'
    meta=torch.load(OLD/'cache/metadata.pt',map_location='cpu',weights_only=True)
    mapping=read(ROOT/'datasplit/mapping_mmc-amd.json');assert mapping=={'no_amd':0,'dry_amd':1,'pcv':2,'wet_amd':3}
    for split,folder in [('train','mmc-amd_train_balance'),('val','mmc-amd_val')]:
        rows=[l.split('\t') for l in (ROOT/'datasplit'/folder/'anno.txt').read_text().splitlines()];ids={r[0]:r[1] for r in rows}
        assert set(ids)==set(meta[split]['ids']) and all(mapping[ids[i]]==int(y) for i,y in zip(meta[split]['ids'],meta[split]['labels']))
    assert not set(meta['train']['ids'])&set(meta['val']['ids'])
    assert (OLD/'cache/train_tokens.npy').exists() and (OLD/'cache/val_tokens.npy').exists()
    assert tensor_hash(checkpoint().items())=='5762629ea241248d6d1a05450be95ec7bf4e4643a89cb409519729ef1d02a7c0'
    save(dest/'source_manifest.json',s);save(dest/'passed.json',{'state':'passed','time':now(),'current_historical_SHA_verified':True,'current_annotation_cache_labels_match':True,'token_cache_available_for_pregate_extraction':True,'patient_independence_confirmed':False,'no_Test':True})
    (P/'阶段一只读审计报告.md').write_text('# 阶段一只读审计报告\n\n当前服务器源码、原EI＋MSRA检查点、DeMo441检查点、token缓存及其来源SHA核验通过。实际训练/验证标注与缓存ID和标签一致，图像ID无交叉。\n\n原分类器已训练；原门控由reduce.0、冻结reduce.2 BN、gate_q/gate_k产生，在专家输出之后、拼接之前相乘。专家前三组顺序CFP/OCT/Joint，各64维。不是在最终192维再次缩放。\n\n本地重统计610唯一训练记录、1168平衡行：155/19/144/292→292/292/292/292。没有可核实患者ID；文件名去眼别代理无交叉，仍不能证明患者独立。详见stage1_local_audit.json。\n\n仅使用train/val；不访问Test。下一阶段须重建79例原logits及通过全部冻结/梯度检查后才能训练。',encoding='utf8')
def prepare():
    global OWNED
    OWNED=P/'prepare';OWNED.mkdir();save(OWNED/'started.json',{'pid':os.getpid(),'time':now()});s=sources();verify(s)
    assert read(P/'audit/passed.json')['state']=='passed'
    state=checkpoint();head=BimodalDeMo().requires_grad_(False).cuda().eval();head.load_state_dict(state)
    initial=tensor_hash(head.state_dict().items());meta=torch.load(OLD/'cache/metadata.pt',map_location='cpu',weights_only=True);manifest={}
    for split in ['train','val']:
        mm=np.load(OLD/f'cache/{split}_tokens.npy',mmap_mode='r');allv={k:[] for k in ['groups','experts','gates','fused','scores']};buf={};hooks=[]
        for j in range(3):hooks.append(head.experts[0][j].register_forward_hook(lambda m,x,y,j=j:buf.__setitem__(j,y.detach().clone())))
        try:
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                for i in range(0,len(mm),8):
                    x=torch.from_numpy(np.array(mm[i:i+8],copy=True)).cuda()
                    z,d=head(x[:,0,1:],x[:,1,1:],x[:,0,0],x[:,1,0],True)
                    values={'groups':d['groups'],'experts':torch.stack([buf[j] for j in range(3)],1),'gates':d['gates'][:,0],'fused':d['features'],'scores':z}
                    assert values['groups'].dtype==values['experts'].dtype==torch.bfloat16
                    assert values['gates'].dtype==values['fused'].dtype==torch.float32
                    for k,v in values.items():allv[k].append(v.float().cpu().numpy())
        finally:
            for h in hooks:h.remove()
        a={k:np.concatenate(v) for k,v in allv.items()};a.update(ids=np.array(meta[split]['ids']),labels=meta[split]['labels'].numpy())
        assert np.array_equal(a['fused'],(a['experts']*a['gates'][:,:,None]).reshape(len(mm),192))
        if split=='val':
            old=np.load(OLD/'run/demo/validation_step0441.npz');assert all(np.array_equal(a[k],old[k]) for k in ['ids','labels','scores'])
        path=OWNED/f'{split}_intermediates.npz';np.savez_compressed(path,**a);manifest[str(path)]=sha(path)
    assert tensor_hash(head.state_dict().items())==initial
    checks={};val=np.load(OWNED/'val_intermediates.npz');train=np.load(OWNED/'train_intermediates.npz');ix=[i for c in range(4) for i in np.flatnonzero(train['labels']==c)[:2]]
    for arm in ['D0','D1','D2','D3']:
        m=Adaptation(state,arm).cuda().train();before=frozen(m);scores=[]
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            for i in range(0,79,8):scores.append(m(torch.from_numpy(val['groups'][i:i+8].copy()).cuda().bfloat16(),torch.from_numpy(val['experts'][i:i+8].copy()).cuda().bfloat16())[0].float().cpu().numpy())
        z=np.concatenate(scores);assert np.array_equal(z,val['scores']),arm+' step0 mismatch'
        norms=[]
        if arm!='D0':
            opt=torch.optim.SGD([p for p in m.parameters() if p.requires_grad],lr=.01,momentum=.9,weight_decay=.0001)
            for step in range(2):
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    out=m(torch.from_numpy(train['groups'][ix].copy()).cuda().bfloat16(),torch.from_numpy(train['experts'][ix].copy()).cuda().bfloat16())[0];loss=torch.nn.functional.cross_entropy(out.float(),torch.from_numpy(train['labels'][ix]).cuda())
                loss.backward();n={k:float(p.grad.norm()) for k,p in m.demo.named_parameters() if p.requires_grad}
                assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in m.parameters() if p.requires_grad)
                opt.step();norms.append(n);assert frozen(m)==before
        assert all(not sub.training for sub in m.demo.modules())
        checks[arm]={'max_logit_difference':0,'prediction_changes':0,'gradients':norms,'frozen_hash_unchanged':True,'trainable_names':list(ALLOWED[arm]),'trainable_count':sum(p.numel() for p in m.parameters() if p.requires_grad)}
    verify(s);save(OWNED/'cache_manifest.json',manifest);save(OWNED/'passed.json',{'state':'passed','time':now(),'checks':checks,'all79_logits_exact':True,'smoke_states_discarded':True,'frozen_BN_statistics_unchanged':True,'no_Test':True});os.sync()
def eligible(m):return round(m['accuracy']*79)>=69 and m['mS2']>=.8926492241223802 and m['recall'][1]>=.8 and m['recall'][2]>=.8 and m['recall'][0]>=1 and m['recall'][3]>=14/19
def run():
    global OWNED
    OWNED=P/'run';OWNED.mkdir();save(OWNED/'started.json',{'time':now(),'pid':os.getpid()});assert read(P/'formal_launch_review.json')['state']=='passed';assert read(P/'prepare/passed.json')['state']=='passed'
    s=sources();verify(s);cache=read(P/'prepare/cache_manifest.json');verify(cache)
    tr=np.load(P/'prepare/train_intermediates.npz');va=np.load(P/'prepare/val_intermediates.npz');meta=torch.load(OLD/'cache/metadata.pt',map_location='cpu',weights_only=True)
    state=checkpoint();summary={}
    for arm in ['D0','D1','D2','D3']:
        dest=OWNED/arm;dest.mkdir();m=Adaptation(state,arm).cuda().train();fh=frozen(m);assert tensor_hash(m.demo.state_dict().items())==tensor_hash(state.items())
        save(dest/'initialization.json',{'time':now(),'independent_DeMo441_initialization':True,'state_sha256':tensor_hash(state.items()),'trainable_names':list(ALLOWED[arm]),'trainable_count':sum(p.numel() for p in m.parameters() if p.requires_grad)})
        rows=[];best=None;candidate=None
        def validate(step,mean_loss):
            nonlocal best,candidate
            before=tensor_hash(m.demo.state_dict().items());scores=[];gates=[]
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                for i in range(0,79,8):
                    z,g,f=m(torch.from_numpy(va['groups'][i:i+8].copy()).cuda().bfloat16(),torch.from_numpy(va['experts'][i:i+8].copy()).cuda().bfloat16());scores.append(z.float().cpu().numpy());gates.append(g.cpu().numpy())
            z=np.concatenate(scores);g=np.concatenate(gates);assert before==tensor_hash(m.demo.state_dict().items()) and frozen(m)==fh
            if step==0:assert np.array_equal(z,va['scores'])
            metrics=evaluate(z,va['labels'])['metrics']['softmax'];ce=float(torch.nn.functional.cross_entropy(torch.from_numpy(z),torch.from_numpy(va['labels'])))
            row={'iteration':step,'time':now(),'metrics':metrics,'validation_CE':ce,'train_CE_last_interval':mean_loss,'eligible':eligible(metrics),'state_sha256':before};rows.append(row)
            payload={'state_dict':{n:t.detach().cpu().clone() for n,t in m.demo.state_dict().items()},'iteration':step,'arm':arm}
            if best is None or metrics['mAP']>best['metrics']['mAP']:best=row;torch.save(payload,dest/'best_mAP.pt')
            if row['eligible'] and (candidate is None or metrics['mAP']>candidate['metrics']['mAP']):candidate=row;torch.save(payload,dest/'best_candidate.pt')
            save(dest/f'validation_step{step:04d}.json',row);np.savez_compressed(dest/f'validation_step{step:04d}.npz',ids=va['ids'],labels=va['labels'],scores=z,gates=g)
            print(json.dumps({'arm':arm,'step':step,'correct':round(metrics['accuracy']*79),'mS2':metrics['mS2'],'eligible':row['eligible']}),flush=True)
        validate(0,None)
        if arm!='D0':
            opt=torch.optim.SGD([p for p in m.parameters() if p.requires_grad],lr=.01,momentum=.9,weight_decay=.0001);rng=torch.Generator().manual_seed(0);balanced=meta['balanced_index'];perm=balanced[torch.randperm(len(balanced),generator=rng)];cursor=0;losses=[]
            with (dest/'training.jsonl').open('x') as log:
                for step in range(1,1471):
                    if cursor>=len(perm):perm=balanced[torch.randperm(len(balanced),generator=rng)];cursor=0
                    ix=perm[cursor:cursor+8].numpy();cursor+=8;lr=.01*step/147 if step<=147 else 1e-6+(.01-1e-6)*.5*(1+math.cos(math.pi*(step-147)/1323));opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True)
                    with torch.autocast('cuda',dtype=torch.bfloat16):z,g,f=m(torch.from_numpy(tr['groups'][ix].copy()).cuda().bfloat16(),torch.from_numpy(tr['experts'][ix].copy()).cuda().bfloat16());loss=torch.nn.functional.cross_entropy(z.float(),torch.from_numpy(tr['labels'][ix]).cuda())
                    loss.backward();assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad);opt.step();assert frozen(m)==fh
                    losses.append(float(loss.detach()));log.write(json.dumps({'iteration':step,'indices':ix.tolist(),'labels':tr['labels'][ix].tolist(),'lr':lr,'CE':losses[-1]})+'\n')
                    if step%147==0:log.flush();validate(step,float(np.mean(losses[-147:])))
        torch.save({'state_dict':{n:t.detach().cpu().clone() for n,t in m.demo.state_dict().items()},'iteration':0 if arm=='D0' else 1470,'arm':arm},dest/'final.pt')
        summary[arm]={'best_mAP':best,'candidate':candidate,'final':rows[-1],'frozen_unchanged':frozen(m)==fh,'checkpoints':{f.name:sha(f) for f in dest.glob('*.pt')}}
    verify(s);verify(cache);save(OWNED/'completed.json',{'state':'completed','time':now(),'arms':summary,'no_Test':True,'server_kept_on':True,'source_cache_unchanged':True});os.sync()
if __name__=='__main__':
    torch.set_num_threads(4);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    try:globals()[sys.argv[1]]()
    except Exception as exc:save(OWNED/('failed_'+sys.argv[1]+'.json'),{'time':now(),'error':str(exc),'traceback':traceback.format_exc()});raise
