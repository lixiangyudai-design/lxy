from pathlib import Path
import os,sys,json,hashlib,time,traceback,subprocess
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');sys.dont_write_bytecode=True
P=Path(__file__).resolve().parent;ROOT=P.parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'reproduction/ei_module2_readout_matched_training_20261116'))
import numpy as np
import torch
torch.set_grad_enabled(False)
from experiment import Readouts,statehash
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(n,z):
    with (P/n).open('x',encoding='utf-8') as f:json.dump(z,f,ensure_ascii=False,indent=2)
def arrays(path):
    with np.load(path,allow_pickle=False) as a:return {k:a[k].copy() for k in a.files}
def main():
    t=time.monotonic();p=read(P/'protocol.json');src=ROOT/'reproduction'/p['source_task']
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    for rel,h in p['inputs_SHA256'].items():assert sha(ROOT/rel)==h,rel
    torch.set_num_threads(4);torch.manual_seed(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    train=arrays(src/'paired_training_features.npz');dev=arrays(ROOT/p['reference_relative'])
    initial=torch.load(src/'initial_readouts.pt',map_location='cpu',weights_only=True);end=torch.load(src/'M_MEAN_READOUT/readouts_step0200.pt',map_location='cpu',weights_only=True)['state']
    sources={'train':dict(ids=train['ids'].ravel(),labels=train['labels'].ravel(),counts=train['counts'].ravel(),anchors=train['anchor_indices'].ravel(),CFP=train['CFP_CLS'].reshape(-1,768),single=train['OCT_single_CLS'].reshape(-1,768),mean=train['OCT_mean_CLS'].reshape(-1,768),views=train['OCT_per_view_CLS'],offsets=train['OCT_offsets']),
             'dev':dict(ids=dev['ids'],labels=dev['labels'],counts=dev['counts'],anchors=np.zeros(len(dev['ids']),int),CFP=dev['A_CFP_CLS'],single=dev['A_OCT_CLS'],mean=dev['B_OCT_CLS'],views=dev['OCT_per_view_CLS'],offsets=dev['offsets'])}
    checks=[];outputs={}
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for name,data in sources.items():
            for label,state in [('initial',initial),('M200',end)]:
                h=Readouts(state).cuda().eval().requires_grad_(False);before=statehash(h.state_dict());z={k:data[k] for k in ['ids','labels','counts','anchors','offsets']};z.update({k:[] for k in ['single','mean','CFP','OCT_mean','route']});all_views=np.empty((len(data['views']),4),np.float32)
                for at in range(0,len(data['ids']),8):
                    stop=min(at+8,len(data['ids']));hf=torch.from_numpy(data['CFP'][at:stop]).cuda();hs=torch.from_numpy(data['single'][at:stop]).cuda();hm=torch.from_numpy(data['mean'][at:stop]).cuda()
                    s=h(hf,hs);m=h(hf,hm)
                    for k,v in dict(single=s[0],mean=m[0],CFP=m[2][0],OCT_mean=m[2][1],route=m[3]).items():z[k].extend(v.float().cpu().numpy())
                    for slot in range(int(data['counts'][at:stop].max())):
                        ix=[int(data['offsets'][i]+(slot if slot<data['counts'][i] else 0)) for i in range(at,stop)]
                        score=h.oct(torch.from_numpy(data['views'][ix]).cuda()).float().cpu().numpy()
                        for row,i in enumerate(range(at,stop)):
                            if slot<data['counts'][i]:all_views[data['offsets'][i]+slot]=score[row]
                z={k:np.asarray(v) for k,v in z.items()};z['view_logits']=all_views
                if label=='initial':
                    if name=='train':
                        assert np.array_equal(z['single'],train['initial_single'].reshape(-1,4));assert np.array_equal(z['mean'],train['initial_mean'].reshape(-1,4))
                    else:
                        assert np.array_equal(z['single'],dev['A_single']) and np.array_equal(z['mean'],dev['B_mean'])
                        assert np.array_equal(all_views,dev['OCT_per_view_logits'])
                    checks.append(dict(split=name,state='initial',native_cached_scores_bitwise_exact=True))
                elif name=='dev':
                    original=arrays(src/'M_MEAN_READOUT/heldout_step0200.npz');assert np.array_equal(z['mean'],original['fused']);checks.append(dict(split=name,state=label,endpoint_bitwise_exact=True))
                assert statehash(h.state_dict())==before and all(v.grad is None for v in h.parameters())
                assert all(np.isfinite(v).all() for v in z.values() if v.dtype.kind=='f')
                file=f'{name}_{label}_scores.npz'
                with (P/file).open('xb') as f:np.savez_compressed(f,**z)
                outputs[file]=sha(P/file)
    for rel,v in p['inputs_SHA256'].items():assert sha(ROOT/rel)==v,rel
    save('completed.json',dict(state='PASS_FROZEN_READOUT_SCORES',outputs_SHA256=outputs,checks=checks,source_weights_unchanged=True,encoder_forward_calls=0,optimizer_steps=0,backward_calls=0,Test=False,seconds=time.monotonic()-t))
if __name__=='__main__':
    try:main()
    except Exception:save('FAILED.json',dict(state='STOP',traceback=traceback.format_exc()));raise
