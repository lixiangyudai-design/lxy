"""Read-only 2x2 linear OCT readout on cached CLS; never builds an EI model."""
from pathlib import Path
import os,sys,json,hashlib,time,subprocess,traceback
os.environ.setdefault('EI_USE_SDPA','1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
import numpy as np
import torch
import torch.nn.functional as F

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def save(n,z):
    with (HERE/n).open('x',encoding='utf-8') as f:json.dump(z,f,ensure_ascii=False,indent=2,allow_nan=False)
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def emit(z):print(json.dumps(z,ensure_ascii=True),flush=True)


def main():
    started=time.monotonic();save('started.json',dict(pid=os.getpid(),unix=time.time(),scope='CACHED_CLS_LINEAR_ARITHMETIC_ONLY'))
    p=read(HERE/'protocol_locked.json')
    for n,h in p['input_SHA256'].items():assert sha(ROOT/n)==h,n
    assert sha(HERE/'cached_head_probe.py')==p['code_SHA256']
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True).strip(),'GPU occupied'
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(4);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
    run=ROOT/'reproduction/ei_full_single_multi_matched_training_20261117'
    cross=ROOT/'reproduction/ei_full_single_multi_cross_eval_20261117'
    data={'A':load(cross/'S_SINGLE__mean.npz'),'B':load(cross/'M_MEAN__mean.npz')}
    assert np.array_equal(data['A']['ids'],data['B']['ids']) and np.array_equal(data['A']['labels'],data['B']['labels'])
    assert np.array_equal(data['A']['CFP'],data['B']['CFP']) and np.array_equal(data['A']['OCT_counts'],data['B']['OCT_counts'])
    assert np.bincount(data['A']['labels'],minlength=4).tolist()==[31,4,29,58]
    for name in ['S_SINGLE__mean.json','M_MEAN__mean.json']:
        assert read(cross/name)['class_order']==p['class_order']
    heads={};head_meta=[];head_export={}
    for label,arm in [('A','S_SINGLE'),('B','M_MEAN')]:
        receipt=read(run/arm/'completed.json');cp=run/arm/'endpoint1911_delta.pt'
        assert sha(cp)==receipt['checkpoint_SHA256']
        state=torch.load(cp,map_location='cpu',weights_only=True)['state']
        w=state['second_backbones.1.fc.weight'].detach().contiguous();b=state['second_backbones.1.fc.bias'].detach().contiguous()
        assert w.shape==(4,768) and b.shape==(4,) and w.dtype==b.dtype==torch.float32
        head_export[label+'_weight']=w.numpy().copy();head_export[label+'_bias']=b.numpy().copy()
        heads[label]=(w.cuda(),b.cuda());head_meta.append(dict(label=label,checkpoint_SHA256=receipt['checkpoint_SHA256'],weight_key='second_backbones.1.fc.weight',bias_key='second_backbones.1.fc.bias',weight_shape=[4,768],bias_shape=[4],existing_parameters=3076,added_parameters=0))
        del state
    output={};proof=[]
    for feature,head in [('A','A'),('B','B'),('A','B'),('B','A')]:
        if feature!=head:assert len(proof)==2,'Both native endpoints must pass before cross readout'
        h=data[feature]['OCT_CLS'];w,b=heads[head];chunks=[]
        assert h.shape==(122,768) and h.dtype==np.float32 and np.isfinite(h).all()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for start in range(0,122,8):
                x=torch.from_numpy(np.ascontiguousarray(h[start:start+8])).cuda()
                score=F.linear(x,w,b)
                assert score.dtype==torch.bfloat16 and torch.isfinite(score).all()
                chunks.append(score.float().cpu().numpy())
        score=np.concatenate(chunks)
        if feature==head:
            difference=float(np.abs(score-data[feature]['OCT']).max())
            assert np.array_equal(score,data[feature]['OCT']),('STOP_NATIVE_OCT_REPLAY_FAILED',feature,difference)
            proof.append(dict(label=feature,records=122,status='PASS_BITWISE',max_difference=difference))
            save('diagonal_'+feature+'.json',proof[-1])
        key='H'+feature+'_W'+head;output[key]=score
        emit(dict(cell=key,native_replay=feature==head,raw_OCT_correct=int((score.argmax(1)==data['A']['labels']).sum())))
    with (HERE/'four_oct_readouts.npz').open('xb') as f:
        np.savez_compressed(f,ids=data['A']['ids'],labels=data['A']['labels'],OCT_counts=data['A']['OCT_counts'],**output)
    with (HERE/'original_heads_readonly_export.npz').open('xb') as f:np.savez_compressed(f,**head_export)
    for label,(w,b) in heads.items():
        assert not w.requires_grad and not b.requires_grad and w.grad is None and b.grad is None
        assert np.array_equal(w.cpu().numpy(),head_export[label+'_weight']) and np.array_equal(b.cpu().numpy(),head_export[label+'_bias'])
    for n,h in p['input_SHA256'].items():assert sha(ROOT/n)==h,n
    save('completed.json',dict(status='PASS_CACHED_OCT_HEAD_CROSS',diagonal_replay=proof,head_metadata=head_meta,
       output_SHA256=sha(HERE/'four_oct_readouts.npz'),heads_export_SHA256=sha(HERE/'original_heads_readonly_export.npz'),
       imported_model_builders=False,EI_or_backbone_forward=False,cached_linear_operations_only=True,
       existing_head_values_unchanged=True,input_files_unchanged=True,optimizer_created=False,backward=False,updates=0,
       Test=False,development79=False,N=122,batch=8,device=torch.cuda.get_device_name(0),torch=torch.__version__,
       arithmetic='F.linear CUDA autocast BF16; fusion analysis separately keeps original FP32',
       elapsed_seconds=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
       no_model_selection=True,no_automatic_training=True))
    emit(dict(status='COMPLETE_NO_TRAINING',seconds=time.monotonic()-started))


if __name__=='__main__':
    try:main()
    except Exception:
        save(f'FAILED_{time.time_ns()}.json',dict(status='STOP_NO_AUTO_RETRY',traceback=traceback.format_exc(),updates=0))
        raise
