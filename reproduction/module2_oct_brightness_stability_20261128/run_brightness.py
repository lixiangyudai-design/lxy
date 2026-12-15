"""Run fixed brightness perturbations on the frozen, anchored EI paths."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
R=ROOT/'reproduction'
DS=R/'ei_dsmil_patch_interface_20261108'
CHAIN=R/'ei_upstream_excluded_single_chain_20261116_posix_verified'
sys.path[:0]=[str(ROOT),str(DS)]
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset
from integration_helpers import controlled_readout,frozen_forward


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save(name,x):
    with (HERE/name).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)


def exact(x,y,label):
    if not np.array_equal(x,y):
        raise ValueError(f'No-perturbation mismatch {label}, max abs={np.max(np.abs(x.astype(float)-y.astype(float)))}')


def setup(name,plan):
    from data import build_dataloader
    from nets import build_model
    from reproduce import seed_all
    from reproduction.smsa_patch_adapter import attach_smsa_adapters
    from reproduction.msra_scale_condition_control_20261031.model_control import build_control

    spec=importlib.util.spec_from_file_location('historical_holdout_setup', CHAIN/'run_locked_chain.py')
    chain=importlib.util.module_from_spec(spec);spec.loader.exec_module(chain)
    chain.seed(0)
    if name=='holdout122':
        runtime=read(CHAIN/'runtime_verified.json')
        cfg=chain.config('MSRA',runtime)
        tp=dict(cfg['training_params'])
        model_name=tp['net']
        os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt']
        proc=build_model(model_name,tp,False,'mmc',0)
        model=attach_smsa_adapters(proc.model)
        checkpoint=chain.checkpoint('MSRA')
        assert sha(checkpoint)==plan['holdout_checkpoint_SHA256']
        model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
        state=plan['holdout_state_SHA256']
        phase='heldout122'
        mapping=str(CHAIN/'mapping.json')
    else:
        src=read(DS/'protocol.json');cfg=read(src['configuration']);ref=read(src['resume_reference'])
        tp=dict(cfg['training_params'])
        os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt']
        assert sha(ref['base_checkpoint'])==plan['dev_base_checkpoint_SHA256']
        checkpoint=Path(ref['current_adapter_reference']['path'])
        assert sha(checkpoint)==plan['dev_adapter_SHA256']
        seed_all(0)
        proc=build_control('A_MSRA',tp['net'],tp,False,'mmc',0)
        model=proc.model
        bundle=torch.load(checkpoint,map_location='cpu',weights_only=True)
        model.smsa_adapters.load_state_dict(bundle['adapter_state'],strict=True)
        state=src['original_model_state']
        phase='mmc-amd_val'
        mapping=cfg['paths']['mapping_path']
    assert not hasattr(proc,'opt')
    tp['num_workers']=0
    load=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],phase,mapping,False)
    assert load.batch_size==8
    model.cuda().eval().requires_grad_(False)
    assert chain.state_hash(model)==state
    return model,load,chain,state,checkpoint


@torch.inference_mode()
def run(name,expected,plan):
    from data.dataset import read_rgb_image

    model,loader,chain,original,checkpoint=setup(name,plan)
    data=loader.dataset
    assert [item[0] for item in data.lst]==expected[name+'_all_ids'].tolist()
    ordered=expected[name+'_indices'].tolist()
    row_by_index={x:i for i,x in enumerate(ordered)}
    results={}
    with controlled_readout(model) as ctx:
        for b in plan['scope'][name]['batch_numbers']:
            indices=list(range(b*8,min((b+1)*8,len(data))))
            wanted=[i for i in indices if i in row_by_index]
            assert wanted
            local=[i-indices[0] for i in wanted]
            rows=[row_by_index[i] for i in wanted]
            ids,xs,_=next(iter(DataLoader(Subset(data,indices),batch_size=8,shuffle=False,num_workers=0)))
            x={m:v.float().contiguous().cuda() for m,v in xs.items()}
            base,base_cls,prompt=frozen_forward(model,x,ctx)
            paths=[sorted(rid.split(',')[1].split()) for rid in ids]
            viewed=Path(data.img_root).resolve()
            second=[]
            for j,p in enumerate(paths):
                path_name=p[1] if len(p)>1 else p[0]
                path=(viewed/path_name).resolve()
                assert path.is_relative_to(viewed/'oct')
                if j in local:
                    assert path_name==expected[name+'_second_path'][rows[local.index(j)]]
                pixels=read_rgb_image(path)
                assert pixels.dtype==np.uint8
                second.append(pixels)
            def run_second(gain):
                features=[]
                for j,pixels in enumerate(second):
                    if gain!=1.0 and j in local:
                        pixels=np.clip(np.rint(pixels.astype(np.float64)*gain),0,255).astype(np.uint8)
                    features.append(data.aug_img(pixels,1)[None])
                view=torch.from_numpy(np.stack(features)).float().contiguous().cuda()
                assert x[1].stride()==view.stride()
                result,cls,pr=frozen_forward(model,{0:x[0],1:view},ctx,anchor=x[1])
                assert torch.equal(result[2][0],base[2][0]) and torch.equal(cls['0'],base_cls['0'])
                assert all(torch.equal(pr[k],v) for k,v in prompt.items())
                pooled=torch.stack([base_cls['1'],cls['1']],dim=1).mean(1)
                merged,merged_cls,pr=frozen_forward(model,x,ctx,pooled=pooled)
                assert torch.equal(merged_cls['0'],base_cls['0'])
                assert all(torch.equal(pr[k],v) for k,v in prompt.items())
                return result[2][1][local].float().cpu().numpy(),merged[0][local].float().cpu().numpy()
            flat=lambda tensor:tensor[local].float().cpu().numpy()
            second_ref,mean_ref=run_second(1.0)
            for key,value in [('anchor',flat(base[0])),('first_view',flat(base[2][1])),
                              ('second_view',second_ref),('mean',mean_ref)]:
                exact(value,expected[name+'_'+key][rows],f'{name}/batch{b}/{key}')
            all_values={1.0:(second_ref,mean_ref)}
            for value in (0.9,1.1):
                all_values[value]=run_second(value)
            for j,i in enumerate(wanted):
                results[i]=[np.stack([all_values[v][k][j] for v in plan['gains']]) for k in (0,1)]
            print(json.dumps(dict(cohort=name,batch=b,eligible=len(wanted),unperturbed_exact=True)),flush=True)
    assert state_unchanged(model,chain,original)
    assert sha(checkpoint)==(plan['holdout_checkpoint_SHA256'] if name=='holdout122' else plan['dev_adapter_SHA256'])
    return dict(indices=np.asarray(ordered),second=np.stack([results[i][0] for i in ordered]),
                pooled=np.stack([results[i][1] for i in ordered]))


def state_unchanged(model,chain,original):
    return (chain.state_hash(model)==original and all(not m.training for m in model.modules())
            and all(not p.requires_grad and p.grad is None for p in model.parameters()))


def main():
    start=time.monotonic()
    os.chdir(ROOT)
    assert os.environ.get('EI_USE_SDPA')=='1'
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    plan=read(HERE/'protocol.json')
    assert sha(HERE/'expected.npz')==plan['expected_SHA256']
    with np.load(HERE/'expected.npz',allow_pickle=False) as opened:
        expected=dict(opened)
    output={}
    receipts={}
    for cohort in ('holdout122','dev79'):
        try:
            x=run(cohort,expected,plan)
            receipts[cohort]=dict(state='PASS_EXACT_UNPERTURBED_AND_RUN',n=len(x['indices']))
            output.update({cohort+'_'+k:v for k,v in x.items()})
        except Exception:
            receipts[cohort]=dict(state='FAILED_NO_RESULT',traceback=traceback.format_exc())
            print(receipts[cohort]['traceback'],flush=True)
        torch.cuda.empty_cache()
    if not output:
        raise RuntimeError('Neither cohort passed the unperturbed gate: '+str(receipts))
    with (HERE/'brightness_outputs.npz').open('xb') as f:
        np.savez_compressed(f,**output)
    save('completed.json',dict(cohorts=receipts,output_SHA256=sha(HERE/'brightness_outputs.npz'),
         test_read=False, training=False,parameter_updates=0,runtime=time.monotonic()-start))


if __name__=='__main__':
    try:main()
    except Exception:
        save('failed.json',dict(error=traceback.format_exc(),test_read=False))
        raise
