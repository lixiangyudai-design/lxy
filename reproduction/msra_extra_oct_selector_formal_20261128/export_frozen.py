"""Replay frozen EI and evaluate the prelocked selector on formal MMC-AMD Test once."""
from pathlib import Path
import hashlib
import json
import os
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
I=ROOT/'reproduction/ei_dsmil_patch_interface_20261108'
SYS_REGIONS=ROOT/'reproduction/ei_raw_patch_region_probe_20261108'
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(I))
sys.path.insert(0,str(SYS_REGIONS))
import numpy as np
import torch
from cache_engine import ReplayEngine
from raw_regions import regions
from frozen_selector import select

READ={}
START=time.monotonic()
TEST_OPENED=False


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while b:=f.read(8*1024*1024):
            h.update(b)
    return h.hexdigest()


def pin(path,expected=None):
    path=Path(path)
    h=sha(path)
    if expected is not None:
        assert h==expected,(str(path),h,expected)
    READ[str(path)]=h
    return path


def read(path,expected=None):
    return json.loads(pin(path,expected).read_text(encoding='utf-8-sig'))


def save(name,obj):
    with (HERE/name).open('x',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)


def state(model):
    h=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()):
        v=v.detach().cpu().contiguous()
        h.update(k.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode())
        h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def annotation(path,expected):
    return [l.rsplit('\t',1) for l in pin(path,expected).read_text().splitlines() if l]


def pathset(rows):
    return {s for rid,_ in rows for m in rid.split(',') for s in m.split()}


def extract(model,loader,bundles,phase):
    ids=[]; labels=[]; offsets=[0]
    base=[]; alternative=[]; per_view=[]; patches=[]
    model.smsa_adapters.load_state_dict(bundles['base']['adapter_state'],strict=True)
    initial_state=state(model)
    engine=ReplayEngine(model,None)
    try:
        for records,xs,y in loader:
            rows,paths,_=engine.capture(loader,records,xs)
            first=rows[0]
            single=engine.pooled(first['clsF'],first['clsO'],first['normF'],first['normO'])
            base.extend(single['mean'].float().cpu().numpy())
            rr=[regions(row['normO']).cpu().numpy() for row in rows]
            for j, bag in enumerate(paths):
                per_view.extend(torch.stack([rows[k]['scoreO'][j] for k in range(len(bag))]).float().cpu().numpy())
                patches.extend(rr[k][j] for k in range(len(bag)))
                offsets.append(offsets[-1]+len(bag))
            ids.extend(records);labels.extend(y.tolist())
    finally:
        engine.close()
    assert state(model)==initial_state
    model.smsa_adapters.load_state_dict(bundles['rank']['adapter_state'],strict=True)
    rank_state=state(model)
    alt_ids=[]
    for records,xs,_ in loader:
        x={k:v.float().contiguous().cuda() for k,v in xs.items()}
        with torch.autocast('cuda',dtype=torch.bfloat16):
            scores=model(x)[0]
        alternative.extend(scores.float().cpu().numpy())
        alt_ids.extend(records)
    assert alt_ids==ids and rank_state==state(model)
    assert all(not m.training for m in model.modules())
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    model.smsa_adapters.load_state_dict(bundles['base']['adapter_state'],strict=True)
    assert state(model)==initial_state
    offsets=np.asarray(offsets)
    print(json.dumps(dict(phase=phase,records=len(ids),views=int(offsets[-1]),elapsed=time.monotonic()-START)),flush=True)
    return dict(ids=np.asarray(ids),labels=np.asarray(labels),counts=np.diff(offsets),
                offsets=offsets,single=np.asarray(base),rank=np.asarray(alternative),
                OCT_regions=np.asarray(patches),per_view=np.asarray(per_view))


@torch.inference_mode()
def main():
    global TEST_OPENED
    plan=read(HERE/'test_protocol.json')
    assert plan['status']=='LOCKED_BEFORE_NEW_TEST_ACCESS' and not plan['selection_labels_used']
    os.chdir(ROOT)
    assert os.environ.get('EI_USE_SDPA')=='1'
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert torch.cuda.mem_get_info()[0]>=5*1024**3
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    for name,h in plan['inputs_SHA256'].items():
        pin(HERE/name,h)
    for rel,h in plan['code_SHA256'].items():
        pin(ROOT/rel,h)
    source=read(I/'protocol.json')
    cfg=read(source['configuration'])
    ref=read(source['resume_reference'])
    pin(ref['base_checkpoint'], plan['base_checkpoint_SHA256'])
    base=pin(ref['current_adapter_reference']['path'],plan['adapter_SHA256'])
    rank=pin(ROOT/'reproduction/msra_oct_pairwise_matched_20261128_bf16/CE_SUPCON/endpoint147_adapter.pt',
             plan['rank_adapter_SHA256'])
    bundles={k:torch.load(path,map_location='cpu',weights_only=True)
             for k,path in [('base',base),('rank',rank)]}
    assert all(v['base_checkpoint_sha256']==plan['base_checkpoint_SHA256'] for v in bundles.values())
    assert bundles['rank']['arm']=='CE_RANK'
    mapping=read(cfg['paths']['mapping_path'])
    assert mapping==dict(no_amd=0,dry_amd=1,pcv=2,wet_amd=3)
    collections=Path(cfg['paths']['collection_root'])
    train=annotation(collections/'mmc-amd_train/anno.txt',plan['annotation_SHA256']['train'])
    val=annotation(collections/'mmc-amd_val/anno.txt',plan['annotation_SHA256']['val'])
    from reproduce import seed_all
    from data import build_dataloader
    from reproduction.msra_scale_condition_control_20261031.model_control import build_control
    seed_all(0)
    tp=dict(cfg['training_params']);tp['num_workers']=0
    os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt']
    proc=build_control('A_MSRA',tp['net'],tp,False,'mmc',0)
    assert not hasattr(proc,'opt')
    model=proc.model.cuda().eval().requires_grad_(False)
    model.smsa_adapters.load_state_dict(bundles['base']['adapter_state'],strict=True)
    before=state(model)
    assert before==source['original_model_state']
    def loader(group):
        data=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],group,
                              cfg['paths']['mapping_path'],False)
        assert data.batch_size==8
        return data
    with np.load(HERE/'coefficients.npz',allow_pickle=False) as f:
        coeff=dict(f)
    def apply(x):
        return select(coeff,*(x[k] for k in ('single','rank','per_view','OCT_regions','counts','offsets')))
    dg=extract(model,loader('mmc-amd_val'),bundles,'dev_gate')
    with np.load(HERE/'dev_reference.npz',allow_pickle=False) as lock:
        residuals={}
        for k in dg:
            residuals[k]=dict(exact=bool(np.array_equal(dg[k],lock[k])))
            if dg[k].dtype.kind=='f' and dg[k].shape==lock[k].shape:
                residuals[k]['max_abs']=float(np.abs(dg[k].astype(float)-lock[k]).max())
        s,e,a,_=apply(dg)
        exact_outputs=all(np.array_equal(x,lock[k]) for x,k in [(s,'selector'),(e,'eligible'),(a,'switched')])
        gate_pass=exact_outputs and all(v['exact'] for v in residuals.values())
        save('dev_online_gate.json',dict(pass_all=gate_pass,arrays=residuals,
             selection_exact=exact_outputs,correct=int((s.argmax(1)==dg['labels']).sum()),Test_read=False))
        assert gate_pass,'Exact development gate did not pass'
    TEST_OPENED=True
    test=annotation(collections/'mmc-amd_test/anno.txt',plan['annotation_SHA256']['test'])
    assert len(test)==len({x[0] for x in test})==79
    assert not ({q[0] for q in test}&{q[0] for q in train+val})
    assert not (pathset(test)&pathset(train+val))
    pack=extract(model,loader('mmc-amd_test'),bundles,'formal_test_once')
    assert pack['ids'].tolist()==[r for r,_ in test]
    assert pack['labels'].tolist()==[mapping[c] for _,c in test]
    z,e,a,rank_score=apply(pack)
    assert state(model)==before
    assert np.array_equal(z[~a],pack['single'][~a]) and np.array_equal(z[a],pack['rank'][a])
    with (HERE/'test_outputs.npz').open('xb') as f:
        np.savez_compressed(f,ids=pack['ids'],labels=pack['labels'],counts=pack['counts'],
            single=pack['single'],rank=pack['rank'],selector=z,eligible=e,switched=a,
            selector_scores=rank_score)
    assert all(sha(p)==h for p,h in READ.items())
    save('completed.json',dict(state='COMPLETE_FROZEN_FORMAL_TEST',records=len(test),
         method_selected_before_Test=True,Test_parameter_updates=0,
         source_state=before,original_model_unchanged=True,source_SHA256=READ,
         output_SHA256=sha(HERE/'test_outputs.npz'),patient_independence='UNKNOWN',
         seconds=time.monotonic()-START))


if __name__=='__main__':
    try:
        main()
    except Exception:
        save('failed.json',dict(Test_opened=TEST_OPENED,traceback=traceback.format_exc()))
        raise
