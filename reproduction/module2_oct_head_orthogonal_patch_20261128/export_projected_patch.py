"""Export compact patch descriptors from the original frozen primary OCT encoder."""
from pathlib import Path
import json
import sys
import time
import traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPRO = HERE.parent
CHAIN = REPRO/'ei_correction_calibration_protocol_20261118'
PRIOR = REPRO/'ei_m3_calibration97_pair_build_20261123'
HELPERS = REPRO/'ei_dsmil_patch_interface_20261108'
for directory in (CHAIN,HELPERS):
    sys.path.insert(0,str(directory))
from run_chain import config, checkpoint, emit, read, seed, sha, state_hash


def write(name,obj):
    with (HERE/name).open('x',encoding='utf8') as stream:
        json.dump(obj,stream,indent=2,allow_nan=False)


def export():
    import numpy as np
    import torch
    from data import build_dataloader
    from data.dataset import read_rgb_image
    from integration_helpers import controlled_readout, frozen_forward
    from median_readout import CenteredMedianEvidence
    from nets import build_model
    from reproduction.smsa_patch_adapter import attach_smsa_adapters

    start = time.monotonic()
    prior_exports = PRIOR
    if not (prior_exports / 'precheck.json').is_file():
        prior_exports = PRIOR / 'server_results'
    before_fit = read(prior_exports/'precheck.json')
    complete = read(prior_exports/'backbone_completed.json')
    training = read(prior_exports/'training_completed.json')
    cp = checkpoint('EI')
    adapter = prior_exports/'msra_adapter_step0147.pt'
    assert sha(cp)==before_fit['sources']['EI']['checkpoint_sha256']
    assert sha(adapter)==training['adapter_checkpoint_SHA256']
    lock = read(CHAIN/'execution_lock.json')
    for source,digest in lock['source_SHA256'].items():
        assert sha(ROOT/source)==digest, source
    assert all(sha(HELPERS/name)==digest for name,digest in before_fit['helper_SHA256'].items())
    assert sha(REPRO/'smsa_patch_adapter.py')==before_fit['adapter_source_SHA256']
    assert sha(CHAIN/'split_execution.json')==before_fit['source_split_SHA256']

    seed()
    cfg = config('EI',read(CHAIN/'runtime_verified.json'))
    tp = cfg['training_params']
    tp['num_workers'] = 0
    base = build_model(tp['net'],tp,False,'mmc',0)
    base.load_model(str(cp))
    model = attach_smsa_adapters(base.model)
    adapter_state = torch.load(adapter,map_location='cpu',weights_only=True)
    missing,unexpected = model.load_state_dict(adapter_state,strict=False)
    assert not unexpected and all(not n.startswith('smsa_adapters.') for n in missing)
    assert set(adapter_state)=={n for n in model.state_dict() if n.startswith('smsa_adapters.')}
    model.cuda().eval().requires_grad_(False)
    before = state_hash(model)
    assert before==complete['frozen_export_SHA256']
    corrector = CenteredMedianEvidence().eval().cuda()


    from torch.utils.data import DataLoader, Subset

    pins = read(HERE / "remote_pins.json")
    assert sha(cp)==pins["checkpoint"] and sha(adapter)==pins["adapter"]
    assert before==pins["state"] and not hasattr(base,"opt")
    assert sha(HERE/"locked_protocol.json")==pins["protocol"]
    assert sha(HERE/"remote_expected.npz")==pins["expected"]
    assert read(CHAIN/"mapping.json")==dict(no_amd=0,dry_amd=1,pcv=2,wet_amd=3)
    memberships=read(CHAIN/"split_execution.json")
    with np.load(HERE/"remote_expected.npz",allow_pickle=False) as f:
        expected=dict(f)

    primary=model.second_backbones["1"]
    w=primary.fc.weight.detach().to(dtype=torch.float64)
    assert w.shape==(4,768)
    _,s,v=torch.linalg.svd(w,full_matrices=False)
    rank=int((s>torch.finfo(s.dtype).eps*768*s.max()).sum())
    assert rank==4
    basis=v[:rank].T.contiguous()
    assert torch.allclose(basis.T@basis,torch.eye(rank,device=w.device,dtype=w.dtype),atol=1e-12,rtol=0)
    captured={}
    def hook(module,args,out):
        assert out.ndim==3 and out.shape[1:]==(1030,768)
        captured["patches"]=out[:,5:1029].detach()
    outputs={}
    maximum_residue=0.0

    def descriptor(patches,rows):
        with torch.autocast("cuda",enabled=False):
            x=patches[rows].double()
            rest=x-(x@basis)@basis.T
            residue=float((rest@w.T).abs().max())
            assert residue<=1e-8 and torch.isfinite(rest).all()
            return rest.var(dim=1,unbiased=False),residue

    with torch.inference_mode(),controlled_readout(model) as ctx:
        handle=primary.backbone.norm.register_forward_hook(hook)
        try:
            for role,key,k2 in (("upstream_unique","upstream_ids",107),("calibration97","calibration_ids",32),("development122","development_ids",41)):
                anno=CHAIN/"collections"/role/"anno.txt"
                assert sha(anno)==pins["annotation"][role]
                ref={k[len(role)+1:]:v for k,v in expected.items() if k.startswith(role+"_")}
                assert ref["ids"].tolist()==memberships[key]
                loader=build_dataloader(cfg["paths"],tp,cfg["augmentation_params"],role,str(CHAIN/"mapping.json"),False)
                assert loader.batch_size==8
                dataset=loader.dataset
                assert [record for record,_ in dataset.lst]==ref["ids"].tolist()
                root=Path(dataset.img_root).resolve()
                dual=np.flatnonzero(ref["counts"]==2)
                assert len(dual)==k2
                vectors=[]
                for batch in sorted(set(dual//8)):
                    start_idx,end=8*int(batch),min(8*(int(batch)+1),len(dataset))
                    idx=np.arange(start_idx,end)
                    desired=idx[ref["counts"][idx]==2]
                    local=(desired-start_idx).tolist()
                    ids,xs,y=next(iter(DataLoader(Subset(dataset,idx.tolist()),batch_size=8)))
                    assert list(ids)==ref["ids"][idx].tolist() and y.tolist()==ref["labels"][idx].tolist()
                    x={m:value.float().contiguous().cuda() for m,value in xs.items()}
                    first,cls0,p0=frozen_forward(model,x,ctx)
                    left,residue=descriptor(captured.pop("patches"),local)
                    maximum_residue=max(maximum_residue,residue)
                    paths=[sorted(record.split(",")[1].split()) for record in ids]
                    assert list(map(len,paths))==ref["counts"][idx].tolist()
                    views=[]
                    for slices in paths:
                        path=(root/slices[1 if len(slices)>1 else 0]).resolve()
                        assert path.is_relative_to(root/"oct")
                        views.append(dataset.aug_img(read_rgb_image(path),1)[None])
                    view=torch.from_numpy(np.stack(views)).float().contiguous().cuda()
                    assert view.stride()==x[1].stride()
                    second,cls1,p1=frozen_forward(model,{0:x[0],1:view},ctx,anchor=x[1])
                    right,residue=descriptor(captured.pop("patches"),local)
                    maximum_residue=max(maximum_residue,residue)
                    assert torch.equal(cls0["0"],cls1["0"]) and torch.equal(first[2][0],second[2][0])
                    assert all(torch.equal(p1[m],v) for m,v in p0.items())
                    pooled=cls0["1"].clone()
                    for slot in local:
                        pooled[slot]=torch.stack([cls0["1"][slot],cls1["1"][slot]]).mean(0)
                    merged,actual_cls,pm=frozen_forward(model,x,ctx,pooled=pooled)
                    captured.pop("patches")
                    assert torch.equal(actual_cls["0"],cls0["0"]) and torch.equal(actual_cls["1"],pooled)
                    assert torch.equal(merged[2][0],first[2][0]) and all(torch.equal(pm[m],v) for m,v in p0.items())
                    flat=lambda t:t[local].float().cpu().numpy()
                    off=ref["offsets"][desired]
                    for got,want in ((flat(first[2][1]),ref["slice_scores"][off]),
                                     (flat(second[2][1]),ref["slice_scores"][off+1]),
                                     (flat(first[2][0]),ref["f"][desired]),(flat(merged[2][1]),ref["o"][desired]),
                                     (flat(merged[3]),ref["g"][desired]),(flat(merged[0]),ref["base"][desired])):
                        assert np.array_equal(got,want),(role,int(batch),float(np.max(np.abs(got-want))))
                    vectors.append(((left+right)/2).log1p().cpu().numpy())
                outputs.update({role+"_ids":ref["ids"][dual],role+"_labels":ref["labels"][dual],
                                role+"_desc":np.concatenate(vectors)})
                print(json.dumps(dict(role=role,records=k2,exact_parity=True)),flush=True)
        finally:
            handle.remove()
    assert state_hash(model)==before
    assert sha(cp)==pins["checkpoint"] and sha(adapter)==pins["adapter"]
    assert all(not q.requires_grad and q.grad is None for q in model.parameters())
    assert all(not m.training for m in model.modules())
    result=HERE/"projected_patch_descriptor.npz"
    with result.open("xb") as f:np.savez_compressed(f,**outputs)
    write("completed.json",dict(state="COMPLETE",n_by_role={"upstream_unique":107,"calibration97":32,"development122":41},
        output_SHA256=sha(result),weights_rank=rank,max_abs_residual_head_projection=maximum_residue,
        exact_native_parity=True,frozen_state_SHA256=before,checkpoint_SHA256=sha(cp),adapter_SHA256=sha(adapter),
        training=False,parameter_updates=0,official_test_read=False,runtime_seconds=time.monotonic()-start))


if __name__=="__main__":
    try:
        export()
    except Exception:
        write("failed.json",dict(error=traceback.format_exc(),official_test_read=False))
        raise
