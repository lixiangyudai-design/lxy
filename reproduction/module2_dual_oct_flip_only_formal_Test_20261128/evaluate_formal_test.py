"""Evaluate locked Module 2 and its local dual-OCT change on the original official Test."""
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




    from conflict_readout import Module2ConflictReadout
    from run_chain import rows as read_annotations

    plan=read(HERE/"locked_protocol.json")
    assert plan["status"]=="LOCKED_BEFORE_FORMAL_TEST" and plan["repeats"]==1
    assert sha(cp)==plan["checkpoint_sha256"] and sha(adapter)==plan["adapter_sha256"]
    assert before==plan["frozen_state_sha256"] and not hasattr(base,"opt")
    assert sha(HERE/"conflict_readout.py")==plan["readout_sha256"]
    assert sha(CHAIN/"split_execution.json")==plan["split_sha256"]
    assert read(CHAIN/"mapping.json")==dict(zip(plan["labels"],range(4)))
    assert not plan["training"] and not plan["parameter_search"] and not plan["threshold_search"]
    test_root=ROOT/"datasplit"
    ann=test_root/"mmc-amd_test/anno.txt"
    assert sha(ann)==plan["test_annotation_sha256"]
    fixed=read(CHAIN/"split_execution.json")
    annotation=read_annotations(ann)
    names=[key for key,_ in annotation]
    labels=[plan["labels"].index(value) for _,value in annotation]
    guard=Module2ConflictReadout().eval().cuda()
    assert not list(guard.parameters()) and not guard.state_dict()
    assert len(names)==len(set(names))==plan["expected_N"]
    assert np.bincount(labels,minlength=4).tolist()==plan["expected_counts"]
    used={row for key in ("upstream_ids","calibration_ids","development_ids","quarantine_ids") for row in fixed[key]}
    assert len(used)==610 and len(fixed["upstream_ids"])==390
    images=lambda seq:{p for rid in seq for mode in rid.split(",") for p in mode.split()}
    assert not set(names)&used and not images(names)&images(used)
    cfg["paths"]["collection_root"]=str(test_root)
    loader=build_dataloader(cfg["paths"],tp,cfg["augmentation_params"],"mmc-amd_test",str(CHAIN/"mapping.json"),False)
    dataset=loader.dataset
    assert loader.batch_size==8 and [rid for rid,_ in dataset.lst]==names
    root=Path(dataset.img_root).resolve()
    done=0
    output={x:[] for x in ("ids","labels","counts","baseline_logits","candidate_logits","proposed","committed")}
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(), controlled_readout(model) as ctx:
        for ids,xs,y in loader:
            end=done+len(ids)
            assert list(ids)==names[done:end] and y.tolist()==labels[done:end]
            data={m:t.float().contiguous().cuda() for m,t in xs.items()}
            first,cls_first,prompt_first=frozen_forward(model,data,ctx)
            paths=[sorted(record.split(",")[1].split()) for record in ids]
            assert all(paths)
            features=[[cls_first["1"][j].clone()] for j in range(len(ids))]
            scores=[[first[2][1][j].float().clone()] for j in range(len(ids))]
            for slot in range(1,max(map(len,paths))):
                view_images=[]
                for bag in paths:
                    path=(root/bag[slot if slot<len(bag) else 0]).resolve()
                    assert path.is_relative_to(root/"oct")
                    view_images.append(dataset.aug_img(read_rgb_image(path),1)[None])
                view=torch.from_numpy(np.stack(view_images)).float().contiguous().cuda()
                assert view.stride()==data[1].stride()
                extra,cls,pr=frozen_forward(model,{0:data[0],1:view},ctx,anchor=data[1])
                assert torch.equal(cls["0"],cls_first["0"]) and torch.equal(extra[2][0],first[2][0])
                assert all(torch.equal(pr[k],v) for k,v in prompt_first.items())
                for j,bag in enumerate(paths):
                    if slot<len(bag):
                        features[j].append(cls["1"][j].clone())
                        scores[j].append(extra[2][1][j].float().clone())
            pooled=torch.stack([torch.stack(x).mean(0) for x in features])
            mixed,cls,prompt=frozen_forward(model,data,ctx,pooled=pooled)
            assert torch.equal(cls["1"],pooled) and torch.equal(cls["0"],cls_first["0"])
            assert torch.equal(mixed[2][0],first[2][0]) and all(torch.equal(prompt[k],v) for k,v in prompt_first.items())
            bags=[torch.stack(x) for x in scores]
            legacy_oct=corrector(mixed[2][1],bags)
            old=(torch.stack((mixed[2][0].float(),legacy_oct),dim=1)*mixed[3].unsqueeze(-1)).sum(1)
            new,trace=guard(mixed[2][0],mixed[2][1],bags,mixed[3],diagnostics=True)
            disabled=guard(mixed[2][0],mixed[2][1],bags,mixed[3],enabled=False)
            change=trace["committed"]
            proposed=torch.zeros_like(change)
            if trace["proposed_rows"] is not None:
                proposed[trace["proposed_rows"]]=True
            assert torch.equal(disabled,old) and torch.equal(old,trace["original"])
            assert torch.equal(legacy_oct,trace["oct_logits"]) and old.dtype==new.dtype==torch.float32
            assert torch.isfinite(new).all() and torch.equal(old[~change],new[~change])
            assert torch.equal(old[:,:2],new[:,:2]) and torch.equal(old.argmax(1)!=new.argmax(1),change)
            counts=np.array(list(map(len,paths)))
            assert np.all(counts[proposed.cpu().numpy()]==2) and torch.all(~change|proposed)
            for j,k in enumerate(counts):
                if k==1:
                    assert torch.equal(first[0][j],old[j])
            for key,value in (("ids",list(ids)),("labels",y.tolist()),("counts",counts),
                              ("baseline_logits",old.cpu().numpy()),("candidate_logits",new.cpu().numpy()),
                              ("proposed",proposed.cpu().numpy()),("committed",change.cpu().numpy())):
                output[key].extend(value)
            done=end
            if done%24==0 or done==len(names):
                print(json.dumps(dict(records=done,total=len(names),exact_fallback=True)),flush=True)
    assert done==len(names) and output["ids"]==names and output["labels"]==labels
    assert state_hash(model)==before and all(not m.training for m in model.modules())
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert sha(cp)==plan["checkpoint_sha256"] and sha(adapter)==plan["adapter_sha256"]
    assert sha(ann)==plan["test_annotation_sha256"]
    dest=HERE/"formal_test_paired_outputs.npz"
    with dest.open("xb") as f:np.savez_compressed(f,**{key:np.asarray(value) for key,value in output.items()})
    write("completed.json",dict(state="COMPLETE_FIXED_FORMAL_TEST",records=done,cohort="mmc-amd_test",official_test_read=True,
          output_SHA256=sha(dest),protocol_SHA256=sha(HERE/"locked_protocol.json"),readout_SHA256=sha(HERE/"conflict_readout.py"),
          annotation_SHA256=sha(ann),source_state_unchanged=before,record_overlap_with_used=0,path_overlap_with_used=0,
          patient_independence="UNKNOWN",train_updates=0,runtime_seconds=time.monotonic()-start,
          peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    try:
        export()
    except Exception:
        write("failed.json",dict(error=traceback.format_exc()))
        raise
