"""Verify the original frozen EI entry plus localized Module 2 flip-only writeback."""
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



    from conflict_readout import Module2ConflictReadout, PCV, WET

    pins=read(HERE/"remote_pins.json")
    assert sha(cp)==pins["checkpoint"] and sha(adapter)==pins["adapter"]
    assert before==pins["state"] and not hasattr(base,"opt")
    assert sha(HERE/"locked_protocol.json")==pins["protocol"]
    assert sha(HERE/"live_expected.npz")==pins["expected"]
    assert read(CHAIN/"mapping.json")==dict(no_amd=0,dry_amd=1,pcv=2,wet_amd=3)
    membership=read(CHAIN/"split_execution.json")
    with np.load(HERE/"live_expected.npz",allow_pickle=False) as z:
        expected=dict(z)
    guard=Module2ConflictReadout().eval().cuda()
    assert not list(guard.parameters()) and not guard.state_dict()
    output={}
    receipts={}
    with torch.inference_mode(), controlled_readout(model) as ctx:
        for role,split_key in (("calibration97","calibration_ids"),("development122","development_ids")):
            ann=CHAIN/"collections"/role/"anno.txt"
            assert sha(ann)==pins["annotation"][role]
            ref={k[len(role)+1:]:v for k,v in expected.items() if k.startswith(role+"_")}
            assert ref["ids"].tolist()==membership[split_key]
            loader=build_dataloader(cfg["paths"],tp,cfg["augmentation_params"],role,str(CHAIN/"mapping.json"),False)
            assert loader.batch_size==8 and [i for i,_ in loader.dataset.lst]==ref["ids"].tolist()
            dataset=loader.dataset
            root=Path(dataset.img_root).resolve()
            done=0
            emitted=[]
            original_scores=[]
            flips=[]
            candidates=0
            for ids,xs,y in loader:
                batch=slice(done,done+len(ids))
                assert list(ids)==ref["ids"][batch].tolist() and y.tolist()==ref["labels"][batch].tolist()
                images={m:t.float().contiguous().cuda() for m,t in xs.items()}
                first,cls_first,prompt_first=frozen_forward(model,images,ctx)
                paths=[sorted(record.split(",")[1].split()) for record in ids]
                assert [len(bag) for bag in paths]==ref["counts"][batch].tolist()
                features=[[cls_first["1"][i].clone()] for i in range(len(ids))]
                scores=[[first[2][1][i].float().clone()] for i in range(len(ids))]
                for slot in range(1,max(map(len,paths))):
                    views=[]
                    for bag in paths:
                        path=(root/bag[slot if slot<len(bag) else 0]).resolve()
                        assert path.is_relative_to(root/"oct")
                        views.append(dataset.aug_img(read_rgb_image(path),1)[None])
                    view=torch.from_numpy(np.stack(views)).float().contiguous().cuda()
                    assert view.stride()==images[1].stride()
                    extra,cls,pr=frozen_forward(model,{0:images[0],1:view},ctx,anchor=images[1])
                    assert torch.equal(cls["0"],cls_first["0"]) and torch.equal(extra[2][0],first[2][0])
                    assert all(torch.equal(pr[k],v) for k,v in prompt_first.items())
                    for i,bag in enumerate(paths):
                        if slot<len(bag):
                            features[i].append(cls["1"][i].clone())
                            scores[i].append(extra[2][1][i].float().clone())
                pooled=torch.stack([torch.stack(items).mean(0) for items in features])
                mixed,cls,prompt=frozen_forward(model,images,ctx,pooled=pooled)
                assert torch.equal(cls["1"],pooled) and torch.equal(cls["0"],cls_first["0"])
                assert torch.equal(mixed[2][0],first[2][0]) and all(torch.equal(prompt[k],v) for k,v in prompt_first.items())
                bags=[torch.stack(x) for x in scores]
                native=corrector(mixed[2][1],bags)
                legacy=(torch.stack((mixed[2][0].float(),native),dim=1)*mixed[3].unsqueeze(-1)).sum(1)
                candidate,trace=guard(mixed[2][0],mixed[2][1],bags,mixed[3],diagnostics=True)
                disabled=guard(mixed[2][0],mixed[2][1],bags,mixed[3],enabled=False)
                assert torch.equal(legacy,disabled) and torch.equal(legacy,trace["original"])
                assert torch.equal(native,trace["oct_logits"])
                assert candidate.dtype==legacy.dtype==torch.float32
                assert torch.equal(candidate[~trace["committed"]],legacy[~trace["committed"]])
                assert torch.equal(candidate[:,:2],legacy[:,:2])
                to_np=lambda x:x.float().cpu().numpy()
                first_pos,end_pos=ref["offsets"][[done,done+len(ids)]]
                pairs=((to_np(torch.cat(bags)),ref["slice_scores"][first_pos:end_pos]),
                        (to_np(mixed[2][0]),ref["f"][batch]),(to_np(native),ref["o"][batch]),
                        (to_np(mixed[3]),ref["g"][batch]),(to_np(legacy),ref["base"][batch]),
                        (to_np(candidate),ref["expected_output"][batch]),
                        (trace["committed"].cpu().numpy(),ref["expected_flip"][batch]))
                for i,(got,want) in enumerate(pairs):
                    assert np.array_equal(got,want), (role,done,i,float(np.max(np.abs(got.astype(float)-want.astype(float)))))
                all_candidates=np.any(ref["expected_uncast"][batch]!=ref["base"][batch],axis=1)
                if all_candidates.any():
                    proposed_rows=trace["proposed_rows"].cpu().numpy()
                    assert np.array_equal(proposed_rows,np.flatnonzero(all_candidates))
                    assert np.array_equal(trace["proposed_pair_f64"].numpy(),
                        ref["expected_uncast"][batch][all_candidates][:,[PCV,WET]])
                else:
                    assert trace["proposed_rows"] is None
                candidates+=int(all_candidates.sum())
                emitted.append(to_np(candidate))
                original_scores.append(to_np(legacy))
                flips.append(trace["committed"].cpu().numpy())
                done+=len(ids)
                if done%40==0 or done==len(dataset):
                    print(json.dumps(dict(role=role,completed_records=done,exact=True)),flush=True)
            assert done==len(ref["ids"])
            output.update({role+"_ids":ref["ids"],role+"_labels":ref["labels"],
                           role+"_baseline":np.concatenate(original_scores),role+"_output":np.concatenate(emitted),
                           role+"_committed":np.concatenate(flips)})
            receipts[role]=dict(records=done,committed=int(sum(int(f.sum()) for f in flips)),
                proposed=candidates,source_F32_exact=True,disabled_exact=True,proposal_F64_exact=True,
                emitted_F32_exact=True,no_flip_exact=True)
    assert state_hash(model)==before
    assert sha(cp)==pins["checkpoint"] and sha(adapter)==pins["adapter"]
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert all(not m.training for m in model.modules())
    destination=HERE/"live_entry_outputs.npz"
    with destination.open("xb") as f:np.savez_compressed(f,**output)
    write("completed.json",dict(state="PASS_LIVE_FROZEN_ENTRY",receipts=receipts,
        output_SHA256=sha(destination),model_state_before_after=before,checkpoint_SHA256=sha(cp),
        adapter_SHA256=sha(adapter),trained=False,parameter_updates=0,official_test_read=False,
        candidate_parameters=0,runtime_seconds=time.monotonic()-start))


if __name__=="__main__":
    try:
        export()
    except Exception:
        write("failed.json",dict(error=traceback.format_exc(),official_test_read=False))
        raise
