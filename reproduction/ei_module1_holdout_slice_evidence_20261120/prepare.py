from pathlib import Path
import hashlib
HERE=Path(__file__).resolve().parent
T=HERE.parent/'ei_pre_int_oct_holdout122_20261118'
helper=HERE.parent/'ei_dsmil_patch_interface_20261108/integration_helpers.py'
template=T/'export_holdout.py'
assert hashlib.sha256(template.read_bytes()).hexdigest()=='1eb60e4bf7c63b23007afc81c2a03fc59392c1b119713cc86c69bda89b02a283'
assert hashlib.sha256(helper.read_bytes()).hexdigest()=='2b21f49fa0670651bbb3819921ce2e1a0123b6010cb2ab0a8f4f1ccff68daeae'
body=template.read_text(encoding='utf-8')
capture=helper.read_text(encoding='utf-8').split('def collect_bags(',1)[1].split('\ndef gradient_probe(',1)[0]
capture='def collect_bags_with_scores('+capture
def replace(s,old,new):
    assert s.count(old)==1, old
    return s.replace(old,new,1)
capture=replace(capture,"features=[[c0['1'][i].clone()] for i in range(len(ids))]",
    "features=[[c0['1'][i].clone()] for i in range(len(ids))]\n    logits=[[base[2][1][i].float().clone()] for i in range(len(ids))]")
capture=replace(capture,"if slot<len(p):features[i].append(cls['1'][i].clone())",
    "if slot<len(p):\n                features[i].append(cls['1'][i].clone())\n                logits[i].append(extra[2][1][i].float().clone())")
capture=replace(capture,"return base,result,bags,c0,prompts",
    "return base,result,bags,paths,[torch.stack(v) for v in logits]")
body=replace(body,'from pathlib import Path','from pathlib import Path\nimport os\nos.environ.setdefault("EI_USE_SDPA","1")\nos.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")')
body=replace(body,"def main():",capture+"\n\ndef main():\n    from integration_helpers import frozen_forward") if False else body
body=replace(body,"def main():\n",capture+"\n\ndef main():\n")
body=replace(body,'protocol = ref.read(H / "protocol.json")','protocol = ref.read(H / "original_protocol.json")\n    assert ref.sha(H/"fixed_holdout122_scores.npz") == "44a408a542c1769358d13605d6c93e5432c1dc09c2361a789b8beb54b038cdb3"\n    with np.load(H/"fixed_holdout122_scores.npz",allow_pickle=False) as f:\n        original=dict(f)')
body=replace(body,'sources[helper] = ref.sha(helper)','sources[helper] = "2b21f49fa0670651bbb3819921ce2e1a0123b6010cb2ab0a8f4f1ccff68daeae"\n    assert ref.sha(helper) == sources[helper]')
body=replace(body,"from integration_helpers import collect_bags, controlled_readout, frozen_forward","global frozen_forward\n    from integration_helpers import controlled_readout, frozen_forward")
body=replace(body,'    done = 0','    slice_paths, slice_scores, offsets = [], [], [0]\n    done = 0')
body=replace(body,'direct, first, bags, _, _ = collect_bags(model, loader, rid, xb, ctx)','direct, first, bags, batch_paths, batch_scores = collect_bags_with_scores(model, loader, rid, xb, ctx)\n            for paths,scores in zip(batch_paths,batch_scores):\n                assert scores.shape == (len(paths),4) and torch.isfinite(scores).all()\n                slice_paths.extend(paths); slice_scores.extend(scores.cpu().numpy()); offsets.append(len(slice_paths))')
body=replace(body,'    output = H / "fixed_holdout122_scores.npz"','''    fresh={key:np.asarray(value) for key,value in rows.items()}
    assert set(fresh)==set(original)
    assert all(np.array_equal(fresh[k],original[k]) for k in original), {
        k:float(np.max(np.abs(fresh[k]-original[k]))) for k in original if fresh[k].dtype.kind=='f'}
    assert len(slice_paths)==194 and np.array_equal(np.diff(offsets),fresh["counts"])
    for i,k in enumerate(fresh["counts"]):
        if k==1:
            assert np.array_equal(slice_scores[offsets[i]],fresh["OCT_second_mean"][i])
    output = H / "holdout122_per_slice_logits.npz"''')
body=replace(body,'np.savez_compressed(f, **{key: np.asarray(value) for key, value in rows.items()})',
             'np.savez_compressed(f, ids=fresh["ids"], labels=fresh["labels"], counts=fresh["counts"], offsets=offsets, paths=slice_paths, per_image_scores=slice_scores)')
body=replace(body,'output_SHA256=ref.sha(output), original_state_SHA256=state,','output_SHA256=ref.sha(output), original_state_SHA256=state, all_original_holdout_arrays_bitwise_equal=True, slices=194, patch_features_exported=0,')
compile(body,'export_held_slices.py','exec')
with (HERE/'export_held_slices.py').open('x',encoding='utf-8') as f:f.write(body)