"""Frozen-weight SMSA validation ablation. No optimizer, training or Test loader."""
import copy
import json
import os
from pathlib import Path
import sys
import types
import traceback
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from reproduction.branch_diagnostic_20261019 import read,save,sha,now,measure,CLASSES
from reproduction.smsa_patch_adapter import attach_smsa_adapters

SOURCE = ROOT/'reproduction/innovation_seed0_smsa_patch_20261019'
OUT = ROOT/'reproduction/smsa_root_cause_20261019'


def run():
    import torch
    from data import build_dataloader
    from nets import build_model
    from reproduce import seed_all
    from reproduction.shared_gate_control_20261019 import tensor_hash
    os.chdir(ROOT)
    assert os.environ.get('EI_USE_SDPA')=='1'
    assert not OUT.exists(), 'No overwrite or automatic retry'
    OUT.mkdir()
    save(OUT/'started.json',{'time':now(),'pid':os.getpid(),'validation_only':True,
                           'fixed_conditions':['on','bypass_cfp','bypass_oct','bypass_both']})
    torch.set_num_threads(4)
    settings=read(ROOT/'reproduction/settings.json')
    cfg=read(settings['configs']['fusion']);tp=copy.deepcopy(cfg['training_params'])
    assert settings['collections'][1]=='mmc-amd_val' and tp['batch_size']==8
    os.environ['DINOV2_B_CKPT']=settings['base_checkpoint']
    tp['num_workers']=0
    seed_all(0)
    done=read(SOURCE/'screen/completed.json');cp=Path(done['checkpoint'])
    assert done['state']=='completed' and sha(cp)==done['checkpoint_sha256']
    tracked={str(cp):sha(cp),str(Path(__file__)):sha(Path(__file__)),
             str(ROOT/'reproduction/smsa_patch_adapter.py'):sha(ROOT/'reproduction/smsa_patch_adapter.py')}
    loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],settings['collections'][1],cfg['paths']['mapping_path'],False)
    assert len(loader.dataset)==79 and not loader.dataset.train
    for row in loader.dataset.lst:
        for paths in loader.dataset.get_img_paths(row[0]).values():
            for p in paths:tracked.setdefault(str(p),sha(p))
    proc=build_model(tp['net'],tp,False,'mmc',0)
    assert not hasattr(proc,'opt')
    model=attach_smsa_adapters(proc.model)
    state=torch.load(cp,map_location='cpu',weights_only=True,mmap=True)
    model.load_state_dict(state,strict=True);del state
    model.requires_grad_(False).to('cuda:0').eval()
    before=tensor_hash(model.state_dict().items())
    mode={'disabled':set(),'statistics':{}}
    for key,adapter in model.smsa_adapters.items():
        original=adapter.forward
        def instrument(self,x,key=key,original=original):
            if key in mode['disabled']:return x
            out=original(x)
            delta=(out-x).float()
            # Per-case relative norm; no tensors retained on GPU after forward.
            ratio=delta.flatten(1).norm(dim=1)/(x.float().flatten(1).norm(dim=1)+1e-12)
            mode['statistics'].setdefault(key,[]).append(ratio.cpu().numpy())
            return out
        adapter.forward=types.MethodType(instrument,adapter)
    all_results={};on=None
    for tag,disabled in [('on',set()),('bypass_cfp',{'0'}),('bypass_oct',{'1'}),('bypass_both',{'0','1'})]:
        mode.update(disabled=disabled,statistics={})
        arrays={k:[] for k in ['ids','labels','fused','routes','cfp_second','oct_second']}
        with torch.inference_mode():
            for names,xs,y in loader:
                xs={k:v.float().to('cuda:0') for k,v in xs.items()}
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    fused,first,second,routes=model(xs)
                arrays['ids'].extend(names);arrays['labels'].append(y.numpy())
                for k,v in {'fused':fused,'routes':routes,'cfp_second':second[0],'oct_second':second[1]}.items():
                    arrays[k].append(v.float().cpu().numpy())
        arrays={k:np.asarray(v) if k=='ids' else np.concatenate(v) for k,v in arrays.items()}
        arrays['uniform_second']=.5*(arrays['cfp_second']+arrays['oct_second'])
        if tag=='on':
            old=np.load(SOURCE/f"screen/validation_step{done['best_by_original_validation_mAP']['iteration']:04d}.npz",allow_pickle=False)
            assert np.array_equal(arrays['ids'],old['ids']) and np.array_equal(arrays['labels'],old['labels'])
            assert np.array_equal(arrays['fused'],old['scores']), 'On replay must match exactly'
            on=arrays
        assert np.array_equal(arrays['ids'],on['ids']) and np.array_equal(arrays['labels'],on['labels'])
        y=arrays['labels'];metrics={k:measure(arrays[k],y) for k in ['fused','cfp_second','oct_second','uniform_second']}
        ratios={k:np.concatenate(v) for k,v in mode['statistics'].items()}
        stats={k:{'mean':float(v.mean()),'max':float(v.max()),
                  'class_mean':{CLASSES[c]:float(v[y==c].mean()) for c in range(4)}} for k,v in ratios.items()}
        pc,po,pf=[arrays[k].argmax(1) for k in ['cfp_second','oct_second','fused']]
        record={'time':now(),'condition':tag,'metrics':metrics,'adapter_delta_relative_norm':stats,
                'max_logit_change_from_on':{k:float(np.abs(arrays[k]-on[k]).max()) for k in ['fused','cfp_second','oct_second']},
                'changed_fused_predictions_from_on':int((pf!=on['fused'].argmax(1)).sum()),
                'at_least_one_branch_correct_but_fused_wrong':int(((pf!=y)&((pc==y)|(po==y))).sum()),
                'both_branches_wrong':int(((pc!=y)&(po!=y)).sum()),
                'class_mean_oct_route':{CLASSES[c]:float(arrays['routes'][y==c,1].mean()) for c in range(4)}}
        np.savez_compressed(OUT/(tag+'.npz'),**arrays)
        save(OUT/(tag+'.json'),record);all_results[tag]=record
        assert tensor_hash(model.state_dict().items())==before
        print(json.dumps({'condition':tag,'fused':metrics['fused'],'delta_ratio':stats}),flush=True)
    assert all(sha(p)==h for p,h in tracked.items())
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    save(OUT/'summary.json',{'state':'completed','time':now(),'checkpoint':str(cp),'checkpoint_sha256':sha(cp),
                           'model_state_unchanged':True,'input_files_unchanged':True,'on_replay_exact':True,
                           'validation_cases':79,'no_training':True,'no_test':True,'conditions':all_results,
                           'input_sha256':tracked,
                           'limits':'Frozen switch effects do not identify the cause of the training trajectory or prove an earlier insertion would improve generalization.'})


if __name__=='__main__':
    try:run()
    except Exception:
        if OUT.exists() and not (OUT/'failed.json').exists():
            save(OUT/'failed.json',{'time':now(),'traceback':traceback.format_exc(),'automatic_retry':False})
        raise
