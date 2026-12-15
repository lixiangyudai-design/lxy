"""Inspect saved EI checkpoints on validation only; never train or edit weights."""
import gc
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT);sys.path.insert(0,str(ROOT))
from data import build_dataloader
from nets import build_model
from utils import Evaluater

def main():
    settings=json.loads((ROOT/'reproduction/settings.json').read_text())
    os.environ['DINOV2_B_CKPT']=settings['base_checkpoint']
    os.environ['EI_USE_SDPA']='1'
    torch.set_num_threads(4)
    config_path=Path(settings['configs']['fusion']);config=json.loads(config_path.read_text())
    config['training_params']['num_workers']=0
    loader=build_dataloader(config['paths'],config['training_params'],config['augmentation_params'],settings['collections'][1],config['paths']['mapping_path'],train=False)
    rows=[]
    for run in range(3):
        started=time.monotonic()
        processor=build_model(config['training_params']['net'],config['training_params'],False,'mmc',run)
        checkpoint=Path(settings['output_root'])/settings['collections'][0]/'Models'/settings['collections'][1]/config_path.name/f'runs_{run}/best_model.pkl'
        processor.load_model(str(checkpoint));processor.requires_grad_false()
        model=processor.model.to('cuda:0').eval()
        all_modes={}
        for precision in ['fp32','bf16']:
            predictions=[];labels=[];gates=[];branches={0:[],1:[]}
            with torch.inference_mode():
                for _,xs,ys in loader:
                    xs={k:v.float().to('cuda:0') for k,v in xs.items()}
                    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=precision=='bf16'):
                        scores,first,second,route=model(xs)
                    predictions.append(scores.float().cpu().numpy());labels.append(ys.numpy());gates.append(route.float().cpu().numpy())
                    for k in branches:branches[k].append(second[k].float().cpu().numpy())
            scores=np.concatenate(predictions);target=np.concatenate(labels);route=np.concatenate(gates)
            _,rec,spec,f1,auc,ap,acc=Evaluater().evaluate(scores,target)
            bmetrics={};branch_arrays={}
            for k,values in branches.items():
                b=np.concatenate(values);branch_arrays[k]=b;_,_,_,_,ba,bp,bc=Evaluater().evaluate(b,target)
                bmetrics[str(k)]={'mAP':float(bp.mean()),'mAUC':float(ba.mean()),'accuracy':float(bc)}
            uniform=.5*(branch_arrays[0]+branch_arrays[1])
            _,_,_,_,ua,up,uc=Evaluater().evaluate(uniform,target)
            cp=branch_arrays[0].argmax(1);op=branch_arrays[1].argmax(1);fp=scores.argmax(1)
            gate_checks={'uniform_second_branch_average':{'mAP':float(up.mean()),'mAUC':float(ua.mean()),'accuracy':float(uc)},
                         'cfp_correct_oct_wrong_cases':int(np.sum((cp==target)&(op!=target))),
                         'oct_correct_cfp_wrong_cases':int(np.sum((op==target)&(cp!=target))),
                         'fused_argmax_differs_from_oct_cases':int(np.sum(fp!=op)),
                         'fused_correct_oct_wrong_cases':int(np.sum((fp==target)&(op!=target))),
                         'oct_correct_fused_wrong_cases':int(np.sum((op==target)&(fp!=target)))}
            all_modes[precision]={'scores':scores,'target':target,'mAP':float(ap.mean()),'mAUC':float(auc.mean()),'accuracy':float(acc),
                                  'mean_route_weights':route.mean(0).tolist(),'min_route_weights':route.min(0).tolist(),'max_route_weights':route.max(0).tolist(),
                                  'second_branch_validation':bmetrics,'gate_counterfactual_checks':gate_checks}
        a=all_modes['fp32'];b=all_modes['bf16']
        comparison={'max_abs_logit_difference':float(np.max(np.abs(a['scores']-b['scores']))),
                    'different_argmax_cases':int(np.sum(a['scores'].argmax(1)!=b['scores'].argmax(1))),
                    'mAP_bf16_minus_fp32':b['mAP']-a['mAP']}
        for values in all_modes.values():values.pop('scores');values.pop('target')
        row={'seed':run,'validation_cases':len(loader.dataset),'checkpoint':str(checkpoint),'precision_comparison_same_weights':comparison,
             'validation':all_modes,'seconds':time.monotonic()-started}
        rows.append(row);print(json.dumps(row),flush=True)
        del model,processor;gc.collect();torch.cuda.empty_cache()
    report={'scope':'Validation set only, same saved weights, inference-only precision comparison and fixed uniform-gate counterfactual; does not measure training trajectory effects','classifiers':'second branches are EI-trained branches with INT; not original standalone MoR checkpoints','runs':rows}
    (ROOT/'reproduction/validation_diagnostics_20261018_v2.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
