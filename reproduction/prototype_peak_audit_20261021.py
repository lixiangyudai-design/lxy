"""CPU-only examination of existing patch caches; no encoder/image inference.

Reads original training/validation images only to locate nearly-black peak patches.
One fixed top16-vs-max arithmetic ablation, no fitting or pooling sweep.
"""
from pathlib import Path
import json,sys,os
import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from reproduction.branch_diagnostic_20261019 import read,save,sha,now,measure
from data.dataset import read_rgb_image
from data.augmentation import OurAug

OLD=ROOT/'reproduction/innovation_seed0_prototype_evidence_20261021'
OUT=ROOT/'reproduction/prototype_peak_audit_20261021'


def main():
    assert not OUT.exists(),'No repeat or overwrite'
    OUT.mkdir();torch.set_num_threads(4)
    save(OUT/'started.json',{'time':now(),'pid':os.getpid(),'CPU_only':True,'no_Test':True})
    banks=torch.load(OLD/'prototype_banks.pt',map_location='cpu',weights_only=True)['banks'][3]
    state=torch.load(OLD/'best_prototype_K3.pt',map_location='cpu',weights_only=True)
    weights=state['state_dict']['weights'].softmax(-1).reshape(4,2,3)
    settings=read(ROOT/'reproduction/settings.json');cfg=read(settings['configs']['fusion'])
    image_root=Path(cfg['paths']['image_root']);resize=OurAug({'size_h':448,'size_w':448})
    summary={'near_black_definition':'14x14 original resized image patch; mean<=8 and std<=3 on0..255 RGB; not a clinical lesion mask',
        'fixed_pooling_ablation':'mean of top16 patch similarities instead of max, same banks and trained weights, no refit or selection',
        'source_banks_sha256':sha(OLD/'prototype_banks.pt'),'splits':{}}
    for split in ['train','val']:
        stats={m:{'tokens':0,'nearly_black_tokens':0,'peaks':0,'near_black_peaks':0,
                  'trueclass_peaks':0,'trueclass_near_black_peaks':0,'border_peaks':0} for m in range(2)}
        responses=[];ids_all=[];ys=[];baselines=[]
        paths=sorted((OLD/'feature_cache'/split).glob('batch*.pt'))
        for path in paths:
            b=torch.load(path,map_location='cpu',weights_only=True)
            p=b['patches'][:,:,0]
            top16=[]
            for m in range(2):
                normalized=F.normalize(p[:,m].float(),dim=-1)
                sim=torch.einsum('bnd,ckd->bnck',normalized,banks[m])
                maximum,peak=sim.max(1)
                top16.append(sim.topk(16,dim=1).values.mean(1))
                for i,raw in enumerate(b['ids']):
                    candidate=sorted(raw.split(',')[m].split(' '))[0]
                    image=read_rgb_image(str(image_root/candidate))
                    image,_=resize.process(image)
                    tiles=image.reshape(32,14,32,14,3).transpose(0,2,1,3,4).reshape(1024,-1)
                    black=(tiles.mean(1)<=8)&(tiles.std(1)<=3)
                    ix=peak[i].numpy();true=int(b['labels'][i])
                    s=stats[m];s['tokens']+=1024;s['nearly_black_tokens']+=int(black.sum())
                    s['peaks']+=12;s['near_black_peaks']+=int(black[ix].sum())
                    s['trueclass_peaks']+=3;s['trueclass_near_black_peaks']+=int(black[ix[true]].sum())
                    s['border_peaks']+=int(((ix//32==0)|(ix//32==31)|(ix%32==0)|(ix%32==31)).sum())
            responses.append(torch.stack(top16,1));ids_all.extend(b['ids']);ys.extend(b['labels'].tolist());baselines.append(b['baseline_scores'])
        r=torch.cat(responses).permute(0,2,1,3).reshape(len(ids_all),4,6)
        scores=(r*weights.reshape(4,6)).sum(-1).numpy()/.2
        labels=np.array(ys)
        np.savez_compressed(OUT/f'{split}_top16_arithmetic.npz',ids=np.array(ids_all),labels=labels,scores=scores)
        for s in stats.values():
            s['nearly_black_token_fraction']=s['nearly_black_tokens']/s['tokens']
            s['near_black_peak_fraction']=s['near_black_peaks']/s['peaks']
            s['trueclass_near_black_peak_fraction']=s['trueclass_near_black_peaks']/s['trueclass_peaks']
        summary['splits'][split]={'peak_stats_by_modality':stats,'fixed_top16_metrics':measure(scores,labels),
            'original_baseline_metrics':measure(torch.cat(baselines).numpy(),labels)}
        print(json.dumps({'split':split,'summary':summary['splits'][split]}),flush=True)
    save(OUT/'completed.json',{'state':'completed','time':now(),**summary,'no_GPU_or_Test':True})
    os.sync()


if __name__=='__main__':main()
