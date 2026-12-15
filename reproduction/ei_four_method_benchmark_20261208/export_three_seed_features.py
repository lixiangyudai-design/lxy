"""Recompute original EI, frozen MSRA choices, and case inputs from the two new adapter pairs."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent/'code'
R=ROOT/'reproduction'
M1=R/'msra_extra_oct_selector_formal_20261128'
sys.path[:0]=[str(ROOT),str(M1)]
os.chdir(ROOT)
import export_frozen as archived
from frozen_selector import features, select
from cache_engine import ReplayEngine
from integration_helpers import controlled_readout, frozen_forward
from reproduction.msra_scale_condition_control_20261031 import model_control
from data import build_dataloader
from reproduce import seed_all



def gather(model, loader, mode):
    ids, labels, offsets = [], [], [0]
    columns = {k:[] for k in ('single','f','mean_oct','g','slice_scores','maps')}
    regions = []
    engine = archived.ReplayEngine(model,None)
    head = model.second_backbones['1'].fc
    axis = head.weight[2].float()-head.weight[3].float()
    bias = head.bias[2].float()-head.bias[3].float()
    try:
        for records, tensors, truth in loader:
            rows,paths,_ = engine.capture(loader,records,tensors)
            first = rows[0]
            x = {k:v.float().contiguous().cuda() for k,v in tensors.items()}
            with torch.autocast('cuda',dtype=torch.bfloat16):
                direct = model(x)[0]
            pooled_single = engine.pooled(first['clsF'],first['clsO'],first['normF'],first['normO'])['mean']
            assert torch.equal(direct,pooled_single),mode
            columns['single'].extend(direct.float().cpu().numpy())
            pooled = torch.stack([torch.stack([rows[k]['clsO'][j] for k in range(len(bag))]).mean(0)
                                  for j,bag in enumerate(paths)])
            with controlled_readout(model) as ctx:
                result, cls, _ = frozen_forward(model,x,ctx,pooled=pooled)
            assert torch.equal(cls['0'],first['clsF']) and torch.equal(cls['1'],pooled)
            for key,value in [('f',result[2][0]),('mean_oct',result[2][1]),('g',result[3])]:
                columns[key].extend(value.float().cpu().numpy())
            maps,region_maps = [],[]
            for row in rows:
                norm=row['normO']
                assert norm.shape[1:]==(1030,768)
                maps.append((norm[:,5:1029].float() @ axis + bias).reshape(-1,32,32).cpu().numpy())
                if mode=='base':
                    region_maps.append(archived.regions(norm).cpu().numpy())
            for j,bag in enumerate(paths):
                count=len(bag)
                for k in range(count):
                    columns['slice_scores'].append(rows[k]['scoreO'][j].float().cpu().numpy())
                    columns['maps'].append(maps[k][j])
                    if mode=='base':
                        regions.append(region_maps[k][j])
                offsets.append(offsets[-1]+count)
                if count==1:
                    assert torch.equal(result[2][1][j],first['scoreO'][j])
                    assert torch.equal(result[0][j],direct[j])
            ids.extend(records)
            labels.extend(truth.tolist())
    finally:
        engine.close()
    data={k:np.asarray(v) for k,v in columns.items()}
    data.update(ids=np.asarray(ids),labels=np.asarray(labels),offsets=np.asarray(offsets),counts=np.diff(offsets))
    if mode=='base':
        data['regions']=np.asarray(regions)
    assert len(set(ids))==len(ids) and len(data['maps'])==len(data['slice_scores'])==offsets[-1]
    assert all(np.isfinite(v).all() for k,v in data.items() if k!='ids')
    return data


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


def save_npz(path,**payload):
    with path.open('xb') as file:
        np.savez_compressed(file,**payload)


@torch.inference_mode()
def run(seed, attempt):
    receipt=load(HERE/'source_receipt_20261208.json')['data']
    protocol=load(HERE/'benchmark_reference.json')
    assert os.environ.get('EI_USE_SDPA')=='1'
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    seed_all(seed)
    cfg_ref=receipt['shapes']['fusion']['config']
    cfg=load(cfg_ref['path'])
    assert digest(cfg_ref['path'])==cfg_ref['sha256']
    for name,h in protocol['code_SHA256'].items():
        assert digest(ROOT/name)==h,name
    for name,h in protocol['needed_inputs'].items():
        assert digest(HERE/name)==h,name
    assert load(cfg['paths']['mapping_path'])==dict(no_amd=0,dry_amd=1,pcv=2,wet_amd=3)
    tp=dict(cfg['training_params'],num_workers=0)
    os.environ['DINOV2_B_CKPT']=tp['dinov2_b_ckpt']
    base=receipt['shapes']['fusion']['stages'][seed]
    assert digest(base['path'])==base['sha256']

    def load_frozen(model):
        model.load_state_dict(torch.load(base['path'],map_location='cpu',weights_only=True,mmap=True),strict=True)
        return model.requires_grad_(False)

    model_control.load_frozen_baseline=load_frozen
    proc=model_control.build_control('A_MSRA',tp['net'],tp,False,'mmc',seed)
    assert not hasattr(proc,'opt')
    model=proc.model.cuda().eval().requires_grad_(False)
    area=HERE/f'seed{seed}_{attempt}'
    adapters={}
    for mode in ['base','rank']:
        path=area/mode/'endpoint147_adapter.pt'
        meta=load(area/mode/'completed.json')
        assert meta['seed']==seed and meta['base_sha256']==base['sha256'] and meta['adapter_sha256']==digest(path)
        state=torch.load(path, map_location='cpu', weights_only=True)
        assert state['base_checkpoint_sha256']==base['sha256']
        adapters[mode]=state['adapter_state']

    def extract(collection,mode):
        model.smsa_adapters.load_state_dict(adapters[mode if mode=='rank' else 'base'],strict=True)
        model._smsa_enabled=mode!='plain'
        before=archived.state(model)
        loader=build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],collection,cfg['paths']['mapping_path'],False)
        assert loader.batch_size==8
        result=gather(model,loader,mode)
        assert archived.state(model)==before
        assert all(not v.requires_grad and v.grad is None for v in model.parameters())
        print(f'seed {seed} {collection} {mode} feature replay done',flush=True)
        return result

    data_root=Path(cfg['paths']['collection_root'])
    train=archived.annotation(data_root/'mmc-amd_train/anno.txt',protocol['annotation_SHA256']['train'])
    dev=archived.annotation(data_root/'mmc-amd_val/anno.txt',protocol['annotation_SHA256']['val'])
    train_data=extract('mmc-amd_train','base')
    assert train_data['ids'].tolist()==[name for name,label in train] and len(train)==610
    idx,scores,spatial=features(train_data['single'],train_data['slice_scores'],train_data['regions'],
                                train_data['counts'],train_data['offsets'])
    fit=load(HERE/'fit_split_locked.json')
    selected=np.flatnonzero((train_data['labels'][idx]>=2)&np.isin(train_data['ids'][idx],fit['fit_ids']))
    assert len(selected)==190
    with threadpool_limits(limits=4):
        pca=PCA(n_components=16,svd_solver='randomized',random_state=seed)
        x=np.column_stack([scores[selected],pca.fit_transform(spatial[selected])])
        scale=StandardScaler().fit(x)
        classifier=LogisticRegression(C=1.0,class_weight='balanced',max_iter=1000,solver='lbfgs')
        classifier.fit(scale.transform(x),train_data['labels'][idx][selected]==3)
    coeff=dict(components=pca.components_,pca_mean=pca.mean_,scaler_mean=scale.mean_,scaler_scale=scale.scale_,
               weight=classifier.coef_[0],bias=classifier.intercept_[0])
    save_npz(area/'trained_selector.npz',**coeff)
    del train_data

    for role,collection,key in [('development79','mmc-amd_val','val'),('formal_test79','mmc-amd_test','test')]:
        rows=archived.annotation(data_root/collection/'anno.txt',protocol['annotation_SHA256'][key])
        assert not archived.pathset(rows)&archived.pathset(train)
        if key=='test':
            assert not archived.pathset(rows)&archived.pathset(dev)
        pack={}
        for mode in ('base','rank','plain'):
            dat=extract(collection,mode)
            assert dat['ids'].tolist()==[name for name,label in rows] and len(rows)==79
            assert dat['labels'].tolist()==[('no_amd','dry_amd','pcv','wet_amd').index(label) for name,label in rows]
            for item in ('ids','labels','counts','offsets'):
                value=dat.pop(item)
                if item in pack:
                    assert np.array_equal(value,pack[item])
                else:
                    pack[item]=value
            pack.update({mode+'_'+k:v for k,v in dat.items() if k!='maps'})
        out,eligible,switched,_=select(coeff,pack['base_single'],pack['rank_single'],
            pack['base_slice_scores'],pack['base_regions'],pack['counts'],pack['offsets'])
        pack.update(m1_single=out,m1_eligible=eligible,m1_switched=switched)
        save_npz(area/f'{role}.npz',**pack)
    with (area/'export_completed.json').open('x') as file:
        json.dump({k:digest(area/k) for k in ('development79.npz','formal_test79.npz','trained_selector.npz')},file,indent=2)


if __name__=='__main__':
    run(int(sys.argv[1]), sys.argv[2] if len(sys.argv)>2 else 'run1')