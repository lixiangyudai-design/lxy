import argparse
import ast
import hashlib
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from benchmark_data import HERE, PILPairs, check_splits, evaluate_to_files, read_records


def model_factory():
    sys.path.insert(0, str(HERE/'Multimodal_AMD'))
    from CCAtools import cca_loss
    import models_vit
    from LoRA.lora import LoRA_ViT_timm

    def prepare_model(weight, arch):
        net = models_vit.__dict__[arch](img_size=224,num_classes=4,drop_path_rate=0.2,global_pool=False)
        state = torch.load(weight, map_location='cpu', weights_only=True)['model']
        missing, _ = net.load_state_dict({k:v for k,v in state.items() if not k.startswith('head.')}, strict=False)
        if set(missing) - {'head.weight','head.bias'}:
            raise ValueError(f'RETFound initialization misses backbone keys: {missing}')
        return LoRA_ViT_timm(vit_model=net,r=2,alpha=2,num_classes=4)

    # Load only the author's model definitions. The rest of the training file
    # opens a separate dataset and prepares its own random split at import time.
    file = HERE/'Multimodal_AMD/ours_train.py'
    parsed = ast.parse(file.read_text(encoding='utf-8-sig'), filename=str(file))
    classes = ('MlpNet','DeepCCA','CombinedModel')
    selected = [n for n in parsed.body if isinstance(n,ast.ClassDef) and n.name in classes]
    if [n.name for n in selected] != list(classes):
        raise ValueError('Author model definitions changed')
    env = {'torch':torch,'nn':torch.nn,'cca_loss':cca_loss,'prepare_model':prepare_model}
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(file),'exec'),env)
    return env['CombinedModel']


def run(output, seed, smoke):
    weights = [HERE/'weights'/f'RETFound_{name}_weights.pth' for name in ('oct','cfp')]
    for weight in weights:
        if not weight.is_file() or weight.stat().st_size < 1_000_000_000:
            raise FileNotFoundError(f'Missing complete original RETFound MAE weights: {weight}')
        with weight.open('rb') as f:
            print(weight.name, hashlib.file_digest(f,'sha256').hexdigest(), flush=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    training, development = read_records(0), read_records(1)
    print('Aligned train/val',check_splits([training,development]),flush=True)
    device = torch.device('cuda:0')
    transform = transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor()])
    dataset = PILPairs(training,transform,True)
    if smoke:
        dataset = Subset(dataset,range(16))
    dl = DataLoader(dataset,batch_size=16,shuffle=True,drop_last=True,num_workers=4,pin_memory=True)
    dv = DataLoader(PILPairs(development,transform),batch_size=16,num_workers=4)
    build = model_factory()
    model = build(*weights,'vit_large_patch16',combined_out_features=256,num_classes=4,deepcca_outdim_size=128).to(device)
    trainable = {k:v for k,v in model.named_parameters() if v.requires_grad}
    mutable = [*trainable,*dict(model.named_buffers())]
    optimizer = torch.optim.Adam(trainable.values(),lr=0.001,weight_decay=0.001)
    criterion = torch.nn.CrossEntropyLoss()
    output.mkdir(exist_ok=False)
    best, bad = float('inf'), 0
    epochs = 1 if smoke else 100

    def forward(net, batch):
        cfp, oct_image, labels = batch
        return net(oct_image.to(device),cfp.to(device)),labels

    for epoch in range(1,epochs+1):
        model.train()
        total_loss = 0.0
        for batch in dl:
            optimizer.zero_grad(set_to_none=True)
            z,y = forward(model,batch)
            loss = criterion(z,y.to(device)) + 1e-5*sum(p.abs().sum() for p in trainable.values())
            if not math.isfinite(float(loss.detach())):
                raise FloatingPointError('Nonfinite classification loss')
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach())
        model.eval()
        val_loss = 0.0
        with torch.inference_mode():
            for batch in dv:
                z,y = forward(model,batch)
                val_loss += float(criterion(z,y.to(device)))*len(y)
        val_loss /= len(development)
        print(f'epoch={epoch}/{epochs} train_loss_without_frozen_constant={total_loss/len(dl):.6f} val_loss={val_loss:.6f}',flush=True)
        if val_loss < best:
            best, bad = val_loss, 0
            state = model.state_dict()
            torch.save({k:state[k] for k in mutable},output/'best.pending.pth')
            (output/'best.pending.pth').replace(output/'best_adapters.pth')
        else:
            bad += 1
            if bad >= 50:
                break
    if smoke:
        return
    missing, unexpected = model.load_state_dict(torch.load(output/'best_adapters.pth',map_location='cpu',weights_only=True),strict=False)
    if unexpected or set(missing) != set(model.state_dict())-set(mutable):
        raise ValueError('Best adapter checkpoint did not restore the expected state')
    test = read_records(2)
    check_splits([training,development,test])
    for split, rows in [('development',development),('formal_test',test)]:
        evaluate_to_files(model,DataLoader(PILPairs(rows,transform),batch_size=16,num_workers=4),rows,output,split,forward)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    run(args.output.resolve(),args.seed,args.smoke)
