import argparse
import functools
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from benchmark_data import HERE, PILPairs, check_splits, evaluate_to_files, read_records


def run(output, seed, smoke):
    sys.path.insert(0, str(HERE/'OphFusionNet'))
    import train
    from utils import train_one_epoch

    trainset, valset = read_records(0), read_records(1)
    print('Aligned train/val', check_splits([trainset,valset]), flush=True)
    device = torch.device('cuda:0')
    transforms = train.build_transforms()
    train_data = PILPairs(trainset, transforms['train'], True)
    if smoke:
        train_data = Subset(train_data, range(8))
    val_data = PILPairs(valset, transforms['val'])
    train.build_dataloaders = lambda a: (
        DataLoader(train_data, batch_size=a.batch_size, shuffle=True, drop_last=True, num_workers=4, pin_memory=True),
        DataLoader(val_data, batch_size=a.batch_size, num_workers=4))
    create_model = functools.partial(train.create_model, model_weight_path=str(HERE/'weights/resnet34-333f7ec4.pth'))
    train.create_model = create_model
    output.mkdir(exist_ok=False)
    sys.argv = ['train.py','--output-dir',str(output),'--log-dir',str(output/'tensorboard'),
                '--num-classes','4','--seed',str(seed),'--device','cuda:0']
    if smoke:
        sys.argv.extend(['--epochs','1'])
        original = train.create_lr_scheduler
        train.create_lr_scheduler = lambda optimizer, steps, epochs, **_: original(optimizer, steps, epochs, warmup=False)
    args = train.parse_args()
    train.main(args)
    if smoke:
        return
    model = create_model(num_classes=4).to(device)
    model.load_state_dict(torch.load(output/'best_model.pth', map_location='cpu', weights_only=True), strict=True)

    def forward(net, batch):
        cfp, oct_image, labels = batch
        return net(cfp.to(device), oct_image.to(device))[0], labels

    test = read_records(2)
    check_splits([trainset,valset,test])
    for split, rows in (('development',valset), ('formal_test',test)):
        evaluate_to_files(model, DataLoader(PILPairs(rows,transforms['val']), batch_size=args.batch_size,num_workers=4),
                          rows, output, split, forward)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    run(a.output.resolve(), a.seed, a.smoke)
