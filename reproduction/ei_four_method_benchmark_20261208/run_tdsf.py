import argparse
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from benchmark_data import HERE, PILPairs, check_splits, evaluate_to_files, read_records


def run(output, seed, smoke):
    sys.path.insert(0,str(HERE/'TDSFNet'))
    import utils
    from TDSF.model import TDSFNet

    # The author's Config.py uses ConfigDict only as an attribute container.
    sys.modules['ml_collections'] = SimpleNamespace(ConfigDict=SimpleNamespace)
    import Config

    training, development = read_records(0), read_records(1)
    print('Aligned train/val', check_splits([training, development]), flush=True)
    utils.set_seed(seed)
    device = torch.device('cuda:0')
    transform = transforms.Compose([transforms.Resize([224,224]), transforms.ToTensor()])
    augmentation = transforms.Compose([transforms.Resize([224,224]), transforms.RandomHorizontalFlip(0.5),
        transforms.RandomVerticalFlip(0.5), transforms.RandomRotation(40), transforms.ToTensor()])
    data = PILPairs(training, augmentation, True)
    if smoke:
        data = Subset(data, range(8))
    dl = DataLoader(data,batch_size=8,shuffle=True,drop_last=True,num_workers=4,pin_memory=True)
    dv = DataLoader(PILPairs(development,transform),batch_size=8,num_workers=4)
    model = TDSFNet(class_list=[4,3,3,3,2,3,2,3], config=Config.get_model_config()).to(device)
    # The seven Derm7pt attribute logits have no MMC-AMD labels.
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-5)
    criterion = torch.nn.CrossEntropyLoss()
    epochs = 1 if smoke else 350
    schedule = utils.create_cosine_learing_schdule(epochs,5e-5)
    output.mkdir(exist_ok=False)
    best = -1.0

    def forward(net, batch):
        cfp, oct_image, label = batch
        z = net((cfp.to(device), oct_image.to(device)))[0][0]
        return z, label

    for epoch, rate in enumerate(schedule,1):
        model.set_mode('train')
        utils.adjust_learning_rate(optimizer,rate)
        total_loss = 0.0
        for batch in dl:
            optimizer.zero_grad(set_to_none=True)
            z, y = forward(model,batch)
            loss = criterion(z,y.to(device))
            if not math.isfinite(float(loss.detach())):
                raise FloatingPointError('Nonfinite diagnosis loss')
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach())
        model.set_mode('valid')
        correct = 0
        with torch.inference_mode():
            for batch in dv:
                z,y = forward(model,batch)
                correct += int((z.argmax(dim=1).cpu()==y).sum())
        accuracy = correct/len(development)
        print(f'epoch={epoch}/{epochs} loss={total_loss/len(dl):.5f} validation_accuracy={accuracy:.6f}',flush=True)
        if accuracy > best:
            best = accuracy
            torch.save(model.state_dict(),output/'best.pending.pth')
            (output/'best.pending.pth').replace(output/'best.pth')
    if smoke:
        return
    model.load_state_dict(torch.load(output/'best.pth',map_location='cpu',weights_only=True),strict=True)
    test = read_records(2)
    check_splits([training,development,test])
    for name, rows in [('development',development),('formal_test',test)]:
        evaluate_to_files(model, DataLoader(PILPairs(rows,transform),batch_size=8,num_workers=4),
                          rows, output, name, forward)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    run(args.output.resolve(),args.seed,args.smoke)
