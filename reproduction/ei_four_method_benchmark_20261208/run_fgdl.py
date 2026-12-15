import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from benchmark_data import HERE, check_splits, evaluate_to_files, read_records


def run(output, seed, smoke):
    sys.path.insert(0, str(HERE/'FGDL-Fundus'))
    import train
    from data.DataOrganizer import DataOrganizer
    from data.dataset import MultiDataset

    records = [read_records(0), read_records(1)]
    print('Aligned train/val', check_splits(records), flush=True)
    training = tuple(dict.fromkeys(records[0]))
    output.mkdir(exist_ok=False)
    os.chdir(HERE/'FGDL-Fundus')
    config = train.load_config('config-mm')
    if smoke:
        config.train_params = dict(config.train_params, samples_num=8, max_epoch=1)
    train.load_config = lambda _: config

    class ExactPairs(MultiDataset):
        def __init__(self, rows, aug_params, transform, is_training):
            super().__init__([row.pair(False) for row in rows], [row.label for row in rows], aug_params, transform, False, 4)
            self.rows, self.is_training = rows, is_training

        def __getitem__(self, index):
            if self.is_training:
                self.pairs_path_list[index] = self.rows[index].pair(True)
            return super().__getitem__(index)

    def get_mm_data(collection, aug_params=None, transform=None, **_):
        is_train = Path(collection).name == 'train'
        return ExactPairs(training if is_train else records[1], aug_params, transform, is_train)

    DataOrganizer.get_mm_data = staticmethod(get_mm_data)
    device = torch.device('cuda:0')
    sys.argv = ['train.py','--train_collection',str(output/'train'),'--val_collection',str(output/'val'),
                '--model_configs','config-mm','--attention_type','dual_modal_non_local','--dual_cross_modal_ratio','0.1',
                '--multi_task','--use_dgl','--use_cagp','--dgl_alpha','5.0','--seed',str(seed),'--device','0']
    opts = train.parse_args()

    def save_model(state, options, epoch, metric, best_model=False, best_epoch=-1, if_syn=False):
        print('Author-selected epoch', best_epoch, 'metric', metric, flush=True)
        torch.save(state, output/'best.pth')

    train.save_model = save_model
    train.main(opts)
    if smoke:
        return
    model = train.load_fusion_comparison_model(config, device, fusion_type='concat', multi_task=True,
            attention_type=opts.attention_type, attention_kwargs={'reduction':opts.nonlocal_reduction,'cross_modal_ratio':0.1}, use_dgl=True)
    model.load_state_dict(torch.load(output/'best.pth', map_location='cpu', weights_only=True), strict=True)

    def forward(net, batch):
        inputs, labels, _ = batch
        result = net(inputs[0].to(device), inputs[1].to(device))
        return result[0], labels.argmax(dim=1)

    test = read_records(2)
    check_splits([*records, test])
    for split, rows in (('development',records[1]), ('formal_test',test)):
        ds = ExactPairs(rows, config.aug_params['onlyresize'], config.transform, False)
        evaluate_to_files(model, DataLoader(ds, batch_size=1, num_workers=4), rows, output, split, forward)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    run(a.output.resolve(), a.seed, a.smoke)
