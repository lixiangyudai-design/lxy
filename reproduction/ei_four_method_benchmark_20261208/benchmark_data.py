import csv
import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.special import softmax
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
import torch
from torch.utils.data import Dataset

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
CLASSES = ('no_amd', 'dry_amd', 'pcv', 'wet_amd')
SOURCE = ('mmc-amd_train_balance', 'mmc-amd_val', 'mmc-amd_test')


@dataclass(frozen=True)
class Record:
    identifier: str
    modalities: tuple
    label: int

    def pair(self, training):
        select = random.choice if training else lambda candidates: candidates[0]
        return tuple(select(candidates) for candidates in self.modalities)


def digest(path):
    return hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()


def read_records(split):
    paths = json.loads((BASE/'code/runtime_configs/mmc_dinov2_b_ei_modal01_all_sgd_ft_448.json').read_text(encoding='utf-8-sig'))['paths']
    hashes = json.loads((HERE/'sources.json').read_text())['annotation_sha256']
    folder = Path(paths['collection_root'])
    root = Path(paths['image_root']).resolve(strict=True)
    mapping_file = Path(paths['mapping_path'])
    annotation = folder/SOURCE[split]/'anno.txt'
    for path, key in ((mapping_file, 'mapping'), (annotation, SOURCE[split])):
        if digest(path) != hashes[key]:
            raise ValueError(f'Annotation or label map hash changed: {path}')
    mapping = json.loads(mapping_file.read_text(encoding='utf-8-sig'))
    if mapping != {label: i for i, label in enumerate(CLASSES)}:
        raise ValueError('Unexpected class mapping')
    records = []
    for line in annotation.read_text(encoding='utf-8-sig').splitlines():
        key, label = line.split('\t')
        mods = tuple(tuple(str((root/p).resolve()) for p in sorted(part.split())) for part in key.split(','))
        if len(mods) != 2 or any(not choices for choices in mods):
            raise ValueError(f'Malformed modalities: {key}')
        for path in (Path(p) for choices in mods for p in choices):
            if not path.is_relative_to(root) or not path.is_file():
                raise FileNotFoundError(path)
        records.append(Record(key, mods, mapping[label]))
    if len(records) != (1168, 79, 79)[split] or len(set(records)) != (610, 79, 79)[split]:
        raise ValueError(f'Unexpected record counts for {SOURCE[split]}')
    if len({r.identifier for r in records}) != len(set(records)):
        raise ValueError('Duplicate record ID with different label')
    return records


def check_splits(splits):
    ids = [{r.identifier for r in rows} for rows in splits]
    if any(a & b for i, a in enumerate(ids) for b in ids[i+1:]):
        raise ValueError('Duplicate record between splits')
    return [dict(count=len(rows), unique=len(set(rows)), classes=dict(sorted(Counter(r.label for r in rows).items()))) for rows in splits]


class PILPairs(Dataset):
    def __init__(self, records, transform, training=False):
        self.records = records
        self.transform = transform
        self.training = training

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        images = []
        for path in row.pair(self.training):
            with Image.open(path) as image:
                images.append(self.transform(image.convert('RGB')))
        return *images, row.label


def metric_results(y, z):
    y, z = np.asarray(y), np.asarray(z, dtype=np.float64)
    if z.shape != (len(y), 4) or set(y) != set(range(4)) or not np.isfinite(z).all():
        raise ValueError('Expected finite four-category scores with every class represented')
    pred = z.argmax(axis=1)
    probability = softmax(z, axis=1)
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=range(4), zero_division=0)
    cm = confusion_matrix(y, pred, labels=range(4))
    spec = 1 - (cm.sum(axis=0)-cm.diagonal())/(len(y)-cm.sum(axis=1))
    s2 = np.divide(2*r*spec, r+spec, out=np.zeros_like(r), where=(r+spec)>0)
    return dict(N=len(y), correct=int(cm.trace()), accuracy=float(np.mean(y==pred)),
                macro_precision=float(p.mean()), macro_recall=float(r.mean()), macro_f1=float(f.mean()),
                mAP=float(average_precision_score(np.eye(4)[y], probability)),
                mAUC=float(roc_auc_score(np.eye(4)[y], probability)), mS2=float(s2.mean()),
                confusion=cm.tolist(), recall_per_class=r.tolist())


@torch.inference_mode()
def evaluate_to_files(model, loader, records, output, split, forward):
    model.eval()
    logits = []
    labels = []
    for batch in loader:
        z, y = forward(model, batch)
        logits.extend(z.float().cpu().numpy())
        labels.extend(y.cpu().tolist())
    if labels != [r.label for r in records]:
        raise ValueError('Score rows and benchmark annotations do not match')
    metrics = metric_results(labels, logits)
    with (output/f'{split}_predictions.csv').open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['record_id','label','prediction',*CLASSES])
        for r, z in zip(records, logits, strict=True):
            writer.writerow([r.identifier,CLASSES[r.label],CLASSES[np.argmax(z)],*map(float,z)])
    with (output/f'{split}_metrics.json').open('x') as f:
        json.dump(metrics, f, indent=2)
    print(split, json.dumps(metrics), flush=True)
