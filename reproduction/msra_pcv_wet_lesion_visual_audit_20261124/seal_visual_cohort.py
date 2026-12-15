"""Seal stage-one OCT comparisons and generate score-blind review sheets."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPRO = ROOT/'reproduction'
TRAIN = REPRO/'ei_current_three_module_ablation_sdpa_fixed_20261116/verified_download'
DEV = REPRO/'ei_mmc_legacy_three_modules_pooled_audit_20261123'
IMAGES = Path('D:/桌面文件/复现实验/数据集/mmc-amd-images/mmc-amd/ImageData')
LABELS = ('normal','dry AMD','PCV','wet AMD')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def paired(split, off, on, expected):
    for p,h in zip((off,on),expected):
        assert digest(p)==h,p
    with np.load(off,allow_pickle=False) as a,np.load(on,allow_pickle=False) as b:
        for k in ('ids','labels','counts','offsets','OCT_paths'):
            assert np.array_equal(a[k],b[k]),k
        labels=a['labels']
        formal=ROOT/'datasplit'/('mmc-amd_train' if split=='train' else 'mmc-amd_val')/'anno.txt'
        truth={row.rsplit('\t',1)[0]:row.rsplit('\t',1)[1] for row in formal.read_text(encoding='utf-8-sig').splitlines() if row.strip()}
        assert len(truth)==len(labels) and set(truth)==set(a['ids'])
        assert all(truth[r]==('no_amd','dry_amd','pcv','wet_amd')[c] for r,c in zip(a['ids'],labels))
        x,y=a['single_logits'].astype(float),b['single_logits'].astype(float)
        f,g=a['single_OCT_logits'].astype(float),b['single_OCT_logits'].astype(float)
        p,q=x.argmax(1),y.argmax(1)
        ret=[]
        for i,t in enumerate(labels):
            if t not in (2,3):
                continue
            ids=str(a['ids'][i])
            view=str(a['OCT_paths'][a['offsets'][i]])
            assert view==sorted(ids.split(',',1)[1].split())[0]
            record=dict(split=split,id=ids,oct=view,available_oct=int(a['counts'][i]),
                        truth=LABELS[t],before=LABELS[p[i]],after=LABELS[q[i]],
                        original_preference=float(x[i,3]-x[i,2]),msra_preference=float(y[i,3]-y[i,2]),
                        oct_preference_before=float(f[i,3]-f[i,2]),oct_preference_after=float(g[i,3]-g[i,2]))
            if t==2 and p[i]==2 and q[i]==3:
                role='PCV_harmed'
            elif t==3 and p[i]==2 and q[i]==3:
                role='wet_rescued'
            elif (t,p[i]) in ((2,3),(3,2)):
                role='prior_mutual_error'
            elif t==p[i]==q[i]:
                role='stable_correct'
            else:
                role='other'
            ret.append(dict(**record,role=role))
        return ret


def main():
    tr=read(TRAIN/'export_completed.json')['outputs']
    de=read(DEV/'server_delivery.json')
    records=paired('train',TRAIN/'MSRA_OFF_train610.npz',TRAIN/'MSRA_ON_train610.npz',
                   [tr[k]['SHA256'] for k in ('MSRA_OFF','MSRA_ON')])
    records+=paired('dev',DEV/'frozen_upstream/MSRA_OFF.npz',DEV/'frozen_upstream/MSRA_ON.npz',
                   [de[f'frozen_upstream/MSRA_{s}.npz'] for s in ('OFF','ON')])
    train=[r for r in records if r['split']=='train']
    dev=[r for r in records if r['split']=='dev']
    def key(r):
        return hashlib.sha256(('MSRA morphology 20261124|'+r['id']).encode()).hexdigest()
    # Include all flips into wet for originally correct train PCV, then hash-select 6 true-wet rescues.
    selected=[r for r in train if r['role']=='PCV_harmed']
    selected+=sorted([r for r in train if r['role']=='wet_rescued'],key=key)[:6]
    selected +=[r for r in dev if r['role'] in ('PCV_harmed','wet_rescued','prior_mutual_error')]
    assert len(selected)==21
    assert len({r['oct'] for r in selected})==len(selected)
    used={r['oct'] for r in selected}
    control=[]
    for r in selected:
        options=[q for q in records if q['split']==r['split'] and q['truth']==r['truth']
                 and q['role']=='stable_correct' and q['oct'] not in used]
        matched=min(options,key=lambda q: (r['available_oct']!=q['available_oct'],key(q)))
        matched['match_id']=r['id']
        matched['same_oct_count']=r['available_oct']==matched['available_oct']
        control.append(matched)
        used.add(matched['oct'])
    cases=sorted(selected+control,key=key)
    assert len(cases)==len({r['oct'] for r in cases})==42
    sheets=HERE/'blind_sheets'
    sheets.mkdir()
    face=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',23)
    # Original pixel layout is preserved. Encode no scores, history, or diagnostic labels.
    for i in range(0,len(cases),6):
        subset=cases[i:i+6]
        imgs=[]
        for j,r in enumerate(subset,start=i+1):
            p=(IMAGES/r['oct']).resolve()
            assert p.is_relative_to(IMAGES.resolve()) and p.is_file()
            r['blind_id']=f'B{j:02}'
            r['image_sha256']=digest(p)
            with Image.open(p) as image:
                img=image.convert('RGB')
            imgs.append(img)
        w=max(img.width for img in imgs)+24
        h=max(img.height for img in imgs)+44
        panel=Image.new('RGB',(w*2,h*3),color=(28,30,34))
        draw=ImageDraw.Draw(panel)
        for n,(record,img) in enumerate(zip(subset,imgs)):
            left,top=(n%2)*w,(n//2)*h
            panel.paste(img,(left+12,top+36))
            draw.text((left+13,top+4),record['blind_id'],font=face,fill=(238,244,250))
        panel.save(sheets/f'review_{i//6+1:02}.png')
    with (HERE/'case_key.json').open('x',encoding='utf8') as f:
        json.dump(cases,f,ensure_ascii=False,indent=2)
    with (HERE/'scope.json').open('x',encoding='utf8') as f:
        json.dump(dict(groups={s:dict(Counter(r['role'] for r in cases if r['split']==s)) for s in ('train','dev')},
                       matched_counts=sum(r['same_oct_count'] for r in control),total=len(cases)),f,indent=2)
    print('Wrote 42 blinded first-OCT inputs on 7 sheets')


if __name__=='__main__':
    main()

