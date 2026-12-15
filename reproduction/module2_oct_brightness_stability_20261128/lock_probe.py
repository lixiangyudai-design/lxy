"""Lock gains and choose affected records using cached predictions only."""
from pathlib import Path
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
R=HERE.parent
A=R/'ei_upstream_excluded_single_chain_20261116_posix_verified/verified_download'
B=R/'ei_mmc_legacy_three_modules_pooled_audit_20261123'


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    src={}
    manifest={}
    out={}
    for name,path,receipt,k in [
          ('holdout122',A/'heldout122_outputs.npz', read(A/'export_completed.json')['output_SHA256'],
           ('new_EI_MSRA_single','new_EI_MSRA_mean','OCT_per_view_logits')),
          ('dev79',B/'frozen_upstream/MSRA_ON.npz',read(B/'server_delivery.json')['frozen_upstream/MSRA_ON.npz'],
           ('single_logits','native_mean_logits','native_per_view_OCT_logits'))]:
        assert sha(path)==receipt
        src[name]=dict(path=path.relative_to(R).as_posix(),sha256=receipt)
        with np.load(path,allow_pickle=False) as f:
            ids=f['ids']
            first,mean,vs=[f[s] for s in k]
            off=f['offsets'];counts=f['counts'];paths=f['OCT_paths']
            found=[]
            for i in np.flatnonzero(counts==2):
                start,end=off[i:i+2]
                scores=vs[start:end]
                assert paths[start:end].tolist()==sorted(ids[i].split(',')[1].split())
                if scores.argmax(1)[0]!=scores.argmax(1)[1] and first[i].argmax()!=mean[i].argmax():
                    found.append(i)
            i=np.asarray(found)
            s=off[i]
            for key,value in dict(indices=i,ids=ids[i],all_ids=ids,anchor=first[i],mean=mean[i],
                    first_view=vs[s],second_view=vs[s+1],second_path=paths[s+1]).items():
                out[name+'_'+key]=value
            manifest[name]=dict(records=len(ids),eligible=len(i),batch_numbers=sorted({int(j//8) for j in i}))
    assert manifest['holdout122']['eligible']==4 and manifest['dev79']['eligible']==3
    with (HERE/'expected.npz').open('xb') as f: np.savez_compressed(f,**out)
    history=read(A/'stages/MSRA/completed.json')
    pins=read(R/'ei_formal_Test_fixed8_20261116/source_pins.json')
    protocol=dict(state='LOCKED_BEFORE_PERTURBATION_FORWARD',
        gains=[0.9,1.0,1.1], scope=manifest,
        preprocessing='Only second-stage second slice RGB pixel multiplier, round and clip to uint8, then native preprocessing; unaltered Stage1 anchor and CFP',
        acceptance_diagnostic='Aggregate-vs-anchor class margin of second view strictly positive at all three gains; no tuning',
        additional_output='Full mean fusion class and margin under the same fixed gains',
        expected_SHA256=sha(HERE/'expected.npz'), source_caches=src, Test_read=False,training=False,
        holdout_checkpoint_SHA256=history['checkpoint_SHA256'],holdout_state_SHA256=history['final_state_SHA256'],
        dev_base_checkpoint_SHA256=pins['base_checkpoint_SHA256'],dev_adapter_SHA256=pins['adapter_SHA256'])
    with (HERE/'protocol.json').open('x',encoding='utf-8') as f:json.dump(protocol,f,ensure_ascii=False,indent=2)
    print(json.dumps(manifest))


if __name__=='__main__':main()
