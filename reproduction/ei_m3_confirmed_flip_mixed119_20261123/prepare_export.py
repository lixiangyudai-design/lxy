"""Create isolated 119-only exporter from the prior verified frozen 122 path."""
from pathlib import Path
import hashlib
import json

HERE=Path(__file__).resolve().parent
parent=HERE.parent/'ei_m3_flip_only_holdout122_20261123/extract.py'
pin=json.loads((HERE/'protocol.json').read_text(encoding='utf8'))['source_SHA256']
key=str(parent.relative_to(HERE.parents[1])).replace(chr(92),'/')
assert hashlib.sha256(parent.read_bytes()).hexdigest()==pin[key]
source=parent.read_text(encoding='utf8')


def edit(old,new):
    global source
    assert source.count(old)==1,old
    source=source.replace(old,new)


edit('"""Export 122-only compact OCT PCV-wet responses and same-chain baseline logits."""',
     '"""Run one frozen export for the sealed historical Test79 + Dev40 roster."""')
edit("    p = read(HERE/'protocol.json')['frozen_ancestors']", """    plan = read(HERE/'protocol.json')
    assert plan['status']=='SEALED_BEFORE_FORWARDS' and plan['no_fit']
    assert plan['cohort_order']==['test79','dev40'] and plan['original_formal_test_in_scope']
    p = plan['frozen_ancestors']""")
edit("    cfg = config('EI',read(CHAIN/'runtime_verified.json'))",
     """    cfg = config('EI',read(CHAIN/'runtime_verified.json'))
    cfg['paths']['collection_root']=str(HERE/'collections')""")
a=source.index("        for role,n in [('development122',122)]:")
z=source.index("            with torch.inference_mode(),controlled_readout(model) as ctx:",a)
edit(source[a:z],"""        for role in plan['cohort_order']:
            spec = plan['roles'][role]
            n = spec['N']
            annotation = HERE/spec['path']
            assert sha(annotation)==spec['sha256']
            loader = build_dataloader(cfg['paths'],tp,cfg['augmentation_params'],role,str(CHAIN/'mapping.json'),False)
            expected_ids = [r for r,y in loader.dataset.lst]
            allowed = set(expected_ids)
            assert len(allowed)==n==len(expected_ids)
            arrays = dict(ids=[],labels=[],maps=[],slice_scores=[],counts=[],offsets=[0],f=[],o=[],g=[],base=[],EI=[],EI_MSRA=[])
""")
edit("                    first,first_cls,prompts = frozen_forward(model,x,ctx)",
     """                    model._smsa_enabled=False
                    plain,_,_ = frozen_forward(model,x,ctx)
                    model._smsa_enabled=True
                    first,first_cls,prompts = frozen_forward(model,x,ctx)""")
edit("                    for key,value in dict(f=mean[2][0],o=oct_scores,g=mean[3],base=scores).items():",
     """                    for key,value in dict(f=mean[2][0],o=oct_scores,g=mean[3],base=scores,EI=plain[0],EI_MSRA=first[0]).items():""")
edit("            assert arrays['ids']==split['development_ids']\n            assert np.bincount(result['labels'],minlength=4).tolist()==[31,4,29,58]",
     """            assert arrays['ids']==expected_ids
            mapping=read(CHAIN/'mapping.json')
            assert result['labels'].tolist()==[mapping[label] for rid,label in loader.dataset.lst]
            assert all(result[k].shape==(n,4) and np.isfinite(result[k]).all() for k in ('EI','EI_MSRA'))""")
edit("seconds=time.monotonic()-start,excluded_roles_read=False))",
     "seconds=time.monotonic()-start,authorized_test_read=True,roles_read=plan['cohort_order'],optimizer_updates=0))")
compile(source,str(HERE/'extract.py'),'exec')
with (HERE/'extract.py').open('x',encoding='utf8',newline='\n') as f:f.write(source)

