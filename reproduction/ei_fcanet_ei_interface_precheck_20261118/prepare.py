from pathlib import Path
import json,hashlib
H=Path(__file__).resolve().parent;R=H.parents[1]
S=H.parent/'ei_correction_calibration_protocol_20261118'
A=H.parent/'ei_pdf_module_shortlist_20261118'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
author=json.loads((A/'author_code_manifest.json').read_text());content=(A/'author_code/FcaNet_layer.py').read_bytes()
assert hashlib.sha256(content).hexdigest()==author['SHA256']
with (H/'FcaNet_layer.py').open('xb') as f:f.write(content)
with (H/'AUTHOR_LICENSE').open('xb') as f:f.write((A/'author_code/LICENSE').read_bytes())
protocol=dict(date='2026-11-18',stage='EI native interface and no-update gradient precheck',
    source_checkpoint_SHA256='6d2c61ceaeadece3743fc4fd97eca78b909cb30c93878d438bf26fff7d213bee',
    source_state_SHA256='95796dd7addd00bc0148238f8a2e29d8a6c160f056a607decc4f9881854ea52d',
    author_commit=author['commit'],author_source_SHA256=author['SHA256'],
    split_SHA256=sha(S/'split_execution.json'),annotation_SHA256=sha(S/'collections/upstream_unique/anno.txt'),
    reference_train_cache_SHA256='4449231bd80fe3cf382a30917ce24e2f21cf7d3f42281758fa34f40a671a2df0',
    baseline='new390 original EI plus native all-OCT mean; no MSRA',
    records='first fixed 8 upstream_unique records in existing loader order; train records only',
    preprocessing='original eval transforms, contiguous layout, batch8; sorted OCT; anchored first-stage OCT',
    insertion='OCT backbone final block pre-hook; real spatial patch tokens only; CLS/register/INT unchanged',
    variants=['top1','top16'],parameters_per_variant=73728,grid=[32,32],dim=768,reduction=16,
    initialization='identical FC seeds, second Linear zero, gain=2*sigmoid; identity',
    precision='original CUDA BF16 path; new DCT and MLP computed FP32 then gain cast to token dtype',
    gradient_loss='original second-stage OCT four-class CE on original head after mean CLS',
    expected_gradient='last FC finite nonzero; first FC gradient present finite zero at zero-init',
    original_fusion_CE='expected detached from new gate under untouched EI; do not remove detach',
    source_and_state_unchanged=True,updates=0,optimizer_created=False,training=False,
    calibration97=False,development122=False,Test=False,storage='/root/'+H.name,
    stop='Any source, state, baseline, layout or gradient check fails -> stop; do not start training')
with (H/'protocol_locked.json').open('x',encoding='utf-8') as f:json.dump(protocol,f,ensure_ascii=False,indent=2)
print(json.dumps(dict(state='LOCAL_PROTOCOL_PREPARED',author_SHA256=author['SHA256']),ensure_ascii=True))
