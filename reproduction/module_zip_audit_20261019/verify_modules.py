"""Serial CPU audit of reviewed archive definitions; never runs demos or EI training."""
import ast
import contextlib
import hashlib
import json
import math
import pathlib
import sys
import time
import warnings

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'deps'))
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

torch.set_num_threads(2)
torch.manual_seed(20261019)
INV = json.loads((ROOT / 'inventory.json').read_text(encoding='utf-8'))
RESULT = {'environment': {'torch': torch.__version__, 'device': 'cpu',
                         'seed': 20261019, 'threads': 2}, 'cases': [], 'checks': {}}


def load(index=None, path=None, classes=None):
    path = pathlib.Path(INV['files'][index]['local']) if path is None else pathlib.Path(path)
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    # Only reviewed imports and definitions; no archive demos/top-level statements.
    body = []
    allowed = {'torch', 'einops', 'typing', 'numpy', 'math', 'numbers',
               'pytorch_wavelets', 'torch_dct'}
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            roots = [a.name.split('.')[0] for a in node.names] if isinstance(node, ast.Import) else [(node.module or '').split('.')[0]]
            if all(x in allowed for x in roots):
                body.append(node)
            elif classes is None:
                raise RuntimeError('Unreviewed import: ' + ast.unparse(node))
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef)) and (classes is None or node.name in classes):
            body.append(node)
    env = {'__name__': 'archive_audit_' + str(index), 'torch': torch,
           'nn': nn, 'F': F, 'rearrange': rearrange, 'math': math}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), 'exec'), env)
    return env


def case(index, name, factory, c=64, hw=(32, 32), tokens=False, pair=False,
         bf16=False, value='random', invoke=None):
    record = {'index': index, 'module': name, 'c': c, 'hw': hw,
              'tokens': tokens, 'pair': pair, 'cpu_bf16_autocast': bf16, 'input': value}
    start = time.perf_counter()
    try:
        model = factory(c).train()
        record['parameters'] = sum(p.numel() for p in model.parameters())
        shape = (2, hw[0] * hw[1], c) if tokens else (2, c, *hw)
        x = torch.randn(shape) if value == 'random' else torch.zeros(shape)
        x.requires_grad_()
        y = torch.randn_like(x, requires_grad=True) if pair else None
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
            out = invoke(model, x) if invoke else (model(x, y) if pair else model(x))
        record['output_shape'] = list(out.shape)
        record['dtype'] = str(out.dtype)
        record['finite_output'] = bool(torch.isfinite(out).all())
        record['same_shape'] = out.shape == x.shape
        target = torch.randn_like(out, dtype=torch.float32)
        ((out.float() - target).square().mean()).backward()
        record['input_grad_finite_nonzero'] = x.grad is not None and bool(torch.isfinite(x.grad).all()) and bool(x.grad.abs().sum() > 0)
        if pair:
            record['second_input_grad_finite_nonzero'] = y.grad is not None and bool(torch.isfinite(y.grad).all()) and bool(y.grad.abs().sum() > 0)
        record['grad_none'] = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        record['grad_nonfinite'] = [n for n, p in model.named_parameters() if p.grad is not None and not bool(torch.isfinite(p.grad).all())]
        record['grad_zero'] = [n for n, p in model.named_parameters() if p.grad is not None and bool(torch.isfinite(p.grad).all()) and not bool(p.grad.abs().sum() > 0)]
        record['status'] = 'pass' if (record['finite_output'] and record['same_shape'] and record['input_grad_finite_nonzero'] and not record['grad_none'] and not record['grad_nonfinite']) else 'flag'
        if record.get('second_input_grad_finite_nonzero') is False:
            record['status'] = 'flag'
    except Exception as exc:
        record['status'] = 'error'
        record['error'] = type(exc).__name__ + ': ' + str(exc)
    record['seconds'] = round(time.perf_counter() - start, 4)
    RESULT['cases'].append(record)
    print(json.dumps({k: record[k] for k in ['index', 'module', 'c', 'hw', 'cpu_bf16_autocast', 'input', 'status']}), flush=True)


def equivalence(label, a, b, x, mapping=None):
    src = a.state_dict()
    if mapping:
        mapped = {}
        for key, val in src.items():
            root, dot, rest = key.partition('.')
            mapped[mapping.get(root, root) + dot + rest] = val
        src = mapped
    b.load_state_dict(src, strict=True)
    xa, xb = x.clone().requires_grad_(), x.clone().requires_grad_()
    ya, yb = a(xa), b(xb)
    weight = torch.randn_like(ya)
    (ya * weight).sum().backward()
    (yb * weight).sum().backward()
    RESULT['checks'][label] = {'output_max_abs': float((ya-yb).abs().max().detach()),
                               'input_grad_max_abs': float((xa.grad-xb.grad).abs().max())}


def main():
    modules = {i: load(i) for i in [178, 193, 194, 216, 227, 229, 26, 46, 14, 38, 0, 12, 182, 226, 47, 48, 221, 34]}
    specs = [
        (178, 'TSSA', lambda c: modules[178]['AttentionTSSA'](c), True, False, None),
        (193, 'SMSA', lambda c: modules[193]['Shareable_Multi_Semantic_Spatial_Attention'](c), False, False, None),
        (194, 'PCSA', lambda c: modules[194]['Progressive_Channel_wise_Self_Attention'](c), False, False, None),
        (216, 'EDFFN', lambda c: modules[216]['EDFFN'](c, 8), False, False, None),
        (227, 'MRFA', lambda c: modules[227]['MRFA'](c), False, False, None),
        (229, 'SPCS', lambda c: modules[229]['SPCS'](c), False, False, None),
        (26, 'LGFP', lambda c: modules[26]['LowFrequencyGuidedFeaturePurification'](c), False, False, None),
        (46, 'WDAM', lambda c: modules[46]['DWT_WindowAttention_SW'](c, 4, 32), False, False, None),
        (14, 'DIFF', lambda c: modules[14]['DynamicInteractionFFN'](c), False, False, None),
        (38, 'PFGBlock', lambda c: modules[38]['PFGBlock'](c), False, False, None),
        (0, 'PartialCH', lambda c: modules[0]['PartialAttentionCH'](c), False, False, None),
        (182, 'LCA', lambda c: modules[182]['LCA'](c, 4), False, True, None),
        (226, 'MALA', lambda c: modules[226]['MALAttention'](c, 4), False, False,
         lambda m,x: m(x, *modules[226]['RoPE'](x.shape[1],4)(x.shape[-2:]))),
        (47, 'CrossModalAggregation', lambda c: modules[47]['CrossModalAggregation'](c), False, True, None),
        (48, 'FusionModule', lambda c: modules[48]['FusionModule'](c), False, True, None),
        (221, 'HFPM', lambda c: modules[221]['High_Frequency_Perception_Module'](c), False, False, None),
        (34, 'SparsePrompt', lambda c: modules[34]['SparsePromptModule'](c,5,8,c,1), False, False, None),
    ]
    for i, name, factory, tokens, pair, invoke in specs:
        case(i, name, factory, tokens=tokens, pair=pair, invoke=invoke)
        if i in [178,193,194,216,227,14,226]:
            case(i, name, factory, c=768, tokens=tokens, pair=pair, invoke=invoke)
            case(i, name, factory, hw=(16,32), tokens=tokens, pair=pair, invoke=invoke)
            case(i, name, factory, bf16=True, tokens=tokens, pair=pair, invoke=invoke)
    for i,name,factory,tokens,pair,invoke in specs:
        if i in [193,194,216,227,26,46]:
            case(i,name,factory,hw=(31,33),tokens=tokens,pair=pair,invoke=invoke)
    case(229,'SPCS_C_equals_heads',lambda c:modules[229]['SPCS'](c),c=4,hw=(8,8))
    case(0,'PartialCH_CLS',lambda c:modules[0]['PartialAttentionCH'](c),hw=(1,1))
    for i in [178,193,194,216,227]:
        spec=next(s for s in specs if s[0]==i)
        case(i,spec[1],spec[2],tokens=spec[3],value='zero')
    o=ROOT/'official'
    official_tssa=load(path=o/'ToST__tost_vision__tost.py',classes=['AttentionTSSA'])['AttentionTSSA']
    equivalence('TSSA_vs_official',modules[178]['AttentionTSSA'](64),official_tssa(64),torch.randn(2,1024,64))
    official_edffn=load(path=o/'EVSSM__basicsr__models__archs__EVSSM_arch.py',classes=['EDFFN'])['EDFFN']
    equivalence('EDFFN_vs_official',modules[216]['EDFFN'](64,8),official_edffn(64,4,True),torch.randn(2,64,32,32))
    official_conv=load(path=o/'UniConvNet__models__UniConvNet.py',classes=['LayerNorm','ConvMod'])['ConvMod']
    mapping={'ln_stage1':'norm1','ctx_branch_s1':'a1','gate_branch_s1':'v1','post_gate_s1':'v11',
             'prep_quarter2':'v12','refine3x3_s1':'conv3_1','ln_stage2':'norm2','ctx_branch_s2':'a2',
             'gate_branch_s2':'v2','post_gate_s2':'v21','prep_quarter3':'v22','refine3x3_s2':'conv3_2',
             'proj_ctx_to_q3':'proj2','ln_stage3':'norm3','ctx_branch_s3':'a3','gate_branch_s3':'v3',
             'post_gate_s3':'v31','prep_quarter4':'v32','refine3x3_s3':'conv3_3','proj_ctx_to_q4':'proj3'}
    a=modules[227]['MRFA'](64);b=official_conv(64)
    mapped={}
    for k,v in a.state_dict().items():
        parts=k.split('.');parts[0]=mapping.get(parts[0],parts[0]);parts[-1]={'gamma':'weight','beta':'bias'}.get(parts[-1],parts[-1]);mapped['.'.join(parts)]=v
    b.load_state_dict(mapped)
    x=torch.randn(2,64,32,32);xa=x.clone().requires_grad_();xb=x.clone().requires_grad_();ya=a(xa);yb=b(xb);w=torch.randn_like(ya);(ya*w).sum().backward();(yb*w).sum().backward()
    RESULT['checks']['MRFA_vs_official_ConvMod']={'output_max_abs':float((ya-yb).abs().max().detach()),'input_grad_max_abs':float((xa.grad-xb.grad).abs().max())}
    # Isolate subband order from the purification/attention transformations.
    env=modules[26];x=torch.randn(1,3,32,32)
    dec=env['DiscreteWaveletTransform2D']();inv=env['InverseDiscreteWaveletTransform2D']()
    packed=dec(x);recovered=inv(packed[:,:3],packed[:,3:])
    from pytorch_wavelets import DWTForward,DWTInverse
    dwt=DWTForward(J=1,wave='haar',mode='zero');idwt=DWTInverse(wave='haar',mode='zero')
    ll,hh=dwt(x);correct=idwt((ll,hh))
    RESULT['checks']['LGFP_subband_roundtrip']={'archive_max_abs':float((x-recovered).abs().max()),'library_max_abs':float((x-correct).abs().max()),'channels':3}
    # Source hashes prove the audit left archive sources unchanged.
    RESULT['source_hashes_unchanged']=all(hashlib.sha256(pathlib.Path(f['local']).read_bytes()).hexdigest()==f['sha256'] for f in INV['files'])
    (ROOT/'runtime_results.json').write_text(json.dumps(RESULT,ensure_ascii=False,indent=2),encoding='utf-8')
    print('CHECKS',json.dumps(RESULT['checks']),flush=True)
    print('COUNTS',json.dumps({s:sum(c['status']==s for c in RESULT['cases']) for s in ['pass','flag','error']}),flush=True)


if __name__ == '__main__':
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FutureWarning)
        main()
