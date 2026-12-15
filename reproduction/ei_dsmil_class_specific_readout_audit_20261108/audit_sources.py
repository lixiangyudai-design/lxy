"""Static DSMIL/EI audit. No torch import, model execution, fitting or server access."""
from pathlib import Path
from datetime import datetime, timezone
import ast, csv, hashlib, io, json, time, urllib.request, zipfile
import numpy as np

H = Path(__file__).resolve().parent
ROOT = H.parent.parent
START = time.monotonic()
READS = {}

def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()

def source(p):
    p = ROOT / p
    READS[str(p)] = digest(p)
    return p.read_text(encoding='utf-8-sig')

def write_json(name, value):
    with (H/name).open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)

def csv_out(name, rows):
    with (H/name).open('x', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent':'EI-static-research-audit'}),timeout=30) as r:
        return r.read()

def header_inventory(p):
    READS[str(p)] = digest(p)
    result=[]
    with zipfile.ZipFile(p) as z:
        for item in z.infolist():
            if not item.filename.endswith('.npy'): continue
            with z.open(item) as f:
                version=np.lib.format.read_magic(f)
                shape, order, dtype=np.lib.format._read_array_header(f,version)
            result.append(dict(file=str(p),sha256=READS[str(p)],key=item.filename[:-4],shape=str(shape),dtype=str(dtype),fortran_order=order))
    return result

def main():
    original=[
      'nets/ei_fusion.py','nets/base_net.py','reproduction/smsa_patch_adapter.py',
      'reproduction/ei_raw_patch_region_probe_20261108/cache_engine.py',
      'reproduction/ei_raw_patch_region_probe_20261108/integration_helpers.py',
      'reproduction/ei_raw_patch_region_probe_20261108/extract.py',
      'reproduction/ei_raw_patch_region_probe_20261108/raw_regions.py',
      'reproduction/ei_raw_patch_region_probe_20261108/median_readout.py',
      'reproduction/ei_raw_patch_region_probe_20261108/protocol.json',
      'reproduction/ei_raw_patch_region_probe_20261108/原始Patch读出对照报告.md',
      'reproduction/ei_raw_patch_region_probe_20261108/verified_download/completed.json',
      'reproduction/ei_local_response_probe_20261106/局部响应增量判别信息检验报告.md',
      'reproduction/ei_local_response_probe_20261106/probe_protocol.json',
      'reproduction/demo_metric_audit_20261022/single_label_metrics.py',
      'reproduction/ei_spatial_response_increment_probe_20261106/空间邻接读出验证报告_20261108.md',
      'reproduction/ei_pair_specialist_interface_precheck_20261108/专属接口初始化与梯度预检报告.md',
    ]
    for p in original: source(p)
    authors=H/'author_sources'; authors.mkdir(exist_ok=False)
    commit=json.loads(get('https://api.github.com/repos/binli123/dsmil-wsi/commits/master'))
    pin=commit['sha']
    downloaded=[]
    for name in ['dsmil.py','train_tcga.py','train_mil.py','README.md','LICENSE']:
        url=f'https://raw.githubusercontent.com/binli123/dsmil-wsi/{pin}/{name}'
        data=get(url)
        p=authors/name
        with p.open('xb') as f: f.write(data)
        downloaded.append(dict(path=str(p),url=url,sha256=digest(p),bytes=len(data),commit=pin))
    url='https://arxiv.org/html/2011.08939v3'
    data=get(url)
    with (authors/'paper_v3.html').open('xb') as f:f.write(data)
    downloaded.append(dict(path=str(authors/'paper_v3.html'),url=url,sha256=digest(authors/'paper_v3.html'),bytes=len(data),commit='paper v3 2021-04-02'))
    write_json('author_source_manifest.json',dict(commit=pin,commit_date=commit['commit']['committer']['date'],files=downloaded,note='Pinned current author implementation; not asserted identical to 2021 submission code. No author code executed.'))
    tree=ast.parse((authors/'dsmil.py').read_text())
    classes={n.name:n for n in tree.body if isinstance(n,ast.ClassDef)}
    assert {'FCLayer','BClassifier','MILNet'} <= set(classes)
    code=(authors/'dsmil.py').read_text()
    assert 'nn.Conv1d(output_class, output_class, kernel_size=input_size)' in code
    assert 'A = F.softmax' in code and 'm_indices[0, :]' in code
    d,c,q=768,4,128
    params=[dict(component='instance classifier',formula='D*C+C',parameters=d*c+c),dict(component='query Linear1',formula='D*Q+Q',parameters=d*q+q),dict(component='query Linear2',formula='Q*Q+Q',parameters=q*q+q),dict(component='value Identity',formula='0',parameters=0),dict(component='bag Conv1d groups=1',formula='C*C*D+C',parameters=c*c*d+c)]
    total=sum(x['parameters'] for x in params)
    assert total==130312
    csv_out('parameter_formula_audit.csv',params)
    write_json('static_interface_audit.json',dict(status='STATIC_ONLY',D=d,C=c,Q=q,parameters_per_modality=total,parameters_two_independent_modalities=2*total,optional_value_projection_extra=d*d+d,instance_scores=['N',c],query=['N',q],attention=['N',c],class_bag=[c,d],output_logits=[1,c],batch_handling='one record per bag or explicit independent per-record loop; not batch flattening',learned_spatial_geometry=False,supports_768_by_constructor=True,synthetic_forward='NOT_RUN',real_forward='NOT_RUN',backward='NOT_RUN',initial_baseline_equivalence='NOT_RUN; author default does not preserve EI baseline',checkpoint_load='NOT_RUN',training='NOT_RUN'))
    inv=[]
    cache_paths=[
      ROOT/'reproduction/ei_raw_patch_region_probe_20261108/verified_download/train_raw_regions.npz',
      ROOT/'reproduction/ei_raw_patch_region_probe_20261108/verified_download/val_raw_regions.npz',
      ROOT/'reproduction/ei_spatial_response_increment_probe_20261106/verified_download/train_spatial_maps.npz',
      ROOT/'reproduction/ei_spatial_response_increment_probe_20261106/verified_download/val_spatial_maps.npz',
    ]
    for p in cache_paths:inv+=header_inventory(p)
    csv_out('cache_inventory.csv',inv)
    with np.load(cache_paths[0],allow_pickle=False) as a, np.load(cache_paths[1],allow_pickle=False) as b:
        assert a['ids'].shape==(610,) and b['ids'].shape==(79,)
        assert a['raw_regions'].shape==(610,6144) and b['raw_regions'].shape==(79,6144)
        assert len(set(a['ids'])&set(b['ids']))==0
        assert sum(a['counts'])==952 and sum(b['counts'])==134
        assert np.array_equal(np.diff(a['offsets']),a['counts']) and np.array_equal(np.diff(b['offsets']),b['counts'])
        coverage=dict(train_unique=610,val_unique=79,train_labels=np.bincount(a['labels'],minlength=4).tolist(),val_labels=np.bincount(b['labels'],minlength=4).tolist(),train_OCT_views=int(sum(a['counts'])),val_OCT_views=int(sum(b['counts'])),full_raw_patch_cache='NOT_AVAILABLE in directly audited caches; region means and projected 4-channel maps are not invertible raw patches',patient_identity='UNKNOWN',upstream_training_exposure='all 610; existing 122 readout holdout is not full pipeline OOF')
    raw_units=(610+952+79+134)*1024*768
    write_json('resource_and_coverage.json',dict(**coverage,raw_patch_all_records_FP32_bytes=raw_units*4,raw_patch_all_records_BF16_bytes=raw_units*2,raw_cache_scope='one selected CFP per record and all OCT candidates; uncompressed tensor payload only',one_image_attention_shape=[1024,4],one_image_query_shape=[1024,128],no_N_by_N_attention=True,training_seconds='UNKNOWN',training_VRAM='UNKNOWN',export_runtime_historical_seconds=111.496,export_runtime_limit='Historical region export only; not measured full patch export or DSMIL training'))
    after={p:digest(p) for p in READS}
    assert after==READS
    csv_out('input_SHA256.csv',[dict(path=p,sha256=h,sha256_after=after[p],unchanged=True) for p,h in READS.items()])
    write_json('execution_log.json',dict(completed=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-START,commands=['D:/python/python.exe -B audit_sources.py'],scope='Static author/local source reading; NPZ headers and IDs/labels/counts only; no raw image reading',original_files_read=list(READS),original_files_unchanged=True,server_access=False,model_forward_calls=0,backward_calls=0,optimizer_instances=0,parameter_updates=0,Test_access=False,new_predictions=0,dependencies_installed=False,next='STOP after written static report; no automatic extraction or training'))
    print(json.dumps(dict(commit=pin,parameters=total,cache_coverage=coverage,raw_FP32_GiB=raw_units*4/2**30,raw_BF16_GiB=raw_units*2/2**30),ensure_ascii=False))

if __name__=='__main__':main()
