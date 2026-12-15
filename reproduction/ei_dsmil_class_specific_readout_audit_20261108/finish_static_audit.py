"""Finish static audit using public NumPy header readers; no models are imported."""
import ast,csv,json,time,zipfile
from datetime import datetime,timezone
import numpy as np
import audit_sources as a
H,ROOT=a.H,a.ROOT
start=time.monotonic()
# Preserve the first attempt and its already downloaded, pinned source files.
a.write_json('first_attempt_error.json',dict(stage='NPZ header inventory',error='NumPy 2 public format module has no _read_array_header',author_sources_saved=True,training_updates=0,model_forward_calls=0,resolution='Separate finish script uses public header reader APIs; no prior files overwritten.'))
src=(H/'audit_sources.py').read_text(encoding='utf-8')
module=ast.parse(src)
main=next(x for x in module.body if isinstance(x,ast.FunctionDef) and x.name=='main')
original=ast.literal_eval(next(x.value for x in main.body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='original' for t in x.targets)))
for p in original:a.source(p)
manifest=json.loads((H/'author_source_manifest.json').read_text(encoding='utf-8'))
for item in manifest['files']:
    assert a.digest(item['path'])==item['sha256']
    a.READS[item['path']]=item['sha256']

paths=[ROOT/'reproduction/ei_raw_patch_region_probe_20261108/verified_download'/f'{s}_raw_regions.npz' for s in ['train','val']]
paths += [ROOT/'reproduction/ei_spatial_response_increment_probe_20261106/verified_download'/f'{s}_spatial_maps.npz' for s in ['train','val']]
inventory=[]
for p in paths:
    a.READS[str(p)]=a.digest(p)
    with zipfile.ZipFile(p) as z:
        for item in z.infolist():
            if not item.filename.endswith('.npy'):continue
            with z.open(item) as f:
                version=np.lib.format.read_magic(f)
                if version==(1,0):shape,order,dtype=np.lib.format.read_array_header_1_0(f)
                elif version==(2,0):shape,order,dtype=np.lib.format.read_array_header_2_0(f)
                else:raise RuntimeError(f'Unsupported NPY header version {version}')
            inventory.append(dict(file=str(p),sha256=a.READS[str(p)],key=item.filename[:-4],shape=str(shape),dtype=str(dtype),fortran_order=order))
a.csv_out('cache_inventory.csv',inventory)
with np.load(paths[0],allow_pickle=False) as tr,np.load(paths[1],allow_pickle=False) as va:
    assert tr['ids'].shape==(610,) and va['ids'].shape==(79,)
    assert tr['raw_regions'].shape==(610,6144) and va['raw_regions'].shape==(79,6144)
    assert not set(tr['ids'])&set(va['ids'])
    assert sum(tr['counts'])==952 and sum(va['counts'])==134
    for z in [tr,va]:assert np.array_equal(np.diff(z['offsets']),z['counts'])
    coverage=dict(train_unique=610,val_unique=79,train_labels=np.bincount(tr['labels'],minlength=4).tolist(),val_labels=np.bincount(va['labels'],minlength=4).tolist(),train_OCT_views=952,val_OCT_views=134,full_raw_patch_cache='NOT_AVAILABLE in directly audited caches; region means and 4-channel projected maps cannot reconstruct raw patches',patient_identity='UNKNOWN',upstream_training_exposure='all 610; existing 122 readout holdout is not full pipeline OOF')
raw_units=(610+952+79+134)*1024*768
a.write_json('resource_and_coverage.json',dict(**coverage,raw_patch_all_records_FP32_bytes=raw_units*4,raw_patch_all_records_BF16_bytes=raw_units*2,raw_cache_scope='One selected CFP per record and all OCT candidates; uncompressed tensor payload only',one_image_attention_shape=[1024,4],one_image_query_shape=[1024,128],no_N_by_N_attention=True,training_seconds='UNKNOWN',training_VRAM='UNKNOWN',export_runtime_historical_seconds=111.496,export_runtime_limit='Region export only; not measured full raw export or DSMIL training'))
after={p:a.digest(p) for p in a.READS}
assert after==a.READS
a.csv_out('input_SHA256.csv',[dict(path=p,sha256=h,sha256_after=after[p],unchanged=True) for p,h in a.READS.items()])
a.write_json('execution_log.json',dict(completed=datetime.now(timezone.utc).isoformat(),finish_elapsed_seconds=time.monotonic()-start,commands=['D:/python/python.exe -B audit_sources.py (NPZ public API error; preserved)','D:/python/python.exe -B finish_static_audit.py'],scope='Static code reading, pinned source download, NPZ headers plus IDs/labels/counts; no raw image reading',actual_files_read=list(a.READS),source_download_commit=manifest['commit'],files_unchanged_during_final_audit=True,server_access=False,model_forward_calls=0,backward_calls=0,optimizer_instances=0,parameter_updates=0,Test_access=False,new_predictions=0,dependencies_installed=False,skipped=['real feature interface','synthetic model forward','gradient test','training','79 trained candidate evaluation'],next='STOP; static report only'))
print(json.dumps(dict(commit=manifest['commit'],coverage=coverage,raw_FP32_GiB=raw_units*4/2**30,raw_BF16_GiB=raw_units*2/2**30),ensure_ascii=False))
