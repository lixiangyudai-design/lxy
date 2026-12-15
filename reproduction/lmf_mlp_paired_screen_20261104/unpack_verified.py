from pathlib import Path
import zipfile,hashlib,json
H=Path(__file__).resolve().parent;a=H/'delivery.zip'
assert hashlib.sha256(a.read_bytes()).hexdigest()=='87dd1ed2b5932db45a4cc394630a2db2cca1470efc224092145eb1c7e2e77efa'
d=H/'verified_download';d.mkdir(exist_ok=False);z=zipfile.ZipFile(a);base=d.resolve()
assert all((base/n).resolve().is_relative_to(base) and not (base/n).exists() for n in z.namelist())
z.extractall(d);m=json.loads((d/'remote_delivery_manifest.json').read_text())
assert all(hashlib.sha256((d/n).read_bytes()).hexdigest()==v['sha256'] for n,v in m['files'].items())
p=json.loads((d/'completed.json').read_text())
print(json.dumps(dict(state='VERIFIED_DOWNLOAD',seconds=p['elapsed_seconds'],completed=p['completed_unix'],groups={g:dict(step=v['selected_step'],correct=v['best']['correct'],metrics=v['best']['metrics'],endpoint=v['endpoint'],baseline_protection=v['baseline_protection']) for g,v in p['groups'].items()})))
