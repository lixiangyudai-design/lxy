from pathlib import Path
import hashlib
import time

HERE=Path(__file__).resolve().parent
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def run(client,event,connection):
    work=connection.ROOT+'/reproduction/'+HERE.name
    prefix=f'from pathlib import Path\np=Path({work!r})\n'
    names=('matrix_protocol.json','export_matrix_inputs.py')
    connection.execute(client,prefix+"""
import json,shutil
assert shutil.disk_usage(p.parent).free>200*1024**2
p.mkdir()
print(json.dumps(True))
""")
    with client.open_sftp() as sftp:
        for name in names:
            sftp.put(str(HERE/name),work+'/'+name)
        expected={n:sha(HERE/n) for n in names}
        launch=prefix+f'expected={expected!r}\n'+"""
import hashlib,json,os,subprocess,sys
assert all(hashlib.sha256((p/n).read_bytes()).hexdigest()==h for n,h in expected.items())
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),'GPU in use'
env=dict(os.environ,EI_USE_SDPA='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OPENBLAS_NUM_THREADS='4')
with (p/'export.log').open('xb') as f:
    job=subprocess.Popen([sys.executable,'-B','-u',str(p/'export_matrix_inputs.py')],cwd=p,env=env,
                         stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps({'pid':job.pid,'SHA256':expected}))
"""
        event('launched',**connection.execute(client,launch))
        sql=prefix+"""
import hashlib,json
files=('completed.json','failure.json','development79.npz','formal_test79.npz','export.log')
ready=any((p/n).exists() for n in files[:2])
print(json.dumps({n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in files if (p/n).is_file()} if ready else {}))
"""
        deadline=time.monotonic()+900
        while time.monotonic()<deadline:
            entries=connection.execute(client,sql)
            if entries:
                dest=HERE/'verified_remote'
                dest.mkdir()
                for name,digest in entries.items():
                    pending=dest/(name+'.pending')
                    sftp.get(work+'/'+name,str(pending))
                    assert sha(pending)==digest
                    pending.replace(dest/name)
                import json
                (dest/'SHA256.json').write_text(json.dumps(entries,indent=2),encoding='utf-8')
                event('retrieved',files=entries)
                if 'failure.json' in entries:
                    raise RuntimeError('Remote export stopped, see failure.json')
                return
            time.sleep(5)
        raise TimeoutError('Frozen export still running after 900 seconds')

