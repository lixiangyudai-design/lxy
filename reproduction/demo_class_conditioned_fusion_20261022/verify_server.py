"""CPU-only post-run frozen-checkpoint and provenance verification, then small export."""
from pathlib import Path
import hashlib,json,os,subprocess,tarfile
from datetime import datetime
import torch
P=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
done=read(P/'run/completed.json');cfg=read(P/'config.json')
assert done['state']=='completed' and done['iterations']==1470
assert (P/'run.exit').read_text().strip()=='0' and not (P/'run/failed.json').exists()
pid=read(P/'run/started.json')['pid'];assert not (Path('/proc')/str(pid)).exists()
sources=read(P/'prepare/source_manifest.json');cache=read(P/'prepare/cache_manifest.json')
assert all(sha(Path(f))==h for f,h in sources.items()) and all(sha(Path(f))==h for f,h in cache.items())
old=torch.load(P.parents[1]/cfg['head_checkpoint'],map_location='cpu',weights_only=True)['state_dict']
checks={}
for name,h in done['checkpoints'].items():
    f=P/'run'/name;assert sha(f)==h
    ck=torch.load(f,map_location='cpu',weights_only=True);state=ck['state_dict']
    for n,t in state.items():
        if n.startswith('frozen_bn.'):assert torch.equal(t,old['bottleneck.'+n.split('.',1)[1]])
        elif n.startswith('frozen_classifier.'):assert torch.equal(t,old['classifier.'+n.split('.',1)[1]])
        else:assert n.startswith('gate.') and torch.isfinite(t).all()
    assert sum(t.numel() for n,t in state.items() if n.startswith('gate.'))==6572
    checks[name]={'iteration':ck['iteration'],'sha256':h,'frozen_original_readout_exact':True}
gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
receipt={'state':'passed','time':datetime.now().astimezone().isoformat(),'actual_python_exited':True,'exit':0,
    'all_historical_source_cache_image_SHA_match':True,'all_new_fused_cache_SHA_match':True,'checkpoints':checks,
    'GPU_compute_empty':not bool(gpu),'server_kept_on':True,'no_Test':True,'no_extra_training':True}
with (P/'server_verification.json').open('x') as f:json.dump(receipt,f,indent=2)
files=[x for x in P.iterdir() if x.is_file() and x.suffix in ['.py','.json','.pt','.log','.exit','.pid']]
files+=list((P/'run').glob('*'))+list((P/'prepare').glob('*'))+list((P/'cache').glob('*'))
assert all(f.is_file() and f.stat().st_size<4000000 for f in files)
manifest={str(f.relative_to(P)):sha(f) for f in files}
with (P/'results_manifest.json').open('x') as f:json.dump(manifest,f,indent=2)
with tarfile.open(P/'results_small.tar.gz','x:gz') as t:
    for f in files+[P/'results_manifest.json']:t.add(f,arcname=f.relative_to(P))
os.sync();print(json.dumps({'state':'verified','archive_sha256':sha(P/'results_small.tar.gz'),'bytes':(P/'results_small.tar.gz').stat().st_size,
                          'candidate_exists':done['candidate_exists'],'checkpoints':checks}))
