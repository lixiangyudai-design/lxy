from pathlib import Path
import ast,hashlib,json,shutil
from raw_regions import unit
H=Path(__file__).resolve().parent;R=H.parent.parent;P=R/'reproduction/proker_zero_optimizer_interface_20261105';S=R/'reproduction/ei_spatial_response_increment_probe_20261106';OLD=R/'reproduction/ei_local_response_probe_20261106'
REMOTE='/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/'+H.name
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def swap(s,a,b):assert s.count(a)==1,a;return s.replace(a,b,1)
def main():
 for n in ['cache_engine.py','integration_helpers.py','median_readout.py']:assert not (H/n).exists();shutil.copyfile(P/n,H/n)
 shutil.copyfile(OLD/'split_locked.json',H/'split_locked.json')
 for s in ['train','val']:shutil.copyfile(OLD/f'{s}_baseline_reference.npz',H/f'{s}_baseline_reference.npz')
 shutil.copyfile(S/'reference_live_outputs.npz',H/'reference_live_outputs.npz')
 p=read(P/'export_protocol.json');p['reference_outputs']=REMOTE+'/reference_live_outputs.npz'
 for s in ['train','val']:p['reference_'+s]=REMOTE+f'/{s}_baseline_reference.npz'
 p['scope']='Frozen native raw768 patch four-region means;no class-head projection for local features;no optimizer'
 save('export_protocol.json',p)
 expected={k:v for k,v in read(S/'input_manifest.json').items() if '/ei_spatial_response_increment_probe_' not in k}
 for n in ['reference_live_outputs.npz','train_baseline_reference.npz','val_baseline_reference.npz']:expected[REMOTE+'/'+n]=sha(H/n)
 save('input_manifest.json',expected)
 s=(P/'screen.py').read_text(encoding='utf-8');s=swap(s,'from cache_engine import ReplayEngine,exact','from cache_engine import ReplayEngine,exact\nfrom raw_regions import regions\nimport subprocess')
 s=swap(s,"p=read(H/'export_protocol.json');expected=read(H/'input_manifest.json')", "assert not subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.strip(),'GPU occupied'\n p=read(H/'export_protocol.json');expected=read(H/'input_manifest.json')")
 s=swap(s,";ref=arr(p['reference_outputs'])",";ref=arr(p['reference_outputs']);baseline={s:arr(p['reference_'+s]) for s in ['train','val']}")
 s=swap(s,';views=[];offset=[0];pos=0',';views=[];offset=[0];pos=0;cfp_regions=[];oct_regions=[];raw_features=[]')
 s=swap(s,"r=engine.pooled(hf,ho,rows[0]['normF'],rows[0]['normO']);bags=", "fr=regions(rows[0]['normF']);ors=[regions(rr['normO']) for rr in rows]\n     cfp_regions.extend(fr.cpu().numpy())\n     for j,pp in enumerate(paths):\n      valid=torch.stack([ors[k][j] for k in range(len(pp))]);oct_regions.extend(valid.cpu().numpy());raw_features.append(torch.cat([fr[j].reshape(-1),valid.mean(0).reshape(-1)]).cpu().numpy())\n     r=engine.pooled(hf,ho,rows[0]['normF'],rows[0]['normO']);bags=")
 s=swap(s,'assert all(np.isfinite(result[k]).all()',"for k in result:assert np.array_equal(result[k],baseline[split][k]),'Baseline mismatch:'+k\n    result.update(CFP_regions=np.asarray(cfp_regions,dtype=np.float32),OCT_regions=np.asarray(oct_regions,dtype=np.float32),raw_regions=np.asarray(raw_features,dtype=np.float32))\n    assert result['raw_regions'].shape==(len(ids_all),6144) and np.isfinite(result['raw_regions']).all()\n    assert all(np.isfinite(result[k]).all()")
 s=s.replace("f'{split}_baseline_readout.npz'","f'{split}_raw_regions.npz'");ast.parse(s)
 (H/'extract.py').write_text(s,encoding='utf-8')
 (H/'launcher.py').write_text((OLD/'launcher.py').read_text(encoding='utf-8').replace("'extract_frozen.py'","'extract.py'"),encoding='utf-8')
 save('protocol.json',dict(primary='REGIONS',question='Raw768 patch regional readout incremental classification beyondCLS',original_model_state=p['original_model_state'],
  features='Four equal2x2 grid region means per image,all768 channels;CFP sortedfirst and OCT candidate equal mean;no disease projection',
  arms=['REGIONS','GLOBAL_MEAN_REPEATED','RECORD_SHUFFLED_REGIONS'],inputs_each=7680,parameters_each=30724,
  controls='Mean repeated4times removes region differences; record permutation seed20261108 inside fit/hold/val independently removes correspondence. All have same head parameters.',
  head='Baseline logits+zero-initialized Linear(7680,4);original EI never updated',optimizer='Adam lr0.001 wd0;200fullbatch updates each;inverse-fit-class-count balancedCE;seed0;no intermediate selection',
  reuse=dict(checkpoint=str(OLD/'diagnostic_heads0200.pt'),sha256=sha(OLD/'diagnostic_heads0200.pt'),outputs=str(OLD/'probe_train_source_outputs.npz'),output_sha256=sha(OLD/'probe_train_source_outputs.npz')),
  split='Existing488fit/122internal-development,upstream trainedall610;notOOF orpatientindependent',
  normalize='fit488 mean/std only;std below1e-8 replaced1',
  acceptance='REGIONS correct count andMacroF1 strictly above currentbaseline,reusedCLS andboth matchedcontrols;mAP/mS2/all classrecalls >=baseline. Only then one79endpoint comparison;otherwise stop without79candidateevaluation',
  no_Test=True,no_search=True,no_extra_seed=True,no_extension=True,limits='Four region means still compress patches;no claim of clinical lesion evidence or full patch information;failure only refutes this readout',
  synthetic=unit()))
 names=['cache_engine.py','integration_helpers.py','median_readout.py','raw_regions.py','extract.py','export_protocol.json','input_manifest.json','reference_live_outputs.npz','train_baseline_reference.npz','val_baseline_reference.npz']
 save('payload_SHA256.json',{n:sha(H/n) for n in names});print('PREPARED_FIXED_RAW_REGION_PROBE')
if __name__=='__main__':main()
