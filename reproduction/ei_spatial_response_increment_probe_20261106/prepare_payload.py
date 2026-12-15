"""Prepare a portable, fixed frozen-export payload. Never connect or launch."""
from pathlib import Path
import ast,hashlib,json,shutil
from datetime import datetime,timezone,timedelta
from spatial_response import unit
H=Path(__file__).resolve().parent;ROOT=H.parent.parent;P=ROOT/'reproduction/ei_local_response_probe_20261106'
REMOTE='/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/'+H.name
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def copy(a,b):
 assert not b.exists();shutil.copyfile(a,b);assert sha(a)==sha(b)
def swap(source,a,b):assert source.count(a)==1,a;return source.replace(a,b,1)

def main():
 for n in ['cache_engine.py','integration_helpers.py','median_readout.py','local_response.py','split_locked.json']:
  copy(P/n,H/n)
 for s in ['train','val']:
  copy(P/f'{s}_baseline_reference.npz',H/f'{s}_baseline_reference.npz')
  copy(P/f'verified_download/{s}_local_response.npz',H/f'{s}_previous_local.npz')
 copy(ROOT/'reproduction/cmsa_frozen_ei_equivalence_20261105/server24498_payload/reference_live_outputs.npz',H/'reference_live_outputs.npz')
 old_remote='/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/'+P.name
 expected={k.replace(old_remote,REMOTE):v for k,v in read(P/'input_manifest.json').items()}
 p=read(P/'export_protocol.json')
 for k,v in list(p.items()):
  if isinstance(v,str):p[k]=v.replace(old_remote,REMOTE)
 p['reference_outputs']=REMOTE+'/reference_live_outputs.npz'
 expected.pop('/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/ei_oct_centered_median_live_verify_20261104/live_outputs.npz',None)
 expected[p['reference_outputs']]=sha(H/'reference_live_outputs.npz')
 for s in ['train','val']:
  p['previous_'+s]=REMOTE+f'/{s}_previous_local.npz';expected[p['previous_'+s]]=sha(H/f'{s}_previous_local.npz')
 p['scope']='One necessary frozen export of original postnorm projected patch maps; exact current baseline/CLS and all previous28 local statistics required; no optimization'
 p['map_layout']='CFP[N,4,32,32],OCT[views,4,32,32],FP32 class-centered classifier-direction projections; no disease probability interpretation'
 save('export_protocol.json',p);save('input_manifest.json',expected)
 s=(P/'extract_frozen.py').read_text(encoding='utf-8')
 s=swap(s,'from local_response import summarize_tokens,summarize_record','from local_response import summarize_tokens,summarize_record\nfrom spatial_response import projected_maps')
 s=swap(s,";baseline={s:arr(p['reference_'+s]) for s in ['train','val']}",";baseline={s:arr(p['reference_'+s]) for s in ['train','val']};previous={s:arr(p['previous_'+s]) for s in ['train','val']}")
 s=swap(s,';local_all=[];per_view_local=[];cfp_local=[]',';local_all=[];per_view_local=[];cfp_local=[];CFP_maps=[];OCT_maps=[]')
 s=swap(s,"for j,pp in enumerate(paths):\n      valid=torch.stack([ol[k][j] for k in range(len(pp))]);local_all.append", "fm=projected_maps(rows[0]['normF'],ff.weight,ff.bias,grid=grid[0],register_tokens=4,prompt_tokens=1)\n     om=[projected_maps(rr['normO'],of.weight,of.bias,grid=grid[1],register_tokens=4,prompt_tokens=1) for rr in rows]\n     CFP_maps.extend(fm.cpu().numpy())\n     for j,pp in enumerate(paths):\n      OCT_maps.extend(torch.stack([om[k][j] for k in range(len(pp))]).cpu().numpy())\n      valid=torch.stack([ol[k][j] for k in range(len(pp))]);local_all.append")
 s=swap(s,"assert np.isfinite(result['local_response']).all()", "assert np.isfinite(result['local_response']).all()\n    for key in previous[split]:assert np.array_equal(result[key],previous[split][key]),'Previous export mismatch:'+key\n    result.update(CFP_maps=np.asarray(CFP_maps,dtype=np.float32),OCT_maps=np.asarray(OCT_maps,dtype=np.float32))\n    assert result['CFP_maps'].shape==(len(ids_all),4,32,32) and result['OCT_maps'].shape==(len(views),4,32,32)\n    assert np.isfinite(result['CFP_maps']).all() and np.isfinite(result['OCT_maps']).all()")
 s=s.replace("f'{split}_local_response.npz'","f'{split}_spatial_maps.npz'")
 ast.parse(s)
 with (H/'extract_frozen_maps.py').open('x',encoding='utf-8') as f:f.write(s)
 launch=(P/'launcher.py').read_text(encoding='utf-8').replace("'extract_frozen.py'","'extract_frozen_maps.py'")
 with (H/'launcher.py').open('x',encoding='utf-8') as f:f.write(launch)
 previous_protocol=read(P/'probe_protocol.json');previous_done=read(P/'probe_completed.json')
 assert not previous_done['internal_gate_passed'] and not previous_done['candidate79_evaluated']
 save('fixed_probe_protocol.json',dict(created=datetime.now(timezone(timedelta(hours=8))).isoformat(),
  hypothesis='Fixed within-image neighbour cross-products add usable class discrimination beyond original CLS and order-free local moments',
  original_model_state=p['original_model_state'],original_model_updates=0,
  reuse_CLS_and_local_controls=dict(path=str(P/'diagnostic_heads0200.pt'),sha256=sha(P/'diagnostic_heads0200.pt'),predictions=str(P/'probe_train_source_outputs.npz'),predictions_sha256=sha(P/'probe_train_source_outputs.npz'),protocol_sha256=sha(P/'probe_protocol.json'),new_training_steps=0),
  information='64 new stored numbers: horizontal/vertical4x4 neighbour response cross-products forCFP and valid-OCT mean. Spatial means removed;one per-imageRMS;numeric floor1e-12 only.',
  previous_features='Same1536CLS+same28order-free statistics; previous values must match bitwise',
  new_arms={'ADJACENCY':dict(input_dimensions=1628,parameters=6516),'SHUFFLED_ADJACENCY':dict(input_dimensions=1628,parameters=6516)},
  sole_difference='Within-image spatial permutation of all4 channels together, keyed by fixed seed20261106/split/modality/integer source ordinal, never labels. Each image retains the same patch vectors and histogram; original EI is never fed shuffled inputs.',
  initialization='New residual diagnostic readout weight/bias0: current baseline logits exact. Not approved as an integrated third module.',
  optimizer=previous_protocol['optimizer'],loss=previous_protocol['loss'],normalization=previous_protocol['normalization'],
  split='Exact existing488fit/122internal-development; source upstream model fitted all610; notOOF or patient-independent',
  budget='Two local CPU heads200steps each only;reuse priorCLS6148 andCLS_LOCAL6260 endpoint predictions;no repeated old-arm training',
  positive_internal_gate=['ADJACENCY correct count strictly above baseline,priorCLS,priorCLS_LOCAL,SHUFFLED_ADJACENCY',
   'ADJACENCY MacroF1 strictly above all four references','mAP andmS2 at least frozen baseline','Every class recall at least frozen baseline'],
  candidate79='Only if internal gate passes;one pre-fixed endpoint evaluation;no fitting/normalization/tuning on79;otherwiseNOT_RUN',
  candidate79_acceptance='Evaluate reusedCLS/reusedCLS_LOCAL and both new endpoints once;ADJACENCY correct count andMacroF1 strictly above all four references,including baseline70/79; mAP,mS2 andall class recalls not below exact baseline. Otherwise no candidate qualification. Exploratory only.',
  new_maps_storage=dict(CFP_train=610,OCT_train=952,CFP_val=79,OCT_val=134,FP32_uncompressed_bytes=1775*4*32*32*4),
  historical_cost=dict(previous_same_state_frozen_export_seconds=read(P/'verified_download/completed.json')['elapsed_seconds'],new_actual_cost='UNKNOWN_NOT_RUN',GPU_rent_rate='UNKNOWN'),
  interpretation='Anatomy,lesions,clinical disease evidence not established by class-direction adjacency. Transformer/MSRA already encode spatial information;no claim original lacks all spatial processing.',
  no_Test=True,no_search=True,no_extra_seed=True,no_extension=True,no_original_source_change=True,no_doctor_required_for_algorithmic_test=True,
  stop='No extra corrections beyondCLS and shuffled control or class harm -> stop this descriptor/readout; no universal claim all spatial information useless'))
 save('synthetic_checks.json',unit())
 save('pre_execution_serial_review.json',dict(source='PASS for preparation: reuse pinned prior frozen export;additional full maps required;real maps currentlyNOT_AVAILABLE',
  logic='PASS: equal histogram/mean/covariance can have different neighbour statistics;within-map shuffled control matches input count/parameters and keeps baseline predictions untouched at initialization',
  unsupported_claims='PASS: no true-data incremental information,clinical marker,novelty or generalization asserted',no_subagents=True,
  status='WAITING_SERVER',actual_GPU_forwards=0,actual_head_fits=0,new_parameter_updates=0))
 names=['cache_engine.py','integration_helpers.py','median_readout.py','local_response.py','spatial_response.py','extract_frozen_maps.py','export_protocol.json','input_manifest.json','reference_live_outputs.npz','train_baseline_reference.npz','val_baseline_reference.npz','train_previous_local.npz','val_previous_local.npz']
 save('payload_SHA256.json',{n:sha(H/n) for n in names})
 print(json.dumps(dict(status='PREPARED_NOT_RUN',remote=REMOTE,synthetic='PASS_ONLY',new_arms=2,steps_each=200,original_model_updates=0)))

if __name__=='__main__':main()
