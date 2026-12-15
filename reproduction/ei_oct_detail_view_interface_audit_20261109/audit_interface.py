"""Source/metadata + synthetic-only interface checks. Never execute EI forward."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import ast,csv,json,hashlib,time,datetime,types,collections
import numpy as np
import cv2
import torch
from detail_view_interface import (plan_crops,paired_pixels,view_tensor,ei_tensor,
                                    global_pixels,dispatch_contract,split_ei_tokens)

H=Path(__file__).resolve().parent;R=H.parent;ROOT=R.parent
START=time.monotonic();READ={};TESTS=[]
def read(p):
 b=p.read_bytes();READ[str(p)]=hashlib.sha256(b).hexdigest();return b
def load(p):return json.loads(read(p).decode('utf-8-sig'))
def save(n,v):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def csvsave(n,v):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(v[0]));w.writeheader();w.writerows(v)
def ok(name,**v):TESTS.append(dict(name=name,state='PASS',**v))


def main():
 torch.set_grad_enabled(False);torch.set_num_threads(1)
 manifest=load(R/'ei_oct_multi_instance_zero_train_20261025/candidate_image_manifest.json')
 records=load(R/'ei_oct_multi_instance_zero_train_20261025/authorized_records.json')
 assert collections.Counter(r['split'] for r in records)=={'train':610,'val':79}
 assert len({r['record_id'] for r in records})==689
 # Pixel-processing reference comes from actual source AST; no old module import.
 space=dict(np=np,cv2=cv2)
 for filename,clname in [('geometric_transformer.py','GeometricTransformer'),
                         ('color_transformer.py','ColorTransformer'),('augmentation.py','OurAug')]:
  p=ROOT/'data'/filename;t=ast.parse(read(p).decode('utf-8'))
  node=next(n for n in t.body if isinstance(n,ast.ClassDef) and n.name==clname)
  exec(compile(ast.Module(body=[node],type_ignores=[]),str(p),'exec'),space)
 tree=ast.parse(read(ROOT/'data/dataset.py').decode('utf-8'))
 cl=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='BaseDataset')
 augfn=next(n for n in cl.body if isinstance(n,ast.FunctionDef) and n.name=='aug_img')
 exec(compile(ast.Module(body=[augfn],type_ignores=[]),'original_aug_img','exec'),space)
 resize=space['GeometricTransformer'].resize
 dummy=types.SimpleNamespace(augs={1:space['OurAug']({'size_h':448,'size_w':448})})
 rng=np.random.default_rng(0)
 actual_shapes=sorted({tuple(v['decoded_shape'][:2]) for k,v in manifest.items() if k.startswith('oct/')})
 assert len(actual_shapes)==8
 rows=[]
 for height,width in actual_shapes+[(448,448),(224,224)]:
  boxes=plan_crops(height,width);covered=np.zeros((height,width),np.int16)
  assert len(set((b.y0,b.y1,b.x0,b.x1) for b in boxes))==len(boxes)
  for b in boxes:
   assert 0<=b.y0<b.y1<=height and 0<=b.x0<b.x1<=width
   covered[b.y0:b.y1,b.x0:b.x1]+=1
  assert covered.min()>=1
  image=rng.integers(0,256,size=(height,width,3),dtype=np.uint8);snapshot=image.copy()
  native,degraded=paired_pixels(image,resize)
  reference=torch.from_numpy(space['aug_img'](dummy,image,1)).float().contiguous()
  assert torch.equal(reference,ei_tensor(image,resize))
  assert np.array_equal(image,snapshot)
  for b in boxes:
   n=view_tensor(native,b,resize);d=view_tensor(degraded,b,resize)
   assert n.shape==d.shape==(3,448,448)
   assert n.dtype==d.dtype==torch.float32 and n.is_contiguous() and d.is_contiguous()
   assert torch.isfinite(n).all() and torch.isfinite(d).all()
   if (height,width)==(448,448):assert torch.equal(n,d) and torch.equal(n,reference)
  rows.append(dict(height=height,width=width,crop_side=min(448,height,width),
     crops=len(boxes),all_pixels_covered=True,min_coverage=int(covered.min()),
     max_overlap=int(covered.max()),requires_crop_upsampling=min(height,width)<448))
  ok(f'geometry_pixels_{height}x{width}',crops=len(boxes),baseline_preprocess_exact=True,
     shape=[3,448,448],input_unchanged=True)
 csvsave('synthetic_geometry_checks.csv',rows)
 # Coordinates independent of pixel values, all eight real shape classes tested.
 ok('coordinates_use_dimensions_only',labels_used=False,content_used=False,padding=False)
 # Verify normalization remains finite on a degenerate synthetic constant image.
 const=np.full((496,768,3),127,np.uint8)
 n,d=paired_pixels(const,resize)
 assert np.array_equal(n,d)
 assert torch.isfinite(ei_tensor(n,resize)).all()
 ok('constant_image_control',native_degraded_exact=True)

 # Opaque synthetic record IDs and labels never enter selection/dispatch.
 prompts={k:torch.full((1,768),float(i)) for i,k in enumerate(['R0','R1','R2'])}
 views=[]
 for record,image_index,shape in [('R1',0,(496,1536)),('R0',0,(496,384)),('R1',1,(496,512)),('R2',0,(448,448))]:
  # Constant marker makes record provenance testable without real image data.
  image=np.full((*shape,3),30+int(record[-1]),np.uint8)
  native,degraded=paired_pixels(image,resize)
  for condition,pixels in [('source',native),('degraded448',degraded)]:
   for b in plan_crops(*shape):views.append(dict(record_id=record,image_index=image_index,
          crop_index=b.index,condition=condition,tensor=view_tensor(pixels,b,resize)))
 observed=[]
 def fake_encode(x,pr,batch):
  assert all(torch.equal(pr[i],prompts[r['record_id']]) for i,r in enumerate(batch))
  observed.extend((r['record_id'],r['image_index'],r['crop_index'],r['condition']) for r in batch)
  tokens=torch.zeros(len(batch),1030,768)
  tokens[:,0]=pr[:,0];tokens[:,1:5]=-10;tokens[:,5:1029]=7;tokens[:,1029]=99
  return tokens
 outputs=dispatch_contract(views,prompts,fake_encode,microbatch=3)
 expected=[(r['record_id'],r['image_index'],r['crop_index'],r['condition']) for r in views]
 assert observed==expected and len(outputs)==len(views)
 assert all(torch.equal(r['cls'],prompts[r['record_id']][0]) and r['patch_shape']==(1024,768) for r in outputs)
 assert all(not r['cls'].requires_grad for r in outputs)
 ok('mixed_record_dispatch',synthetic_views=len(outputs),microbatch=3,record_prompt_exact=True,
    original_hierarchies_retained=True,real_EI_called=False)
 for bad_length in [1025,1029,1031]:
  try:split_ei_tokens(torch.zeros(1,bad_length,768))
  except ValueError:pass
  else:raise AssertionError('Wrong prefix/tail admitted')
 ok('reject_wrong_token_layout',expected=[1030,768],patch_slice=[5,1029],INT_index=1029)
 t=torch.zeros(1,1030,768);t[:,0]=1;t[:,1:5]=2;t[:,5:1029]=3;t[:,1029]=4;before=t.clone()
 cls,patch=split_ei_tokens(t)
 assert torch.equal(t,before) and torch.all(cls==1) and torch.all(patch==3)
 ok('CLS_register_patch_tail_separation',tokens_unchanged=True,prefix=5,tail_INT=1)

 # Derive complete future crop workload from EXISTING train/val metadata only.
 plans=[];per_image=[];per_record=[];totals=collections.defaultdict(lambda:dict(records=0,OCT_images=0,local_views_one_arm=0))
 for rec in records:
  split=rec['split'];rid=rec['record_id'];paths=sorted(rec['OCT_paths']);record_total=0
  assert split in ('train','val') and len(paths)==rec['OCT_candidates']
  for image_index,path in enumerate(paths):
   m=manifest[path];height,width,channels=m['decoded_shape'];assert channels==3
   assert any(q['split']==split and q['record_index']==rec['record_index'] for q in m['references'])
   boxes=plan_crops(height,width);record_total+=len(boxes)
   per_image.append(dict(split=split,record_id=rid,image_index=image_index,OCT_path=path,
     height=height,width=width,crop_side=min(448,height,width),crops=len(boxes),
     existing_file_SHA256=m['file_SHA256'],new_image_read=False))
   for b in boxes:plans.append(dict(split=split,record_id=rid,image_index=image_index,OCT_path=path,
      crop_index=b.index,y0=b.y0,y1=b.y1,x0=b.x0,x1=b.x1,
      paired_conditions='source|degraded448',encoder_shape='1x3x448x448'))
  per_record.append(dict(split=split,record_id=rid,OCT_candidates=len(paths),
       crops_one_arm=record_total,crops_two_arms=2*record_total,
       role='METADATA_PLAN_NOT_EXECUTED',labels_used=False))
  totals[split]['records']+=1;totals[split]['OCT_images']+=len(paths);totals[split]['local_views_one_arm']+=record_total
 assert totals['train']['OCT_images']==952 and totals['val']['OCT_images']==134
 csvsave('metadata_only_view_coordinates.csv',plans)
 csvsave('metadata_only_per_image_workload.csv',per_image)
 csvsave('metadata_only_per_record_workload.csv',per_record)
 for x in totals.values():x['local_views_two_arms']=2*x['local_views_one_arm']
 ok('all689_metadata_plan',totals=dict(totals),no_labels_selected=True,new_images_read=0)
 # Read exact baseline linkage as evidence, not as an imported runtime.
 for p in [ROOT/'nets/ei_fusion.py',ROOT/'reproduction/smsa_patch_adapter.py',
           ROOT/'data/dataloader.py',
           R/'ei_dsmil_patch_interface_20261108/export_and_probe.py',
           R/'ei_dsmil_patch_interface_20261108/integration_helpers.py',
           R/'ei_dsmil_patch_interface_20261108/完整Patch输入与DSMIL隔离接口核验报告.md',
           R/'ei_dsmil_patch_interface_20261108/protocol.json',
           R/'ei_oct_abmil_single_screen_20261025/actual_runtime_config_snapshot.json',
           R/'ei_additional_discriminative_information_search_20261109/S2_s2wrapper_core.py',
           R/'ei_additional_discriminative_information_search_20261109/S2_s2wrapper_utils.py']:
  read(p)
 for p,sha in READ.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==sha,p
 save('synthetic_checks.json',dict(state='PASS_SYNTHETIC_ONLY',checks=TESTS,
      elapsed_seconds=time.monotonic()-START,packages={'torch':torch.__version__,'cv2':cv2.__version__,'numpy':np.__version__},
      real_EI_forward=False,real_image_reads=0,backward=False,optimizer_created=False,
      training_updates=0,Test=False,inputs_unchanged=True))
 save('metadata_workload_summary.json',dict(totals=totals,maximum_views_per_OCT_image=max(x['crops'] for x in per_image),
       maximum_views_per_record=max(x['crops_one_arm'] for x in per_record),
       actual_encoder_runs=0,actual_new_features=0,cost='UNKNOWN; counts are planned image encodings, not measured GPU time'))
 save('input_SHA256.json',READ)
 save('interface_protocol.json',dict(scope='non-square local-source-vs-degraded interface only; not full S2',
   crop_geometry='side=min(448,H,W), full coverage edge-anchored, row-major, explicit overlap, no padding',
   resize='Original GeometricTransformer.resize + original eval clipping/normalization; after processing contiguousFP32',
   control='source copy vs448global-resized then resized back tooriginalH,W; identical boxes',
   short_side_rule='13 currentOCTfiles have width384;384square crops upsampleto448 inbotharms; no new resolution claimed',
   hierarchy='record -> originalOCTimage -> condition -> crop; do not use crops as independentOCTrecords',
   INT='fixedoriginalrecordCFP-derivedprompt repeatedbyexplicitrecordID; OCTstage1anchor/CFP preserved in future real check',
   sequence=dict(CLS=0,register=[1,5],patch=[5,1029],tail_INT=1029,required_total=1030),
   original_baseline='untouched path; new views are separate exports only, no override tooriginalheads/route/median',
   new_learned_parameters=0,aggregation_or_classifier_implemented=False,training_config=None,
   live_baseline_equivalence='NOT_RUN',live_frozen_export='NOT_RUN',accuracy_or_mAP='NOT_RUN',
   teacher_or_label_selection=False,Test=False))
 print(json.dumps({'state':'SYNTHETIC_INTERFACE_PASS','checks':len(TESTS),'planned_workload':dict(totals),'real_EI_forward':False,'train':False}))


if __name__=='__main__':main()
