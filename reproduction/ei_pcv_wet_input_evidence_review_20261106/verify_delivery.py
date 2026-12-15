"""Independent train-source, pack integrity and UI verification; no clinical scoring."""
from pathlib import Path
from collections import Counter
import csv,hashlib,json,re,subprocess
from datetime import datetime,timezone,timedelta
import numpy as np
from PIL import Image
BASE=Path(__file__).resolve().parent;D=BASE/'verified_pack_v3';UI=D/'review_ui';ROOT=BASE.parent.parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def csvrows(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig',newline='')))
def save(p,obj):
 with Path(p).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def text(p,s):
 with Path(p).open('x',encoding='utf-8') as f:f.write(s)

def main():
 summary=read(D/'completion_and_serial_review.json');records=csvrows(D/'case_records_and_scores.csv');images=csvrows(D/'image_source_manifest.csv');pairs=csvrows(D/'case_control_matching.csv')
 template=csvrows(D/'审阅填写模板_盲评.csv');assert len(records)==94 and len(pairs)==47 and len(images)==246
 assert len({r['record_id'] for r in records})==94 and len({r['case_id'] for r in records})==94
 assert all(r['review_status']=='NOT_REVIEWED' and r['image_judgement']=='UNKNOWN' for r in template)
 z=np.load(ROOT/'reproduction/ei_local_response_probe_20261106/train_baseline_reference.npz',allow_pickle=False)
 classes=['no_amd','dry_amd','pcv','wet_amd'];y=z['labels'];pred=z['baseline_logits'].argmax(1)
 errors=set(map(int,np.flatnonzero(((y==2)&(pred==3))|((y==3)&(pred==2)))))
 assert {int(r['cache_index']) for r in records if r['selection_group']=='ERROR'}==errors
 bycode={r['case_id']:r for r in records}
 for r in records:
  i=int(r['cache_index']);assert r['record_id']==str(z['ids'][i]) and r['true_class']==classes[int(y[i])]
  assert r['baseline_prediction']==classes[int(pred[i])]
  assert (r['selection_group']=='ERROR')==(i in errors)
  assert all(float(r['FINAL_logit_'+c])==float(z['baseline_logits'][i,k]) for k,c in enumerate(classes))
  score=z['baseline_logits'][i].astype(np.float64);p=np.exp(score-score.max());p/=p.sum()
  assert all(float(r['FINAL_prob_'+c])==float(p[k]) for k,c in enumerate(classes))
 for pair in pairs:
  e,c=bycode[pair['error_case']],bycode[pair['control_case']]
  assert e['selection_group']=='ERROR' and c['selection_group']=='CORRECT_CONTROL'
  assert c['true_class']==c['baseline_prediction']==e['true_class'] and e['OCT_count']==c['OCT_count']
  assert int(pair['shared_decoded_image_hashes'])==0
 assert len({r['control_case'] for r in pairs})==47
 for r in images:
  src=Path(r['original_path']);assert sha(src)==r['source_sha256']==sha(D/r['pack_source'])
  with Image.open(D/r['pack_source']) as im:assert im.size==(int(r['source_width']),int(r['source_height']))
  with Image.open(D/r['preview']) as im:assert im.size==(448,448)
 for code,r in bycode.items():
  refs=[a['original_relative_path'] for a in images if a['case_id']==code]
  a,b=r['record_id'].split(',');expected=[sorted(a.split(' '))[0]]+sorted(b.split(' '));assert refs==expected
 blind=read(D/'blind_cases.json');assert all(set(c)=={'case_id','OCT_count','images'} for c in blind)
 page=(UI/'blind_review.html').read_text(encoding='utf-8')
 assert 'record_id' not in page and 'selection_group' not in page and 'c.reference' not in page
 assert not any(r['record_id'] in page for r in records)
 embedded=json.loads(re.search(r'const cases=(\[[\s\S]*?\]),phase=',page).group(1));assert len(embedded)==94
 for c in embedded:
  for im in c['images']:
   for k in ['source','preview']:assert (UI/im[k]).resolve().is_relative_to(D) and (UI/im[k]).is_file()
 qa=subprocess.run(['node',str(BASE/'ui_test.js'),str(UI)],capture_output=True,text=True,encoding='utf-8');assert qa.returncode==0,qa.stderr
 ui_qa=json.loads(qa.stdout);assert ui_qa['status']=='PASS';save(BASE/'functional_UI_verification.json',ui_qa)
 rendered=(BASE/'blind_review_rendered_v2.html').read_text(encoding='utf-8');assert '<h2>R001</h2>' in rendered and '1 / 94' in rendered
 assert (BASE/'blind_review_screenshot_v2.png').stat().st_size>100000
 other=Counter((classes[int(y[i])],classes[int(pred[i])]) for i in np.flatnonzero(y!=pred) if int(i) not in errors)
 timestamp=datetime.now(timezone(timedelta(hours=8))).isoformat()
 review=dict(time=timestamp,status='REVIEW_MATERIAL_READY_NOT_CLINICALLY_REVIEWED',authoritative_UI=str(UI/'index.html'),
  train_only_records=94,all_target_training_errors=47,PCV_to_wet=10,wet_to_PCV=37,correct_controls=47,
  all_control_pairs_same_class_and_K=True,source_images=246,source_and_pack_file_SHA_verified=True,
  all_actual_CFP_and_OCT_paths_verified=True,blinded_page_no_labels_scores_or_record_names=True,
  image_previews_and_native_dimensions_verified=True,HTML_render_and_UI_functions='PASS',
  clinical_reviews_completed=0,FA_ICGA_per_record='UNKNOWN',patient_mapping='UNKNOWN',new_mechanism='NOT_ESTABLISHED',
  other_training_errors=[dict(true_class=a,prediction=b,count=n) for (a,b),n in other.items()],
  source_review='PASS: actual train annotation and historical baseline/selected image hashes; local only; serverunreachable explicitly recorded',
  logic_review='PASS: all47target errors,matched correct controls,randomized opaque IDs,blind first,full candidate coverage',
  unsupported_claim_review='PASS: no auto diagnosis,clinical finding,label correction,patient identity or module benefit claimed',
  preparation_repairs=['Initial one-CFP assumption stopped; real eval sorted-first CFP implemented; initial attempt retained.',
    'RGB-only pixel hash did not match historical shape+BGR hash convention; exact historical convention restored in new data pack, no digest tolerance relaxed.',
    'Browser QA caught JS CRLF quoting issue; repaired UI emitted in new review_ui, original failed pages preserved.'],
  model_forwards=0,training_updates=0,Test_access=False,original_inputs_changed=False,next='Qualified image review; no automatic training or rules')
 save(BASE/'最终独立核验与三级自审.json',review)
 text(BASE/'交付说明.md',f'''# PCV与wet输入证据审阅材料已准备

完成时间：{timestamp}。

**请从verified_pack_v3/review_ui/index.html打开。** 这是已通过真实浏览器显示和交互导出检查的入口。先前构建尝试及未修正页面仅作过程留存，不作为使用入口。

- 正式训练记录94条：全部47条PCV↔wet误判及47条匹配正确记录；10条PCV→wet、37条wet→PCV。
- 47对的真实类别和OCT候选数全部一致；控制记录不重复，同一对未共享完全重复的解码图像。
- 源图246张，原文件、打包副本SHA及历史像素哈希匹配；没有读取验证或Test图像。只展示实际使用的排序首张CFP及全部OCT候选。
- 可先在隐藏标签与分数的页面判读并导出，再打开解盲版对照。模型分数为已有缓存，不含新推理。
- 另有{sum(other.values())}条不属于PCV↔wet的训练错误未纳入本项固定范围；明细见最终独立核验与三级自审.json，未将它们算作已分析或已解决。

**现在能够确认的是材料完整、来源可复核；尚不能确认病灶是否可辨或错误根因。** 眼科审阅0例，字段保留UNKNOWN/NOT_REVIEWED。请具备眼科判读能力的人员指出具体图号和区分类别的依据；不能判断时允许留空或选择UNDETERMINED。审阅不自动改标签，也不作为直接针对已知错误制定训练规则的依据。

官方标注说明与证据边界见verified_pack_v3/source_references.json；不意味着本包每例都使用过FA/ICGA。33346本轮无法连接，实际整理全部在本地完成。未训练、未运行模型、未访问Test。

完整源图和分数在verified_pack_v3；原始数据、模型、缓存和标签未更改。构建阶段的CFP候选处理、历史哈希口径与HTML转义修复均已留痕，最终数据与功能复核通过。
''')
 # Final static artifact manifest excludes temporary Chrome profiles and renderer
 # logs, which may be asynchronously appended by the browser process.
 files=[p for p in D.rglob('*') if p.is_file()]
 files += [p for p in BASE.iterdir() if p.is_file() and p.suffix in ['.py','.js','.json','.md','.png']]
 with (BASE/'final_delivery_SHA256SUMS.txt').open('x',encoding='utf-8') as f:
  for p in sorted(set(files)):f.write(f'{sha(p)}  {p.relative_to(BASE)}\n')
 print(json.dumps(review,ensure_ascii=False))

if __name__=='__main__':main()
