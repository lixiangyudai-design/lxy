"""Independent CPU array/provenance review; no model, backward, or training."""
from pathlib import Path
import json,csv,hashlib,datetime,collections
import numpy as np

H=Path(__file__).resolve().parent;D=H/'verified_download';R=H.parent;READ={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):READ[str(p)]=sha(p);return json.loads(p.read_text(encoding='utf-8-sig'))
def arr(p):
 READ[str(p)]=sha(p)
 with np.load(p,allow_pickle=False) as a:return {k:a[k].copy() for k in a.files}
def save(n,v):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2)
def text(n,v):
 with (H/n).open('x',encoding='utf-8') as f:f.write(v)
def csvsave(n,v):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(v[0]));w.writeheader();w.writerows(v)


def main():
 manifest=load(D/'result_manifest.json')
 for n,w in manifest.items():assert sha(D/n)==w,n
 p=load(H/'protocol.json');done=load(D/'completed.json');exit_=load(D/'pipeline_exit.json')
 receipt=load(D/'process_exit_receipt.json');fr=load(D/'frozen_state.json');be=load(D/'baseline_equivalence.json')
 checks=load(D/'per_forward_checks.json');er=load(D/'local_export_receipt.json')
 assert not (D/'failed.json').exists() and done['state']=='completed' and exit_['exit_code']==0 and receipt['python_exited']
 assert done['training_updates']==done['optimizer_instances']==done['backward_calls']==done['classification_metrics']==0 and done['Test'] is False
 assert done['records']==8 and done['valid_local_views']==76 and done['full_model_forward_calls']==20
 assert fr['before']==fr['after']==p['original_model_state']
 assert fr['original_parameters_buffers_unchanged'] and fr['all_original_grad_None'] and fr['all_eval']
 assert be['state']=='PASS_EXACT' and be['floating_tolerance']==0
 assert len(checks)==16 and all(c['INT_exact'] and c['stage1_exact'] and c['CFP_exact'] and c['preprocess_exact'] for c in checks)
 assert sum(c['valid_views'] for c in checks)==76 and sum(c['padded_lanes'] for c in checks)==52
 assert er['physical_OCT_lanes']==128 and er['actual_token_dtypes']==['torch.float32']
 src=load(H/'payload_SHA256.json')
 for n,w in src.items():assert sha(H/n)==w and sha(D/n)==w,n
 # Independently compare all selected baseline outputs to the actual older cache.
 base=arr(D/'selected_baseline.npz');prior_path=R/'ei_raw_patch_region_probe_20261108/train_baseline_reference.npz'
 matching=[v for k,v in done['inputs'].items() if k.endswith('/ei_raw_patch_region_probe_20261108/train_baseline_reference.npz')]
 assert len(matching)==1 and sha(prior_path)==matching[0]
 old=arr(prior_path);index={str(v):i for i,v in enumerate(old['ids'])};idx=np.array([index[str(v)] for v in base['ids']])
 assert base['ids'].tolist()==[c['record_id'] for c in p['cases']]
 for k in ['baseline_logits','native_mean_logits','CFP_logits','OCT_mean_logits','route']:
  assert np.array_equal(base[k],old[k][idx]),k
 # A second current-baseline source from the prior completed ablation.
 both={}
 for tag in ['fit488','internal122']:
  a=arr(R/f'ei_three_module_ablation_20261109_fp32/verified_download/M110_{tag}.npz')
  for rid,z in zip(a['ids'],a['logits']):assert str(rid) not in both;both[str(rid)]=z
 assert all(np.array_equal(z,both[str(rid)]) for rid,z in zip(base['ids'],base['baseline_logits']))

 a=arr(D/'paired_local_features.npz');keys=load(D/'view_provenance.json')
 assert a['CLS'].shape==a['Patch_mean'].shape==(76,768) and len(keys)==76
 assert np.isfinite(a['CLS']).all() and np.isfinite(a['Patch_mean']).all()
 ix={}
 for i,r in enumerate(keys):
  key=(r['record_id'],r['OCT_path'],r['condition'],r['crop_index']);assert key not in ix;ix[key]=i
  assert a['record_id'][i]==r['record_id'] and a['OCT_path'][i]==r['OCT_path'] and a['condition'][i]==r['condition'] and a['crop_index'][i]==r['crop_index']
  assert a['boxes_yxyx'][i].tolist()==[r['y0'],r['y1'],r['x0'],r['x1']]
 pairs=[]
 for (rid,path,condition,k),i in ix.items():
  if condition!='source':continue
  j=ix[(rid,path,'degraded448',k)]
  assert np.array_equal(a['boxes_yxyx'][i],a['boxes_yxyx'][j])
  row=dict(record_id=rid,OCT_path=path,crop_index=k,
      y0=int(a['boxes_yxyx'][i,0]),y1=int(a['boxes_yxyx'][i,1]),
      x0=int(a['boxes_yxyx'][i,2]),x1=int(a['boxes_yxyx'][i,3]))
  for field in ['CLS','Patch_mean']:
   b=a[field][i].astype(np.float64);c=a[field][j].astype(np.float64);d=b-c
   row.update({field+'_equal':bool(np.array_equal(b,c)),field+'_L2':float(np.linalg.norm(d)),
      field+'_relative_L2':float(np.linalg.norm(d)/np.linalg.norm(b)),
      field+'_max_abs':float(np.abs(d).max()),field+'_cosine':float(b@c/(np.linalg.norm(b)*np.linalg.norm(c)))})
  pairs.append(row)
 assert len(pairs)==38
 csvsave('paired_feature_differences.csv',pairs)
 summary=[]
 for case in p['cases']:
  rows=[r for r in pairs if r['record_id']==case['record_id'] and r['OCT_path']==case['OCT_path']]
  assert len(rows)==case['local_views_per_arm']
  r=dict(record_id=case['record_id'],OCT_path=case['OCT_path'],height=case['height'],width=case['width'],paired_crops=len(rows))
  for f in ['CLS','Patch_mean']:
   r[f+'_exact_pairs']=sum(x[f+'_equal'] for x in rows)
   for v in ['L2','relative_L2','max_abs','cosine']:
    nums=[x[f+'_'+v] for x in rows]
    for n,fun in [('min',np.min),('median',np.median),('max',np.max)]:r[f+'_'+v+'_'+n]=float(fun(nums))
  summary.append(r)
 csvsave('per_image_feature_summary.csv',summary)
 now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
 completed=datetime.datetime.fromtimestamp(done['completed_unix'],datetime.timezone(datetime.timedelta(hours=8))).isoformat()
 stats=dict(pairs=38,CLS_exact_pairs=sum(r['CLS_equal'] for r in pairs),
      CLS_L2_min=min(r['CLS_L2'] for r in pairs),CLS_L2_median=float(np.median([r['CLS_L2'] for r in pairs])),CLS_L2_max=max(r['CLS_L2'] for r in pairs),
      CLS_cosine_min=min(r['CLS_cosine'] for r in pairs),CLS_cosine_median=float(np.median([r['CLS_cosine'] for r in pairs])),CLS_cosine_max=max(r['CLS_cosine'] for r in pairs),
      Patch_mean_exact_pairs=sum(r['Patch_mean_equal'] for r in pairs))
 save('independent_verification.json',dict(state='PASS_FROZEN_INTERFACE_ONLY',verified=now,baseline_two_local_sources_exact=True,
      paired_source_order_boxes_exact=True,outputs_finite=True,valid_views=76,records=8,
      stats=stats,source_payload_unchanged=True,original_model_unchanged=True,
      pipeline_exit=0,python_exited=True,classification_benefit='NOT_EVALUATED',training_updates=0,Test=False))

 report=['# OCT细节视图最小冻结验证报告','','## Material Passport','',
   f'完成：{completed}；独立核验：{now}。一次运行，8个训练记录、8种尺寸、76个有效局部视图（38对）；不训练、不反向、不创建优化器、不访问Test。',
   '', '## 结论','', '**真实EI冻结接口通过。原提供图像与同位置448退化视图产生可区分特征，但还没有证明这些差异能增加疾病判别信息或分类纠错。** 不把特征差异当成第三模块有效，本轮到此停止。',
   '', '## 原基线与冻结证据','',
   '- 8条记录的完整ID与来源对应，原两模块最终logits、均值分数、两分支logits、route均与历史缓存逐值相同。原CFP/均值OCT CLS也在服务器与成对缓存逐值一致。',
   '- 本机另从既有train_baseline_reference.npz与当前消融M110两套来源独立核对8条最终输出，均逐值相同；没有只相信服务器“PASS”汇总。',
   '- 76个有效局部视图的INT输入、第一阶段分数、CFP最后block输入/CLS/分类分数均保持原记录基线，不跨记录混配。',
   '- 原模型参数与缓冲区前后状态均为`'+fr['before']+'`；全部eval、原梯度None；原输入文件和检查点SHA前后不变。',
   '', '## 实际导出','',
   '- 只读取8个记录允许的19条图像路径（CFP与必要OCT候选），没有扫描原图目录，也没有下载图像或权重。',
   '- 每图末层序列实测[1030,768]，CLS0/register1:5/Patch5:1029/INT1029；实际norm输出dtype为float32。计算仍沿用原CUDA BF16/SDPA上下文，不能把autocast模式当作每个输出一定BF16。',
   '- 导出CLS与Patch均值各[76,768]，没有存储全量Patch或新局部类别预测。B/C来源、坐标、OCT图索引和crop索引完全对应。',
   '- 为保持原B8布局，共16次局部完整EI调用、128个OCT批次位置，其中76有效、52为原全局输入填充；填充位置也逐值复现原全局特征。加原基线核验，本轮完整模型调用总20次。填充值未计入有效数据。',
   '', '## 成对特征差异（38对，不是38个独立病例）','',
   '|量|最小|中位数|最大|','|---|---:|---:|---:|',
   f"|CLS L2差|{stats['CLS_L2_min']:.6f}|{stats['CLS_L2_median']:.6f}|{stats['CLS_L2_max']:.6f}|",
   f"|CLS余弦相似度|{stats['CLS_cosine_min']:.6f}|{stats['CLS_cosine_median']:.6f}|{stats['CLS_cosine_max']:.6f}|",'',
   f"CLS逐值相同为{stats['CLS_exact_pairs']}/38对；Patch均值逐值相同为{stats['Patch_mean_exact_pairs']}/38对。这里只证明同位置的原提供像素与448下采样再映回的像素能被当前冻结编码器区分，没有设‘差异足够大’的事后阈值。",
   '', '逐图结果：','', '|尺寸H×W|成对视图|CLS余弦中位数|CLS L2中位数|','|---|---:|---:|---:|']
 for r in summary:report.append(f"|{r['height']}×{r['width']}|{r['paired_crops']}|{r['CLS_cosine_median']:.6f}|{r['CLS_L2_median']:.6f}|")
 report += ['', '## 能与不能说明什么','',
   '已确认：非方形视图能经原EI路径提取，INT上下文未错位，原两模块基线未被破坏；原提供/退化视图特征不是完全相同。',
   '尚不能确认：特征差异来自有用疾病细节，还是插值、纹理、噪声、标注/背景及分布偏移；不能据此声称解释了PCV/wet错分。8个案例按尺寸选取，不代表类别平衡或独立患者评价。',
   '没有训练新的融合头，也没有测新模型mAP/Accuracy，因此本轮没有“涨点结果”。已有70/79基线保持原记录，不冒称在本轮重新评价了全部79例。',
   '本实现是参考S²思想的原提供细节视图诊断，不是完整S²空间重拼/通道拼接；没有引入可训练模块或额外预训练权重。',
   '', '## 成本与执行','',
   f"一次核心运行耗时{done['elapsed_seconds']:.3f}秒，峰值reserved显存{done['peak_reserved_bytes']/2**30:.3f}GiB；流水线exit0，实际Python已退出。包含模型构建、哈希、基线和局部导出，不是部署FPS。",
   '没有扩大到610/79全部原图细节提取，没有重跑本实验、调参数或换样本；一次只读监控命令因相对解释器路径不在预期cwd而返回127，随后改绝对解释器路径读取同一次完成回执，没有重新执行前向。',
   '', '## 下一步边界','',
   '若后续获准继续，下一关应是同读出、同初始化、同预算的原提供细节与同位置退化视图信息价值对照，需超越只看全局特征，并完整披露纠错和新增错误。不能仅因38对不同就直接训练复杂聚合器，也不能把退化对照省掉。',
   '本次8例只够接口核验，不够拟合或判断分类有效性。已有488/122及79例均有开发/上游训练依赖，患者独立性未核实；本轮没有补齐这些证据。',
   '当前决策：允许进入信息价值对照的设计审查；不自动训练、不自动全量提取、不追加尺度或新模块。服务器保持开启。']
 text('OCT细节视图最小冻结验证报告.md','\n'.join(report)+'\n')
 csvsave('verification_input_SHA256.csv',[dict(path=p,sha256=s) for p,s in READ.items()])
 save('review_final_1_sources.json',dict(state='PASS',basis='23downloadhashes;payloadexact;8baselinecomparedtotwoactualcachedsources;paired76provenancechecked'))
 save('review_final_2_logic.json',dict(state='PASS',basis='38featurepairs !=38independentcases;featurediscrimination !=diseaseinformation;no classification gain claimed;76valid vs128padded lanes distinguished'))
 save('review_final_3_unverified.json',dict(state='PASS_WITH_LIMITS',unproven=['Classification improvement','Original detail is pathology','PCV/wet root cause','Patient-independent effect','Original innovation'],next='STOP'))
 save('outcome_status.json',dict(state='completed_verified_frozen_interface_only',completed=completed,verified=now,
      records=8,valid_views=76,paired_views=38,baseline_exact=True,original_state_unchanged=True,
      feature_pairs_different=38-stats['CLS_exact_pairs'],classification_effect='NOT_EVALUATED',
      training_updates=0,automatic_next=False,server_keep_on=True))
 with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
  for x in sorted(H.rglob('*')):
   if x.is_file() and x.name!='SHA256SUMS.txt' and '__pycache__' not in x.parts:f.write(sha(x)+'  '+str(x.relative_to(H)).replace('\\','/')+'\n')
 print(json.dumps(dict(state='VERIFIED',stats=stats,report=str(H/'OCT细节视图最小冻结验证报告.md')),ensure_ascii=True))


if __name__=='__main__':main()
