"""Static source review and saved-cache descriptive audit; no candidate fit."""
from pathlib import Path
import csv,hashlib,json,time,urllib.request
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent.parent;START=time.monotonic();READS={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def text(p):READS[str(p)]=sha(p);return Path(p).read_text(encoding='utf-8-sig')
def ar(p):
 READS[str(p)]=sha(p)
 with np.load(p,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(n,rows):
 with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def line(src,needle):return [i for i,l in enumerate(src.splitlines(),1) if needle in l]
def main():
 source=H/'author_sources';source.mkdir(exist_ok=False);manifest=[]
 old=R/'reproduction/ei_next_innovation_discovery_20261025/_evidence';oldmanifest=json.loads(text(old/'public_code_sources.json'))
 for item in oldmanifest:
  if item['repo']=='Yinan-Xia/PDF':
   p=old/item['local'];raw=p.read_bytes();READS[str(p)]=sha(p);assert sha(p)==item['SHA256'];(source/item['local']).write_bytes(raw);manifest.append(dict(item,origin=str(p)))
 trustcommit='e2a3dc9faa8553d0ad9bae530c4853e617fba464'
 for name in ['Trust/models/tf.py','Trust/models/util.py']:
  url=f'https://raw.githubusercontent.com/OverfitFlow/Trust4Conflict/{trustcommit}/{name}';raw=urllib.request.urlopen(url,timeout=30).read();n='Trust4Conflict__'+name.replace('/','__')+'.txt';(source/n).write_bytes(raw);manifest.append(dict(repo='OverfitFlow/Trust4Conflict',commit=trustcommit,source=name,url=url,local=n,SHA256=hashlib.sha256(raw).hexdigest(),bytes=len(raw)))
 save('author_source_manifest.json',manifest)
 protocol=json.loads(text(R/'reproduction/proker_fixed_offline_screen_20261105/protocol.json'));oldhashes=json.loads(text(R/'reproduction/proker_fixed_offline_screen_20261105/input_manifest.json'))
 for key in ['train_baseline','val_baseline']:
  path=protocol['paths'][key];assert sha(path)==oldhashes[path]
 names=protocol['class_order'];rows=[];summaries={}
 for split,key in [('train','train_baseline'),('dev79','val_baseline')]:
  z=ar(protocol['paths'][key]);y=z['labels'];median=[]
  for i in range(len(y)):
   bag=z['native_per_view_OCT_logits'][z['offsets'][i]:z['offsets'][i+1]].astype(np.float64);e=bag-bag.mean(1,keepdims=True);adj=np.median(e,axis=0)-e.mean(0);median.append(z['OCT_mean_logits'][i].astype(np.float32)+adj.astype(np.float32))
  median=np.stack(median);sf=z['CFP_logits'];g=z['route'];f=(np.stack([sf.astype(np.float32),median],axis=1)*g[:,:,None]).sum(1)
  assert np.array_equal(f.argmax(1),z['baseline_logits'].argmax(1));delta=float(np.abs(f-z['baseline_logits']).max());assert delta<1e-5
  pf=sf.argmax(1);po=median.argmax(1);pred=z['baseline_logits'].argmax(1);summaries[split]=dict(N=len(y),CFP_correct=int((pf==y).sum()),OCT_robust_correct=int((po==y).sum()),fusion_correct=int((pred==y).sum()),CFP_only_correct=int(((pf==y)&(po!=y)).sum()),OCT_only_correct=int(((pf!=y)&(po==y)).sum()),fusion_errors_CFP_only_correct=int(((pred!=y)&(pf==y)&(po!=y)).sum()),fusion_errors_both_branches_wrong=int(((pred!=y)&(pf!=y)&(po!=y)).sum()),reconstructed_fusion_max_abs_error=delta)
  for c,name in enumerate(names):
   mask=y==c;rows.append(dict(split=split,class_name=name,N=int(mask.sum()),CFP_correct=int((mask&(pf==y)).sum()),OCT_robust_correct=int((mask&(po==y)).sum()),fusion_correct=int((mask&(pred==y)).sum()),CFP_only_correct=int((mask&(pf==y)&(po!=y)).sum()),OCT_only_correct=int((mask&(po==y)&(pf!=y)).sum())))
 table('当前缓存可靠性监督覆盖.csv',rows);save('cache_descriptive_summary.json',summaries)
 eis=text(R/'nets/ei_fusion.py');processor=text(R/'nets/processor.py');median_source=text(R/'reproduction/proker_zero_optimizer_interface_20261105/median_readout.py');pdf=text(source/'Yinan-Xia__PDF__src__models__latefusion_pdf.py.txt');pdftrain=text(source/'Yinan-Xia__PDF__train_pdf.py.txt');trust=text(source/'Trust4Conflict__Trust__models__tf.py.txt');trustutil=text(source/'Trust4Conflict__Trust__models__util.py.txt')
 loc=dict(EI_router=line(eis,'self.route ='),EI_detach_scores=line(eis,'out_scores = out_scores.detach()'),EI_route_target=line(processor,'modality_performance *= self.prior_gaps'),PDF_predictor=line(pdf,'self.ConfidNet_txt'),PDF_scores=line(pdf,'txt_img_out = w_txt'),PDF_true_probability_target=line(pdftrain,'txt_tcp, _ ='),PDF_L1_loss=line(pdftrain,'maeloss ='),Trust_positive_evidence=line(trustutil,'nn.Softplus()'),Trust_functional_head=line(trust,'self.func_net ='),Trust_reference_head=line(trust,'refer_in_dims ='),Trust_discount=line(trust,'disc_evidence_v = refer_p_v'))
 save('source_line_evidence.json',loc)
 report=f'''# 第三模块：可靠性估计候选核查

## 研究问题要改正
“核修正不知道该改谁且破坏正确预测”是ProKeR固定适配的失败现象，不是已证明EI原框架存在的核模块缺陷。第三板块应回到当前基线已有的具体问题：**经过INT的两路分支证据冲突时，能否在推理时识别相对可靠的一路，减少已有正确证据被融合压制。** 不能把第三模块定义为给一个失败模块再加保护层。

已完成MSRA（单图空间增强）、第二模块（同记录OCT稳健聚合）；此处只审查记录级分支可靠性，技术层级不同。并非保证此方向一定有效或已经构成创新。

## 唯一优先文献参照：PDF，ICML2024
[论文官方页面](https://proceedings.mlr.press/v235/cao24c.html)，[论文原文](https://arxiv.org/html/2406.04802v3)，[作者代码](https://github.com/Yinan-Xia/PDF)。本文预测各模态真实类别概率作为可靠性，再结合相对可靠性融合。作者代码有普通logits接口与独立可靠性预测器；适合借鉴“预测可靠性而非直接相信最大Softmax概率”的监督思路。不是将PDF完整模型直接接入EI。

本次复用了10月25日已固定提交864867426cde076fb3d0529d4df6b440d6963451的小型作者源码并核对SHA。它不是刚发现的新论文：当时缺当前链路训练双分支缓存，故未批准训练；11月5日导出的610训练读出使这一来源缺口得到补充，训练外资格与独立评价问题仍未解决。

### 实际代码适配限制
作者模块文件latefusion_pdf.py中可靠性输入分别768与6144维，不能直接用于双768。预测器三层Linear之间没有激活，不能把它描述为已经有非线性特征增强；原结构参数量也不适合不加审查地照搬到610记录。原文真实类别概率预测采用MSE描述，现有train_pdf.py使用L1；必须固定所用版本与损失，不混称复现。

它以预测可靠性形成类别共享的模态权重，仍可能改坏原正确样本；原文理论不能直接保证INT交互后的EI分支、强OCT先验和稳健读出的适用性。作者完整路径还包括原数据及分类网络，不能直接运行其主入口。未经实现与第0步逐值等价检查，不能声称保留当前基线。

### 可审查的接入位置（尚未实现）
保留EI骨干、INT、MSRA和原分类头；先由第二模块得到稳健OCT四类分数，再由可靠性估计影响最终两路融合。原路由Bx2与类别共享这一结构不必同时改为类别级路由。不接入本轮已失败的ProKeR，不新建四分类头、不加类别权重与其他模块。

目标为“学习相对可靠性”的受控对照，不能承诺无损纠错。如何使初始化严格等于原路由、如何限幅或是否需要保持约束，属于后续设计与接口审核，当前没有预先指定新公式，也未实现或训练。不能把这些未实施设计冒称作者PDF模块原有功能。

## 新补齐缓存给出的事实
训练{summaries['train']['N']}记录：CFP正确{summaries['train']['CFP_correct']}，OCT稳健分支正确{summaries['train']['OCT_robust_correct']}，原融合正确{summaries['train']['fusion_correct']}；CFP独有正确{summaries['train']['CFP_only_correct']}，OCT独有正确{summaries['train']['OCT_only_correct']}。这说明训练内确实有相对分支优劣的不同情况，可用于检查监督信号，不等于预测器能泛化。

当前79开发样本的融合9例余错中，{summaries['dev79']['fusion_errors_CFP_only_correct']}例只有CFP分支正确，{summaries['dev79']['fusion_errors_both_branches_wrong']}例两路都错。可靠性路线首先针对前者；对后者没有充分改善依据，更不能承诺仅换权重解决全部错误。固定两路对同一竞争类均为负边界时，非负类别共享权重无法反转该比较。两路均错不自动等于任何融合都无解。

训练dry19例在两路均全部正确，而开发dry20例有错。二分类“分支是否正确”的监督没有dry负例；PDF的连续真实类别概率仍可变化，但不能据此声称学会识别未见dry错误。必须审查训练与留出可靠性分布，不能将当前79例标签拿去拟合开关。

缓存来自任务拟合模型，非OOF。可用于普通监督拟合并如实说明，但训练内误差不能自证可靠性泛化；若要元级可靠性模型的诚实留出，应检查上游是否曾训练过留出记录，不能只切缓存就称全链路独立。

## 为什么不优先Trust Discounting（ICML2025）
[原文](https://arxiv.org/html/2406.00958v3)，[作者实现](https://github.com/OverfitFlow/Trust4Conflict)。论文学习实例级信任并折减证据，与本问题相关。固定提交e2a3dc9faa8553d0ad9bae530c4853e617fba464源码中，func_net生成Softplus非负证据，refer_net生成二元信任证据，再按主观逻辑融合。EI是原始分类logits，不能把负logits直接当非负证据；硬加Softplus会改变原输出语义。原版不满足保留原头和初始输出的最小接入条件，故只作相关研究，不作为首选移植。只取其中信任预测思想将属于新的适配，不是原版可即插即用。

## 决策和停止条件
**GO_FOR_DESIGN_REVIEW_ONLY：唯一优先参照为PDF的可靠性估计与相对融合思想；效果与创新成立均NOT_VERIFIED，本轮不批准自动开训。**

首先核查监督目标在各类的覆盖、可靠性输入与原路由的差别、零改动初始化能否逐值复现、能否只训练小型估计器且冻结原链路、是否能制定可信评价安排。若只能用79例手工定规则、必须替换成熟分类头、无法保持第0步、不能说明与原路由的技术差异，或只纠错同时破坏更多原正确，则NO-GO。

不把已有“相似度纠错失败”当作新门控必然有效的证据。不加入新的核模块，不重训骨干，不做参数搜索，不访问Test。GPU时间与新参数量尚未有固定实现，记UNKNOWN，而不是编造预算。所有历史文件保持不变。
'''
 with (H/'第三模块问题定位与唯一候选.md').open('x',encoding='utf-8') as f:f.write(report)
 table('候选比较.csv',[dict(candidate='PDF confidence estimation / relative fusion',paper_year=2024,source_verified=True,ordinary_logits_compatible=True,current_EI_drop_in=False,decision='GO_FOR_DESIGN_REVIEW_ONLY',blocker='New cache removes previous missing-source blocker, not OOF or independent reliability evidence; initialization and small adaptation not implemented'),dict(candidate='Trust Discounting / Trust4Conflict',paper_year=2025,source_verified=True,ordinary_logits_compatible=False,current_EI_drop_in=False,decision='NOT_FIRST_CHOICE',blocker='Positive evidential heads and subjective-logic fusion differ from original EI logits; direct conversion changes predictor')])
 save('execution_log_and_serial_review.json',dict(read_files=READS,source_lines=loc,cache_statistics=summaries,paper_sources=['https://proceedings.mlr.press/v235/cao24c.html','https://arxiv.org/html/2406.04802v3','https://proceedings.mlr.press/v267/lu25a.html','https://arxiv.org/html/2406.00958v3'],seconds=time.monotonic()-START,network_text_sources=manifest,model_forward=0,train_updates=0,new_candidate_fits=0,backward=0,Test=False,GPU=False,original_files_unchanged=all(sha(f)==h for f,h in READS.items()),reviews=dict(source='PASS pinned text hashes and current exported arrays; no import of author entrypoints',logic='PASS reliability route distinguished from kernel correction;3 versus6 error scope explicit',unsupported_claims='PASS no guaranteed improvement, decision preservation, full authors replication, independent generalization or innovation claim'),decision='DESIGN_REVIEW_ONLY_STOP'))
 assert all(sha(f)==h for f,h in READS.items())
 with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
  for item in sorted(H.rglob('*')):
   if item.is_file() and item.name!='SHA256SUMS.txt':f.write(sha(item)+'  '+str(item)+'\n')
  for item,hh in READS.items():f.write(hh+'  '+item+'\n')
 print(json.dumps(dict(status='COMPLETE',scope='static review and existing arrays only',summary=summaries,report=str(H/'第三模块问题定位与唯一候选.md')),ensure_ascii=True))
if __name__=='__main__':main()
