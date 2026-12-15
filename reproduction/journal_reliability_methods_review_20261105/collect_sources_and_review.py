"""Targeted journal/source review, text only; never import author code."""
from pathlib import Path
from datetime import datetime
import json,csv,hashlib,urllib.request
H=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,v):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2)
def main():
 source=H/'author_sources';source.mkdir(exist_ok=False);manifest=[];errors=[]
 jobs=[('INFORMSJoC/2023.0448','12813913ef709962f5a955dbd73f1ab0a045e946',f) for f in ['stage2/stage2.py','stage2/u.py']]+[('hushaobo01/RCMCL-main','6a7bdaf59f3cc604965a60b97ed5c8c181913205',f) for f in ['model.py','loss_function.py']]
 for repo,commit,path in jobs:
  url=f'https://raw.githubusercontent.com/{repo}/{commit}/{path}';name=repo.replace('/','__')+'__'+path.replace('/','__')+'.txt'
  try:
   raw=urllib.request.urlopen(url,timeout=25).read();(source/name).write_bytes(raw);manifest.append(dict(repo=repo,commit=commit,path=path,url=url,local=name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
  except Exception as e:errors.append(dict(url=url,error=type(e).__name__,message=str(e),status='NOT_DOWNLOADED_NO_RETRY'))
 save('source_manifest.json',manifest)
 notes=[]
 for x in manifest:
  ss=(source/x['local']).read_text(encoding='utf-8-sig')
  needles=['def pred_correct','return (preds.argmax','data_i["dev"]','F.mse_loss(preds, pred_correct','nn.Linear(min(length_logits','def relative_weighting','w = w / w.sum','class EvidenceCollector','nn.Softplus','torch.min(E_con','class_contrastive_loss','Penalty(alpha']
  for i,line in enumerate(ss.splitlines(),1):
   if any(n in line for n in needles):notes.append(dict(repo=x['repo'],path=x['path'],line=i,code=line.strip(),sha256=x['sha256']))
 with (H/'code_evidence.csv').open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['repo','path','line','code','sha256']);w.writeheader();w.writerows(notes)
 papers=[dict(name='Two-Stage Dynamic Fusion Framework for Multimodal Classification Tasks',journal='INFORMS Journal on Computing',year='online2025; issue2026',doi='10.1287/ijoc.2023.0448',paper='https://pubsonline.informs.org/doi/10.1287/ijoc.2023.0448',code='https://github.com/INFORMSJoC/2023.0448',verification='publisher abstract/metadata and pinned stage2 code; full published PDF NOT_READ',fit='first candidate for targeted interface review, not qualified experimental module'),dict(name='Deep evidential fusion with uncertainty quantification and reliability learning for multimodal medical image segmentation',journal='Information Fusion',year='2025, volume113 article102648',doi='10.1016/j.inffus.2024.102648',paper='https://doi.org/10.1016/j.inffus.2024.102648',code='https://github.com/iWeisskohl/Deep-evidential-fusion',verification='publisher abstract and author repo README; full publisher text403 and author PDF timeout, full methods NOT_VERIFIED',fit='class-context reliability discounting reference; segmentation-to-classification adaptation unverified'),dict(name='Robust Trusted Conflictive Multiview Collaborative Contrastive Learning',journal='IEEE TPAMI',year='2026,48(6):7161-7176',doi='10.1109/TPAMI.2026.3663788',paper='https://pubmed.ncbi.nlm.nih.gov/41671120/',code='https://github.com/hushaobo01/RCMCL-main',verification='indexed journal abstract/metadata and pinned model/loss code; full final paper NOT_READ',fit='consistent/complementary evidence training reference; not current-logits drop-in'),dict(name='Confidence-aware multi-modality learning for eye disease screening',journal='Medical Image Analysis',year='2024,96:103214; supplementary older eye-specific reference',doi='10.1016/j.media.2024.103214',paper='https://pubmed.ncbi.nlm.nih.gov/38815358/',code='https://github.com/Cocofeat/EyeMoSt/tree/main/MedIA%E2%80%9924',verification='indexed journal metadata, arXivv1 fulltext and MedIA24 code tree; not MICCAI2023 version; no runtime qualification',fit='NIG/Student-t confidence fusion and ranking reference; requires new evidential outputs')]
 save('journal_sources.json',papers)
 report='''# 近两年期刊的分支可靠性与冲突证据方法核查

时间范围：以2025—2026期刊为主，另列2024眼科直接参照，不能将其混入严格近两年的条目。PDF（ICML2024）是会议论文，不列为本轮期刊成果。

## 两类问题不能混成一个模块保证
当前基线中，3例存在CFP正确但最终融合错误，适合研究如何识别相对可信分支；6例两路均错，不能预设仅调权重就能全部纠正。已有标量混合共同负边界反例依旧成立。可靠性、概率校准、冲突检测与分类纠错是不同目标。

## 1. 唯一优先代码审查参照：Two-Stage Dynamic Fusion
Shoumeng Ge、Ying Chen，INFORMS Journal on Computing。2025年5月29日在线，编入2026年38(2):625–644，DOI10.1287/ijoc.2023.0448。仓库INFORMSJoC/2023.0448与论文关联，有MIT许可。

论文摘要提出先进行不确定性感知融合，再学习第二阶段回归权重。固定代码stage2.py的pred_correct把每路是否判对作为0/1监督；回归器读取已有分类分数，最后由相对权重组合分数。它与此前连续TCP回归在监督目标上不同，适合审查“预测正确性是否比预测真类概率更能支持选择”。这只是待验证假设，不能据论文结果认定EI一定改善。

源码审查发现：WModel/CModel默认先读取dev的分数与标签，部分路径还合并train。这可以属于作者拥有独立后续评价集的二阶段设计，不能直接指控作者泄漏；但本项目不能把79例开发标签用于拟合后又报告同一79例提升。Net对输入长度用min(length_logits,top_k_logits)，四类不是被200硬卡死，但实际接口与来源仍需核验。部分回归头无最终Sigmoid，relative_weighting仅按权重和归一化，不能直接假定非负、数值安全或初始保持。

最小下一步仅静态审查其正确性监督、排序分数输入、权重有效域以及EI中性初始化；不运行作者main、不使用其数据文件、不用79例拟合。当前训练源dry无错误负例、任务拟合缓存非OOF、122内部开发集已使用等限制不因换目标而消失。是否值得训练仍NOT_VERIFIED。

## 2. Information Fusion2025：上下文可靠性折减
Ling Huang等，Deep evidential fusion with uncertainty quantification and reliability learning for multimodal medical image segmentation，113:102648。其摘要与作者仓库描述：将各模态特征映射为证据质量函数，学习与类别上下文相关的可靠性折减后融合。适合借鉴“可靠性不一定只用一个全局标量”。

限制：原任务为PET-CT、多MRI分割，不是四分类。不能把类别上下文系数直接说成已经能识别当前每条CFP/OCT记录的正确性。仓库有nnFormer等三维分割代码，公开代码存在不等于当前CLS/logits接口兼容。最终全文未读到：出版社403、作者PDF超时，仅作摘要级方法与仓库说明核查，不声称公式实现完整通过。

## 3. TPAMI2026：RCMCL
Shaobo Hu等，Robust Trusted Conflictive Multiview Collaborative Contrastive Learning，48(6):7161–7176，DOI10.1109/TPAMI.2026.3663788。索引摘要提出冲突证据约束、共同和互补证据协同，以及类别级对比学习。

公开代码model.py中EvidenceCollector为Linear+Softplus；Evidence_DC提取各类共同证据并与互补证据组合，loss_function.py存在类别对比与其他证据损失。它不是在原两路四类logits上只换一组权重，原版需要新证据读出和对应训练目标。这使它在概念上更接近“改善证据”的问题，但没有证明能纠正EI的6例两路共错。完整移植可能破坏成熟分类边界，不满足即插即用、零训练继承的默认假设。全文最终版未读，摘要与代码已核查；不将片段代码当作完整复现审核。

## 4. 2024补充眼科参照：EyeMoSt+
Ke Zou等，Confidence-aware multi-modality learning for eye disease screening，Medical Image Analysis96:103214，DOI10.1016/j.media.2024.103214。arXiv正文及MedIA24目录可核查，需与MICCAI2023 EyeMoSt区分。

该研究使用多参数证据头估计不确定性，以Student-t分布融合并加入置信度排序约束，眼科任务相关性高。它支持可靠性问题有实际研究背景，但其体数据骨干、证据输出和损失与当前EI普通logits不同，不能只把普通Softmax换个名字就称用了它，也不能承诺解决干净数据中的语义混淆。

## 对当前项目的明确建议
有近两年的期刊方法，但尚未找到在本项目中已经验证有效、无需改动即可接入的模块。优先审Two-Stage Dynamic Fusion的第二阶段**正确性监督**，而不是继续重复TCP回归；目前只给代码和数据资格审查优先级，不自动批准训练。若研究重点转为两路共错，则应另立证据学习问题，RCMCL可作参考，但不能同时叠加全部损失、再声称只改一个模块。

任何新方法均需保留当前MSRA、第二模块和分类头的成熟输出，披露新增错误，并受原来源与独立性边界限制。文献存在不等于当前数据支持或创新成立。本轮未运行模型、未训练、未计算新分类指标、未访问Test。
'''
 with (H/'近两年期刊方法与EI适配判断.md').open('x',encoding='utf-8') as f:f.write(report)
 save('execution_and_review.json',dict(time=datetime.now().astimezone().isoformat(),scope='targeted journal metadata, published abstracts/full preprint as available and small author text sources only',model_forward=0,train=0,backward=0,Test=False,GPU=False,download_errors=errors,earlier_access_limits=['one GitHub commits/HEAD API response incomplete; used compact git-ref endpoint to identify pinned commits','publisher DEF fulltext403; author PDF timeout','some web cache misses resolved through small raw text reads'],source_review='PASS bibliographic year/publication type separated, original and extension code versions distinguished',logic_review='PASS conflict selection versus evidence learning versus calibration not conflated',unsupported_claim_review='PASS no proof of EI gains, no full-paper/runtime compatibility claim where unverified',decision='SOURCE_REVIEW_ONLY_NO_TRAINING'))
 with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
  for x in sorted(H.rglob('*')):
   if x.is_file() and x.name!='SHA256SUMS.txt':f.write(sha(x)+'  '+str(x)+'\n')
 print(json.dumps(dict(state='REVIEW_COMPLETE',sources_downloaded=len(manifest),errors=errors,report=str(H/'近两年期刊方法与EI适配判断.md')),ensure_ascii=True))
if __name__=='__main__':main()
