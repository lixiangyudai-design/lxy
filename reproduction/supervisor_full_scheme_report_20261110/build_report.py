from pathlib import Path
import csv,json,hashlib
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from PIL import Image,ImageDraw,ImageFont

H=Path(__file__).resolve().parent;R=H.parent;SOURCES={}
def readcsv(p):
 SOURCES[str(p.resolve())]=hashlib.sha256(p.read_bytes()).hexdigest()
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def record(p):SOURCES[str(p.resolve())]=hashlib.sha256(p.read_bytes()).hexdigest()
abl=readcsv(R/'ei_three_module_ablation_20261109_fp32/八组完整指标_独立复算.csv')
new=readcsv(R/'ei_channel_relation_local_only_control_20261110/metrics.csv')
detail=readcsv(R/'ei_oct_detail_information_control_20261109/metrics.csv')
rel=readcsv(R/'ei_patch_channel_relation_control_20261110/metrics.csv')
for p in [R/'module3_supervisor_summary_20261110/第三模块阶段总结_导师汇报版_模块归类修正版.md',R/'ei_remaining_errors_module_search_20261105/当前剩余问题与下一模块选择.md',R/'ei_robust_readout_mechanism_validation_20261105/机制与创新证据核验报告.md',R/'smsa_patch_adapter.py',R/'ei_dsmil_patch_interface_20261108/median_readout.py',R/'ei_dsmil_controlled_readout_run_20261109/DSMIL三组受控读出筛选报告.md',R/'pct_correct_preservation_run_20261109/PCT正确样本保护单组实验报告.md',R/'ei_max_readout_smoothap_control_20261109/AP导向读出受控实验报告.md',R/'proker_fixed_offline_screen_20261105/ProKeR固定配置离线筛查审计报告.md',R/'tmf_relative_ranking_control_20261106/相对可靠性排序对照报告.md',R/'ei_channel_relation_contribution_audit_20261110/conditional_training_gate.json']:
 record(p)
base=next(x for x in abl if x['split']=='development79' and x['arm']=='M110')
third=next(x for x in abl if x['split']=='development79' and x['arm']=='M111')
assert int(base['correct'])==70 and int(third['correct'])==65
assert int(next(x for x in new if x['split']=='internal122' and x['arm']=='CROSS')['correct'])==110

doc=Document();sec=doc.sections[0]
sec.page_width=Inches(8.5);sec.page_height=Inches(11)
sec.top_margin=Inches(.75);sec.bottom_margin=Inches(.7);sec.left_margin=sec.right_margin=Inches(.8)
sec.header_distance=Inches(.3);sec.footer_distance=Inches(.3)
styles=doc.styles
for name in ['Normal','Title','Subtitle','Heading 1','Heading 2','Heading 3','Caption']:
 st=styles[name];st.font.name='Times New Roman';st._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'宋体');st.font.color.rgb=RGBColor(0,0,0)
normal=styles['Normal'];normal.font.size=Pt(11.5);normal.paragraph_format.line_spacing=1.28;normal.paragraph_format.space_after=Pt(6)
normal.paragraph_format.widow_control=True
for n,size in [('Title',22),('Heading 1',16),('Heading 2',12.5),('Heading 3',11.5)]:
 st=styles[n];st.font.size=Pt(size);st.font.bold=True;st._element.rPr.rFonts.set(qn('w:eastAsia'),'黑体');st.paragraph_format.space_before=Pt(10);st.paragraph_format.space_after=Pt(7);st.paragraph_format.keep_with_next=True
styles['Title'].paragraph_format.space_before=Pt(0);styles['Title'].paragraph_format.space_after=Pt(9)
styles['Subtitle'].font.size=Pt(11);styles['Subtitle'].paragraph_format.space_after=Pt(12)
styles['Caption'].font.size=Pt(10);styles['Caption'].paragraph_format.space_after=Pt(7)
header=sec.header.paragraphs[0];header.alignment=WD_ALIGN_PARAGRAPH.CENTER
r=header.add_run('EI多模态眼底疾病分类方案阶段汇报');r.font.size=Pt(9);r.font.color.rgb=RGBColor(0,0,0)
border=OxmlElement('w:pBdr');bottom=OxmlElement('w:bottom');bottom.set(qn('w:val'),'single');bottom.set(qn('w:sz'),'4');bottom.set(qn('w:color'),'B7B7B7');border.append(bottom);header._p.get_or_add_pPr().append(border)
footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
footer.add_run('第 ')
fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');footer._p.append(fld);footer.add_run(' 页')
for r in footer.runs:r.font.size=Pt(9)
settings=doc.settings.element;upd=OxmlElement('w:updateFields');upd.set(qn('w:val'),'true');settings.append(upd)
doc.core_properties.title='EI整体方案与第三模块阶段总结'
doc.core_properties.subject='导师阶段汇报 方案结构 受控验证与第三模块问题总结'
doc.core_properties.author='';doc.core_properties.keywords='EI MSRA 多OCT 稳健聚合 第三模块'

def para(text,bold=False,small=False):
 p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
 r=p.add_run(text);r.bold=bold
 if small:r.font.size=Pt(10)
 return p
def heading(text,newpage=False):
 p=doc.add_paragraph(text,'Heading 1');p.paragraph_format.page_break_before=newpage
 return p
def sub(text):return doc.add_paragraph(text,'Heading 2')
def caption(text):
 p=doc.add_paragraph(text,'Caption');p.paragraph_format.keep_with_next=True;return p
def table(headers,rows,widths,small=10.5,center_cols=()):
 t=doc.add_table(rows=1,cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
 for c,w in zip(t.columns,widths):c.width=Inches(w)
 for i,h in enumerate(headers):t.rows[0].cells[i].text=h
 repeat=OxmlElement('w:tblHeader');repeat.set(qn('w:val'),'true');t.rows[0]._tr.get_or_add_trPr().append(repeat)
 for row in rows:
  cells=t.add_row().cells
  for c,text in zip(cells,row):c.text=str(text)
 for ri,row in enumerate(t.rows):
  cant=OxmlElement('w:cantSplit');row._tr.get_or_add_trPr().append(cant)
  for ci,c in enumerate(row.cells):
   c.width=Inches(widths[ci]);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
   tcpr=c._tc.get_or_add_tcPr();borders=OxmlElement('w:tcBorders')
   for edge in ['top','left','bottom','right']:
    el=OxmlElement('w:'+edge);el.set(qn('w:val'),'single');el.set(qn('w:sz'),'4');el.set(qn('w:color'),'D9D9D9');borders.append(el)
   tcpr.append(borders);marg=OxmlElement('w:tcMar')
   for edge,v in [('top',65),('bottom',65),('left',80),('right',80)]:
    el=OxmlElement('w:'+edge);el.set(qn('w:w'),str(v));el.set(qn('w:type'),'dxa');marg.append(el)
   tcpr.append(marg)
   if ri==0:
    sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'E8EFF4');tcpr.append(sh)
   for p in c.paragraphs:
    p.paragraph_format.space_after=Pt(0);p.paragraph_format.space_before=Pt(0);p.paragraph_format.line_spacing=1.12
    p.alignment=WD_ALIGN_PARAGRAPH.CENTER if ri==0 or ci in center_cols else WD_ALIGN_PARAGRAPH.LEFT
    for r in p.runs:r.font.size=Pt(small);r.font.bold=ri==0;r.font.color.rgb=RGBColor(0,0,0)
 doc.add_paragraph().paragraph_format.space_after=Pt(0)
 return t

# Page 1
doc.add_paragraph('EI多模态眼底疾病分类\n整体方案与第三模块阶段总结','Title')
doc.add_paragraph('导师阶段汇报    截至2026年11月10日','Subtitle')
para('本报告汇总当前EI改进方案的结构、已有开发结果，以及第三模块多条路线的受控验证。汇报重点是第三模块为什么尚未通过筛选、现有证据能说明什么，以及下一阶段需要明确的研究问题。')
para('阶段结论：当前保留MSRA与多OCT稳健聚合两个改进部分；第三模块尚未同时证明额外净纠错、机制独有收益及困难类别保护，暂不能作为有效的第三创新点。',bold=True)
heading('一 研究对象与方案定位')
table(['部分','当前职责','阶段状态'],[
 ['EI基础框架','双模态编码、INT交互、原分类头与路由','保留'],
 ['模块一 MSRA','对单张图像的Patch进行空间残差适配','保留当前实现'],
 ['模块二 多OCT稳健聚合','特征均值聚合与类别分数稳健修正','作为同一模块组织'],
 ['模块三 待验证方向','补充判别或改进决策，兼顾原正确样本','尚未筛选成功']], [1.55,4.05,1.3],center_cols=(2,))
para('均值池化归入第二模块，不单独列为第四个模块。第二模块中的均值对照用于区分“利用更多OCT”的收益与“稳健修正”的额外作用。')
sub('数据与评价范围')
para('MMC-AMD四分类：no_amd、dry_amd、PCV、wet_amd。正式训练源610条唯一记录，四类分别为155、19、144、292条；开发验证79条。另从训练源划出488条拟合、122条内部读出留出，用于部分小头筛查。')
para('mAP与mAUC使用Softmax概率；Precision、Recall、F1采用Macro宏平均。79例与122条结果分别报告，不互相替代。全部结果均属于探索性开发证据。',small=True)

# Page 2
heading('二 整体流程与两个保留模块',True)
sub('整体处理流程')
para('同一记录的CFP与OCT进入原EI。第一阶段产生CLS并通过双向INT提供对侧上下文；第二阶段保留原编码路径，在最后一个Transformer块之前加入MSRA。CFP沿原分类路径输出分数，OCT在第二模块中完成多图汇总与稳健修正，最后仍用原路由进行融合预测。')
im=Image.new('RGB',(1500,330),'white');draw=ImageDraw.Draw(im);font=ImageFont.truetype('C:/Windows/Fonts/simhei.ttf',25);smallfont=ImageFont.truetype('C:/Windows/Fonts/simsun.ttc',22)
boxes=[(15,35,290,245),(355,35,680,245),(745,35,1100,245),(1165,35,1485,245)]
texts=[['配对输入','CFP与K张OCT'],['原EI与模块一','第一阶段与INT','第二阶段与MSRA'],['模块二','OCT特征均值聚合','逐图类别分数稳健修正'],['原融合路径','CFP分数与OCT修正分数','原路由与Softmax']]
for box,ls in zip(boxes,texts):
 draw.rounded_rectangle(box,radius=12,outline='#657789',width=2,fill='#F5F8FA')
 for j,t in enumerate(ls):
  f=font if j==0 else smallfont;b=draw.textbbox((0,0),t,font=f);draw.text(((box[0]+box[2]-(b[2]-b[0]))/2,73+j*47),t,font=f,fill='black')
for a,b in zip(boxes,boxes[1:]):
 x=a[2]+6;y=140;end=b[0]-8;draw.line((x,y,end,y),fill='#45586B',width=4);draw.polygon([(end,y),(end-13,y-8),(end-13,y+8)],fill='#45586B')
draw.text((120,285),'汇报级流程图  第一阶段沿原选图策略  第二阶段使用该记录全部OCT',font=smallfont,fill='black')
im.save(H/'scheme_flow.png');doc.add_picture(str(H/'scheme_flow.png'),width=Inches(6.9))
sub('模块一 MSRA的具体作用')
para('两模态各自使用独立适配器，仅处理Patch，CLS、register与INT保留旁路。既有实现为无仿射LayerNorm、768到64维降维、SMSA两轴多尺度空间运算、升维回768，再与原Patch残差相加。两路共198016个新增参数，升维层零初始化使初始输出保持原EI。')
para('该部分研究单图内表征适配，不负责选择OCT图像或替换原分类头。内部借鉴SMSA运算，不能仅因更名MSRA认定原创；现有结果也不能把全部收益唯一归因于空间位置选择性。',small=True)
sub('模块二 多OCT稳健聚合的两个环节')
para('特征层：同记录每张OCT经原第二阶段编码，提取逐图CLS后取算术均值，保留原头与路由所使用的全局表示。类别分数层：对逐图四类分数中心化后逐类别取中位数，用“中位数减均值”的差修正原OCT分数。该修正不新增训练参数，不按真实标签选图。')
para('单图及双图时修正严格为零，只有至少3张OCT时才可能改变分数。它不是多数投票，也不是把CLS换成特征中位数；不能声称能够处理全部单图或共同误判。',small=True)

# Page 3
heading('三 当前方案的开发结果',True)
para('为避免版本混用，下表采用同一轮固定阶段消融的79例输出。共同底座已经使用多OCT均值；表中“稳健修正”开关只控制第二模块的分数修正部分，不是整个第二模块的开关。[E1]')
caption('表1 同一79例开发记录上的保留部分比较')
rs=[]
for key,label in [('M000','EI多OCT均值底座'),('M100','底座＋MSRA'),('M010','底座＋稳健修正'),('M110','MSRA＋完整第二模块')]:
 r=next(x for x in abl if x['split']=='development79' and x['arm']==key)
 rs.append([label]+[f'{float(r[k]):.4f}' for k in ['mAP','mAUC','mS2','F1']]+[r['correct']+'/79'])
table(['条件','mAP%','mAUC%','mS2%','Macro-F1%','正确数'],rs,[2.0,.95,.95,.95,1.1,.95],small=10.5,center_cols=(1,2,3,4,5))
para('当前两模块基线的Macro Precision为88.8461%，Macro Recall为88.5526%，Accuracy为88.6076%。其9条错误为dry4条、PCV2条、wet3条；5条错误记录仅含一张OCT。[E1、E2]')
sub('第二模块已有一条可复核的机制证据')
para('PCV记录4699-r包含3张OCT，逐图PCV相对wet的分差约为−5.6289、＋1.1563、＋0.5000。算术均值受到第一张较大负分差影响；类别分数稳健修正将最终分差由负变正，在该冻结模型中实现纠错。该例支持分数幅度问题及聚合位置的作用，不能证明某张图像有病灶伪影或质量问题。[E3]')
para('当前MSRA条件下，均值阶段为69/79，稳健修正后为70/79。中心化与原始分数中位数的预测类别相同，中心化的额外收益主要表现为排序变化；不能把均值阶段的全部收益归给中位数，也不能把中心化称为额外纠错来源。',small=True)
sub('第三模块的一次关键反例')
caption('表2 该版Patch-max第三模块的79例结果')
table(['指标','前两模块','加入该版第三模块'],[[label,f'{float(base[k]):.4f}%',f'{float(third[k]):.4f}%'] for k,label in [('mAP','mAP'),('mAUC','mAUC'),('mS2','mS2'),('F1','Macro-F1'),('accuracy','Accuracy')]]+[['正确数','70/79','65/79']],[2.3,2.3,2.3],center_cols=(1,2))
para('该模块提高mAP与mAUC，却纠正1例、同时新增6例错误。排序改善不能替代类别判断的净收益。上述组件开关属于分阶段冻结与固定读出重拟合，不是从头训练的同总预算比较。',small=True)

# Page 4
heading('四 第三模块的尝试与筛选结论',True)
para('第三模块的目标逐步从“换一种融合”收敛为“新增何种判别依据，能否获得额外纠错，能否保留已有正确判断”。以下按研究问题归类；79例与122条结果均注明，不能横向拼成统一算法排行榜。')
caption('表3 主要尝试路线及代表性结果')
table(['路线','原本要解决的问题','代表性结果与对照','当前结论'],[
 ['融合与新分类头','利用两路特征与交互信息','DeMo、低秩融合等有局部纠错但伴随新错；CMSA纠错1例、新错1例','未获稳定净收益'],
 ['核邻域适配','借助相似训练记录补充类别依据','ProKeR固定适配在79例上纠错2例、新错9例；70降至63正确','相似性未成可靠修正'],
 ['可靠性监督','识别应相信哪一分支','内部24条冲突记录中，正确性及相对排序头仍18/24；未超简单置信参照','选择增量未成立'],
 ['DSMIL及Patch读出','寻找CLS外可用局部信息','完整DSMIL113/122；取消类别关键选择为114/122；关键选择未胜简化对照','机制独有收益不足'],
 ['AP与保护损失','改善排序并保护原正确样本','Smooth-AP相对匹配CE在122条上117降至114；PCT在79例上65降至63','目标生效但未达保护'],
 ['原尺寸局部细节','检验缩放是否损失判别信息','原尺寸与448退化局部对照均110/122，预测逐样本一致','未证明细节增量'],
 ['通道关系与独立优化','检验特征共变及优化掩盖','真实关系与打乱关系均110/122；冻结全局后116参数适配仍无额外纠错','该具体路线停止']],[1.13,1.42,3.05,1.3],small=10.5)
para('部分方案只完成源码或接口审查，没有做效果实验，不能归为“算法验证无效”。上述负结果仅针对实际固定配置与适配，不代表原论文或整个方法家族无效。证据来源见E4至E10。',small=True)
sub('尝试后的认识变化')
para('复杂模块并不自动优于简单对照。完整DSMIL没有超过取消关键选择的版本，真实通道关系没有超过打乱关系，可靠性学习没有超过简单置信参照。当前需要证明机制本身的不可替代增量，而不是仅证明新头能改变输出。')
para('另一方面，若某组仅提高mAP却不增加正确数，应报告排序改善；若正确数增加却损害PCV召回，也不能按本课题预先规定的类别保护条件接受。')

# Page 5
heading('五 第三模块反复出现的问题',True)
sub('问题一 wet收益与dry及PCV损害并存')
para('代表性Patch-max读出在内部122条上由110提高至117正确，7条纠错全部来自wet；同一权重用于79例时却由70降至65，纠正1例wet，却新增3例dry和3例PCV误判为wet。[E1、E6]')
table(['类别','前两模块召回','加入该版第三模块召回'],[['no_amd','100.0000%','100.0000%'],['dry_amd','80.0000%','65.0000%'],['PCV','90.0000%','75.0000%'],['wet_amd','84.2105%','89.4737%']],[2.0,2.45,2.45],center_cols=(1,2))
para('已有分解显示，多例退化主要来自学到的整体类别响应向wet偏移；max相对mean的额外项有时反而缓和该偏移。因此，不能把全部退化归结为“max选到了噪声Patch”。平均保护KL下降也没有阻止少量样本跨越决策边界。')
sub('问题二 剩余错误并非同一种融合问题')
para('当前9条错误中，3条存在CFP正确而融合错误的证据；6条两个分支均错，其中4条对同一竞争类的真类分差均为负。固定现有分数、只改非负且四类共享的模态权重，不能扭转这4条比较。另有5条错误仅含单OCT，不能依赖改变多图权重解决。[E2]')
sub('问题三 数据支持与两套评价记录存在边界')
table(['记录集合','no_amd','dry','PCV','wet'],[['488条拟合','124','15','115','234'],['122条内部读出留出','31','4','29','58'],['79例开发验证','20','20','20','19']],[2.45,1.1,1.1,1.1,1.15],center_cols=(1,2,3,4))
para('dry训练源仅19条唯一记录，重复平衡采样不增加病例多样性；可靠性监督中的dry训练样本缺少错误负例。122条的上游特征模型已使用这些记录，只能作为新读出的内部留出，不能称为全链路折外预测。79例又已被多轮开发使用，患者级独立性尚未核实。')
para('类别组成、原决策分差和训练支持与观察到的取舍相容，但不足以证明它们是退化的唯一原因。不能断言存在或不存在患者泄漏，也不能将当前结果作独立泛化或显著性结论。',small=True)

# Page 6
heading('六 最近一次通道关系补救的完整结论',True)
sub('为什么考虑这个方向')
para('均值、最大值主要概括特征强度；通道交叉关系试图补充不同特征共同变化的信息。它与旧四类响应协方差不严格等价，但CLS也可能已隐式编码这些关系，因此只能把它视为待检验入口，不能先认定为疾病瓶颈。')
sub('从信息对照到独立优化的三步验证')
table(['步骤','实际检验','观察结果'],[
 ['固定统计对照','同全局CLS、同读出头，比较均值方差、旧四类统计、真实与打乱通道关系','真实关系110/122；均值方差与打乱也110；全局与旧四类统计111'],
 ['保存权重贡献拆分','分离全局与局部增量，检查局部纠错是否被全局抵消','局部项单独无新增纠错；未发现明确被抵消的纠错，不触发原条件训练'],
 ['另行授权独立优化','冻结同一全局读出，重置局部Linear28到4；真实与打乱各116参数、50步','真实与打乱均110/122，无新增纠错，各新增1错；全局111']],[1.3,3.0,2.6],small=10.5)
caption('表4 最近局部独立优化的内部122条结果')
rs=[]
labels={'TWO_MODULE_BASELINE':'原两模块基线','FIXED_GLOBAL':'固定全局读出','CROSS':'加真实关系局部头','SHUFFLED_CROSS':'加打乱关系局部头'}
for a,label in labels.items():
 r=next(v for v in new if v['split']=='internal122' and v['arm']==a)
 rs.append([label,r['correct']+'/122',f"{float(r['mAP']):.4f}",f"{float(r['F1']):.4f}",r['fixes_vs_global']+' / '+r['new_errors_vs_global']])
table(['条件','正确数','mAP%','Macro-F1%','相对全局纠错与新错'],rs,[2.0,1.0,1.0,1.15,1.75],small=10.5,center_cols=(1,2,3,4))
para('真实与打乱关系在122条上的预测逐样本相同，PCV正确数从固定全局的26/29降至25/29。新局部参数确实获得有限非零梯度并更新；固定全局参数和输出哈希未变，排除了“局部没有训练”和“偷偷继续训练全局”这两种实现解释。[E9、E10]')
para('结论：这次隔离优化仍未展示真实关系的额外分类价值，结束该7维投影、14维关系压缩与线性头的具体路线。不能扩展为全部768维关系无用，亦不能继续主要用“全局抢走局部学习”解释本次失败。未进入79例评价，未使用GPU，未追加预算。')

# Page 7
heading('七 当前结论与需要导师讨论的问题',True)
sub('现阶段可以确认的结论')
para('第一，第三模块已有多条可复核反例，不能按复杂程度或某一个上升指标来选。第二，部分错误具有分支互补线索，但存在无法靠当前分支标量重加权解决的错误。第三，当前已试局部描述、关键选择与可靠性目标尚未证明独有的净纠错价值。第四，零初始化只能保证初始不改基线，不能保证训练后原正确样本不被破坏。')
sub('尚不能确认的原因')
para('尚不能在“原表征缺少判别信息”与“读出及优化未有效利用信息”之间给出统一答案。小样本、有限难例、低维压缩、线性读出与类别边界变化都可能参与，但当前试验不足以将其中某一项写成唯一根因。没有病灶定位或可靠患者映射时，也不能把特征差异直接解释为病理机制。')
sub('建议汇报时提出的三项讨论')
para('1．明确第三板块的主问题。是新增细粒度判别证据、控制适配过程的负向翻转，还是分支可靠性利用？先确定一项主问题及直接证据，不把三种目标同时叠成一个复杂模块。')
para('2．明确后续允许改变的层级。若长期冻结原表征、只改小头，已经存在多项负结果；是否允许开展有严格对照的任务表征适配，或补充更有代表性的困难类别训练支持，需要事先决定。不能承诺换一个模块就会解决。')
para('3．明确评价与论文证据要求。现有79例适合保留为开发记录；如需独立泛化主张，应先解决独立评价安排与患者身份信息的可获得性。若仍无法获得映射，应按实际证据限定图像记录级探索结论。')
sub('下一阶段的统一准入与停止原则')
para('任何新方案先写清：新增哪种判别依据、现有框架为何未充分利用、相对哪个简单对照具有独有增量。评价同时报告正确数、Macro-F1、mAP、逐类召回及纠错和新增错误；没有额外净纠错或损害受保护类别，就停止该固定方案，不事后放宽条件或扩大搜索。')
para('目前建议保留前两模块开发基线，将第三模块作为尚未完成的研究问题如实汇报。当前没有一项已通过上述证据门槛的第三创新模块，不能为了满足模块数量将负结果包装为有效贡献。',bold=True)

# Page 8
heading('八 汇报提要与证据索引',True)
sub('可直接口头汇报的版本')
para('老师，目前整体方案是EI底座加MSRA，再加多OCT稳健聚合。均值池化属于第二模块内部，当前开发基线是79例中正确70例。第三模块已经从融合、可靠性判断、局部读出和新增特征等方向做了受控验证，主要困难不是模块接不上，而是部分纠错会伴随原正确dry和PCV被推向wet。一组读出在内部122条上提高到117条正确，但在79例上从70降至65；简化与打乱对照还表明，一些收益并非来自特有机制。最近冻结全局、只训练116个局部参数，也没有得到额外纠错。因此第三模块尚不能写成有效创新，下一步需要先明确它解决的具体问题、允许改变的层级以及独立评价安排。')
sub('主要证据索引')
table(['编号','已有产物','主要用途'],[
 ['E1','三模块八组消融及独立复算\nei_three_module_ablation_20261109_fp32','同口径组件结果与79例第三模块反例'],
 ['E2','当前剩余问题与下一模块选择\nei_remaining_errors_module_search_20261105','9例剩余错误、单图范围及分支证据'],
 ['E3','机制与创新证据核验报告\nei_robust_readout_mechanism_validation_20261105','第二模块4699-r机制与适用边界'],
 ['E4','ProKeR固定配置与相对可靠性排序审计','核邻域与分支选择的负结果'],
 ['E5','DSMIL三组受控读出筛选报告','完整机制与取消关键选择对照'],
 ['E6','AP导向读出与读出方向诊断','117/122来源、排序目标及类别取舍'],
 ['E7','PCT正确样本保护单组实验报告','保护项生效但未保护分类的反例'],
 ['E8','原尺寸局部细节与通道关系匹配对照','新增描述与退化、打乱参照'],
 ['E9','全局与局部贡献拆分审计报告','抵消假设未得到明确证据'],
 ['E10','局部116参数独立适配审计报告','最新隔离优化结果与冻结核验']],[.6,4.35,1.95],small=10)
para('证据均来自本地项目reproduction目录下已保存的报告、CSV和预测数组。完整输入路径与SHA256随本次报告保存在source_manifest.json，供复核；正文只保留与导师判断有关的结果，不展开终端日志和认证信息。',small=True)
para('本报告只整理已有产物，没有运行训练或模型推理，没有访问Test，也没有修改历史实验。各固定适配的失败不等于原论文方法整体无效；接口通过、开发筛选通过与独立泛化验证应分别判断。',small=True)

out=H/'EI整体方案与第三模块阶段总结.docx'
assert not out.exists();doc.save(out)
for path,w in SOURCES.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==w,path
with (H/'source_manifest.json').open('x',encoding='utf-8') as f:json.dump(SOURCES,f,ensure_ascii=False,indent=2)
with (H/'authoring_receipt.json').open('x',encoding='utf-8') as f:json.dump({'document':str(out),'intended_pages':8,'tables':len(doc.tables),'experiment_numbers_checked':True,'new_training':False,'new_inference':False,'Test':False,'historical_files_changed':False,'page_size':'Letter','module2_includes_mean_pooling':True},f,ensure_ascii=False,indent=2)
print(str(out))
