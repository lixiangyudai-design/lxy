"""Static source screening only; never import or execute supplied module files."""
from pathlib import Path
import ast,json,csv,hashlib,math
import numpy as np
H=Path(__file__).resolve().parent;R=H.parents[1];SRC=H/'sources'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(n,s):
    with (H/n).open('x',encoding='utf-8') as f:f.write(s)
def save(n,v):write(n,json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False))
def table(n,rows):
    with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

# Mechanism | interface | disposition | direct relevance and limits.
reviews={
'000':('三路concat后1x1卷积/BN/ReLU降维','3个[B,C,H,W]→1个空间图','工具参考','普通降维；定义的Linear未用于forward。不能解释疾病纠错或作为独立创新。'),
'001':('沿高/宽的固定尺寸Linear，再合并','[B,C,H,W]且H/W与构造尺寸一致','暂不推荐','空间尺寸固定；有未使用卷积分支；没有证据表明轴向MLP解决当前错误。'),
'002':('Haar四子带concat后卷积','空间图→半分辨率空间图','条件参考','需要pytorch_wavelets；输出空间减半，不能不加适配地替换EI空间接口，也未保留双向INT输出。'),
'003':('方形/横向/纵向DWConv加concat','[B,C,H,W]→同尺寸','条件参考','局部方向增强可作为实现参考；与已有MSRA空间增强有功能重叠，当前没有方向缺失证据。'),
'004':('幅度与相位sin/cos加条带卷积','[B,C,H,W]→同尺寸','暂不推荐','无类别可靠性或冲突监督；包含BN和随机特征变换，不是输出分数尺度修正。'),
'005':('按方向学习固定窗口位置加法','固定方形H/W空间图','暂不推荐','不是图像证据或可靠性；EI已具位置编码。不能用切片文件排序推断解剖位置。'),
'006':('通道压到1的GELU代理与逐通道残差缩放','[B,C,H,W]→同尺寸','工具参考','可借鉴残差强度控制；初始系数1e-5非0，不是严格恒等，更不保证不损害正确样本。'),
'007':('cosine(A,B)加权B，再加A及ReLU','两路同通道向量或空间图→一路','暂不推荐','相似不等于正确；无类别条件；CLS形式也可算但改变负特征且不保留两分支，不是可信度模型。'),
'008':('3x3和1x1分支训练后合并卷积','[B,C,H,W]→同尺寸','原实现阻断','分支ConvNormLayer内部无条件ReLU，折叠时却只融合Conv/BN；不能保证部署前后等价。'),
'009':('分组归一化得分经布尔阈值生成高低掩码','空间图→两个互补空间图','原实现阻断','gate仅通过布尔比较连接输出，未提供可微替代或损失；这些门控参数在当前输出路径无可微梯度；scale.sum无分母保护。'),
'010':('常量sin/cos参数旋转后普通自注意力','[B,H,W,C]→同尺寸','暂不推荐','sin/cos没有坐标或位置索引，同一旋转用于所有位置，不能当真正位置编码直接使用。'),
'011':('离均差平方与方差的无参数空间权重','[B,C,H,W]→同尺寸','工具参考','与SimAM主公式一致，可作为简单比较组件；H*W=1除零，不可把CLS伪装为空间输入。'),
'012':('输入减局部均值，生成边缘门控','[B,C,H,W]→同尺寸','条件参考','可做低成本边缘增强参考；没有证据表明当前共同错源于边缘丢失，BN与随机门控会改变输入。'),
'013':('每通道方差平方生成广播权重','[B,C,H,W]→同尺寸','暂不推荐','权重只剩[B,C,1,1]，并无空间差异；公式中同一标量再除自身易使门控饱和，不能等同011。'),
'014':('中心化平方Q/K的线性注意力','空间图→序列→空间图','暂不推荐','属于新特征变换；定义的output_projection和layer_norm未使用；不保证原分支判别保护。'),
'015':('分块rFFT可学习频率权重加输入残差','H/W可被patch_size整除','暂不推荐','Featuremodel是恒等占位；频率权重初始全1并额外加原输入，初始约为2x而非x。'),
'016':('高斯初始化DWConv/BN/GELU乘输入','[B,C,H,W]→同尺寸','暂不推荐','卷积权重仍是默认可训练Parameter，不能当固定高斯先验；无当前错误对应证据。'),
'017':('Scharr初始化DWConv与边缘幅度门控','[B,C,H,W]→同尺寸','条件参考','可借鉴边缘算子；卷积权重仍可训练，且门控不是分类正确性，未证明适合PCV/wet。'),
'018':('FFT实虚concat后可学习通道混合及逆变换','[B,C,H,W]→同尺寸','条件参考','真实频域变换工具；输入需真实空间图，不能从CLS恢复；没有证明当前缺少频域信息。'),
'019':('分组sigmoid后where增强/保留','[B,C,H,W]→同尺寸','暂不推荐','内部XXXX模块当前仅return x，是待填框架；无病种证据与可靠性监督。'),
'020':('分块rFFT逐频率可学习滤波','H/W可被patch_size整除','工具参考','频率权重初始全1，数学上近恒等；是可用滤波基础，不是已证实的疾病模块。'),
'021':('双输入sigmoid交叉乘法、concat、FFT块','两路同尺寸空间图→一路','条件参考','不估计分类可靠性，频率块权重不随频率位置变化；输出数量不符合原INT双向路径。'),
'022':('分块重排后通道平均、MLP及上采样','空间图→重建空间图','暂不推荐','不是多OCT bag池化；unfold后reshape没有显式重排C/P轴，需单独核对实例布局，当前不作可用判定。'),
'023':('空间令牌Q/K/V交叉注意力','两路[B,C,H,W]→一路','条件参考','已有INT交互功能重叠；若把CLS设H=W=1则softmax恒1，输出只依赖V(K)，不再是有效查询选择。'),
'024':('全局通道权重乘FFT后逆变换取幅值','[B,C,H,W]→同尺寸','暂不推荐','权重对所有频率位置相同；FFT/IFFT可约去，等价通道加权取绝对值，不构成高低频选择。'),
'025':('空间张量直接乘FFT张量后重建','[B,C,H,W]→同尺寸','暂不推荐','将空间位置与频率位置直接逐元素对应，缺少解释；alpha=0也不等于输入恒等，基础分支已改变x。'),
'026':('63核多方向DWConv与投影','[B,C,H,W]→同尺寸','暂不推荐','对32x32 patch图核比网格还大，需看真实边界效应；没有尺度瓶颈证据，不是轻量可靠性修正。'),
'027':('空间归一化Q/K的跨通道多头交叉注意力','两路空间图→一路','条件参考','注意力矩阵是[C/head,C/head]，不是Patch对Patch；特征Q/K归一化不等于分类logits校准。'),
'028':('固定DCT高频掩码重建后乘输入','[B,C,H,W]→同尺寸','暂不推荐','需torch_dct；固定去低频不保证保留疾病信息，当前未证高频不足或低频有害。'),
'029':('零偏移零mask-logit的可变形卷积','空间图→按卷积stride输出','条件参考','mask初始为1，工程上可对齐同一卷积；不等于x恒等，不可替换任意ViT操作，需torchvision算子。'),
'030':('ASPP式多膨胀率普通卷积','[B,C,H,W]→同尺寸','暂不推荐','768通道直接使用约3775万参数，且与MSRA上下文增强重叠；当前没有膨胀率瓶颈证据。'),
'031':('沿高平均后四组宽向DWConv/GN门控','空间图→同尺寸','暂不推荐','与当前项目SMSA宽轴分支核心机制高度重叠，不能作为独立新方向。'),
'032':('沿宽平均后四组高向DWConv/GN门控','空间图→同尺寸','暂不推荐','与当前项目SMSA高轴分支核心机制高度重叠，不能作为独立新方向。'),
'033':('四向非对称padding及条带卷积','空间图→卷积图','条件参考','需输出通道可被4整除等条件；方向假设未被当前疾病错误证明，不应泛化为有效小病灶增强。'),
'034':('单输入空间/傅里叶分支用同一门控求和','单个空间图→单个空间图','暂不推荐','不是CFP/OCT双模态融合；同一g同时乘两个分支，等价g*(spatial+frequency)，无二者可靠性竞争。'),
'035':('固定四象限共享通道/空间注意力','H/W>=2空间图→同尺寸','条件参考','固定分区并非病灶定位；与已有空间注意力重叠，不能称为新增类别证据。'),
'036':('平滑/细节/边缘/背景四分支竞争残差','空间图→同尺寸','条件参考','未真正做FFT/DWT；所谓频率是低通代理，不能据名称认定解决频域缺陷；scale=.1非恒等。'),
'037':('局部/中尺度/池化代理上下文竞争','单空间图→同尺寸','条件参考','router选择尺度而非模态/疾病可靠性；固定proxy_size=16需重新核查，scale=.1非恒等。'),
'038':('局部max-mean、弱边缘和背景相减','单空间图→同尺寸','条件参考','峰值不是已证明的病灶，背景相减可能删去有效层结构；与已失败max读出假设有风险重叠。'),
'039':('真实频率半径掩码与空间差分融合','单空间图→同尺寸','条件参考','可作频域/边缘实现参考；roll引入周期边界，scale=.1非恒等，未证明当前错误由高频丢失导致。'),
'040':('池化低频代理、roll差分和形态学梯度','单空间图→同尺寸','条件参考','haar_like不是真正可逆Haar变换；非负边缘sigmoid门控>=.5，不是疾病置信度。'),
'041':('有界偏移grid_sample与差异置信混合','单空间图→同尺寸','条件参考','confidence衡量采样前后差异，不是疾病正确率；同患者模态冲突并非该接口的输入任务。'),
'042':('unfold动态核加纹理平衡和门控','单空间图→同尺寸','条件参考','通道乘k²的展开带来内存开销；没有证据认定纹理重构是当前缺失信息，scale=.1非恒等。'),
'043':('无类别标签原型注意力加边缘门控','单空间图→同尺寸','条件参考','8个原型无疾病绑定；reliability=sigmoid(mean(abs(edge)))>=.5，不是类别条件正确性；不能直接解决融合可靠性。'),
'044':('共享卷积多级细化后gamma残差','单空间图→同尺寸','条件参考','gamma初始0提供数学上的恒等入口，但BN统计和后续负迁移仍需核验；恒等初始化不等于有效模块。'),
'045':('多阶非线性响应加编码解码残差','单空间图→同尺寸','条件参考','零增益只保护初始输出；F.batch_norm固定training=True使eval也依赖当前批次，不能直接用于冻结可复核路径。'),
'046':('横/纵/局部/上下文四分支逐通道竞争','单空间图→同尺寸','条件参考','与MSRA方向多尺度高度重叠；没有明确缺失尺度证据；不是边界分类保护机制。'),
'047':('DWT/IDWT加未定义子带处理占位','空间图→子带及重建二元组','原实现阻断','forward调用self.subband_model但从未定义，按包内代码不能直接运行；注释称不执行却实际执行。'),
'048':('PixelShuffle上采样再PixelUnshuffle重组','空间图→同尺寸','条件参考','内部放大到4倍高宽，不是新增成像细节；768通道代价较高，不适合当低成本输出修补。')}
assert len(reviews)==49
inventory=[]
for f in sorted(SRC.glob('*.py')):
    ident=f.name[:3];tree=ast.parse(f.read_text(encoding='utf-8-sig'));mechanism,shape,status,reason=reviews[ident]
    imports='; '.join(ast.unparse(n) for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom)))
    forwards=[f'{c.name}.forward:{m.lineno}' for c in tree.body if isinstance(c,ast.ClassDef) for m in c.body if isinstance(m,ast.FunctionDef) and m.name=='forward']
    inventory.append(dict(ID=ident,file=f.name,mechanism=mechanism,input_output=shape,decision=status,reason=reason,
        source_forward_lines='; '.join(forwards),imports=imports,syntax='PASS',module_runtime='NOT_RUN',EI_runtime='NOT_RUN',
        original_paper_provenance='NOT_PROVIDED_IN_ARCHIVE',SHA256=sha(f)))
table('49个模块逐项筛选.csv',inventory)

# Independent mathematical checks, not execution/import of archive classes.
rng=np.random.default_rng(0);x=rng.normal(size=(1,3,8,8));a=np.array([.4,-.2,1.7])[None,:,None,None]
left=np.abs(np.fft.ifft2(np.fft.fft2(x)*a));right=np.abs(a*x)
fft_error=float(np.max(np.abs(left-right)));assert fft_error<1e-12
relu=lambda t:max(t,0.)
unfolded=relu(relu(-2)+relu(1));folded=relu(-2+1);assert unfolded!=folded
proofs=dict(scope='independent NumPy/scalar algebra only; no supplied module execution',
    module024_frequency_independent_weight_cancels_fft_max_error=fft_error,
    module008_nonlinear_fold_counterexample=dict(branch_a=-2,branch_b=1,unfolded=unfolded,folded=folded),
    module043_gate_lower_bound=0.5,reason043='mean(abs(edge)) >= 0; sigmoid is monotone',
    module023_single_token='softmax of a length-one row is exactly one, so output is V(K) independently of Q',
    module009_gradient_path='comparison produces bool masks; group normalization parameters reach outputs only through these nondifferentiable masks; no straight-through surrogate present')
save('独立数学核验.json',proofs)

risks=[
 dict(ID='008',lines='27-31,46-54,56-93',risk='部署折叠不等价',evidence='训练分支内部含ReLU；折叠仅合并Conv和BN；标量反例1 != 0。',confidence='STATIC_AND_ALGEBRA_CONFIRMED'),
 dict(ID='009',lines='61-75',risk='门控参数输出路径不可微',evidence='group_norm参数仅影响>=/<比较；最终仅bool_mask*x，无可微门控路径；同时scale.sum分母无保护。',confidence='STATIC_CONFIRMED_NO_RUNTIME_BACKWARD'),
 dict(ID='010',lines='50-56,58-84',risk='没有实际位置索引',evidence='sin/cos Parameter形状1x1x1x1，所有位置相同，不产生位置依赖旋转。',confidence='STATIC_CONFIRMED'),
 dict(ID='013',lines='21-29',risk='空间注意力退化为通道常量',evidence='var后形状B,C,1,1，再广播回所有位置；不能代表逐Patch空间差异。',confidence='STATIC_CONFIRMED'),
 dict(ID='015',lines='25-56',risk='全1频率初始化仍改变基线',evidence='逆变换约回到x，forward又加res，初始约2x。',confidence='STATIC_ALGEBRA_NO_MODULE_RUNTIME'),
 dict(ID='023',lines='20-39',risk='单CLS伪造1x1后查询失效',evidence='注意力矩阵1x1，softmax恒1，输出只取V(K)。',confidence='STATIC_ALGEBRA'),
 dict(ID='024',lines='36-44',risk='频率变换可约去',evidence='实通道权重与频率位置无关，输出等价abs(weight*features)，独立FFT公式误差<1e-12。',confidence='STATIC_AND_ALGEBRA_CONFIRMED'),
 dict(ID='034',lines='81-108',risk='双重融合并非双模态可靠性融合',evidence='只有一个输入；同一gate同时乘空间和频率分支，等价gate*(a+b)。',confidence='STATIC_CONFIRMED'),
 dict(ID='040',lines='78-98',risk='Haar名称与真实变换不同',evidence='使用均值池化上采样和roll差分，没有标准Haar四滤波器或逆变换。',confidence='STATIC_CONFIRMED'),
 dict(ID='041',lines='115-124',risk='采样差异置信不等于疾病可靠性',evidence='confidence=exp(-clamp(avg(abs(sampled-f)),0,6))，不输入疾病类别或正确性监督。',confidence='STATIC_CONFIRMED'),
 dict(ID='043',lines='70,82-107,117-124',risk='原型和可靠性不具有疾病语义保证',evidence='自由原型与单空间图余弦匹配；边缘绝对值门控>=.5；没有类绑定和病例正确性目标。',confidence='STATIC_CONFIRMED'),
 dict(ID='045',lines='88-98',risk='eval仍使用当前批统计',evidence='函数式batch_norm显式training=True且running_mean/var=None，模块eval不能关闭它。',confidence='STATIC_CONFIRMED'),
 dict(ID='047',lines='281-300',risk='明确缺失属性',evidence='构造函数只定义dwt/idwt，forward调用未定义的self.subband_model。',confidence='STATIC_CONFIRMED')]
table('关键代码风险.csv',risks)

core=[R/'nets/ei_fusion.py',R/'nets/base_net.py',R/'nets/processor.py',R/'reproduction/smsa_patch_adapter.py',
      R/'reproduction/ei_correction_calibration_protocol_20261118/configs/EI.json',
      R/'reproduction/ei_calibration_error_repairability_20261118/summary.json',
      R/'reproduction/ei_calibration_error_repairability_20261118/校准错误可修正空间审查报告.md',
      R/'reproduction/ei_full_cls_train390_readout_20261118/fit_completed.json']
lock=read(R/'reproduction/ei_correction_calibration_protocol_20261118/execution_lock.json')
for q in core[:4]:assert sha(q)==lock['source_SHA256'][str(q.relative_to(R)).replace('\\','/')]
table('EI输入来源哈希.csv',[dict(path=str(q),SHA256=sha(q)) for q in core])

# Layer-definition estimates only, not instantiated parameter/memory measurements.
C=768;hidden=C//4;K=8;heads=8;P=4
estimates=[dict(ID='006',assumption='Aggregation embedding_dims=768',parameter_formula='2*C+1',estimated_parameters=2*C+1),
 dict(ID='011',assumption='any valid spatial map H*W>1',parameter_formula='0',estimated_parameters=0),
 dict(ID='020',assumption='channels=768, patch_size=4 (illustration, not selected experiment)',parameter_formula='C*P*(P//2+1)',estimated_parameters=C*P*(P//2+1)),
 dict(ID='023',assumption='embed_dim=768',parameter_formula='3*(C*C+C)',estimated_parameters=3*(C*C+C)),
 dict(ID='027',assumption='dim=768,heads=8,bias=False',parameter_formula='4*C*C+29*C+heads',estimated_parameters=4*C*C+29*C+heads),
 dict(ID='030',assumption='in_c=768',parameter_formula='64*C*C+8*C',estimated_parameters=64*C*C+8*C),
 dict(ID='043',assumption='channels=768,reduction=4,prototypes=8; single module',parameter_formula='2*C*h+2*h*h+15*h+C+K*h+1',estimated_parameters=2*C*hidden+2*hidden*hidden+15*hidden+C+K*hidden+1)]
# For 043, GN affine: reduce 2h and depthwise boundary 2h; q and memory bias 2h; boundary DW weights9h ->15h.
table('参数量静态估算.csv',[dict(**r,status='ESTIMATE_FROM_LAYER_DEFINITIONS_NOT_INSTANTIATED') for r in estimates])
assert estimates[-1]['estimated_parameters']==373825
web=[dict(name='SimAM',url='https://github.com/ZjjConan/SimAM',status='VERIFIED_AUTHOR_REPOSITORY_AND_README_FORMULA',relevance='011 matches the published variance-deviation weighting formula'),
     dict(name='RepVGG',url='https://github.com/DingXiaoH/RepVGG',status='VERIFIED_AUTHOR_REPOSITORY',relevance='008 uses the name but its nonlinear pre-fusion branches invalidate a direct linear fold'),
     dict(name='CBAM author repository attempt',url='https://github.com/Jongchan/attention',status='NOT_VERIFIED_TOOL_RETURNED_404',relevance='035 attribution cannot be marked verified from this access attempt')]
save('公开来源核查.json',web)

def link(ident,line):
    f=next(SRC.glob(ident+' *.py'))
    return f'[{ident} 源码](<{f.as_posix()}:{line}>)'
decision='''**结论：有工程上可借鉴的组件，但没有一个已满足“针对当前EI已确认瓶颈、值得立即训练”的条件。当前不推荐从这49项中直接选一个作为第三创新模块。**'''
report=f'''# 二创.zip模块可用性与EI适配审查

## Material Passport

2026-11-18；静态源码与独立代数核验；完成并停止。压缩包SHA256：`7be3d4adb03c0c68980b4a30d8afcba6a6fb91a4e7cdfa061f4197ac210369ad`。只将49个Python源文件逐字节复制到本独立目录用于查看，未导入、执行任一包内脚本、__main__或模块构造器；未训练、反向传播、安装依赖、使用服务器、运行EI或读取Test。

{decision}

## 1. 包内到底是什么

51个ZIP条目中有2个目录、49个.py文件，合计253593字节。全部通过Python AST语法解析；这不等于可运行或有效。包内没有README、训练配置、评价结果、论文PDF、论文参考清单或独立LICENSE文件；大量说明指向视频讲解。它是局部代码片段集合，不是49个已复核的完整论文方法。不能根据文件名或“微创新、代码无误”的打印文本认定方法原创或实现正确。

## 2. 与当前真正问题的对应关系

目前两类证据：20条校准错误中5条至少一路分类正确但融合丢失；15条两路都错，其中12条有共同错误竞争类压过CFP及全部OCT分数。当前完整CLS线性读出净增1条，却损害dry/wet召回，未通过保护条件。

本包大多数模块处理**一个空间特征图**，旨在改变边缘、纹理或多尺度响应。它们没有直接读取两路四类logits和原路由，不会自动估计CFP/OCT分类可靠性，也没有识别PCV/wet冲突、保护正确病例的训练目标。空间增强可能将来有用，但没有证据表明当前共同错误就是高频、边缘或尺度不足，不能用这个包跳过问题证明。

## 3. 最容易误判为适用的候选

|文件|真实运算|EI适配与判定|
|---|---|---|
|043 原型记忆与边界可靠性|单空间图查询8个自由原型；用边缘强度混合局部与记忆|可借鉴原型读取；不是疾病原型或模态可靠性，不直接接入|
|041 置信校正采样|单空间图预测偏移，grid_sample，再用采样前后差异混合|置信是重采样一致性，不是分类正确性，不解决当前分支选择问题|
|027 多头交叉注意力|跨模态Q/K归一化后进行通道注意力，输出一个空间图|属于特征交互；不等于logit校准，并与INT已有交互职责重叠|
|023 单头交叉注意力|两个空间序列间的QK/V注意力|需要真实Patch；将CLS做1x1时注意力退化成只输出V(K)|
|037/046 多尺度竞争与方向增强|竞争的是尺度/方向分支|不是模态或疾病可靠性；与既有MSRA方向多尺度重叠|
|039 频域边界融合|真实FFT半径高频掩码与空间差分融合|可作频率实现参考；当前未证PCV/wet错误源于高频丢失，暂不训练|
|034 双重融合|同一图的空间与傅里叶分支，同一个gate同时乘两者|不是CFP/OCT可靠性融合；实为gate*(spatial+frequency)|

043的关键证据在{link('043',70)}及117—124行：原型只是自由Parameter，没有疾病类别绑定。`reliability=sigmoid(mean(abs(edge)))`的输入非负，所以可靠性至少0.5，不可能覆盖全范围低可靠状态；更没有病例正确性标签或跨模态比较。它不能被直接改名为“类别条件可靠性模块”。原型通道与图像特征相似，不证明疾病证据正确。

041在{link('041',115)}将`abs(sampled-f)`做平滑、截断后取exp(-difference)。即便采样前后非常一致，原来特征也可能判错；因此该confidence不能当疾病可靠性概率。

027的注意力矩阵实际为`[B,heads,C/heads,C/heads]`，不是`[B,heads,HW,HW]`；Q/K归一化只作用特征相关性，不能据此宣称解决最终分支logits尺度差异。

## 4. 可借鉴的工具与已重叠方法

- **006：残差缩放工具。** 参数少，能够控制改动幅度；初始1e-5不是严格零，不能保证逐值保留基线，更不能保证训练后保护正确病例。
- **020：分块频率滤波工具。** 有真实逐频率权重，数学上全1初始化近似恒等；这只是滤波实现。必须先证明需要频率信息，而且H/W须可被块尺寸整除。
- **011：无参数空间加权参照。** 公式与作者公开的[SimAM](https://github.com/ZjjConan/SimAM)主公式一致，是已有方法，不能改名视作新创新。H*W=1会除零，不能用于伪造空间的CLS输入。
- **031/032：不作为新方向。** 它们分别对一个空间轴求均值、通道分四组、使用3/5/7/9深度卷积和GroupNorm门控，与本地`reproduction/smsa_patch_adapter.py`的SMSA两轴核心机制高度重叠。不同文件、不同名字不构成新问题或新机制。

035的固定四象限通道/空间注意力只能按源码描述；本次作者仓库访问返回404，未把其作者代码来源记为核验通过。

## 5. 直接影响可用性的代码问题

1. **047 明确缺失属性。** {link('047',281)}构造函数只设置dwt、idwt，299—300行却调用`self.subband_model`。没有定义，也没有外部赋值入口；按包内原样不能直接前向。注释称子带逻辑不执行，实际未注释，必须以代码为准。
2. **009 门控不可按现有路径学习。** {link('009',61)}使用scale/sum(scale)，没有零分母保护；67—72行只把info_scores变成布尔掩码再乘x，门控归一化参数没有可微输出路径。没有straight-through或其他替代损失，不能认定它是端到端可训练可靠性门控。输出还是两个图，不是单一可直接替换的张量。
3. **008 重参数化不等价。** {link('008',27)}的ConvNormLayer内部总有ReLU，即使act=None也一样。部署转换只合并Conv/BN，却丢了分支非线性。独立标量反例：a=-2,b=1时，ReLU(ReLU(a)+ReLU(b))=1，ReLU(a+b)=0。不能把这种转换称为等价部署。[RepVGG作者仓库](https://github.com/DingXiaoH/RepVGG)可作原方法参照，但本包实现需单独审查。
4. **024 傅里叶可约去。** {link('024',36)}的实通道权重在所有频率位置相同，`abs(IFFT(a*FFT(f)))=abs(a*f)`。独立NumPy核验最大误差{fft_error:.3g}；它不提供频率选择，不能包装成高低频辨别模块。
5. **013 没有空间差异权重。** var后只剩[B,C,1,1]，后续始终广播，且公式易近饱和；与011离均差逐位置权重不同。
6. **015 初始约为2x。** 频率权重为1使逆变换约回原输入，再加res使输出约翻倍，不保留基线。
7. **045 eval仍依赖当前批次。** {link('045',88)}的函数式batch_norm固定training=True、无运行统计。整体eval不能消除此行为。零残差增益只在初始且内部有限时保护输出，不能消除后续批次依赖。
8. **040 只是Haar类代理。** 平均池化/上采样/roll差分不是标准可逆Haar四滤波器，不能直接宣称完整DWT/IDWT机制。

这些是静态计算图、形状或独立代数证据；未执行包内反向传播，也没有把未运行的模块标成实测失败。详见关键代码风险.csv。

## 6. 与当前EI真实接口的适配

原EI第二阶段经最后Transformer和norm后取CLS，Linear(768,4)产生分支分数；路由输入两路CLS，输出两个Softmax权重，所有类别共享这两个权重。最终是两路原始logits加权。源码为`nets/ei_fusion.py:100-130`。

当前缓存的`[B,768]` CLS没有H/W维，不能直接reshape成`[B,768,32,32]`；那需要1024倍元素。把它变为1x1虽能凑接口，也会让方差、边缘、空间卷积和注意力机制退化或无定义。**源码支持768通道，不等于已有CLS缓存可直接使用。**

项目既有MSRA接入代码确认第二阶段空间Patch有1024个、768维，源于448输入与14像素Patch；空间模块只能使用这些真实Patch，CLS/register/INT另行保留。该接入代码可用于理解接口，当前新390模型本身没有挂MSRA。

若要保留原CLS分类头，空间增强应放在仍有Transformer能把Patch变化传到CLS的位置，例如已核实的最后一个block之前。**在最后CLS已经形成后只修改Patch，再仍取原CLS分类，会对最终分类没有作用。** 因此此类候选不能仅靠当前390/97 postnorm CLS缓存完成，需要新的真实Patch接口与重新计算后续依赖，不能冒用旧610上游Patch缓存。

双输入模块021/023/027通常输出一个空间图，原INT路径是双向提示分别注入两路骨干，不是一个可直接替换的共同空间图；复制结果到两路或拼接后改头均改变原架构语义。CFP和OCT同样32x32不代表解剖位置已配准。

梯度也不能跳过：`ei_fusion.py:124`的route_feature.detach及129行out_scores.detach使原最终融合损失不直接训练上游新空间模块；原辅助分支损失有另外路径。若以后只允许最终融合损失训练，需独立审查可微训练读出，而不是直接删除detach。当前训练/导出缓存里的inference_mode也不能拿来训练新增空间模块。

## 7. 参数与资源：先不要把“即插即用”当轻量

本次没有实例化模块。参数表全部为按层定义的**静态估算**，不是运行统计，也不是正式配置；显存、耗时、训练收益NOT_RUN/UNKNOWN。

例如768通道直接使用：023约177万参数；027设8头约238万；030约3775万。043在reduction=4、8个原型时单块约373825参数；006约1537。020在示例块大小4时9216参数。若两模态分别使用，还要分别核算，而不是把单块数字当全模型新增量。

包内002要求pytorch_wavelets，028要求torch_dct，047要求pywt，029要求torchvision deform_conv2d；015/020/027要求einops。已有环境是否安装及BF16兼容性本轮未运行核实，未安装任何新包。

## 8. 最终筛选结论与停止

**代码工具可参考，针对当前瓶颈的训练候选为0。** 最像当前任务的043和041在实际实现上都没有解决病例级、类别级分类可靠性；031/032与已尝试空间机制重叠；大多数其他模块把问题转成未经证实的纹理/边缘/尺度不足。

不能说这些模块在EI上永远无效；只能说尚无充分理由投入一次新模块训练。若未来证明确有频域或边缘信息不足，020/039等工具可以重新进入有针对性的接口评审；当前不基于文件名批准它们。

当前5条融合失误暴露的是类别logit证据强弱与原路由权重共同作用，包内没有直接的分支分数校准、类别冲突监督或正确决策保护实现。用一个空间增强模块替代这个问题，会重复此前“先加模块、再找解释”的路线。

已交付全部49项筛选、关键代码风险、静态参数估算、独立数学检查、公开来源核查、源码和输入哈希。没有读取新的预测或筛查更多评价样本；本轮至此停止。
'''
write('二创模块与EI适配审查报告.md',report)
save('execution_log.json',dict(status='COMPLETE_STATIC_AUDIT_STOPPED',archive_path='D:/BaiduNetdiskDownload/二创.zip',
    files_read=[str(q) for q in SRC.glob('*.py')]+[str(q) for q in core],module_files=49,AST_syntax_pass=49,
    supplied_module_import=False,supplied_module_execution=False,original_EI_execution=False,original_parameter_updates=False,
    gradient_execution=False,server_access=False,GPU=False,Test=False,new_dependency_installed=False,
    independent_algebra_checks=True,web_sources=web,eligible_immediate_training_candidates=0,
    limits=['runtime shape/dtype/gradient checks NOT_RUN','no classifier performance claims','spatial-deficit hypothesis unproven']))
assert sha(Path('D:/BaiduNetdiskDownload/二创.zip'))==read(H/'source_manifest.json')['archive_SHA256']
hashes=[]
for q in sorted(H.rglob('*')):
    if q.is_file() and q.name!='SHA256SUMS.txt':hashes.append(f'{sha(q)}  {q.relative_to(H)}')
for q in core:hashes.append(f'{sha(q)}  {q}')
write('SHA256SUMS.txt','\n'.join(hashes)+'\n')
print(json.dumps(dict(status='COMPLETE_STATIC_AUDIT_STOPPED',reviewed=49,syntax_pass=49,training_candidates=0,report=str(H/'二创模块与EI适配审查报告.md')),ensure_ascii=True))

if __name__=='__main__':pass
