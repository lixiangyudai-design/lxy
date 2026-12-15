from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from docx import Document
from docx.oxml import OxmlElement
from docx.text.paragraph import Paragraph
import zipfile,os
H=Path(__file__).resolve().parent;p=H/'EI整体方案与第三模块阶段总结.docx'
doc=Document(p)
anchor=next(x for x in doc.paragraphs if x.text=='数据与评价范围')
el=OxmlElement('w:p');anchor._p.addnext(el);pp=Paragraph(el,anchor._parent);pp.style=doc.styles['Normal']
pp.add_run('CFP指彩色眼底照相，OCT指光学相干断层扫描。AMD为年龄相关性黄斑变性，dry与wet分别为干性与湿性；PCV为息肉状脉络膜血管病变。')
doc.save(p)
im=Image.new('RGB',(1500,330),'white');d=ImageDraw.Draw(im);font=ImageFont.truetype('C:/Windows/Fonts/simhei.ttf',30);f2=ImageFont.truetype('C:/Windows/Fonts/simsun.ttc',28);fc=ImageFont.truetype('C:/Windows/Fonts/simsun.ttc',25)
boxes=[(15,35,290,245),(355,35,680,245),(745,35,1100,245),(1165,35,1485,245)]
texts=[['配对输入','CFP与K张OCT'],['原EI与模块一','第一阶段与INT','第二阶段与MSRA'],['模块二','OCT特征均值聚合','逐图类别分数稳健修正'],['原融合路径','两模态类别分数','原路由与Softmax']]
for box,ls in zip(boxes,texts):
 d.rounded_rectangle(box,radius=12,outline='#657789',width=2,fill='#F5F8FA')
 for j,t in enumerate(ls):
  f=font if j==0 else f2;b=d.textbbox((0,0),t,font=f);assert b[2]-b[0]<box[2]-box[0]-12
  d.text(((box[0]+box[2]-(b[2]-b[0]))/2,66+j*53),t,font=f,fill='black')
for a,b in zip(boxes,boxes[1:]):
 x=a[2]+6;y=140;end=b[0]-8;d.line((x,y,end,y),fill='#45586B',width=4);d.polygon([(end,y),(end-13,y-8),(end-13,y+8)],fill='#45586B')
d.text((76,285),'第一阶段沿原选图策略  第二阶段使用该记录全部OCT',font=fc,fill='black')
im.save(H/'scheme_flow.png')
tmp=H/'docx_media_update.tmp'
with zipfile.ZipFile(p) as z,zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as w:
 names=[n for n in z.namelist() if n.startswith('word/media/')];assert names==['word/media/image1.png']
 for info in z.infolist():w.writestr(info,(H/'scheme_flow.png').read_bytes() if info.filename==names[0] else z.read(info.filename))
os.replace(tmp,p)
print('Acronyms defined and diagram labels enlarged')
