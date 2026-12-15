from pathlib import Path
import json,hashlib
from docx import Document
from docx.oxml.ns import qn
from docx.shared import RGBColor
H=Path(__file__).resolve().parent
p=H/'EI整体方案与第三模块阶段总结.docx';doc=Document(p)
for name in ['Title','Subtitle']:
 st=doc.styles[name]
 for e in list(st.element.xpath('./w:pPr/w:pBdr')):e.getparent().remove(e)
 for e in list(st.element.xpath('./w:pPr/w:numPr')):e.getparent().remove(e)
 for e in list(st.element.xpath('./w:rPr/w:u')):e.getparent().remove(e)
 st.font.underline=False
doc.styles['Subtitle'].font.italic=False
for st in doc.styles:
 for rf in st.element.xpath('./w:rPr/w:rFonts'):
  for key in list(rf.attrib):
   if 'Theme' in key or key.endswith('cstheme'):del rf.attrib[key]
for para in doc.paragraphs:
 if para.style.name=='Title':
  for e in list(para._p.xpath('./w:pPr/w:pBdr')):e.getparent().remove(e)
  for r in para.runs:r.font.underline=False;r.font.color.rgb=RGBColor(0,0,0)
doc.save(p)
sources=json.loads((H/'source_manifest.json').read_text(encoding='utf-8'))
for rel in ['ei_patch_max_direction_diagnostic_20261109/读出方向与最大响应机制诊断报告.md','tmf_correctness_objective_control_20261105/正确性监督单因素对照报告.md']:
 f=H.parent/rel;sources[str(f.resolve())]=hashlib.sha256(f.read_bytes()).hexdigest()
(H/'source_manifest.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2),encoding='utf-8')
with (H/'polish_receipt.json').open('x',encoding='utf-8') as f:json.dump({'removed_inherited_title_blue_rule':True,'removed_theme_font_overrides':True,'numerical_content_changed':False},f,indent=2)
print('Title inherited rule removed; fonts explicit; contents preserved')
