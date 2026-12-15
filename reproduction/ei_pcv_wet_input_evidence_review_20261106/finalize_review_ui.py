"""Repair only review UI in a new subdirectory; preserve all prepared data."""
from pathlib import Path
import hashlib,importlib.util,json,re,subprocess
BASE=Path(__file__).resolve().parent;DATA=BASE/'verified_pack_v3';OUT=DATA/'review_ui'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    OUT.mkdir(exist_ok=False)
    spec=importlib.util.spec_from_file_location('previous_builder',BASE/'build_review_pack_v3.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    # The former Python template interpreted JS CRLF escapes as actual line
    # breaks inside string literals. Keep failed UI and emit new corrected UI.
    assert m.PAGE.count("'\r\n'")==2
    m.PAGE=m.PAGE.replace("'\r\n'","'\\r\\n'")
    m.H=OUT
    for filename,is_unblinded in [('blind_cases.json',False),('unblinded_cases.json',True)]:
        cases=json.loads((DATA/filename).read_text(encoding='utf-8'))
        for c in cases:
            for im in c['images']:
                im['source']='../'+im['source'];im['preview']='../'+im['preview']
        target='unblinded_review.html' if is_unblinded else 'blind_review.html'
        m.page(target,cases,is_unblinded)
        script=re.search(r'<script>([\s\S]*)</script>',(OUT/target).read_text(encoding='utf-8')).group(1)
        js=OUT/(target+'.js');js.write_text(script,encoding='utf-8')
        r=subprocess.run(['node','--check',str(js)],capture_output=True,text=True)
        assert r.returncode==0,r.stderr
    m.textfile('index.html','''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>训练图像证据审阅</title><style>body{font:18px/1.8 system-ui,"Microsoft YaHei";max-width:850px;margin:60px auto;padding:20px;color:#172332}a{display:block;padding:18px;margin:18px 0;background:#edf3f8;border:1px solid #cad7e3;border-radius:8px;color:#174b78;text-decoration:none}small{color:#536171}</style><h1>训练图像证据审阅</h1><p>47条PCV↔wet误判＋47条匹配正确记录；246张源图像。尚未完成眼科判读。</p><a href="blind_review.html">① 先看图：隐藏标签、模型分数和误判分组</a><a href="unblinded_review.html">② 导出初评记录后，再查看标注和模型信息</a><small>建议由具备眼科判读能力的人员填写。无法判断保留UNKNOWN；原始标签不会自动修改。图像和意见只在本地使用。</small></html>''')
    m.save('ui_preparation_check.json',dict(authoritative_UI=str(OUT),data_source=str(DATA),
        javascript_syntax='PASS for both pages using node--check',
        repair='Original templateCRLF string quoting fixed in new review_ui directory; original pages preserved; no source image, cached score or review data changed',
        clinical_reviews=0,expert_status='NOT_REVIEWED'))
    print(json.dumps(dict(UI=str(OUT/'index.html'),scripts_syntax_pass=True),ensure_ascii=False))

if __name__=='__main__':main()
