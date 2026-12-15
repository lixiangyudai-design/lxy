"""Local train-only image evidence pack. No model inference or clinical diagnosis."""
from pathlib import Path
import csv,hashlib,html,importlib.util,json,shutil,sys,time,traceback
from collections import Counter,defaultdict
from datetime import datetime,timezone,timedelta
import numpy as np
import cv2
from PIL import Image,ImageDraw,ImageFont

BASE=Path(__file__).resolve().parent;H=BASE/'verified_pack_v3';ROOT=BASE.parent.parent
IMAGE_ROOT=Path('D:/桌面文件/复现实验/数据集/mmc-amd-images/mmc-amd/ImageData')
CLASSES=['no_amd','dry_amd','pcv','wet_amd'];START=time.monotonic();READS={}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):READS[str(p)]=sha(p);return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def arr(p):
    READS[str(p)]=sha(p)
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,obj):
    with (H/n).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def textfile(n,s):
    with (H/n).open('x',encoding='utf-8') as f:f.write(s)
def table(n,rows):
    with (H/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def probability(z):
    z=np.asarray(z,dtype=np.float64);e=np.exp(z-z.max(axis=-1,keepdims=True));return e/e.sum(axis=-1,keepdims=True)
def paths(rid):
    pair=rid.split(',');assert len(pair)==2
    a=sorted(pair[0].split(' '));b=sorted(pair[1].split(' '));assert a and b
    a=a[:1] # Original deterministic eval selects sorted-first CFP, including multi-CFP records.
    for p in a+b:
        assert p and not Path(p).is_absolute() and '..' not in Path(p).parts
        assert p.split('/')[0] in ['cfp-448x448','oct']
    return a+b

PAGE='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__</title>
<style>*{box-sizing:border-box}body{font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif;color:#172332;margin:0;background:#f3f6fa}header{background:white;border-bottom:1px solid #cdd5df;padding:16px 4vw;position:sticky;top:0;z-index:5}h1{font-size:22px;margin:0 0 7px}.muted{color:#536171;font-size:14px}button,select,input,textarea{font:inherit;border:1px solid #aebdcd;border-radius:5px;padding:7px;background:white}button{cursor:pointer}button.primary{background:#174b78;color:white;border-color:#174b78}.tools{display:flex;gap:9px;flex-wrap:wrap;align-items:center;margin-top:10px}main{max-width:1500px;margin:20px auto;padding:0 20px}.card{background:white;padding:20px;border:1px solid #d6dfe8;border-radius:9px;margin-bottom:16px}.images{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px}figure{margin:0;border:1px solid #d5dde5;padding:9px;background:#fcfcfc}figure img{width:100%;height:290px;object-fit:contain;background:#111}figcaption{font-size:14px;margin-bottom:5px}a{color:#18578c}.form{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:12px}label{display:flex;flex-direction:column;gap:4px}textarea{width:100%;min-height:82px}.wide{grid-column:1/-1}table{border-collapse:collapse;width:100%;font-size:14px;margin:10px 0}td,th{border:1px solid #cbd5df;padding:7px;text-align:left}th{background:#edf2f7}.badge{padding:3px 8px;border-radius:5px;background:#eef3f8}details{margin-top:12px}#saved{font-size:13px;color:#315c45}@media print{header{position:static}.tools,.form,#saved{display:none}figure img{height:200px}}</style>
<header><h1>__TITLE__</h1><div class="muted">__NOTE__</div><div class="tools"><button onclick="go(-1)">上一例</button><select id="chooser" onchange="position=+this.value;render()"></select><button onclick="go(1)">下一例</button><span id="count"></span><button class="primary" onclick="exportData('json')">导出审阅JSON</button><button onclick="exportData('csv')">导出审阅CSV</button><span id="saved"></span></div></header>
<main><section id="content"></section></main><script>
const cases=__DATA__,phase=__PHASE__,key='EI_input_evidence_20261106_'+phase;let position=0,answers={};try{answers=JSON.parse(localStorage.getItem(key)||'{}')}catch(e){}
const categories=['UNKNOWN','no_amd','dry_amd','pcv','wet_amd','UNDETERMINED'];const fields=[
 ['reviewer_code','审阅人员代号','text'],['review_status','审阅状态',['NOT_REVIEWED','REVIEWED']],
 ['image_judgement','仅凭所示图像的判断',categories],['judgement_confidence','判断把握',['UNKNOWN','LOW','MEDIUM','HIGH']],
 ['distinguishing_evidence_visible','区分类别的影像依据是否可见',['UNKNOWN','YES','NO','UNCERTAIN']],
 ['image_coverage_sufficient','所示候选是否足以判断',['UNKNOWN','YES','NO','UNCERTAIN']],
 ['additional_exam_needed','是否需要更多图像或其他检查',['UNKNOWN','YES','NO','UNCERTAIN']],
 ['square_preview_effect','448方形预览对判读的影响',['UNKNOWN','NO_OBVIOUS_CHANGE','LESS_CLEAR','MORE_CLEAR','UNDETERMINED']],
 ['evidence_image_and_location','依据所在图号、位置及所见描述','textarea'],['missing_information','不足之处或所需补充信息','textarea'],['other_notes','其他说明','textarea']];
function esc(s){return String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function defaults(id){return Object.fromEntries(fields.map(f=>[f[0],Array.isArray(f[2])?f[2][0]:'']))}
function get(id){return {...defaults(id),...(answers[id]||{})}}
function go(d){position=Math.max(0,Math.min(cases.length-1,position+d));render();window.scrollTo(0,0)}
function update(name,value){const id=cases[position].case_id;answers[id]={...get(id),[name]:value};try{localStorage.setItem(key,JSON.stringify(answers));document.getElementById('saved').textContent='已保存于本机浏览器；请另行导出备份'}catch(e){document.getElementById('saved').textContent='浏览器未允许本地保存，请及时导出'}}
function render(){const c=cases[position],a=get(c.case_id);document.getElementById('chooser').value=position;document.getElementById('count').textContent=(position+1)+' / '+cases.length;
 let out='<div class="card"><h2>'+esc(c.case_id)+'</h2><p class="muted">CFP 1张；OCT候选 '+c.OCT_count+' 张。候选编号为排序编号，不表示扫描位置或连续切片次序。</p><div class="images">';
 for(const im of c.images){out+='<figure><figcaption>'+esc(im.caption)+' · 源图 '+im.width+'×'+im.height+'</figcaption><a href="'+esc(im.source)+'" target="_blank"><img loading="lazy" src="'+esc(im.source)+'" alt="'+esc(c.case_id+' '+im.caption)+'"></a><div><a href="'+esc(im.source)+'" target="_blank">打开源图</a>　<a href="'+esc(im.preview)+'" target="_blank">打开448方形预览</a></div><details><summary>448方形预览</summary><img loading="lazy" src="'+esc(im.preview)+'" alt="448预览"></details></figure>'}out+='</div></div>';
 if(c.reference){out+='<div class="card"><h3>解盲信息</h3><p>标注类别：<b>'+esc(c.reference.true_class)+'</b>；当前模型：<b>'+esc(c.reference.prediction)+'</b>；抽样类型：'+esc(c.reference.selection_group)+'</p><table><tr><th>经过INT的分支/融合输出</th><th>no_amd</th><th>dry_amd</th><th>pcv</th><th>wet_amd</th></tr>';for(const [k,v] of Object.entries(c.reference.probabilities)){out+='<tr><td>'+esc(k)+'</td>'+v.map(x=>'<td>'+(x*100).toFixed(3)+'%</td>').join('')+'</tr>'}out+='</table><details><summary>正式记录与来源</summary><p style="overflow-wrap:anywhere">'+esc(c.reference.record_id)+'</p><p>'+esc(c.reference.source_split)+'；第一阶段OCT为排序首张，第二阶段使用全部候选并保留稳健读出。</p></details></div>'}
 out+='<div class="card"><h3>审阅记录</h3><div class="form">';for(const f of fields){out+='<label class="'+(f[2]==='textarea'?'wide':'')+'">'+esc(f[1]);if(Array.isArray(f[2])){out+='<select data-field="'+f[0]+'">'+f[2].map(v=>'<option '+(a[f[0]]===v?'selected':'')+'>'+esc(v)+'</option>').join('')+'</select>'}else if(f[2]==='textarea'){out+='<textarea data-field="'+f[0]+'">'+esc(a[f[0]])+'</textarea>'}else{out+='<input data-field="'+f[0]+'" value="'+esc(a[f[0]])+'">'}out+='</label>'}out+='</div><p class="muted">未填写项保留UNKNOWN；未完成审阅请保留NOT_REVIEWED。模型分数不替代影像判读，审阅结果不自动修改原标签。</p></div>';document.getElementById('content').innerHTML=out;document.querySelectorAll('[data-field]').forEach(e=>e.addEventListener('change',()=>update(e.dataset.field,e.value)))}
function exportData(type){const rows=cases.map(c=>({case_id:c.case_id,phase,...get(c.case_id)}));let data,mime;if(type==='json'){data=JSON.stringify({task:'EI_train_input_evidence_20261106',phase,exported:new Date().toISOString(),rows},null,2);mime='application/json'}else{const names=Object.keys(rows[0]);const q=x=>'"'+String(x??'').replace(/"/g,'""')+'"';data='\ufeff'+names.map(q).join(',')+'\r\n'+rows.map(r=>names.map(k=>q(r[k])).join(',')).join('\r\n');mime='text/csv;charset=utf-8'}const url=URL.createObjectURL(new Blob([data],{type:mime}));const link=document.createElement('a');link.href=url;link.download='EI_image_review_'+phase+'.'+type;link.click();setTimeout(()=>URL.revokeObjectURL(url),2000)}
document.getElementById('chooser').innerHTML=cases.map((c,i)=>'<option value="'+i+'">'+esc(c.case_id)+'</option>').join('');render();
</script></html>'''

def page(name,cases,unblind):
    title='训练图像审阅｜解盲版' if unblind else '训练图像审阅｜先看图版'
    note='建议完成并导出先看图记录后，再打开本版核对标注与模型分数。' if unblind else '仅显示训练记录图像；标签、模型分数和误判/正确分组均已隐藏。请先独立判读再导出。'
    data=json.dumps(cases,ensure_ascii=False).replace('</','<\\/')
    out=PAGE.replace('__TITLE__',title).replace('__NOTE__',note).replace('__DATA__',data).replace('__PHASE__',json.dumps('after_reference' if unblind else 'image_only'))
    assert '__DATA__' not in out and '<script src=' not in out
    if not unblind:
        start=out.index(' if(c.reference){');end=out.index('\n out+=',start)
        out=out[:start]+out[end:]
        assert 'record_id' not in out and 'selection_group' not in out and 'probabilities' not in out.replace('c.reference.probabilities','REMOVED') # rendering code contains no actual reference data
    textfile(name,out)

def main():
    save('started.json',dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(),scope='Local train-only case review preparation',training_updates=0,model_forwards=0))
    anno=ROOT/'datasplit/mmc-amd_train_balance/anno.txt';READS[str(anno)]=sha(anno)
    assert sha(anno)=='76588ccbe0ed0bad5f26884b9e1649b36bea35b58913fa4034ccd71922d3c888'
    official={}
    for line in anno.read_text(encoding='utf-8-sig').splitlines():
        rid,label=line.split('\t');assert rid not in official or official[rid]==label;official[rid]=label
    assert len(official)==610
    mapping=read(ROOT/'datasplit/mapping_mmc-amd.json');assert [mapping[k] for k in CLASSES]==[0,1,2,3]
    refpath=ROOT/'reproduction/ei_local_response_probe_20261106/train_baseline_reference.npz'
    assert sha(refpath)=='17eaed7e66efe2ffcdbd564328ea3617219a02be4613fcd83f37b7723f9b0637'
    z=arr(refpath);assert set(z['ids'])==set(official)
    assert all(int(y)==mapping[official[str(r)]] for r,y in zip(z['ids'],z['labels']))
    prior=read(ROOT/'reproduction/ei_oct_multi_instance_zero_train_20261025/candidate_image_manifest.json')
    split=read(ROOT/'reproduction/tmf_relative_ranking_control_20261106/split_locked.json');fit=set(split['fit_indices']);hold=set(split['holdout_indices'])
    assert z['ids'][split['fit_indices']].tolist()==split['fit_ids'] and z['ids'][split['holdout_indices']].tolist()==split['holdout_ids']
    # Current OCT robust branch exactly as the existing fixed readout.
    oct_corrected=[]
    for i in range(610):
        lo,hi=map(int,z['offsets'][i:i+2]);v=z['native_per_view_OCT_logits'][lo:hi].astype(np.float64);e=v-v.mean(1,keepdims=True)
        oct_corrected.append(z['OCT_mean_logits'][i]+(np.median(e,axis=0)-e.mean(0)).astype(np.float32))
    oct_corrected=np.asarray(oct_corrected)
    final=(np.stack([z['CFP_logits'],oct_corrected],1)*z['route'][:,:,None]).sum(1)
    assert np.array_equal(final,z['baseline_logits'])
    pred=final.argmax(1);y=z['labels'];errors=np.flatnonzero(((y==2)&(pred==3))|((y==3)&(pred==2)))
    assert len(errors)==47 and int(((y==2)&(pred==3)).sum())==10 and int(((y==3)&(pred==2)).sum())==37
    assert int((pred==y).sum())==559
    save('review_protocol.json',dict(created=datetime.now(timezone(timedelta(hours=8))).isoformat(),source='Current EI+MSRA+allOCT-mean+centered-median TRAIN610 cache',
        scope='All47 PCV-to-wet or wet-to-PCV training errors plus one matched correct control per error; no val or Test image read',
        selection_rule='All errors included. Controls correct, same true class, sameK if possible; otherwise nearestK. Fixed seed20261106, no replacement. Exclude controls sharing source bytes or decoded pixels with their matched error.',
        display='Random opaque case IDs; blind first hides truth, model prediction and error/control membership. Unblinded page adds existing scores only.',
        preprocessing='Source image is byte-identical copy. Preview runs native eval OurAug448 on local OpenCV;quantizedPNG for human display only,not a bitwise server input-tensor claim.',
        clinical_status='NOT_REVIEWED; requires qualified ophthalmic interpretation. No automatic labels, lesions, patient IDs or new training rules inferred.',
        no_training=True,no_forward=True,no_Test=True,no_original_file_changes=True,server_status='33346 refused connection; local data and previously verified cache used',
        labels_not_rewritten=True,no_GPU_job=True))
    keysets={i:{prior[p]['decoded_pixel_SHA256'] for p in paths(str(z['ids'][i]))} for i in range(610)}
    rng=np.random.default_rng(20261106);used=set();pairs=[]
    for i in sorted(errors.tolist(),key=lambda j:str(z['ids'][j])):
        pool=[int(j) for j in np.flatnonzero((y==y[i])&(pred==y)) if int(j) not in used and not keysets[int(j)]&keysets[i]]
        assert pool,'No nonduplicate correct control for record '+str(z['ids'][i])
        distance=min(abs(int(z['counts'][j])-int(z['counts'][i])) for j in pool)
        eligible=sorted([j for j in pool if abs(int(z['counts'][j])-int(z['counts'][i]))==distance],key=lambda j:str(z['ids'][j]))
        j=int(rng.choice(eligible));used.add(j);pairs.append((i,j))
    selected=[i for pair in pairs for i in pair];assert len(selected)==94 and len(set(selected))==94
    order=rng.permutation(selected).tolist();codes={i:f'R{j+1:03d}' for j,i in enumerate(order)}
    error_set=set(errors.tolist());assets=H/'assets';assets.mkdir()
    # Use source-identical eval preprocessing code, without loading any network.
    sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
    from data.augmentation import OurAug
    augment=OurAug({'size_h':448,'size_w':448})
    for source in ['data/dataset.py','data/augmentation.py','data/geometric_transformer.py','data/color_transformer.py']:
        READS[str(ROOT/source)]=sha(ROOT/source)
    cache={};image_rows=[];blind=[];unblind=[];records=[];template=[];per_view_rows=[]
    for i in order:
        rid=str(z['ids'][i]);case=codes[i];ps=paths(rid);assert len(ps)-1==int(z['counts'][i])
        ims=[]
        for slot,rel in enumerate(ps):
            src=IMAGE_ROOT/rel;assert src.is_file() and rel in prior
            if rel not in cache:
                raw=src.read_bytes();digest=hashlib.sha256(raw).hexdigest();assert digest==prior[rel]['file_SHA256'],rel
                bgr=cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_COLOR);assert bgr is not None
                rgb=bgr[:,:,[2,1,0]]
                # Historical audit_inputs.py hashes shape prefix + decoded BGR
                # bytes. Reproduce that exact convention rather than compare
                # an RGB-only digest to a differently defined historical hash.
                pixelhash=hashlib.sha256(str(bgr.shape).encode()+bgr.tobytes()).hexdigest()
                assert list(rgb.shape)==prior[rel]['decoded_shape'] and pixelhash==prior[rel]['decoded_pixel_SHA256']
                eval_float,_=augment.process(rgb);preview=np.clip(np.rint(eval_float),0,255).astype(np.uint8)
                assert preview.shape==(448,448,3) and float(np.abs(eval_float-preview).max())<=.50001
                cache[rel]=(raw,digest,rgb.shape,pixelhash,preview)
            raw,digest,shape,pixelhash,preview=cache[rel]
            source_name=f'{case}_{slot:02d}_source.jpg';preview_name=f'{case}_{slot:02d}_448.png'
            with (assets/source_name).open('xb') as f:f.write(raw)
            Image.fromarray(preview).save(assets/preview_name)
            assert sha(assets/source_name)==digest
            caption='CFP' if slot==0 else f'OCT {slot}'
            ims.append(dict(caption=caption,source='assets/'+source_name,preview='assets/'+preview_name,width=int(shape[1]),height=int(shape[0])))
            image_rows.append(dict(case_id=case,modality='CFP' if slot==0 else 'OCT',candidate_order=0 if slot==0 else slot-1,
                original_relative_path=rel,original_path=str(src),source_sha256=digest,prior_sha256_match=True,decoded_pixel_sha256=pixelhash,
                source_width=int(shape[1]),source_height=int(shape[0]),pack_source='assets/'+source_name,preview='assets/'+preview_name,preview_sha256=sha(assets/preview_name),source_split='train'))
        c=dict(case_id=case,OCT_count=int(z['counts'][i]),images=ims);blind.append(c)
        probs={'CFP（经过INT）':probability(z['CFP_logits'][i]).tolist(),'OCT（经过INT及稳健读出）':probability(oct_corrected[i]).tolist(),'当前最终融合':probability(final[i]).tolist()}
        reference=dict(true_class=CLASSES[int(y[i])],prediction=CLASSES[int(pred[i])],selection_group='PCV↔wet误判' if i in error_set else '匹配正确记录',record_id=rid,source_split='正式训练记录；上游模型使用过此记录',probabilities=probs)
        unblind.append(dict(c,reference=reference))
        row=dict(case_id=case,record_id=rid,true_class=CLASSES[int(y[i])],baseline_prediction=CLASSES[int(pred[i])],selection_group='ERROR' if i in error_set else 'CORRECT_CONTROL',OCT_count=int(z['counts'][i]),cache_index=i,readout_subset='fit488' if i in fit else 'internal122',
            route_CFP=float(z['route'][i,0]),route_OCT=float(z['route'][i,1]))
        for branch,values in [('CFP',z['CFP_logits'][i]),('OCT_robust',oct_corrected[i]),('FINAL',final[i])]:
            pp=probability(values)
            for k,name in enumerate(CLASSES):row[f'{branch}_logit_{name}']=float(values[k]);row[f'{branch}_prob_{name}']=float(pp[k])
        fp=probability(final[i]);others=fp.copy();others[int(y[i])]=-1;row['true_minus_strongest_competitor_probability']=float(fp[int(y[i])]-others.max())
        records.append(row)
        template.append(dict(case_id=case,phase='image_only',reviewer_code='',review_status='NOT_REVIEWED',image_judgement='UNKNOWN',judgement_confidence='UNKNOWN',distinguishing_evidence_visible='UNKNOWN',image_coverage_sufficient='UNKNOWN',additional_exam_needed='UNKNOWN',square_preview_effect='UNKNOWN',evidence_image_and_location='',missing_information='',other_notes=''))
        lo,hi=map(int,z['offsets'][i:i+2])
        for k,score in enumerate(z['native_per_view_OCT_logits'][lo:hi]):
            rr=dict(case_id=case,candidate_order=k,original_relative_path=ps[k+1],score_interpretation='Native per-view OCT branch after INT;not independent single-modal diagnosis')
            for j,name in enumerate(CLASSES):rr['logit_'+name]=float(score[j]);rr['prob_'+name]=float(probability(score)[j])
            per_view_rows.append(rr)
    save('blind_cases.json',blind);save('unblinded_cases.json',unblind)
    # Remove reference-rendering code from the blind page rather than include
    # hidden labels/data. The actual blind JSON has image metadata only.
    page('blind_review.html',blind,False);page('unblinded_review.html',unblind,True)
    table('case_records_and_scores.csv',records);table('image_source_manifest.csv',image_rows);table('per_view_OCT_scores.csv',per_view_rows);table('审阅填写模板_盲评.csv',template)
    match=[]
    for a,b in pairs:match.append(dict(error_case=codes[a],control_case=codes[b],true_class=CLASSES[int(y[a])],error_OCT_count=int(z['counts'][a]),control_OCT_count=int(z['counts'][b]),exact_K_match=bool(z['counts'][a]==z['counts'][b]),shared_decoded_image_hashes=len(keysets[a]&keysets[b])))
    table('case_control_matching.csv',match)
    hash_records=defaultdict(set)
    for r in image_rows:hash_records[r['decoded_pixel_sha256']].add(r['case_id'])
    duplicates=[dict(decoded_pixel_sha256=k,cases=sorted(v),interpretation='Same decoded pixels across records;not proof of patient identity') for k,v in hash_records.items() if len(v)>1]
    save('cross_record_duplicate_images.json',duplicates)
    save('source_references.json',dict(
        article='Learning Two-Stream CNN for Multi-Modal Age-related Macular Degeneration Categorization',url='https://arxiv.org/html/2012.01879v2#S4.SS1',
        additional_definition_url='https://arxiv.org/html/2012.01879v2#S1',
        already_checked_facts=['原论文标注由两名眼科医生联合评估，结合CFP、OCT及适用时的FA或ICGA。','论文将wetAMD用作排除PCV后的wet类别；任务是细分类别，不应把PCV和wet当成任意无关疾病。'],
        quote='CFP, OCT, Fluorescein angiography (FA) or indocyanine green angiography (ICGA), when applicable',
        limits='Does not establish which exams were available for any selected record;FA/ICGA per-record statusUNKNOWN. No clinical diagnosis performed.'))
    # A compact native-image contact sheet for layout QA, not clinical scoring.
    preview=Image.new('RGB',(1200,3*350),(246,248,250));draw=ImageDraw.Draw(preview)
    for row,c in enumerate(blind[:3]):
        draw.text((14,row*350+8),c['case_id']+' / source-image layout preview',fill=(25,35,45))
        for col,im in enumerate(c['images'][:3]):
            with Image.open(H/im['source']) as pic:
                thumb=pic.convert('RGB');thumb.thumbnail((375,285));preview.paste(thumb,(col*400+12,row*350+43))
            draw.text((col*400+12,row*350+325),im['caption'],fill=(25,35,45))
    preview.save(H/'layout_preview.png')
    summary=dict(records=94,errors=47,correct_controls=47,PCV_to_wet=10,wet_to_PCV=37,
        exact_K_matches=sum(r['exact_K_match'] for r in match),unique_source_images=len(cache),image_references=len(image_rows),
        cross_record_duplicate_pixel_groups=len(duplicates),all_source_SHA_match_prior=True,all_source_pixels_match_prior=True,
        expert_reviews_completed=0,expert_diagnoses='NOT_REVIEWED',FA_ICGA_per_case='UNKNOWN',patient_mapping='UNKNOWN',
        model_forwards=0,training_updates=0,Test_access=False,original_files_changed=False,server_execution='NOT_RUN_SERVER_UNREACHABLE',
        time=datetime.now(timezone(timedelta(hours=8))).isoformat(),seconds=time.monotonic()-START,inputs=READS)
    save('completion_and_serial_review.json',dict(summary,source_review='PASS: official train IDs,source hashes and decoded pixels match recorded provenance; no new server verification claimed',logic_review='PASS: all47targeterrors included,correct controls pre-fixed,opaque randomized blind display,clinical fieldsNOT_REVIEWED',unsupported_claim_review='PASS: no lesion/label correctness,patient identity,new causal mechanism,clinical generalization or new module efficacy claimed'))
    textfile('审阅说明与当前结论.md',f'''# PCV与wet输入证据审阅材料

本轮完成：47条训练误判及47条匹配正确记录的图像和已有模型分数整理。未进行眼科判读，不能据此认定误判根因。

## 使用顺序

1. 打开blind_review.html，先看图，不看标签或模型分数。每例显示CFP及该正式记录全部OCT候选；点击图像可看完整源图，也可切换448方形预览。
2. 请具备眼科判读能力的人员记录：判断类别、可见依据、具体图号和位置、图像是否足够、是否需其他检查。无法判断保留UNDETERMINED或UNKNOWN，不强迫分类。
3. 导出先看图JSON或CSV。浏览器本地保存不替代导出备份。然后打开unblinded_review.html核对标注和模型分数，可另导出解盲后意见。两阶段记录分开保存。
4. 审阅意见不自动修改数据标签或进入训练。case_control_matching.csv及case_records_and_scores.csv用于追溯，初次盲评前不要查看。

## 实际范围与对照

原EI+MSRA+多OCT均值+稳健读出的训练缓存610条中，559条正确。PCV判为wet10条、wet判为PCV37条，本包包含全部47条。每条匹配同真实类别、尽量相同OCT数量的正确记录；{summary['exact_K_matches']}/47对OCT数量完全匹配。固定种子20261106，无重复控制记录。每对排除了相同解码图像的直接重复，不代表患者独立。

共94条正式训练记录、{len(image_rows)}个图像引用、{len(cache)}个唯一源图像；只读取这些训练图像，没有读取验证或Test图像。训练中的重复平衡行未算作新记录。94例是有意抽样的错误—正确审阅集合，不能用其比例估计模型准确率或临床患病率。

模型分数由既有缓存复算，稳健OCT分支与最终融合逐值复现；未运行模型。两个分支已经过INT，不是相互独立的单模态诊断。OCT编号仅为候选路径排序，不代表临床扫描位置、眼别或连续切片序号。

源图为原文件逐字节复制，文件SHA及解码像素均与历史manifest匹配。448方形预览使用本地原评估预处理代码重建，再量化成PNG便于显示；它不是服务器输入浮点张量逐值核验，也不是新的模型实验。原图可能含自身文字，当前盲法仅隐藏页面标签、文件名和模型信息，不能保证去除原图中的所有提示。

33346本轮拒绝连接；材料来自本机正式路径和已核验历史缓存。没有安装依赖、上传图像、启动GPU或更改原始文件。不能将本轮称为服务器端重新核验。

## 需要判读的核心问题

- 若提供的CFP/OCT内有明确区分类别的依据：记录具体图像和位置，再检查当前模型是否利用，才有针对性监督或结构研究的依据。
- 若候选未覆盖依据、图像不清或需其他检查：记录缺失信息；不能要求新增模块恢复输入中不存在的证据。
- 若标注与图像判断不一致：记录分歧并请数据提供者或合格临床人员核实，不自动改标签，不把模型分歧当作错标证明。
- 无法判断时保留UNKNOWN，不能将“不确定”自动归为输入不足或网络忽略。

原论文说明医生的标注可结合适用时的FA/ICGA，而当前模型输入为CFP/OCT；这是潜在信息差，**不证明当前47例依赖其他检查，也不证明其标签有误或CFP/OCT不可辨**。参考：https://arxiv.org/html/2012.01879v2#S4.SS1 。

## 当前结论与停止点

材料已准备完成，眼科审阅0例。是否存在明确可见而模型未利用的共同类别线索仍UNKNOWN；目前没有成立的新病灶机制或第三模块。本轮停止，不训练、不拟合阈值、不按这些案例人工制定分类规则。临床意见补齐后，再判断是否值得设计一个能够针对明确线索的验证。
''')
    textfile('index.html','''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>PCV与wet图像证据审阅</title><style>body{font:18px/1.8 system-ui,"Microsoft YaHei";max-width:850px;margin:70px auto;padding:20px;color:#172332}a{display:block;padding:18px;margin:18px 0;background:#edf3f8;border:1px solid #cad7e3;border-radius:8px;color:#174b78;text-decoration:none}small{color:#536171}</style><h1>训练图像证据审阅</h1><p>47条误判＋47条匹配正确记录。材料已整理，尚未完成临床判读。</p><a href="blind_review.html">① 先看图：隐藏标签和模型分数</a><a href="unblinded_review.html">② 完成并导出初评后，再查看解盲信息</a><small>只使用正式训练记录。请由具备眼科判读能力的人员填写；无法判断可以保留UNKNOWN。所有内容在本地使用，不会上传图像或意见。</small></html>''')
    # Recheck only sources actually used, no global image hashing or scans.
    assert all(sha(p)==d for p,d in READS.items())
    for rel,(raw,digest,shape,pixelhash,preview) in cache.items():assert sha(IMAGE_ROOT/rel)==digest
    manifest={str(p.relative_to(H)):sha(p) for p in H.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'}
    with (H/'SHA256SUMS.txt').open('x',encoding='utf-8') as f:
        for n,d in sorted(manifest.items()):f.write(f'{d}  {n}\n')
    print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':
    H.mkdir(exist_ok=False)
    try:main()
    except Exception as e:
        save('failed.json',dict(error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc(),seconds=time.monotonic()-START,model_forwards=0,training_updates=0));raise
