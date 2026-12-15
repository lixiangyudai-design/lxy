from pathlib import Path
import csv,json,hashlib,time
import numpy as np
P=Path(__file__).resolve().parent
names=['no_amd','dry_amd','pcv','wet_amd']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def cs(n,r):
    if not r:return
    with (P/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(r[0]));w.writeheader();w.writerows(r)
def js(n,r):
    with (P/n).open('x',encoding='utf-8') as f:json.dump(r,f,ensure_ascii=False,indent=2,allow_nan=False)
def probability(z):
    z=z.astype(float);v=np.exp(z-z.max(1,keepdims=True));return v/v.sum(1,keepdims=True)
def main():
    proof=json.loads((P/'completed.json').read_text());assert proof['state']=='PASS_FROZEN_READOUT_SCORES'
    allrows=[];records=[];summary=[];class_summary=[];conf=[];wrong=[]
    for split in ['train','dev']:
        for state in ['initial','M200']:
            file=f'{split}_{state}_scores.npz';assert sha(P/file)==proof['outputs_SHA256'][file]
            with np.load(P/file,allow_pickle=False) as a:z={k:a[k] for k in a.files}
            y=z['labels'];pred=z['mean'].argmax(1);single=z['single'].argmax(1);p=probability(z['mean']);scores=z['mean'].astype(float);temp=scores.copy();temp[np.arange(len(y)),y]=-np.inf;margin=scores[np.arange(len(y)),y]-temp.max(1)
            rows=[]
            for i,rid in enumerate(z['ids']):
                lo,hi=z['offsets'][i:i+2];v=z['view_logits'][lo:hi];vp=v.argmax(1);wrong_comp=int(np.where(np.arange(4)==y[i],-np.inf,scores[i]).argmax())
                d=dict(split=split,state=state,presentation=i,record_id=str(rid),true_class=names[y[i]],OCT_count=int(z['counts'][i]),anchor_slot=int(z['anchors'][i]),mean_pred=names[pred[i]],single_pred=names[single[i]],mean_error=int(pred[i]!=y[i]),single_error=int(single[i]!=y[i]),mean_true_margin=float(margin[i]),predicted_probability=float(p[i,pred[i]]),true_probability=float(p[i,y[i]]),candidate_disagreement=int(len(set(vp))>1),any_candidate_true=int(np.any(vp==y[i])),all_candidates_wrong=int(np.all(vp!=y[i])),both_branches_same_wrong=int(z['CFP'][i].argmax()==z['OCT_mean'][i].argmax() and z['CFP'][i].argmax()!=y[i]),mean_corrected_single=int(single[i]!=y[i] and pred[i]==y[i]),mean_harmed_single=int(single[i]==y[i] and pred[i]!=y[i]),candidate_predictions=json.dumps([names[c] for c in vp]),candidate_true_minus_competitor=json.dumps((v[:,y[i]]-v[:,wrong_comp]).tolist()))
                rows.append(d)
                if d['mean_error']:wrong.append(d)
            allrows+=rows;by={}
            for r in rows:by.setdefault(r['record_id'],[]).append(r)
            numeric=['mean_error','single_error','mean_true_margin','predicted_probability','true_probability','candidate_disagreement','any_candidate_true','all_candidates_wrong','both_branches_same_wrong','mean_corrected_single','mean_harmed_single']
            group=[]
            for rid,rr in by.items():
                a=dict(split=split,state=state,record_id=rid,true_class=rr[0]['true_class'],OCT_count=rr[0]['OCT_count'],presentations=len(rr),ever_mean_error=int(any(t['mean_error'] for t in rr)),**{k+'_average':float(np.mean([t[k] for t in rr])) for k in numeric})
                records.append(a);group.append(a)
            summary.append(dict(split=split,state=state,presentations=len(rows),unique_records=len(group),error_presentations=sum(r['mean_error'] for r in rows),records_with_any_error=sum(r['ever_mean_error'] for r in group),equal_record_mean_error_frequency=float(np.mean([r['mean_error_average'] for r in group])),error_presentations_with_disagreement=sum(r['mean_error'] and r['candidate_disagreement'] for r in rows),error_presentations_with_a_correct_candidate=sum(r['mean_error'] and r['any_candidate_true'] for r in rows),error_presentations_both_branches_same_wrong=sum(r['mean_error'] and r['both_branches_same_wrong'] for r in rows)))
            for c in names:
                rr=[r for r in rows if r['true_class']==c];gg=[r for r in group if r['true_class']==c]
                class_summary.append(dict(split=split,state=state,class_name=c,unique_records=len(gg),presentations=len(rr),error_presentations=sum(r['mean_error'] for r in rr),records_with_any_error=sum(r['ever_mean_error'] for r in gg),equal_record_mean_error_frequency=float(np.mean([r['mean_error_average'] for r in gg])),candidate_disagreement_frequency=float(np.mean([r['candidate_disagreement_average'] for r in gg]))))
            for flag in [0,1]:
                rr=[r for r in rows if r['OCT_count']>1 and r['candidate_disagreement']==flag]
                er=[r['predicted_probability'] for r in rr if r['mean_error']];ok=[r['predicted_probability'] for r in rr if not r['mean_error']]
                conf.append(dict(split=split,state=state,multi_OCT_candidate_disagreement=flag,presentations=len(rr),unique_records=len(set(r['record_id'] for r in rr)),wrong=sum(r['mean_error'] for r in rr),correct=sum(not r['mean_error'] for r in rr),error_rate=float(np.mean([r['mean_error'] for r in rr])) if rr else 'UNDEFINED_NO_OBSERVATIONS',wrong_confidence_median=float(np.median(er)) if er else 'NO_ERRORS',wrong_confidence_max=float(max(er)) if er else 'NO_ERRORS',correct_confidence_median=float(np.median(ok)) if ok else 'NO_CORRECT'))
    cs('全部呈现与候选冲突.csv',allrows);cs('唯一记录汇总.csv',records);cs('训练与开发摘要.csv',summary);cs('分类别唯一记录统计.csv',class_summary);cs('多图分歧与错误关系.csv',conf);cs('全部错误呈现.csv',wrong)
    js('统计核验.json',dict(training_unique=488,training_presentations=1600,development_unique=122,summary=summary,confidence=conf,classification_rules_fitted=False,no_confidence_threshold_selected=True,encoder_forward_calls=0,training_steps=0,backward_calls=0,Test=False))
    print(json.dumps(dict(summary=summary,confidence=conf,class_summary=class_summary),ensure_ascii=True,indent=2))
if __name__=='__main__':main()
