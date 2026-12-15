"""Offline analysis of the completed EI controls; no SSH, training or inference."""
import csv
from datetime import datetime
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT=Path(__file__).resolve().parents[1]
CONTROL=ROOT/'reproduction/protocol_controls_20261018'
OUT=CONTROL/'analysis_20261019'
SUMMARY=CONTROL/'preservation/validation_comparison.json'
ARMS=['baseline_cosine_nll','historical_cyclic_nll','cosine_legacy_gate_ce']
LABELS=['A 当前 Cosine + NLL','B 历史 Cyclic + NLL','C Cosine + 旧门控 CE']
STAGES=['cfp','oct','fusion']

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    summary=read(SUMMARY);inventory=read(OUT/'recovery_inventory.json')
    evidence={f['path']:ROOT/f['local'] for f in inventory['files']}
    receipts=[read(p) for rel,p in evidence.items() if '/completed/' in rel]
    assert len(receipts)==12 and all(r['early_stop_no_improve']==10 for r in receipts)
    console=evidence['logs/protocol_controls_20261018.log'].read_text(encoding='utf-8')
    logged_losses=re.findall(r'^iteration \d+, loss=([^,]+),',console,re.MULTILINE)
    assert len(logged_losses)==sum(r['iterations'] for r in receipts)
    assert all(math.isfinite(float(x)) for x in logged_losses)
    assert 'Traceback (most recent call last)' not in console
    config_checks=[];sources={}
    for r in receipts:
        relative=r['config'].removeprefix('/root/autodl-tmp/ei_reproduction_20261017/')
        assert sha(evidence[relative])==r['config_sha256']
        assert r['iterations']-r['best_validation_iteration']==1470
        config_checks.append({'arm':r['arm'],'stage':r['stage'],'seed':r['seed'],'config_hash_match':True,'patience_updates':1470})
        for p,digest in r['source_sha256'].items():
            sources.setdefault(p,set()).add(digest)
            assert sha(ROOT/p)==digest
    assert all(len(v)==1 for v in sources.values())
    for arm in ARMS[1:]:
        for seed in range(3):
            r=next(r for r in receipts if r['arm']==arm and r['stage']=='fusion' and r['seed']==seed)
            assert r['best_validation_mAP']==summary['arms'][arm]['values'][seed]
    findings={};seed_rows=[]
    for arm in ARMS:
        values=np.array(summary['arms'][arm]['values'])*100
        delta=values-np.array(summary['arms'][ARMS[0]]['values'])*100
        finding={'mAP_percent':values.tolist(),'mean_percent':float(values.mean()),'sample_sd_pp':float(values.std(ddof=1)),
                 'paired_difference_pp':delta.tolist(),'mean_difference_pp':float(delta.mean())}
        if arm!=ARMS[0]:
            se=float(delta.std(ddof=1)/math.sqrt(3));mean=float(delta.mean())
            ci=stats.t.interval(.95,2,loc=mean,scale=se)
            null=[abs(sum(a*b for a,b in zip(delta,sign))/3) for sign in itertools.product([-1,1],repeat=3)]
            finding.update(paired_delta_sd_pp=float(delta.std(ddof=1)),positive_seeds=int(sum(delta>0)),
                           exploratory_t_ci95_pp=[float(c) for c in ci],exploratory_paired_t_p=float(stats.ttest_1samp(delta,0).pvalue),
                           exact_two_sided_signflip_p=sum(x>=abs(mean)-1e-12 for x in null)/8)
        findings[arm]=finding
        for seed,value in enumerate(values):seed_rows.append({'arm':arm,'seed':seed,'best_validation_mAP_percent':value,'delta_vs_A_pp':delta[seed]})
    def holm(key,out_key):
        ordered=sorted(ARMS[1:],key=lambda a:findings[a][key]);previous=0.
        for i,a in enumerate(ordered):previous=max(previous,min(1.,(2-i)*findings[a][key]));findings[a][out_key]=previous
    holm('exploratory_paired_t_p','exploratory_t_p_holm_two_comparisons')
    holm('exact_two_sided_signflip_p','signflip_p_holm_two_comparisons')
    baseline_receipts=ROOT/'reproduction/remote_logs/completed_artifacts/code/reproduction/completed'
    baseline_out=ROOT/'reproduction/remote_logs/completed_artifacts/out/mmc-amd_train_balance/Models/mmc-amd_val'
    stage_rows=[]
    for stage in STAGES:
        for seed in range(3):
            r=read(baseline_receipts/f'{stage}_run{seed}.json')
            config=Path(r['config']).name
            rows=list(csv.DictReader((baseline_out/config/f'runs_{seed}/log.csv').open()))
            val=[x for x in rows if x['valid/ap']]
            best=max(val,key=lambda x:float(x['valid/ap']))
            stage_rows.append({'arm':ARMS[0],'stage':stage,'seed':seed,'best_validation_mAP_percent':100*r['best_validation_mAP'],
                               'steps':r['iterations'],'best_step_from_rounded_csv':int(best['iteration']),'elapsed_seconds':float(rows[-1]['total_time'])})
    for r in receipts:
        stage_rows.append({'arm':r['arm'],'stage':r['stage'],'seed':r['seed'],'best_validation_mAP_percent':100*r['best_validation_mAP'],
                           'steps':r['iterations'],'best_step_from_receipt':r['best_validation_iteration'],'elapsed_seconds':r['elapsed_seconds']})
    timings={a:{'recorded_training_hours':sum(r['elapsed_seconds'] for r in stage_rows if r['arm']==a)/3600,
                'stage_mean_mAP_percent':{s:statistics.mean(r['best_validation_mAP_percent'] for r in stage_rows if r['arm']==a and r['stage']==s)
                                          for s in STAGES if any(r['arm']==a and r['stage']==s for r in stage_rows)}} for a in ARMS}
    diagnostics=read(ROOT/'reproduction/remote_logs/validation_diagnostics_20261018_v2.json')
    baseline_gate=[100*r['validation']['bf16']['mean_route_weights'][1] for r in diagnostics['runs']]
    gradient_examples=[]
    for p in [.01,.5,.95,.999]:
        nll=-p*(1-p)/(p+1e-8);legacy=-2*p*(1-p)/(1+math.exp(2*p-1))
        gradient_examples.append({'target_gate_probability':p,'d_nll_d_target_minus_other_logit':nll,
                                  'd_legacy_ce_d_target_minus_other_logit':legacy,'legacy_to_nll_abs_gradient_ratio':abs(legacy/nll)})
    result={'analysis_date':'2026-10-19','verification_status':'ANALYZED; offline record consistency, no experimental rerun',
            'metric':'best validation macro AP, percent; sample SD ddof=1; deltas in percentage points',
            'validation_cases':79,'seeds':[0,1,2],'findings':findings,'timings':timings,
            'baseline_bf16_oct_mean_gate_weights_percent':baseline_gate,'new_arm_gate_weights_available':False,
            'route_gradient_examples_binary_target':gradient_examples,'local_consistency_checks':config_checks,
            'source_hashes_consistent_across_twelve_stages':True,'all_twelve_early_stopped_patience10':True,
            'source_hashes_match_current_local_sources':True,'server_pre_shutdown_audit':read(CONTROL/'preservation/completion_audit.json'),
            'formal_control_logged_optimizer_steps':len(logged_losses),'logged_losses_finite':True,'traceback_in_successful_pipeline_log':False,
            'evidence_limit':'Control config/receipt/log recovered from complete early members of a partial local tar. Full local tar and control weights not verified locally; server pre-shutdown audit verified weights. No new control CSV curves, per-case probabilities, class metrics or gate outputs locally available.',
            'test_set_used_for_new_controls':False,'server_started_or_contacted_for_analysis':False}
    save(OUT/'analysis_results.json',result)
    for filename,rows in [('paired_seed_results.csv',seed_rows),('stage_results.csv',stage_rows)]:
        keys=list(dict.fromkeys(k for row in rows for k in row))
        with (OUT/filename).open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors=['#3269b8','#db8a25','#318567'];fig,axes=plt.subplots(1,2,figsize=(11.5,4.8),gridspec_kw={'width_ratios':[1.35,1]})
    offsets=[-.12,0,.12]
    for i,arm in enumerate(ARMS):
        values=np.array(findings[arm]['mAP_percent'])
        for seed,v in enumerate(values):axes[0].scatter(i+offsets[seed],v,color=colors[seed],s=48,label=f'seed {seed}' if i==0 else None,zorder=3)
        axes[0].errorbar(i,values.mean(),yerr=values.std(ddof=1),fmt='_',ms=26,color='#222222',capsize=6,lw=1.4,zorder=2)
    axes[0].set_xticks(range(3),['A 当前配置\nCosine + NLL','B 历史调度\nCyclic + NLL','C 旧门控接口\nCosine + CE(概率)']);axes[0].set_ylabel('最佳验证 mAP（%）')
    axes[0].set_title('三种子结果：黑线为均值 ± 样本标准差');axes[0].legend(frameon=False,ncol=3,loc='upper right');axes[0].set_ylim(86.1,89.25);axes[0].grid(axis='y',alpha=.18)
    for i,arm in enumerate(ARMS[1:]):
        delta=findings[arm]['paired_difference_pp']
        for seed,v in enumerate(delta):axes[1].scatter(i+offsets[seed],v,color=colors[seed],s=48,zorder=3)
        axes[1].plot([i-.23,i+.23],[np.mean(delta)]*2,color='#222222',lw=2)
        axes[1].text(i,np.mean(delta)+(.14 if i else -.24),f'平均 {np.mean(delta):+.3f}',ha='center',fontsize=10)
    axes[1].axhline(0,color='#666666',linestyle='--',lw=1);axes[1].set_xticks([0,1],['B − A\n历史调度','C − A\n旧门控接口']);axes[1].set_ylabel('同种子差值（百分点）');axes[1].set_ylim(-1.65,1.6);axes[1].set_title('门控对照 3/3 提高，调度对照方向不一致');axes[1].grid(axis='y',alpha=.18)
    fig.suptitle('MMC-AMD：EI 训练协议对照（仅验证集，79例）',fontsize=14,y=.99)
    fig.text(.5,.01,'B 包含动量联动，并重训单模态初始化；C 复用 A 的同种子单模态权重。三种子不等于三个独立数据集。',ha='center',fontsize=9,color='#444444')
    fig.tight_layout(rect=[0,.055,1,.95]);fig.savefig(OUT/'protocol_comparison.png',dpi=180);fig.savefig(OUT/'protocol_comparison.svg');plt.close(fig)
    print(json.dumps({'output':str(OUT),'findings':findings,'timings':timings,'local_checks_passed':True},indent=2,ensure_ascii=False))

if __name__=='__main__':main()
