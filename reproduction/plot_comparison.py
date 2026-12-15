"""Render the completed-run comparison without using bars with truncated baselines."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parent
out=root/'comparison_20261018'
d=json.loads((out/'verified_analysis.json').read_text())
colors=['#3579b5','#d78549','#439b79']
fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
values=[r['mAP']*100 for r in d['runs']]
axes[0].scatter(range(3),values,c=colors,s=100,zorder=3)
axes[0].set_xticks(range(3),['Seed 0','Seed 1','Seed 2'])
axes[0].set_xlim(-.6,2.6)
axes[0].axhline(90.9,color='#a83638',linestyle='--',label='Paper point estimate: 90.9%')
axes[0].set_ylim(75,100);axes[0].set_ylabel('Test mAP (%)');axes[0].set_title('A. Repeated runs on the same 79 cases')
for i,v in enumerate(values):axes[0].text(i,v+.6,f'{v:.2f}',ha='center')
axes[0].legend(loc='upper right',fontsize=8)
for run,c in enumerate(colors):
    p=root/'remote_logs/completed_artifacts/out/mmc-amd_train_balance/Models/mmc-amd_val/mmc_dinov2_b_ei_modal01_all_sgd_ft_448.json'/f'runs_{run}/log.csv'
    with p.open() as f:rows=[r for r in csv.DictReader(f) if r['valid/ap']]
    y=np.array([float(r['valid/ap'])*100 for r in rows]);x=np.arange(len(y))
    axes[1].plot(x,y,marker='.',label=f'Seed {run}',color=c)
    k=int(y.argmax());axes[1].scatter([x[k]],[y[k]],s=80,facecolors='none',edgecolors=c)
axes[1].set_xlabel('Validation round (0 = before training)');axes[1].set_ylabel('Validation mAP (%)');axes[1].set_title('B. EI validation curves; circles mark best');axes[1].legend(fontsize=8)
x=np.arange(4)
axes[2].scatter(x-.08,np.array(d['paper']['class_AP'])*100,label='Paper point estimate',color='#8b9299',marker='D',s=42,zorder=3)
axes[2].errorbar(x+.08,np.array(d['aggregate']['class_AP']['mean'])*100,yerr=np.array(d['aggregate']['class_AP']['sample_std'])*100,
                capsize=3,fmt='o',label='Ours: mean +/- seed SD',color='#3579b5',zorder=3)
axes[2].set_xticks(x,['Normal','Dry AMD','PCV','Wet AMD']);axes[2].set_ylabel('Test AP (%)');axes[2].set_ylim(60,104);axes[2].set_title('C. Main AP shortfall is in dry AMD');axes[2].legend(loc='lower left',fontsize=8)
for ax in axes:ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.17);ax.set_axisbelow(True)
fig.savefig(out/'comparison_overview.png',dpi=180)
fig.savefig(out/'comparison_overview.svg')
print(out/'comparison_overview.png')
