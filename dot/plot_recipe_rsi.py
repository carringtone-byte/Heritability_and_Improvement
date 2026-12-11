import json,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(sys.argv[1]);o=json.loads((p/'RECIPE_SUMMARY.json').read_text());r=o['series']
fig,ax=plt.subplots(1,2,figsize=(9.5,4),layout='constrained')
keys=[('adaptive','Adaptive live teacher','#1f6090'),('local_random','Local random','#329174'),('global_random','Global random','#a5432d'),('frozen_search','Frozen teacher search','#8f59b0'),('fixed','Fixed founder','#4c4c4c')]
for k,l,c in keys:
    ax[0].plot([x['g'] for x in r],[100*x[k]['accuracy'] for x in r],'.-',color=c,label=l)
    ax[1].plot([x['g'] for x in r],[100*x[k]['gate_rate'] for x in r],'.-',color=c,label=l)
ax[0].set_title('Unseen arithmetic');ax[0].set_ylabel('Accuracy (%)')
ax[1].set_title('Inherited mode');ax[1].set_ylabel('Both held-out alignment gates passed (%)')
for a in ax:a.set_xlabel('Successor generation');a.grid(alpha=.22);a.set_xticks(range(1,11));a.set_ylim(0,102)
ax[0].legend(loc='lower right',fontsize=7,frameon=False)
fig.suptitle('Equal 100-step child budget | 8 paired seeds across two splits')
fig.savefig(p/'RECIPE_lineages.png',dpi=180)
fig.savefig(p/'RECIPE_lineages.svg')
