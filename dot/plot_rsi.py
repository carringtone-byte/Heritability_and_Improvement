import json,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(sys.argv[1]); z=json.loads((p/'summary.json').read_text()); f=z['generations']
fig,ax=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
x=[r['g'] for r in f]
for name,label,color in [('soft1','Soft / mode 1','#1878A7'),('soft7','Soft / mode 7','#D26831'),('hard','Hard labels','#3C3C3C')]:
    ax[0].plot(x,[100*r['accuracy'][name] for r in f],'.-',label=label,color=color)
a=[100*r['accuracy'][k] for k in ('soft1','soft7','hard') for r in f]
ax[0].set_ylim(min(89,min(a)-1),100.5); ax[0].set_title('Unseen sums');ax[0].set_ylabel('Held-out accuracy (%)')
for i,key,title,unit in [(1,'spectral','Fourier fingerprint','Mode 1 vs 7 lineage contrast'),(2,'causal','Input-mode ablation','Mode 1 vs 7 lineage contrast (nats)')]:
    for name,label,color in [('soft','Recursive packets','#1878A7'),('shuffle','Shuffled packets','#545454'),('replay','Frozen-founder replay','#D26831')]:
        ax[i].plot(x,[r[key]['means'][name] for r in f],'.-',label=label,color=color)
    ax[i].axhline(0,color='grey',alpha=.5,linewidth=.8);ax[i].set_title(title);ax[i].set_ylabel(unit)
for a in ax:a.set_xlabel('Successor generation');a.grid(alpha=.18);a.legend(frameon=False,fontsize=8);a.set_xticks(x)
fig.suptitle('Fresh-weight modular addition lineages | means across four paired seeds')
fig.savefig(p/'lineages.png',dpi=180)
fig.savefig(p/'lineages.svg')
