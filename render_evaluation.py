#!/usr/bin/env python3
"""Draw finite-model evaluations from saved, reproducible numeric records."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
FIG=ROOT/'figures'
FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,
                     'axes.labelsize':8.5,'legend.fontsize':8,'xtick.labelsize':8,
                     'ytick.labelsize':8,'pdf.fonttype':42,'ps.fonttype':42})
curve=pd.read_csv(OUT/'crossing_marginal_curve.csv')
fig,axs=plt.subplots(1,2,figsize=(133/25.4,2.65),layout='constrained')
fig.get_layout_engine().set(w_pad=0.07, wspace=0.12)
blue,orange,purple,grey='#1764A0','#C06B21','#77569A','#666666'
ax=axs[0]
ax.plot(curve.weight_expert_1,curve.robust_loss,color=blue,lw=1.8)
ax.axhline(.6,color=grey,ls=':',lw=1.2,label='Fallback loss')
ax.scatter([.5],[curve.iloc[200].robust_loss],color=blue,s=22,zorder=3)
ax.annotate('Equal mixture\n0.5920',xy=(.5,curve.iloc[200].robust_loss),
            xytext=(.2,.642),arrowprops={'arrowstyle':'->','lw':.7,'color':grey},fontsize=8)
ax.set(xlabel=r'Weight on expert 1, $w$',ylabel='Worst expected loss',
       xlim=(0,1),ylim=(.58,.70))
ax.set_title('(a)',loc='left')
ax.legend(loc='upper right',frameon=False)
ax.grid(alpha=.18)
ax=axs[1]
d=np.linspace(.35,.8,451)
for w,col,style in [(0,blue,'-'),(.005,orange,'--'),(.01,purple,'-.')]:
 e=.4+w
 th=-np.log(d+np.sqrt((2*e-d)*(2-2*e-d)))
 ax.plot(d,th,color=col,ls=style,lw=1.6,label=rf'$h={w:g}$')
ax.axhline(.05,color=grey,ls=':',lw=1.2,label=r'$\epsilon_M=0.05$')
critical_disagreement = 0.565531382389
ax.scatter([critical_disagreement],[.05],color=blue,s=18,zorder=4)
ax.annotate(r'$\Delta_{\rm crit}\approx0.5655$',
            xy=(critical_disagreement,.05),xytext=(.405,.074),
            arrowprops={'arrowstyle':'->','lw':.7,'color':grey},fontsize=7.3)
ax.set(xlabel=r'Disagreement bound, $\Delta$',ylabel='Neutralisation threshold',
       xlim=(.35,.8),ylim=(0,.13))
ax.set_title('(b)',loc='left')
ax.legend(frameon=False,loc='upper left',ncol=1)
ax.grid(alpha=.18)
for a in axs:a.spines[['top','right']].set_visible(False)
fig.savefig(FIG/'model_sensitivity.pdf',metadata={'Author':'Kim Phuc Tran'})
fig.savefig(FIG/'model_sensitivity.png',dpi=240)
plt.close(fig)

cp=json.loads((OUT/'binomial_calibration_summary.json').read_text())
base=json.loads((OUT/'calibration_summary.json').read_text())
lines=[]
for amp in [.6,1.2]:
 block=[r for r in base if r['amplitude']==amp and r['sample_size']==0]
 block += [r for r in cp if r['amplitude']==amp]
 for r in block:
  n='Exact laws' if r['sample_size']==0 else f"{r['sample_size']:,}"
  lines.append(f"{amp:.1f} & {n} & {r['median_context_radius']:.4f} & {r['median_mechanism_radius']:.4f} & {100*r['mean_inclusion']:.2f} & {100*r['joint_advantage_frequency']:.2f} \\\\")
(OUT/'calibration_table_rows.tex').write_text('\n'.join(lines)+'\n')
print(FIG/'model_sensitivity.pdf')
print('\n'.join(lines))
