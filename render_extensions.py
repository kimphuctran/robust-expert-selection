#!/usr/bin/env python3
"""Render the risk--coverage and paired-information experiment figure."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'results'
FIGURES=ROOT/'figures'
FIGURES.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.3,
                     'axes.labelsize':8.3,'legend.fontsize':7.7,
                     'xtick.labelsize':8,'ytick.labelsize':8,
                     'pdf.fonttype':42,'ps.fonttype':42})
frontier=pd.read_csv(RESULTS/'risk_coverage_frontiers.csv')
sequential=json.loads((RESULTS/'sequential_summary.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(133/25.4,66/25.4),layout='constrained')
colours=['#1764A0','#C06B21','#77569A']
styles=['-','--','-.']
ax=axes[0]
for name,label,colour,style in zip(
        ['singleton','disagreement','full_coupling'],
        ['Fixed joint law','Disagreement bound','All couplings'], colours,styles):
    subset=frontier[frontier.reference_class==name]
    ax.plot(subset.kappa,subset.value,label=label,color=colour,ls=style,lw=1.5)
ax.axhline(0,color='#666666',lw=.8,ls=':')
ax.set(xlabel=r'Required coverage $\kappa$',ylabel='Robust comparative risk',
       xlim=(0,1),ylim=(-.028,.065))
ax.legend(loc='upper left',frameon=False)
ax.text(0,1.04,'(a)',transform=ax.transAxes,fontsize=9)
ax.grid(alpha=.15)
ax=axes[1]
for a,colour,style,marker in zip([.05,.11,.125],colours,styles,['o','s','^']):
    rows=[r for r in sequential if r['a']==a]
    assert all(r['censored']==0 for r in rows)
    x=np.log10(1/np.array([r['alpha'] for r in rows]))
    y=[r['mean_to_lower_ratio'] for r in rows]
    sem=[r['mean_standard_error']/r['lower_bound'] for r in rows]
    ax.errorbar(x,y,yerr=sem,color=colour,ls=style,marker=marker,ms=3.5,
                lw=1.3,elinewidth=.8,capsize=2,label=rf'$a={a:g}$')
ax.axhline(1,color='#666666',lw=.8,ls=':')
ax.set(xlabel=r'$\log_{10}(1/\alpha)$',ylabel='Mean pairs / information bound',
       xlim=(.9,3.1))
ax.set_xticks([1,2,3])
ax.legend(frameon=False,loc='upper right')
ax.text(0,1.04,'(b)',transform=ax.transAxes,fontsize=9)
ax.grid(alpha=.15)
for ax in axes:
    ax.spines[['top','right']].set_visible(False)
fig.savefig(FIGURES/'evaluation_extensions.pdf',metadata={'Author':'Kim Phuc Tran'})
fig.savefig(FIGURES/'evaluation_extensions.png',dpi=180)
plt.close(fig)
print(FIGURES/'evaluation_extensions.pdf')
