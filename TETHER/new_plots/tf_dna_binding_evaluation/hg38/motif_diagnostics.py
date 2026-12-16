import pandas as pd,numpy as np
d=pd.read_csv('TETHER/new_plots/tf_dna_binding_evaluation/hg38/tf_motif_binding_scores.tsv',sep='\t')
b=d[d.n_motifs==0].set_index(['tf','seq_num']).model
assert (d.set_index(['tf','seq_num']).random_model==b.reindex(d.set_index(['tf','seq_num']).index)).all()
def logit(p):
 p=p.clip(1e-7,1-1e-7)
 return np.log(p/(1-p))
d['delta']=d.model-d.random_model
d['dl']=logit(d.model)-logit(d.random_model)
e=pd.read_csv('TETHER/cached_data/hg38/tf_dna_cache_site_merged_overlap_filtered/tf_edge_counts.csv').set_index('tf_name')
from pathlib import Path
import matplotlib.pyplot as plt
out=Path("TETHER/new_plots/tf_dna_binding_evaluation/hg38")
scores=d.pivot_table(index='tf',columns='n_motifs',values='model',aggfunc='median').loc[:,:7]
fixed=scores.dropna()
a=d[d.n_motifs==1].groupby('tf').delta.mean().to_frame().join(e)
a.to_csv(out/'one_motif_per_tf.tsv',sep='\t')
bins=pd.cut(a.n_true,[-1,0,4999,19999,20000],labels=['Excluded','1–4,999','5,000–19,999','20,000'])
g=a.groupby(bins,observed=True).delta.agg(['size','median','mean'])
print(g, fixed.median(),scores.count())
fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
ax.plot(scores.median(),'o--',color='#9d5322',label='Available TFs (853 to 196)')
ax.plot(fixed.median(),'o-',color='#006e74',label='Same 196 TFs')
ax.set(xlabel='Motif copies',ylabel='Median binding score',ylim=(0,.5),xticks=range(8))
ax.legend(frameon=False,loc='lower right')
ax.set_title('The same TFs show a steady rise',loc='left',weight='bold')
bars=bx.barh(range(len(g)),g['median'],color='#006e74',height=.55)
bx.set(yticks=range(len(g)),yticklabels=[f'{k}\n({n} TFs)' for k,n in g['size'].items()],xlabel='Median change after one copy',xlim=(-.01,.15))
bx.bar_label(bars,fmt='%.3f',padding=4)
bx.set_title('Response by positive examples in cache',loc='left',weight='bold')
for axis in (ax,bx):
 axis.spines[['right','top']].set_visible(False)
 axis.set_axisbelow(True)
 axis.grid(axis='y' if axis==ax else 'x',alpha=.2)
fig.suptitle('hg38   /   10 shared DNA backgrounds per TF') 
fig.savefig(out/'motif_response_diagnostics.png',dpi=180)
