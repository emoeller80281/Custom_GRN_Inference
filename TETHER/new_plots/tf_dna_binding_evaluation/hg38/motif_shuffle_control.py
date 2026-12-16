"""Run from project root with PYTHONPATH=TETHER in my_env."""
from pathlib import Path
import utils, numpy as np, pandas as pd, torch
root=Path('TETHER')
cache=root/'cached_data/hg38/tf_dna_cache_site_merged_overlap_filtered'
out=root/'new_plots/tf_dna_binding_evaluation/hg38'
idx=pd.read_csv(cache/'tf_name_to_idx.csv').set_index('tf_name').tf_idx
def load(name):
 return torch.load(cache/name,map_location='cpu',mmap=True,weights_only=True)
emb,mask=load('tf_embeddings.pt'),load('tf_masks.pt')
model=utils.load_tf_dna_model(root/'checkpoints/tf_dna_hg38_3930720/epoch_18.ckpt',emb,mask,device=torch.device('cpu')).eval()
rng=np.random.default_rng(42)
names=rng.choice(pd.read_csv(out/'tf_motif_binding_scores.tsv',sep='\t').tf.unique(),48,replace=False)
motifs=utils.load_cisbp_motifs(Path('data/databases/motif_information/hg38'),names,True)
bg=rng.choice([s.strip().upper() for s in open('data/genome_data/homer_background/hg38/hg38_256bp.bg.sequences.fasta') if not s.startswith('>') and s.strip()],16,replace=False)
rows=[]
for name in names:
 i=idx[name]
 motif=np.array(list('ACGT'))[motifs[name]['pwm'].argmax(1)]
 seqs=[]
 for seq in bg:
  j=rng.integers(257-len(motif))
  seqs.extend([seq,seq[:j]+''.join(motif)+seq[j+len(motif):],seq[:j]+''.join(rng.permutation(motif))+seq[j+len(motif):]])
 x=torch.tensor(np.stack([utils.onehot_dna_sequence(s) for s in seqs]))
 L=int(mask[i].sum())
 assert mask[i,:L].all() and L>0
 with torch.inference_mode():
  p=torch.cat([model(emb[i,:L].float().expand(len(z),-1,-1),mask[i,:L].bool().expand(len(z),-1),z).sigmoid() for z in x.split(12)]).view(-1,3).numpy()
 print(name,p.mean(0))
 rows.extend((name,k,*v) for k,v in enumerate(p))
df=pd.DataFrame(rows,columns=['tf','background','baseline','motif','shuffle'])
df.to_csv(out/'motif_shuffle_control_seed42.tsv',sep='\t',index=False)
a=df.groupby('tf').mean()
print(a.mean(),(a.motif-a.shuffle).describe(),(a.motif>a.shuffle).sum())
