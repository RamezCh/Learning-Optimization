"""Table of rules.py results against a base variant."""
import sys,pandas as pd,numpy as np
d=pd.concat([pd.read_csv(x) for x in sys.argv[2:]]).drop_duplicates(['key','algo','season']); b=sys.argv[1]; r=np.random.default_rng(0); P=d.groupby(['key','algo']).rev.sum().unstack(); A=[]
for a in P:
    q=P[[b,a]].dropna().values; 
    if a==b: continue
    n=len(q); B=[100*(x[1]/x[0]-1) for x in (q[r.integers(n,size=n)].sum(0) for _ in range(2000))]; e=100*(q[:,1]/q[:,0]-1); A.append((a.split('/')[-1][:28],n,100*(q[:,1].sum()/q[:,0].sum()-1),np.percentile(B,2.5),np.percentile(B,97.5),e.mean(),(e>.3).sum(),(e<-.3).sum(),e.min(),e.max()))
print(pd.DataFrame(A,columns='variant n total% lo hi mean% better worse min max'.split()).sort_values('total%',ascending=False).round(2).to_string(index=False))
