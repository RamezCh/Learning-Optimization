import pandas as pd,numpy as np,glob,sys
W=int(sys.argv[1]); MIN=int(sys.argv[2]); SH=float(sys.argv[3])
out=[]
for f in glob.glob('data/v7/*.csv')+glob.glob('data/v6.9/**/*.csv',recursive=True):
    d=pd.read_csv(f)
    for cid,g in d.groupby('competition_id'):
        g=g.sort_values(['selling_season','selling_period']); seq=[]
        for s,x in g.groupby('selling_season'):
            o,r,c=x.price.values,x.price_competitor.values,x.competitor_has_capacity.values
            for t in range(3,len(o)):
                if not c[t] or o[t-1]>=200 or r[t]>=200: continue
                if abs(o[t-1]-o[t-2])>0.3:
                    gap=r[t]-o[t-1]; seq.append(int(abs(r[t]-r[t-1])>0.3 and -3.1<=gap<=-0.9))
        a=np.array(seq); flagged=0
        if W==0:
            cum=np.cumsum(a)/np.arange(1,len(a)+1); flagged=((cum>=SH)&(np.arange(1,len(a)+1)>=MIN)).mean() if len(a) else 0
            out.append((f.split("/")[-2][:5]+"/"+f.split("/")[-1][:10],cid,round(a.mean(),3) if len(a) else 0,round(flagged,3))); continue
        if len(a)>=MIN:
            cs=np.convolve(a,np.ones(W),'valid')/W if len(a)>=W else np.array([a.mean()])
            flagged=(cs>=SH).mean()
        out.append((f.split('/')[-2][:5]+'/'+f.split('/')[-1][:10],cid,round(a.mean(),3) if len(a) else 0,round(flagged,3)))
r=pd.DataFrame(out,columns=['file','cid','share','time_flagged'])
print(r.sort_values('share',ascending=False).head(12).to_string()); print('flagged at all:',(r.time_flagged>0).sum(),'of',len(r))
print(r[r.time_flagged>0].sort_values('time_flagged',ascending=False).to_string())
