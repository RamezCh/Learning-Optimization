import pandas as pd,numpy as np,glob,os,warnings; warnings.filterwarnings('ignore')
m=pd.read_pickle('/tmp/w/m.pkl'); out=[]
for v in ['16_12_2026','run8','run9']:
    for f in glob.glob(f'data/{v}/*.csv'):
        d=pd.read_csv(f)
        for c,g in d.groupby('competition_id'):
            P=g.price.values.reshape(-1,100).astype(float); R=np.where(g.competitor_has_capacity.values.astype(bool),g.price_competitor.values,np.nan).reshape(-1,100).astype(float)
            P=np.where(P<120,P,np.nan)
            y=R[:,1:]; r1=R[:,:-1]; p1=P[:,:-1]
            day=np.nanmedian(R,0)[1:]; dayc=np.broadcast_to(day,y.shape)
            ok=np.isfinite(y)&np.isfinite(r1)&np.isfinite(p1)&np.isfinite(dayc)
            Y=y[ok]; tot=np.abs(Y-np.median(Y)).mean()+1e-9
            def r2(X):
                b=np.linalg.lstsq(X,Y,rcond=None)[0]; return 1-np.var(Y-X@b)/max(np.var(Y),1e-9),b
            one=np.ones(ok.sum()); a0,_=r2(np.c_[one,r1[ok],dayc[ok]]); a1,b=r2(np.c_[one,r1[ok],dayc[ok],p1[ok]]); a2,b2=r2(np.c_[one,p1[ok]])
            und=np.median(p1[ok]-Y); 
            out.append(dict(key=f'{v}/{os.path.basename(f)}/{c}',R2_no=a0,R2_with=a1,R2_own=a2,b_own=b[3],c_r=b[1],slope=b2[1],undercut=und,near=np.mean(np.abs((p1[ok]-Y)-und)<1.5),sdY=Y.std(),sdP=p1[ok].std()))
t=pd.DataFrame(out).set_index('key').join(m[['rival','ver','run','eff','eff_fair','gap','oracle','actual','so_seasons','n','wtp','rival_price','our_price']])
t['gain']=t.R2_with-t.R2_no; t.to_pickle('/tmp/w/react.pkl')
pd.set_option('display.width',230)
rv=t.groupby('rival').agg(matches=('eff','size'),R2_own=('R2_own','median'),gain=('gain','median'),b=('b_own','median'),slope=('slope','median'),und=('undercut','median'),near=('near','median'),eff=('eff','mean'),gap=('gap','sum'),oracle=('oracle','sum'),act=('actual','sum')); rv['effw']=100*rv.act/rv.oracle
print(rv.drop(columns=['oracle','act']).sort_values('gain',ascending=False).round(2).to_string())
r=t[(t.b_own>0.3)&(t.gain>0.05)]; print('reactive matches',len(r),'of',len(t),'gap share %.0f%%'%(100*r.gap.sum()/t.gap.sum()),'oracle share %.0f%%'%(100*r.oracle.sum()/t.oracle.sum()))
print(r.groupby('ver').agg(n=('eff','size'),gap=('gap','sum'),act=('actual','sum'),o=('oracle','sum')))
q=t.drop(r.index); print('eff reactive / other by ver', (100*r.groupby('ver').actual.sum()/r.groupby('ver').oracle.sum()).round(1).to_dict(), (100*q.groupby('ver').actual.sum()/q.groupby('ver').oracle.sum()).round(1).to_dict())

import json
k=r.index; json.dump({x:[float(r.b_own[x]),float(np.clip(r.c_r[x],0,.95))] for x in k},open('analytics/evaluations/v7.8/run9/reactions.json','w'),indent=0)
for v in ['16_12_2026','run8','run9']: open(f'/tmp/w/re_{v}.txt','w').write(','.join(x.split('/')[-1] for x in k if x.startswith(v+'/')))
