"""Rivals that follow our price, rebuilt from their logs: r_t = b1 p_{t-1} + b2 p_{t-2} + c1 r_{t-1} + c2 r_{t-2} + day trend + a logged
error, only matches with a clear answer (long-run slope 0.3-1.15). Buyers from the fitted demand. The rivals are linear, so gains are optimistic.
Usage: python analytics/followers.py "v8/Day 1,16_12_2026" analytics/out/followers.csv 60 duopoly.py experiments/duopoly_v87.py
  then: python analytics/same_summary.py duopoly.py analytics/out/followers.csv"""
import sys,os,time,json,zlib; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import same_match as S,numpy as np,pandas as pd; from multiprocessing import Pool
tb=S.tb; M={}; JUMPS=int(os.environ.get('JUMPS','0'))   # 1: days on which the rival jumps far off its own rule ($150, $5) are found and replayed, seasons in real order
MIN_B=float(os.environ.get('MIN_B','.12'))   # share of our move the rival copies the next day; .04 includes slow followers
MAX_LR=float(os.environ.get('MAX_LR','1.15'))   # 1.5 includes rivals that copy more than our whole move
OWN={'AirborneTody','DeftDalmatian','ProficientCivet'}
def build(v,k,g,m=100.):
    P,R,C=[g[x].values.reshape(-1,100) for x in ('price','price_competitor','cap')];P=P.astype(float);R=np.where(C,R,np.nan).astype(float);P=np.minimum(np.where(P<120,P,np.nan),1.2*m)      # the rival does not react to prices far above what buyers pay (m)
    s0=5;Y=R[s0:,2:];X=[P[s0:,1:-1],P[s0:,:-2],R[s0:,1:-1],R[s0:,:-2],np.ones(Y.shape),np.broadcast_to(np.linspace(0,1,98),Y.shape)]
    ok=np.isfinite(Y)&np.all([np.isfinite(x) for x in X],axis=0)
    if JUMPS:                                                          # the rival's jumps are replayed as logged; its answer is measured without them
        J=np.zeros(R.shape,bool); A_=np.stack(X,-1)
        base=np.isfinite(Y)&np.isfinite(A_).all(-1); w=np.zeros(6); w[0]=1.       # start: it posts our price of yesterday
        for it in range(12):
            res=np.where(np.isfinite(Y),Y-np.nan_to_num(A_)@w,np.nan); far=max(15.,5*1.4826*np.nanmedian(np.abs(res[base]))); J[:]=False; J[s0:,2:]=np.nan_to_num(np.abs(res))>far
            good=base&~(J[s0:,2:]|J[s0:,1:-1]|J[s0:,:-2]); w=np.linalg.lstsq(A_[good],Y[good],rcond=None)[0]
        ok&=good
    if ok.sum()<1500: return None
    A=np.stack([x[ok] for x in X],1);y=Y[ok];b=np.linalg.lstsq(A,y,rcond=None)[0];e=np.full(Y.shape,0.);e[ok]=y-A@b
    se=np.sqrt(e[ok].var()*np.linalg.pinv(A.T@A)[0,0]);d=1-b[2]-b[3]
    lr=(b[0]+b[1])/max(d,.02)
    if not(b[0]>MIN_B and b[0]/se>8 and .3<lr<MAX_LR and d>.02): return None
    return dict(top=1.2*m,J=J[s0:] if JUMPS else None,b=b,e=e,R=R[s0:],C=C[s0:],lr=lr,lo=np.nanmin(np.where(J,np.nan,R)) if JUMPS else np.nanmin(R),hi=np.nanquantile(np.where(J,np.nan,R) if JUMPS else R,.99),rival=g.competitor_id.iloc[0])
def job(a):
    path,v,k,th,n,seed=a; E=M[(v,k)]; mod=S._orig(path); mod.poisson=S._FastCdf; info=None; out=[]; b=E['b']
    for s in range(1,n+1):
        rng=np.random.default_rng(seed*100003+s*7919+zlib.crc32(k.encode())%9973); dr=rng.random(100); i=(s-1)%len(E['R']) if JUMPS else rng.integers(len(E['R'])); r2=np.nan_to_num(E['R'][i,:2],nan=np.nanmedian(E['R'][:,:2])); own,riv,sold,shown=[],[],[],[]; left=80
        for t in range(1,101):
            cap=bool(E['C'][i,t-1])
            if t<=2: r=float(r2[t-1])
            else: 
                o=[min(x,E['hi']*1.3,E['top']) for x in own[-2:]]; r=float(np.clip(b[0]*o[1]+b[1]*o[0]+b[2]*riv[-1]+b[3]*riv[-2]+b[4]+b[5]*(t-3)/97.+E['e'][i,t-3],E['lo'],E['hi']))
            z=float(E['R'][i,t-1]) if JUMPS and E['J'][i,t-1] and np.isfinite(E['R'][i,t-1]) else r      # what we see today
            pr,info=mod.p(s,t,np.array([own,shown]) if t>1 else None,np.array(sold) if t>1 else None,cap,info); pr=float(pr)
            q=min(left,S._FastPoisson.ppf(dr[t-1],tb.rate(th,pr,z if cap else 1000.,(t-1)/99.))) if left>0 else 0
            left-=q; own.append(pr);riv.append(r);shown.append(z);sold.append(int(q))
        mod.p(s,101,np.array([own,shown]),np.array(sold),bool(E['C'][i,-1]),info); a_=np.array(own); m_=a_<120
        out.append((v+k,os.path.basename(path),seed,s,float(np.dot(own,sold)),sum(sold),a_[m_].mean(),np.mean(shown)))
    return out
def load(V):
    F={}
    for v in V:
        tb.set_data(v); d=tb.load(); f=tb.fit_all(d,2)
        for k,g in d.groupby('key'):
            if len(g)%100 or len(g)<9000 or g.competitor_id.iloc[0] in OWN: continue
            e=build(v,k,g,float(np.exp(f[k]['theta'][1])))
            if e: M[(v,k)]=e; F[(v,k)]=np.array(f[k]['theta'])
    return F
if __name__=='__main__':
    V=sys.argv[1].split(','); out=sys.argv[2]; n=int(sys.argv[3]); A=sys.argv[4:]; F=load(V)
    print(len(F)); print(' '.join('%s:%s(%.1f)'%(k[1].split('/')[-1],M[k]['rival'],M[k]['lr']) for k in F),flush=True); R=[];t0=time.time(); J=[(os.path.abspath(p),*k,F[k],n,1) for k in F for p in A]
    with Pool(2) as p:
        for i,r in enumerate(p.imap_unordered(job,J)):
            R+=r
            if i%10==9 or i==len(J)-1: pd.DataFrame(R,columns='key algo seed season rev seats own riv'.split()).to_csv(out,index=False); print(i+1,len(J),round(time.time()-t0),flush=True)
