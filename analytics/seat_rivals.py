"""Rivals with real seats: the rival starts every season with 80 seats, its buyers come from the same demand model as ours, and it sells out when they
are gone (testbed.py replays the logged sell-out days instead, so our price can never change them). Its price is the logged path of a random season plus
its reaction, measured in its own logs:  dev_t = c dev_{t-1} + b (our price - logged)_{t-1} + e (its sales so far - logged season's)_{t-1}.
Usage: python analytics/seat_rivals.py "v7.8/Day 2" analytics/out/seats.csv 50 duopoly.py experiments/duopoly_v82.py experiments/duopoly_v83.py [--every 2] [--offset 0] [--match id,id]
  then: python analytics/same_summary.py duopoly_v82.py analytics/out/seats.csv"""
import sys,os,time,zlib,math; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import same_match as S,numpy as np,pandas as pd; from multiprocessing import Pool; from scipy.special import pdtr
tb=S.tb; OWN={'AirborneTody','AirborneToday','DeftDalmatian','ProficientCivet'}; M={}; ORDER=int(os.environ.get('ORDER','0'))   # 1: the rival's logged seasons in their real order, each once (needed when a version learns its price pattern)
EFFECT=float(os.environ.get('EFFECT','1'))   # 1: our price moves the rival's sales as the demand model says (logs: 1 to 1.25), 0: not at all
def both(th,p,r,tau):                      # expected sales per day of us and the rival; r = None: sold out
    n=math.exp(th[0]+th[3]*tau); m=math.exp(th[1]); b=math.exp(th[2]); f=lambda x:math.exp(max(-50.,min(50.,b*(m-x)))); a=f(p) if p<120 else 0.; c=f(r) if r is not None else 0.; d=1+a+c
    return n*a/d,n*c/d
def rho_fit(th,P,R,C):                     # scale of the rival's sales that explains its sell-out days best
    lam=tb.rival_rate(th,R,np.where(P<120,P,1000.),np.arange(100)/99.); cum=np.c_[np.zeros(len(P)),np.cumsum(np.where(C,lam,0),1)]; T=C.argmin(1); T=np.where(C.all(1),100,T); i=np.arange(len(T)); Z=[]
    for rh in np.linspace(.5,1.2,71):
        a=pdtr(79,rh*cum[i,np.maximum(T-1,0)]); z=pdtr(79,rh*cum[i,T]); L=np.log(.98*np.where(T<100,a-z,z)+2e-4).sum(); Z.append((L,rh))
    top=max(Z); return top[1] if (T<100).sum()>=5 else min(.93,max(r for L,r in Z if L>top[0]-2))      # hardly any sell-out: only an upper limit is known, .93 is typical
def build(g,th):
    P,R,C=[g[x].values.reshape(-1,100) for x in('price','price_competitor','cap')]; P=P.astype(float); R=R.astype(float); Q=np.where(C,R,np.nan); n=np.isfinite(Q).sum(0)
    if n[0]<20: return None
    d=np.arange(100); pr=np.nanmedian(Q,0); ok=n>=5; pr=np.interp(d,d[ok],pr[ok]); PX=np.where(P<120,P,np.nan); po=np.nanmedian(np.where(C,PX,np.nan),0); ok=np.isfinite(po); po=np.interp(d,d[ok],po[ok])
    th=np.array(th); th[1]=min(th[1],math.log(150)); rho=rho_fit(th,P,R,C); lam=np.where(C,rho*tb.rival_rate(th,R,np.where(P<120,P,1000.),d/99.),0); cs=np.cumsum(lam,1); pc=np.nanmedian(np.where(C,cs,np.nan),0); pc=np.interp(d,d[n>=5],pc[n>=5])
    y=Q-pr; top=1.2*math.exp(th[1]); x=np.where(P<120,np.minimum(P,top)-np.minimum(po,top),0.); z=cs-pc; s=slice(3,None); Y=y[s,1:]; X=np.stack([y[s,:-1],x[s,:-1],z[s,:-1]],-1); k=np.isfinite(Y)&np.isfinite(X).all(-1); A,B=X[k],Y[k]; G=np.linalg.inv(A.T@A+1e-3*len(A)*np.eye(3)); w=G@A.T@B; se=np.sqrt(np.mean((B-A@w)**2)*np.diag(G))
    c=float(np.clip(w[0],0,.95)); b=float(np.clip(w[1],0,1)) if w[1]>5*se[1] else 0.; e=float(np.clip(w[2],-1,2)) if abs(w[2])>5*se[2] else 0.; b=min(b,1-c)      # long run at most 1:1
    F=np.where(C,R,np.nan); 
    for s_ in range(len(F)):               # days after the logged sell-out: the usual price of that day, kept at the season's own level
        k=np.isfinite(F[s_]); F[s_]=np.where(k,F[s_],pr+(np.median((F[s_]-pr)[k]) if k.any() else 0))
    return dict(top=top,P=np.minimum(np.where(P<120,P,po),top),R=np.maximum(F,.5),cs=cs,th=th.tolist(),rho=rho,b=b,c=c,e=e,lo=float(np.nanmin(Q)),hi=float(np.nanquantile(Q,.995)),rival=g.competitor_id.iloc[0],so=float((~C).any(1).mean()))
def job(a):
    path,k,n,seed=a; W=M[k]; mod=S._orig(path); mod.poisson=S._FastCdf; info=None; out=[]; tmax=0.; tot=0.; th=W['th']
    for s in range(1,n+1):
        rng=np.random.default_rng(seed*100003+s*7919+zlib.crc32(k.encode())%9973); d1,d2=rng.random(100),rng.random(100); i=rng.integers(len(W['R'])) if not ORDER else (s-1)%len(W['R']); RL,PL,CL=W['R'][i],W['P'][i],W['cs'][i]; own,riv,q1=[],[],[]; l1=l2=80; dev=0.; day=101
        for t in range(1,101):
            r=float(RL[t-1])
            if t>1:
                dev=W['c']*dev+(W['b']*(min(own[-1],W['top'])-PL[t-2]) if own[-1]<120 else 0.)+W['e']*((80-l2)-CL[t-2]); r=float(np.clip(r+dev,min(W['lo'],r),max(W['hi'],r)))*1.; dev=r-float(RL[t-1])
            t0=time.perf_counter(); pr,info=mod.p(s,t,np.array([own,riv]) if t>1 else None,np.array(q1) if t>1 else None,l2>0,info); dt=time.perf_counter()-t0; tmax=max(tmax,dt); tot+=dt; pr=float(pr)
            u,v=both(th,pr,r if l2>0 else None,(t-1)/99.)
            if EFFECT<1 and l2>0: v=both(th,PL[t-1]+EFFECT*(min(pr,120.)-PL[t-1]),r,(t-1)/99.)[1]
            x=min(l1,S._FastPoisson.ppf(d1[t-1],u)) if l1 else 0; y=min(l2,S._FastPoisson.ppf(d2[t-1],v*W['rho'])) if l2 else 0
            own.append(pr); riv.append(r); q1.append(int(x)); l1-=x; l2-=y
            if l2==0 and day==101: day=t+1
        mod.p(s,101,np.array([own,riv]),np.array(q1),l2>0,info); o=np.array(own); o=o[o<120]
        out.append((k,os.path.basename(path),seed,s,float(np.dot(own,q1)),sum(q1),o.mean(),float(np.mean(riv)),day,W['rival'],tmax,tot/(s*100),W['b'],W['e']))
    return out
def load(v,every=1,off=0,match=None):
    tb.set_data(v); d=tb.load(); f=tb.fit_all(d,2); ks=[k for k,g in d.groupby('key') if len(g)%100==0 and len(g)>=5000 and g.competitor_id.iloc[0] not in OWN and not f[k]['copier']]; G=dict(tuple(d.groupby('key'))); r=[]
    for k in ks[off::every]:
        if match and not any(m in k for m in match): continue
        w=build(G[k],f[k]['theta'])
        if w: M[v+'|'+k]=w; r.append(v+'|'+k)
    return r
if __name__=='__main__':
    A=sys.argv[1:]; o=lambda n,dflt:(lambda i:(A.pop(i),A.pop(i))[1])(A.index(n)) if n in A else dflt
    ev,of,mt,seed=int(o('--every',1)),int(o('--offset',0)),o('--match',None),int(o('--seed',1)); V,out,n=A[0].split(','),A[1],int(A[2]); ks=sum([load(v,ev,of,mt.split(',') if mt else None) for v in V],[]); w=pd.DataFrame([dict(rival=M[k]['rival'],rho=M[k]['rho'],b=M[k]['b'],c=M[k]['c'],e=M[k]['e'],so=M[k]['so']) for k in ks]); print(len(ks),w.describe().round(2).to_string(),flush=True)
    J=[(os.path.abspath(p),k,n,seed) for k in ks for p in A[3:]]; R=[]; t0=time.time()
    with Pool(2) as p:
        for i,r in enumerate(p.imap_unordered(job,J)):
            R+=r
            if i%20==19 or i==len(J)-1: pd.DataFrame(R,columns='key algo seed season rev seats own riv soday rival tmax tmean b e'.split()).to_csv(out,index=False); print(i+1,len(J),round(time.time()-t0),flush=True)
