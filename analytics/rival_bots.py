"""Our versions against rivals that think, in 8 invented markets: best = Poisson demand + DP, assumes we repeat yesterday's price;
under = just below our price of yesterday, between a floor and a ceiling; or any algorithm file. Both sides have 80 seats.
Usage: python analytics/rival_bots.py analytics/out/bots.csv 60 best,under,duopoly.py duopoly.py experiments/duopoly_v82.py"""
import sys,os,time,json,zlib; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import same_match as S,numpy as np,pandas as pd; from multiprocessing import Pool
tb=S.tb; G=np.arange(3.,100.,.5)
class Best:      # Poisson-model rival: knows demand, plans seats with a DP, assumes we repeat yesterday's price
    def __init__(s,th): s.th=th; s.c={}
    def price(s,t,mine,riv,left,rng):
        q=round((mine[-1] if mine and mine[-1]<150 else 45)/2)*2; 
        if q not in s.c:
            import oracle as O; s.c[q]=O.dp_solve(s.th,np.full(100,float(q)),np.arange(3.,100.1,1.))[1]
        return float(s.c[q][t][left])+rng.normal(0,.3)
class Under:     # posts just below our price of yesterday between a floor and a ceiling (FierceDuck pattern)
    def __init__(s,th): m=np.exp(th[1]); s.top=min(75.,.9*m); s.fl=.35*s.top
    def price(s,t,mine,riv,left,rng):
        if not mine or mine[-1]>150: return s.top
        x=mine[-1]-rng.choice([.3,1.]); return s.top if x<s.fl or x>s.top else x
def job(a):
    path,name,th,n,rk=a; mod=S._orig(path); mod.poisson=S._FastCdf; info=None; th=np.array(th); out=[]; B=None if rk.endswith('.py') else {'best':Best,'under':Under}[rk](th); 
    if B is None: B2=S._orig(rk); B2.poisson=S._FastCdf; i2=None
    for s in range(1,n+1):
        rng=np.random.default_rng(s*7919+zlib.crc32(name.encode())%9973); d1,d2=rng.random(100),rng.random(100); o,r,q1,q2=[],[],[],[]; l1=l2=80
        for t in range(1,101):
            pr,info=mod.p(s,t,np.array([o,r]) if t>1 else None,np.array(q1) if t>1 else None,l2>0,info); pr=float(pr)
            if B is None: x,i2=B2.p(s,t,np.array([r,o]) if t>1 else None,np.array(q2) if t>1 else None,l1>0,i2); x=float(x)
            else: x=B.price(t,o,r,l2,rng) if l2>0 else 999.
            tau=(t-1)/99.; a_=int(min(l1,S._FastPoisson.ppf(d1[t-1],tb.rate(th,pr,x if l2 else 1000.,tau)))) if l1 else 0; b_=int(min(l2,S._FastPoisson.ppf(d2[t-1],tb.rate(th,x,pr if l1 else 1000.,tau)))) if l2 else 0
            o.append(pr);r.append(x);q1.append(a_);q2.append(b_);l1-=a_;l2-=b_
        mod.p(s,101,np.array([o,r]),np.array(q1),l2>0,info)
        if B is None: B2.p(s,101,np.array([r,o]),np.array(q2),l1>0,i2)
        a1=np.array(o); out.append((os.path.basename(rk)+'|'+name,os.path.basename(path),1,s,float(np.dot(o,q1)),sum(q1),a1[a1<150].mean(),float(np.mean(np.minimum(r,150))),float(np.dot(r,q2))))
    return out
if __name__=='__main__':
    out,n,rk=sys.argv[1],int(sys.argv[2]),sys.argv[3].split(','); A=sys.argv[4:]
    L=np.log; MK={'n%.1f_m%d_b%.2f'%(a,m,b):[L(a),L(m),L(b),.65] for a,m,b in [(.35,45,.25),(.6,35,.3),(.6,55,.15),(.9,45,.3),(1.2,40,.2),(1.4,60,.3),(1.8,45,.5),(2.2,60,.25)]}
    J=[(os.path.abspath(p),k,v,n,os.path.abspath(r) if r.endswith('.py') else r) for r in rk for k,v in MK.items() for p in A]; R=[];t0=time.time()
    with Pool(2) as p:
        for i,r in enumerate(p.imap_unordered(job,J)):
            R+=r
            if i%10==9 or i==len(J)-1: pd.DataFrame(R,columns='key algo seed season rev seats own riv rrev'.split()).to_csv(out,index=False); print(i+1,len(J),round(time.time()-t0),flush=True)
