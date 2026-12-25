"""Does our price move the rival's sell-out day? Likelihood of the logged sell-out days when the rival's sales are Poisson(rho * rate(its price, x_t)) with
x_t = our usual price of the day + g * (our price - usual price): g = 0 no effect, g = 1 as the demand model says. PL=1: placebo, our price deviations
from another season. Result (186 matches, runs 5-10): best g 1.25 (1.0 to 1.25), placebo 0; real / model sales of the rival 0.92, sd 0.06.
Usage: python analytics/sellout_response.py "v7.8/Day 2,v8/Day 1"   (writes analytics/out/sellout_response_<0|1>.pkl and prints the summary)"""
import sys,json,glob,os,numpy as np,pandas as pd; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import testbed as tb; from scipy.stats import poisson,chi2; from multiprocessing import Pool
OWN={'AirborneTody','DeftDalmatian','ProficientCivet'}; GR=np.arange(-1.,2.51,.25); PL=int(os.environ.get('PL','0')); WT=1; RH=np.exp(np.linspace(np.log(.3),np.log(3),70))
def job(a):
    k,rv,th,P,R,C,Y=a; th=np.array(th); th[1]=min(th[1],np.log(150)); tau=np.arange(100)/99.; T=[];keep=[]
    for s in range(5,len(P)):
        o=np.where(~C[s])[0]
        if len(o) and (o[0]<5 or C[s][o[0]:].any()): continue
        T.append(o[0] if len(o) else 100); keep.append(s)
    T=np.array(T); keep=np.array(keep)
    if len(T)<30 or (T<100).sum()<8: return None
    P,R=P[keep].astype(float).copy(),R[keep].astype(float).copy(); so=P>=120; P[so]=np.nan; C2=C[keep]; Q=np.where(C2,P,np.nan); n_=np.isfinite(Q).sum(0); pb=np.nanmedian(Q,0); ok=n_>=5; pb=np.interp(np.arange(100),np.arange(100)[ok],pb[ok])
    if PL: rg=np.random.default_rng(1); D=np.where(np.isfinite(Q),Q-pb,0.); D=D[rg.permutation(len(D))]; P=np.where(so,np.nan,pb+D)      # placebo: our price deviations from another season
    if WT: P=np.where(C2,P,np.nan); P=np.where(np.isfinite(P),P,pb)
    L=np.zeros((len(GR),len(RH)))
    for i,g in enumerate(GR):
        X=pb+g*(P-pb); X=np.where(so,1000.,np.clip(X,.5,200)); lam=tb.rival_rate(th,R,X,tau); cum=np.c_[np.zeros(len(P)),np.cumsum(lam,1)]
        a0=cum[np.arange(len(T)),np.maximum(T-1,0)]; a1=cum[np.arange(len(T)),T]     # sold out during day T-1 (index), flag 0 from T
        for j,rh in enumerate(RH):
            c1=poisson.cdf(79,rh*a1); c0=poisson.cdf(79,rh*a0); L[i,j]=np.log((.98*np.maximum(np.where(T<100,c0-c1,c1),0)+.02/100)).sum()
    return dict(key=k,rival=rv,n=len(T),so=(T<100).mean(),sdT=T[T<100].std(),sdp=np.nanmean(np.nanstd(np.where(C2,P,np.nan),0)),L=L.max(1).tolist(),rho=RH[L.argmax(1)].tolist())
if __name__=='__main__':
    V=sys.argv[1].split(','); J=[]
    for v in V:
        tb.set_data(v); d=tb.load(); f=tb.fit_all(d,2)
        for k,g in d.groupby('key'):
            if len(g)%100 or len(g)<5000 or g.competitor_id.iloc[0] in OWN or f[k]['copier']: continue
            A=[g[c].values.reshape(-1,100) for c in('price','price_competitor','cap','demand')]
            if (~A[2]).any(1).sum()<8: continue
            J.append((v+'|'+k,g.competitor_id.iloc[0],f[k]['theta'],*A))
    print(len(J),flush=True)
    with Pool(2) as p: R=[x for x in p.map(job,J,chunksize=2) if x]
    r=pd.DataFrame(R); r.to_pickle(os.path.join(tb.OUT,'sellout_response_%d.pkl'%PL)); L=np.array(r.L.tolist()); rng=np.random.default_rng(0); b=[GR[L[rng.integers(len(L),size=len(L))].sum(0).argmax()] for _ in range(2000)]; print(len(r),'matches, best g',GR[L.sum(0).argmax()],np.quantile(b,[.025,.975]),'matches where g = 1 beats g = 0:',(L[:,8]>L[:,4]).sum(),'rho',np.mean([x[8] for x in r.rho]).round(3))
