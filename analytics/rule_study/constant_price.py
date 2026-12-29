"""Best constant price of every match with a reacting rival: where it beats the algorithm, the algorithm leaves money behind."""
import sys,os; H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[os.path.join(H,'..')]; import seat_rivals as Q,numpy as np,pandas as pd,math,pickle; from multiprocessing import Pool
# simulate many seasons at once with a constant price per season (sold out -> stop)
def sim(W,price,n=60,seed=3):
    rng=np.random.default_rng(seed); th=W['th']; i=rng.integers(len(W['R']),size=n); l1=np.full(n,80);l2=np.full(n,80);dev=np.zeros(n);rev=np.zeros(n);own=None
    U1=rng.random((100,n));U2=rng.random((100,n)); from scipy.stats import poisson
    for t in range(100):
        r=W['R'][i,t].astype(float)
        if t:
            dev=W['c']*dev+np.where(l1>0,W['b']*(price-W['P'][i,t-1]),0)+W['e']*((80-l2)-W['cs'][i,t-1]); q=np.clip(r+dev,np.minimum(W['lo'],r),np.maximum(W['hi'],r)); dev=q-r; r=q
        N=math.exp(th[0]+th[3]*t/99);m=math.exp(th[1]);b=math.exp(th[2]); f=lambda x:np.exp(np.clip(b*(m-x),-50,50)); a=np.where(l1>0,f(price),0);c=np.where(l2>0,f(r),0);d=1+a+c
        x=np.minimum(l1,poisson.ppf(U1[t],N*a/d+1e-12)); y=np.minimum(l2,poisson.ppf(U2[t],N*c/d*W['rho']+1e-12)); x=np.maximum(x,0);y=np.maximum(y,0); rev+=price*x;l1=l1-x;l2=l2-y
    return rev.mean()
def one(k):
    W=Q.M[k]; g=np.r_[np.arange(2,20,2),np.arange(20,100,4)]; v=[sim(W,float(p)) for p in g]; j=int(np.argmax(v)); return k,W['rival'],W['b'],W['c'],float(g[j]),v[j]
if __name__=='__main__':
    ks=sum([Q.load(v) for v in ('v8.6 and v8.3','12-26-2026','v8/Day 1')],[])
    with Pool(2) as p: r=pd.DataFrame(p.map(one,ks),columns='key rival b c pbest const'.split())
    r.to_pickle(os.path.join(H,'..','out','constant_price.pkl')); print(len(r))
