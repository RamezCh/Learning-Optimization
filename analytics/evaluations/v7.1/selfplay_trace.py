import sys, json, numpy as np, importlib.util
sys.path.insert(0,'analytics'); import testbed as tb
from scipy.stats import poisson
def mod(path,tag):
    s=importlib.util.spec_from_file_location(tag,path); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
A,B=mod(sys.argv[1],'A'),mod(sys.argv[1],'B')
F=json.load(open('analytics/demand_fits_v7.json')); theta=np.array(F[[k for k in F if sys.argv[2] in k][0]]['theta'])
ia=ib=None
for s in range(1,int(sys.argv[3])+1):
    rng=np.random.default_rng(100003+s*7919); da,db=rng.random(100),rng.random(100)
    pa,pb,sa,sb=[],[],[],[]; la=lb=80; modes=[]
    for t in range(1,101):
        ha=np.array([pa,pb]) if t>1 else None; hb=np.array([pb,pa]) if t>1 else None
        p1,ia=A.p(s,t,ha,np.array(sa) if t>1 else None,lb>0,ia); p2,ib=B.p(s,t,hb,np.array(sb) if t>1 else None,la>0,ib)
        modes.append(('M' if ia.get('mirror_on_today') else '')+('F' if A._explicit_follower(ia) else '')+('C' if A._rival_is_copier(ia) else ''))
        r1=p2 if lb>0 else 1000.; r2=p1 if la>0 else 1000.; tau=(t-1)/99
        q1=int(min(la,poisson.ppf(da[t-1],tb.rate(theta,p1,r1,tau)))) if la>0 else 0
        q2=int(min(lb,poisson.ppf(db[t-1],tb.rate(theta,p2,r2,tau)))) if lb>0 else 0
        la-=q1; lb-=q2; pa.append(float(p1)); pb.append(float(p2)); sa.append(q1); sb.append(q2)
    A.p(s,101,np.array([pa,pb]),np.array(sa),lb>0,ia); B.p(s,101,np.array([pb,pa]),np.array(sb),la>0,ib)
    from collections import Counter
    mc=ia.get('mirror_checks',[])
    print(s, round(np.dot([x if x<120 else 0 for x in pa],sa)), 'p@10,30,60,90', [round(pa[i]) for i in (9,29,59,89)], [round(pb[i]) for i in (9,29,59,89)], 'latched',ia.get('mirror_latched'), 'mc',round(np.mean(mc),2) if mc else None,len(mc), dict(Counter(modes)), 'fit',ia.get('logit_fitted'), 'follow', ia.get('follow_hits'),ia.get('follow_n'))
