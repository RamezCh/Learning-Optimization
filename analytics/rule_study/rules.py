"""Switch rules of the algorithm on and off, one at a time, on the same matches and buyers.
Usage: python analytics/rule_study/rules.py out.csv SEASONS EVERY OFFSET base,TRUE_MARKET,coop_off,...   (rule@other_file.py uses another version)
Env RUNS: comma list of data folders; env KEYS: file with match keys. Then: python analytics/rule_study/summary.py base out.csv"""
import sys,os,time; H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H,os.path.join(H,'..')]; import seat_rivals as Q,fast,numpy as np,pandas as pd; from multiprocessing import Pool
BASE=os.path.join(H,'..','..','experiments','duopoly_v90.py')
def S(**k): return lambda D,W:[setattr(D,a,b) for a,b in k.items()]
def true(D,W):
    def f(st): st['logit_theta']=[float(x) for x in W['th']]; st['logit_fitted']=True
    D._fit_logit_demand=f; o=D._initialize_or_get_state
    def g(i,s): st=o(i,s); f(st); return st
    D._initialize_or_get_state=g
def legacy(D,W): pass
V={'base':S(),'combo':S(EXPLORE_MIN_GAIN=.05,LAG_PAUSE=0,LAG_MIN_T=3.,RIVAL_PATH_SEASONS=5),'A':S(SEAT_FOLLOWER_GAIN=None),'gap1':S(EXPLORE_GAP=1.),'gap3':S(EXPLORE_GAP=3.),'step2':S(EXPLORE_STEPS=(1.1,1.2,1.35,1.5,1.75,2.)),'gain5':S(EXPLORE_MIN_GAIN=.05),'max8':S(EXPLORE_MAX=8),'from2':S(EXPLORE_FROM=2),'noexp':S(EXPLORE_M=False,LOGIT_WINDOW=3000),'noplan':S(PLAN_BY_RESULT=False),'TRUE_MARKET':true,
'floor18_off':S(UNCONSTRAINED_FLOOR=1.,MIN_PRICE=1.,LOW_DEMAND_MIN_PRICE=1.),'slack_mode_off':S(CAPACITY_SLACK=-1.),'follower_plan_off':S(LAG_DP=False),'seat_plan_off':S(SEAT_DP=False),'coop_off':S(COOP_PRICING=False),
'cheap_rival_floor_off':S(LOW_FLOOR_CHEAP_RIVAL=False),'reaction_test_off':S(REACT_TEST=False),'uncertainty_off':S(RIVAL_UNCERTAINTY_TODAY=False),'reaction_today_off':S(RIVAL_REACTION_TODAY=False),'rival_path_off':S(RIVAL_PATH_IN_DP=False,RIVAL_PATH_IN_SIZING=False),
'rival_sellout_off':S(RIVAL_SELLOUT_IN_DP=False),'rival_inventory_off':S(RIVAL_INVENTORY_IN_DP=False),'mono_learn_off':S(MONO_LEARN=False),
'all_data':S(LOGIT_WINDOW=100000,TRAINING_WINDOW_SIZE=100000),'refit10':S(LOGIT_REFIT_EVERY=10),'dp_refresh1':S(DP_REFRESH_DAYS=1),
'seat_from2':S(SEAT_FROM_SEASON=2),'seat_gain0':S(SEAT_MIN_GAIN=0.),'seat_gain1':S(SEAT_MIN_GAIN=.01),'seat_check_off':S(SEAT_PAUSE=0),'lag_check_off':S(LAG_PAUSE=0),'lag_levels30':S(LAG_LEVELS=30),'lag_t3':S(LAG_MIN_T=3.),'path20':S(RIVAL_PATH_SEASONS=20),'path5':S(RIVAL_PATH_SEASONS=5)}
def mk(k):
    n,_,base=k.partition('@'); return n,(base or BASE)
def job(a):
    var,k,n,seed=a; nm,base=mk(var); o=Q.S._orig
    def g(p): D=o(p); fast.patch(D); V[nm](D,Q.M[k]); return D
    Q.S._orig=g
    try: r=Q.job((base,k,n,seed))
    finally: Q.S._orig=o
    return [(x[0],var,x[2],x[3],x[4],x[5],x[6],x[7],x[8],x[9],x[10],x[11]) for x in r]
RUNS=os.environ.get('RUNS','v8.6 and v8.3,12-26-2026,v8/Day 1').split(',')
def KEYS():
    w=open(os.environ['KEYS']).read().split('\n'); return [k for v in RUNS for k in Q.load(v,match=[x.split('/')[-1] for x in w]) if k in w]
if __name__=='__main__':
    out,n,ev,of,vs=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]; vs=list(V) if vs=='all' else vs.split(','); ks=sum([Q.load(v,ev,of) for v in RUNS],[]) if not os.environ.get('KEYS') else KEYS(); J=[(v,k,n,1) for v in vs for k in ks]; print(len(ks),len(J),flush=True); R=[]; t0=time.time()
    with Pool(2) as p:
        for i,r in enumerate(p.imap(job,J)):
            R+=r
            if i%len(ks)==len(ks)-1: pd.DataFrame(R,columns='key algo seed season rev seats own riv soday rival tmax tmean'.split()).to_csv(out,index=False); print(vs[i//len(ks)],round(time.time()-t0),flush=True)
