import pandas as pd, numpy as np, json, sys
sys.path.insert(0,'analytics'); import testbed as tb
VERS=sys.argv[1:] or ['v7.5','v7.6','v7.7','q-learning']
rows=[]; mono=[]
for v in VERS:
    s=pd.read_csv(f'analytics/oracle_{v}.csv'); s['acct']=s.key.str.split('/').str[1].str.split('_').str[0]
    days=pd.read_csv(f'analytics/oracle_days_{v}.csv.gz')
    tb.set_data(v); d=tb.load(); fits=json.load(open(tb.FITS))
    d['pred']=np.concatenate([tb.rate(np.array(fits[k]['theta']),g.price.values,g.rival_eff.values,g.tau.values) for k,g in d.groupby('key',sort=False)])
    d['rev']=d.price*d.demand
    m=d[~(d.rival_eff<200)]; tot=d.groupby('key').rev.sum()
    for acct,g in s.groupby('acct'):
        e=lambda x: x.actual.sum()/x.o1_floor1.sum()
        keys=g.key.unique(); mm=m[m.key.isin(keys)]; dd=days[days.key.isin(keys)&~days.rival_selling]
        rows.append(dict(version=v,acct=acct,matches=len(keys),whole=e(g),s1=e(g[g.season==1]),s2_100=e(g[g.season>1]),
            mono_rev_share=mm.rev.sum()/d[d.key.isin(keys)].rev.sum(), mono_days=len(mm)/len(d[d.key.isin(keys)]),
            mono_sales_vs_model=mm.demand.sum()/mm.pred.sum(),
            mono_price=dd.ours.mean(), mono_o1_price=dd.o1_price.mean(), mono_gap=(dd.ours-dd.o1_price).mean(),
            mono_gap_med=(dd.ours-dd.o1_price).median()))
r=pd.DataFrame(rows); pd.set_option('display.width',250); print(r.round(3).to_string())
r.to_csv('/tmp/eval.csv',index=False)
