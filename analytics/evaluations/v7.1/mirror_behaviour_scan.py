import pandas as pd,numpy as np,glob
rows=[]
for f in glob.glob('data/v7/*.csv')+glob.glob('data/v6.9/**/*.csv',recursive=True):
    d=pd.read_csv(f)
    for cid,g in d.groupby('competition_id'):
        g=g.sort_values(['selling_season','selling_period']).copy()
        g['op']=g.groupby('selling_season').price.shift(1); g['rp']=g.groupby('selling_season').price_competitor.shift(1)
        live=g[(g.price<200)&(g.price_competitor<200)&(g.competitor_has_capacity.astype(str)=='True')].dropna(subset=['op','rp'])
        live=live[(live.op<200)&(live.rp<200)]
        mv=live[(live.price-live.op).abs()>0.3]
        sync=(np.sign(mv.price-mv.op)==np.sign(mv.price_competitor-mv.rp))&((mv.price_competitor-mv.rp).abs()>0.3)&((mv.price-mv.price_competitor).abs()<=2)
        rows.append((f.split('/')[-1][:10],cid,g.competitor_id.iloc[0][:12],round((live.price-live.price_competitor).abs().le(1).mean(),2),
                     round(sync.mean(),2),len(mv),round(((live.price_competitor-live.op).abs()<=0.6).mean(),2)))
r=pd.DataFrame(rows,columns=['file','cid','rival','same1_all','sync_moved','n_moved','copyY'])
pd.set_option('display.width',200); r.to_csv('analytics/evaluations/v7.1/results/sync_scan.csv',index=False)
print(r.sort_values('sync_moved',ascending=False).head(14).to_string()); print(r.sort_values('same1_all',ascending=False).head(12).to_string())
