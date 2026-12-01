import sys, json, glob, numpy as np, pandas as pd
sys.path.insert(0,'analytics'); import rival_bot
data, cid, out = sys.argv[1], sys.argv[2], sys.argv[3]
for f in glob.glob(f'data/{data}/**/*.csv', recursive=True):
    d = pd.read_csv(f); g = d[d.competition_id == cid]
    if len(g): break
g = g.sort_values(['selling_season', 'selling_period'])
P = g.price.values.reshape(-1, 100); R = g.price_competitor.values.reshape(-1, 100)
cap = g.competitor_has_capacity.astype(str).str.lower().eq('true').values.reshape(-1, 100)
ok = cap & (P < 200) & (R < 200)
q = rival_bot.fit(P, R, ok); json.dump(q, open(out, 'w')); print(cid, 'coef a,c,b,d,g', np.round(q['coef'], 2))
