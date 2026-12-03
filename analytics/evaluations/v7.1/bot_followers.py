import sys, json, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0,'analytics'); import selfplay as sp
F = json.load(open('analytics/demand_fits_v6.9.json'))
def run(a):
    algo, cid, seed = a
    key = [k for k in F if cid in k][0]
    out = sp.play((algo, f'bot:analytics/evaluations/v7.1/bots/{cid}.json', np.array(F[key]['theta']), 30, seed))
    late = [r for r in out if r['season'] > 5]
    return dict(algo=algo.split('/')[-1], cid=cid, seed=seed, rev=np.mean([r['rev_a'] for r in late]), p=np.nanmean([r['p_a'] for r in late]), r=np.nanmean([r['p_b'] for r in late]))
if __name__ == '__main__':
    jobs = [(a, c, s) for a in ['duopoly.py', 'analytics/experiments/duopoly_v70.py'] for c in ['3tAJfD', '36xQfo'] for s in (1, 2)]
    with Pool(2) as p: df = pd.DataFrame(p.map(run, jobs, chunksize=1))
    df.to_csv('analytics/evaluations/v7.1/results/bot_follow.csv', index=False); print(df.groupby(['cid', 'algo'])[['rev', 'p', 'r']].mean().round(1))
