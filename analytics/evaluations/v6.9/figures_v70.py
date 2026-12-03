"""Figures for EVALUATION.md Part A (v7.0): imgs/v70_results.png, imgs/v70_by_market.png.
Usage: python analytics/evaluations/v6.9/figures_v70.py   (after summarize_v70.py)"""
import os, sys
import numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "analytics"))
from plot_style import apply_style, COLORS, plt  # noqa: E402
apply_style()
O = os.path.dirname(os.path.abspath(__file__))

s = pd.read_csv(os.path.join(O, "e70_summary.csv"))
s = s.iloc[::-1].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(9, 0.42 * len(s) + 1.2))
y = np.arange(len(s))
col = [COLORS["ours"] if c >= 0 else COLORS["warn"] for c in s.change]
ax.barh(y, s.change, color=col, height=0.55)
ax.errorbar(s.change, y, xerr=[s.change - s.lo, s.hi - s.change], fmt="none", ecolor=COLORS["dark"], capsize=3, lw=1)
for i, r in s.iterrows():
    ax.text(max(r.hi, r.change, 0) + 0.15, i, f"{r.change:+.2f}%   {int(r.better)} better / {int(r.worse)} worse",
            va="center", fontsize=8, color=COLORS["dark"])
ax.set_yticks(y); ax.set_yticklabels(s.check, fontsize=8)
ax.axvline(0, color=COLORS["dark"], lw=0.8)
ax.set_xlabel("Revenue change of v7.0 vs v6.9 (%), 95% bootstrap interval over matches")
ax.set_title("v7.0 vs v6.9: same buyers, same rival prices")
ax.set_xlim(min(-1, s.lo.min() - 0.5), s.hi.max() + 4.5)
fig.savefig(os.path.join(ROOT, "imgs", "v70_results.png")); plt.close(fig)

t = pd.read_csv(os.path.join(O, "e70_tb69.csv"))
t = t[t["duopoly_v69.py"] > 0].copy()
t["ch"] = 100 * (t["duopoly.py"] / t["duopoly_v69.py"] - 1)
t["mkt"] = np.maximum(t.actual, 10) / 100.0
fig, ax = plt.subplots(figsize=(9, 4.6))
dead = t.actual < 10000
ax.scatter(t.mkt[~dead], t.ch[~dead], color=COLORS["ours"], s=28, label="normal markets (test bed reliable)")
ax.scatter(t.mkt[dead], np.minimum(t.ch[dead], 60), color=COLORS["amber"], marker="^", s=40,
           label="near-dead markets (< $100/season real revenue; test bed unreliable, capped at +60% in plot)")
ax.axhline(0, color=COLORS["dark"], lw=0.8)
ax.set_xscale("log"); ax.set_xlabel("Real revenue per season in the logged match ($, log scale)")
ax.set_ylabel("v7.0 vs v6.9 (%)")
ax.set_title("data/v6.9, 100 seasons: where the change comes from")
ax.legend(loc="center left", fontsize=8)
from matplotlib.ticker import FuncFormatter
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}" if v >= 1 else f"${v:g}"))
fig.savefig(os.path.join(ROOT, "imgs", "v70_by_market.png")); plt.close(fig)
print("figures written")
