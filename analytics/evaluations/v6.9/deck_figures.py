"""Figures for the presentation (imgs/deck/*.png). Palette checked with the dataviz validator:
teal #00897B, coral #E76F51, blue #3B7DD8, gold #D4A017 (gold only with direct labels)."""
import os, sys, json
import numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "analytics"))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import duopoly as D
import testbed as tb

TEAL, CORAL, BLUE, GOLD = "#00897B", "#E76F51", "#3B7DD8", "#B8860B"
INK, SOFT, GRID = "#1F2A44", "#5A6478", "#E6E2DA"
OUT = os.path.join(ROOT, "imgs", "deck")
PRES = os.path.join(ROOT, "analytics", "evaluations", "presentation")
plt.rcParams.update({"text.parse_math": False, "font.size": 15, "axes.edgecolor": "#C9C3B8", "axes.labelcolor": INK,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.titlesize": 18, "axes.titleweight": "bold",
                     "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID, "grid.linestyle": "-",
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
                     "axes.facecolor": "white", "savefig.dpi": 170, "savefig.bbox": "tight", "legend.frameon": False})
FITS = json.load(open(os.path.join(ROOT, "analytics", "demand_fits_v6.9.json")))
tb.set_data("v6.9"); DATA = tb.load()
KEY = [k for k in FITS if k.endswith("QJUrrM")][0]
TH = np.array(FITS[KEY]["theta"])


def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); plt.close(fig); print(name)


def demand_visual():
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.4))
    days = np.arange(1, 101); tau = (days - 1) / 99
    C = np.array([np.exp(np.array(f["theta"])[0] + np.array(f["theta"])[3] * tau) for f in FITS.values()])
    lo, med, hi = np.percentile(C, [10, 50, 90], axis=0)
    ax[0].fill_between(days, lo, hi, color=TEAL, alpha=0.15, label="10%-90% of the 60 markets")
    ax[0].plot(days, med, color=TEAL, lw=3, label="median market")
    ax[0].plot(days, np.exp(TH[0] + TH[3] * tau), color=CORAL, lw=2.5, ls="--", label="market A")
    ax[0].text(100, hi[-1] + 0.12, f"{hi[-1]:.1f}", color=TEAL, ha="right", fontsize=13); ax[0].text(100, med[-1] + 0.12, f"{med[-1]:.1f}", color=TEAL, ha="right", fontsize=13)
    ax[0].text(1.5, hi[0] + 0.12, f"{hi[0]:.1f}", color=TEAL, fontsize=13); ax[0].text(1.5, med[0] + 0.12, f"{med[0]:.1f}", color=TEAL, fontsize=13)
    ax[0].set_title("Buyers arriving per day: fitted n·e^(kτ), latest tournament"); ax[0].set_xlabel("Day of the season"); ax[0].set_ylabel("Buyers per day (all options)")
    ax[0].legend(loc="upper left", fontsize=13); ax[0].set_xlim(1, 100); ax[0].set_ylim(0, max(hi) * 1.25)
    g = DATA[(DATA.key == KEY) & (DATA.price < 120) & (DATA.rival_eff < 120)].copy()
    g["arr"] = np.exp(TH[0] + TH[3] * g.tau.values)
    g["bin"] = pd.cut(g.price - g.rival_eff, [-40, -12, -8, -4, 0, 4, 8, 40])
    a_ = g.groupby("bin", observed=True).agg(sold=("demand", "sum"), arr=("arr", "sum"), n=("demand", "size"), gap=("price", lambda x: 0)).reset_index()
    mid = g.groupby("bin", observed=True).apply(lambda h: (h.price - h.rival_eff).mean()).values
    a_["share"] = a_.sold / a_.arr; a_["mid"] = mid; a_ = a_[a_.n >= 150]
    gp = np.linspace(-30, 25, 200); r0 = 51.0
    o = np.exp(np.exp(TH[2]) * (np.exp(TH[1]) - (r0 + gp))); t = np.exp(np.exp(TH[2]) * (np.exp(TH[1]) - r0))
    ax[1].plot(gp, o / (1 + o + t), color=CORAL, lw=3, label="model: e^b(m-p) / (1 + e^b(m-p) + e^b(m-r))")
    ax[1].scatter(a_.mid, a_.share, s=np.clip(a_.n / 12, 30, 300), color=TEAL, zorder=3, label="observed: seats sold / buyers arriving")
    ax[1].axvline(0, color=SOFT, ls="--", lw=1.2); ax[1].text(0.8, 0.95, "same price\nas the rival", color=SOFT, fontsize=12, va="top")
    ax[1].set_title("Market A: share of arriving buyers who choose us"); ax[1].set_xlabel("Our price minus the rival's price ($)"); ax[1].set_ylabel("Share choosing us")
    ax[1].legend(loc="lower left", fontsize=12); ax[1].set_ylim(0, 1.06); ax[1].set_xlim(-30, 25)
    print(a_[["bin", "share", "n"]].round(3))
    fig.tight_layout(); save(fig, "demand_visual.png")
    print("arrivals day1 med/p90", med[0].round(2), hi[0].round(2), "day100 med/p90", med[-1].round(2), hi[-1].round(2))


def policy_map():
    rival = float(DATA[(DATA.key == KEY) & (DATA.rival_eff < 200)].rival_eff.median())
    V, P = D._dp_values(TH, rival, 1, floor=18.0)
    M = np.array([[P[t][s] for s in range(1, 81)] for t in range(1, 101)])
    fig, ax = plt.subplots(figsize=(10, 6.2))
    im = ax.imshow(M.T, origin="lower", aspect="auto", extent=[1, 100, 1, 80], cmap="YlGnBu")
    cb = fig.colorbar(im, ax=ax); cb.set_label("Optimal price today ($)")
    ax.set_xlabel("Day of the season"); ax.set_ylabel("Seats left"); ax.grid(False)
    ax.set_title(f"Market A: the DP's price for every (day, seats left), rival at ${rival:.0f}")
    save(fig, "policy_map.png"); print("policy range", M.min(), M.max(), "day1 80 seats", M[0, 79], "day100 80 seats", M[99, 79], "day100 5 seats", M[99, 4])


def randomness():
    g = DATA[DATA.key == KEY].copy()
    g["lam"] = D._logit_rate(TH, g.price.values, g.rival_eff.values, g.tau.values)
    g.loc[g.price >= 120, "lam"] = 0.0
    s = g[g.selling_season == 60]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.4))
    ax[0].bar(s.selling_period, s.demand, color=TEAL, alpha=0.55, width=0.8, label="seats sold that day")
    ax[0].plot(s.selling_period, s.lam, color=CORAL, lw=3, label="model: expected seats λ_t")
    ax[0].set_title("One season: the expected rate is predictable,\nthe daily count around it is not"); ax[0].set_xlabel("Day of the season"); ax[0].set_ylabel("Seats")
    ax[0].legend(loc="upper left"); ax[0].set_ylim(0, max(s.demand.max(), 4) + 1)
    a = g[g.price < 120].groupby("selling_period").agg(obs=("demand", "mean"), pred=("lam", "mean")).reset_index()
    ax[1].plot(a.selling_period, a.obs, color=TEAL, lw=2.5, label="observed, mean of 100 seasons")
    ax[1].plot(a.selling_period, a.pred, color=CORAL, lw=3, ls="--", label="model, mean of 100 seasons")
    ax[1].set_title("Averaged over seasons: the systematic part\n(time trend, prices) is captured"); ax[1].set_xlabel("Day of the season"); ax[1].set_ylabel("Seats per day")
    ax[1].legend(loc="upper left"); ax[1].set_ylim(0, a[["obs", "pred"]].values.max() * 1.4)
    fig.tight_layout(); save(fig, "randomness.png")


def trajectory():
    g = DATA[(DATA.key == KEY) & (DATA.selling_season == 60)].sort_values("selling_period")
    rival = np.r_[np.nan, g.rival_eff.clip(upper=100).values, g.rival_eff.values[-1]]
    V, POL = D._dp_values(TH, rival, 1, floor=18.0)
    rng = np.random.default_rng(3); seats = 80; P, S, Q = [], [], []
    for t in range(1, 101):
        p = POL[t][seats] if seats > 0 else np.nan
        q = min(rng.poisson(D._logit_rate(TH, p, rival[t], (t - 1) / 99)), seats) if seats > 0 else 0
        P.append(p); S.append(seats); Q.append(q); seats -= q
    days = np.arange(1, 101)
    fig, ax = plt.subplots(2, 1, figsize=(15, 6.6), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    ax[0].plot(days, rival[1:101], color=SOFT, lw=2, label="rival (logged)")
    ax[0].plot(days, P, color=TEAL, lw=3, label="our DP price")
    ax[0].set_ylabel("Price ($)"); ax[0].legend(loc="lower left", ncol=2); ax[0].set_title("Market A: one simulated season with the DP")
    ax[0].annotate("A: early, a few $ under the rival", xy=(20, P[19]), xytext=(22, max(P[:40]) + 9), fontsize=14, color=INK, arrowprops=dict(arrowstyle="->", color=SOFT))
    lt = 90; ax[0].annotate("B: rival drops, we stay above:\nfew seats left, each worth more", xy=(lt, P[lt - 1]), xytext=(58, max(P[:40]) + 6), fontsize=14, color=INK, arrowprops=dict(arrowstyle="->", color=SOFT))
    ax[0].set_ylim(min(np.nanmin(P), np.nanmin(rival[1:101])) - 5, max(P[:40]) + 18)
    ax[1].fill_between(days, S, color=CORAL, alpha=0.2); ax[1].plot(days, S, color=CORAL, lw=3)
    ax[1].set_ylabel("Seats left"); ax[1].set_xlabel("Day of the season"); ax[1].set_ylim(0, 85); ax[1].set_xlim(1, 100)
    so = next((d for d, s_ in zip(days, S) if s_ == 0), None)
    if so: ax[1].annotate(f"last seat sold on day {so}", xy=(so, 0), xytext=(so - 30, 30), color=INK, fontsize=14, arrowprops=dict(arrowstyle="->", color=SOFT))
    fig.tight_layout(); save(fig, "trajectory.png")
    return sum(np.nan_to_num(P) * np.array(Q))


def rival_visual():
    g = DATA[(DATA.key == KEY) & (DATA.rival_eff < 120)]
    t0, phi = 30, 0.85; d = np.arange(t0, 100); best = []
    for ss in range(20, 100):
        prof = g[(g.selling_season >= ss - 10) & (g.selling_season < ss)].groupby("selling_period").rival_eff.median().reindex(range(1, 101)).ffill().bfill()
        s = g[g.selling_season == ss].set_index("selling_period").rival_eff.reindex(range(1, 101)).ffill()
        if s.isna().any() or len(g[g.selling_season == ss]) < 100: continue
        fc = prof.loc[d].values + phi ** (d - t0) * (s[t0] - prof[t0])
        best.append((np.mean(np.abs(fc - s.loc[d].values)), ss, prof, s, fc))
    best.sort(key=lambda z: z[0]); err, ss, prof, s, fc = best[len(best) // 2]
    print("rival example season", ss, "MAE", round(err, 2))
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.4))
    ax[0].plot(prof.index, prof.values, color=SOFT, lw=2, ls="--", label="profile: median of the last 10 seasons")
    ax[0].plot(s.index[:t0], s.values[:t0], color=INK, lw=2.5, label="rival so far (day 1-30)")
    ax[0].plot(d, fc, color=TEAL, lw=3, label="forecast from day 30")
    ax[0].plot(s.index[t0 - 1:99], s.values[t0 - 1:99], color=CORAL, lw=1.8, alpha=0.8, label="what the rival then did")
    ax[0].set_title("Market A: rival price forecast (a typical season)"); ax[0].set_xlabel("Day of the season"); ax[0].set_ylabel("Rival price ($)")
    ax[0].legend(loc="upper left", fontsize=12); ax[0].set_xlim(1, 100)
    th = TH; days = np.arange(50, 101)
    from scipy.stats import poisson
    for p, c in [(45, BLUE), (50, TEAL), (60, CORAL)]:
        lam = np.array([D._logit_rate(th, 51.0, p, (t - 1) / 99) for t in days])   # market A, rival at $51, roles swapped
        cum = np.cumsum(lam); share = poisson.cdf(79, 60 + cum) / poisson.cdf(79, 60)
        ax[1].plot(days, share, color=c, lw=3, label=f"we charge ${p}")
    ax[1].set_title("Market A: P(rival still selling), rival at $51 sold 60 by day 50"); ax[1].set_xlabel("Day of the season"); ax[1].set_ylabel("Probability"); ax[1].set_ylim(0, 1.05)
    ax[1].legend(loc="lower left", fontsize=14)
    ax[1].set_xlim(50, 100)
    fig.tight_layout(); save(fig, "rival_visual.png")


def oracle_gap():
    o = pd.read_csv(os.path.join(ROOT, "analytics", "oracle_v6.9.csv"))
    m = o.groupby("key").agg(actual=("actual", "sum"), o1=("o1", "sum")).reset_index()
    m["gap"] = (m.o1 - m.actual).clip(lower=0); m = m.sort_values("gap", ascending=False).reset_index(drop=True)
    m["cum"] = 100 * m.gap.cumsum() / m.gap.sum()
    eff = 100 * m.actual.sum() / m.o1.sum()
    fig, ax = plt.subplots(figsize=(15, 5.6)); ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
    x = np.arange(1, len(m) + 1)
    ax.bar(x, m.gap / 1000, color=[CORAL if i < 10 else "#C9C3B8" for i in range(len(m))], width=0.8)
    ax.set_xlabel("Matches, sorted by revenue lost to the oracle"); ax.set_ylabel("Revenue lost over 100 seasons ($k)")
    ax2 = ax.twinx(); ax2.plot(x, m.cum, color=TEAL, lw=3); ax2.set_ylim(0, 105); ax2.set_ylabel("Cumulative share of the gap (%)", color=TEAL)
    ax2.grid(False); ax2.spines["right"].set_visible(True)
    ax2.annotate(f"10 matches = {m.cum[9]:.0f}% of the gap", xy=(10, m.cum[9]), xytext=(18, m.cum[9] - 22), color=INK, fontsize=15,
                 fontweight="bold", arrowprops=dict(arrowstyle="->", color=SOFT))
    ax.set_title(f"Latest tournament: we earned {eff:.1f}% of the oracle; the rest is concentrated"); ax.set_xlim(0, len(m) + 1)
    fig.tight_layout(); save(fig, "oracle_gap.png"); print("eff", eff, "top10", m.cum[9])


def waterfall():
    steps = [("$58 hold only\nbefore fit", 0.08), ("no $25 minimum\non DP price", 0.23), ("$5 floor where\nWTP < $25", 1.00), ("rival's remaining\nseats", 0.09)]
    fig, ax = plt.subplots(figsize=(15, 5.6)); base = 0; ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
    for i, (lab, v) in enumerate(steps):
        ax.bar(i, v, bottom=base, color=TEAL if v >= 0 else CORAL, width=0.6)
        ax.text(i, base + v + 0.04, f"+{v:.2f}", ha="center", color=INK, fontsize=16, fontweight="bold")
        if i < len(steps) - 1: ax.plot([i + 0.3, i + 0.7], [base + v, base + v], color=SOFT, lw=1.2)
        base += v
    ax.bar(len(steps), base, color=BLUE, width=0.6); ax.text(len(steps), base + 0.04, f"+{base:.2f}%", ha="center", color=INK, fontsize=17, fontweight="bold")
    ax.set_xticks(range(len(steps) + 1)); ax.set_xticklabels([s[0] for s in steps] + ["total"], fontsize=14)
    ax.set_ylabel("Revenue vs previous release (%)"); ax.set_ylim(0, base * 1.2)
    ax.set_title("Each change added on top of the last (test bed, latest tournament, same buyers)")
    fig.tight_layout(); save(fig, "waterfall.png")


def box(ax, x, y, w, h, text, fc, ec, fs=17, tc=INK, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else "normal")


def arrow(ax, a, b, text=None, off=(0, 0.12), color=SOFT, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=22, color=color, lw=2.2, connectionstyle=f"arc3,rad={rad}"))
    if text: ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], text, ha="center", fontsize=15, color=SOFT)


def mdp_diagram():
    fig, ax = plt.subplots(figsize=(15, 4.8)); ax.set_xlim(0, 15); ax.set_ylim(0, 4.8); ax.axis("off")
    y0, h = 2.4, 1.4
    box(ax, 0.1, y0, 2.6, h, "State\nday t, seats s", "#E0F2EF", TEAL, bold=True)
    box(ax, 3.9, y0, 2.4, h, "Action\nprice p", "#E3EDFB", BLUE, bold=True)
    box(ax, 7.5, y0, 3.2, h, "Random buyers\nD_t ~ Poisson(λ_t)", "#FBE6E0", CORAL, bold=True)
    box(ax, 11.9, y0, 3.0, h, "Next state\nday t+1, seats s − q", "#E0F2EF", TEAL, bold=True)
    for a_, b_ in [((2.75, 3.1), (3.85, 3.1)), ((6.35, 3.1), (7.45, 3.1)), ((10.75, 3.1), (11.85, 3.1))]:
        arrow(ax, a_, b_)
    ax.text(9.1, 4.3, "we sell q = min(D_t, s) seats and earn p · q", ha="center", fontsize=16, color=INK, fontweight="bold")
    arrow(ax, (13.4, 2.35), (1.4, 2.35), rad=-0.12)
    ax.text(7.4, 0.55, "repeat every day until day 100; unsold seats are worth $0", ha="center", fontsize=15, color=SOFT)
    save(fig, "mdp_diagram.png")


def bellman_tree():
    fig, ax = plt.subplots(figsize=(15, 5.2)); ax.set_xlim(0, 15); ax.set_ylim(0, 5.2); ax.axis("off")
    box(ax, 0.2, 2.1, 2.8, 1.2, "Today: day t\n10 seats, try $50", "#E3EDFB", BLUE, bold=True)
    outs = [(4.0, "sell 0 · chance 55%", "V(t+1, 10) = $412"), (2.3, "sell 1 · chance 33%", "$50 + V(t+1, 9) = $431"),
            (0.6, "sell 2 · chance 12%", "$100 + V(t+1, 8) = $447")]
    for y, lab, val in outs:
        arrow(ax, (3.05, 2.7), (4.55, y + 0.45))
        box(ax, 4.6, y, 6.1, 0.9, lab + "  →  " + val, "#F5F2EC", "#C9C3B8", fs=13)
    ax.text(13.1, 3.3, "Value of trying $50", ha="center", fontsize=17, color=INK, fontweight="bold")
    ax.text(13.1, 2.7, "0.55·412 + 0.33·431 + 0.12·447", ha="center", fontsize=14, color=SOFT)
    ax.text(13.1, 2.1, "= $422", ha="center", fontsize=20, color=TEAL, fontweight="bold")
    ax.text(13.1, 1.25, "Do this for every price $18-$100;\nthe best one gives V(t, 10)", ha="center", fontsize=14, color=SOFT)
    ax.text(0.2, 0.05, "Illustrative numbers. Solved from day 100 backwards, so tomorrow's values V(t+1, ·) are already known.", fontsize=13, color=SOFT)
    save(fig, "bellman_tree.png")


def testbed_diagram():
    fig, ax = plt.subplots(figsize=(15, 4.2)); ax.set_xlim(0, 15); ax.set_ylim(0, 4.2); ax.axis("off")
    box(ax, 0.1, 1.3, 4.0, 1.6, "Identical conditions\n• logged rival prices\n• same random buyers", "#FBE6E0", CORAL, fs=16)
    box(ax, 5.4, 2.6, 3.4, 1.1, "Comparison version", "#F5F2EC", "#C9C3B8", bold=True)
    box(ax, 5.4, 0.5, 3.4, 1.1, "Current algorithm", "#E0F2EF", TEAL, bold=True)
    arrow(ax, (4.15, 2.4), (5.35, 3.1)); arrow(ax, (4.15, 1.8), (5.35, 1.05))
    box(ax, 10.2, 1.5, 4.7, 1.2, "Revenue difference\n= effect of the code only", "#E3EDFB", BLUE, bold=True)
    arrow(ax, (8.85, 3.1), (10.15, 2.4)); arrow(ax, (8.85, 1.05), (10.15, 1.8))
    save(fig, "testbed_diagram.png")


if __name__ == "__main__" and len(sys.argv) == 1:
    os.makedirs(OUT, exist_ok=True)
    demand_visual(); policy_map(); randomness(); print("traj revenue", trajectory()); rival_visual(); oracle_gap(); waterfall()
    mdp_diagram(); bellman_tree(); testbed_diagram()


def sim_figures(season=32):
    """Rival forecast, P(rival still selling) and one season, all from our algorithm itself (deck_sim.npz)."""
    z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "deck_sim.npz"))
    P, Lf, R, C, FP, FS = z["prices"], z["left"], z["rival"], z["cap"], z["fc_path"], z["fc_share"]
    s = season - 1; days = np.arange(1, 101)
    riv = np.where(C[s] & (R[s] < 200), R[s], np.nan)
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.4))
    ax[0].plot(days[:30], riv[:30], color=INK, lw=2.5, label="rival's price up to day 30 (observed)")
    ax[0].plot(days[30:], FP[s][31:101], color=TEAL, lw=3, label="our forecast, made on day 30")
    ax[0].plot(days[29:], riv[29:], color=CORAL, lw=1.8, alpha=0.85, label="what the rival actually charged")
    mae = np.nanmean(np.abs(FP[s][31:101] - riv[30:]))
    ax[0].set_title(f"Rival price forecast, market A, season {season}"); ax[0].set_xlabel("Day of the season"); ax[0].set_ylabel("Rival price ($)")
    ax[0].legend(loc="upper left", fontsize=12); ax[0].set_xlim(1, 100)
    lo_, hi_ = np.nanmin(np.r_[riv, FP[s][31:101]]), np.nanmax(np.r_[riv, FP[s][31:101]])
    ax[0].set_ylim(lo_ - 5, hi_ + 22)
    picks = [(season, BLUE)] + [(ss + 1, c) for ss, c in zip([i for i in range(100) if not C[i][-1] and FS[i][100] < 0.5][:2], [CORAL, GOLD])]
    for ss, c in picks:
        out = int(np.argmin(C[ss - 1])) + 1 if not C[ss - 1][-1] else None
        lab = f"season {ss}: rival " + (f"sold out on day {out}" if out else "never sold out")
        ax[1].plot(days[29:], FS[ss - 1][30:101], color=c, lw=3, label=lab)
        if out: ax[1].scatter([out], [FS[ss - 1][out]], color=c, s=90, zorder=4, edgecolor="white", linewidth=1.5)
    ax[1].set_title("Our estimate on day 30: P(rival still has seats)"); ax[1].set_xlabel("Day of the season"); ax[1].set_ylabel("Probability")
    ax[1].legend(loc="lower left", fontsize=12); ax[1].set_ylim(0, 1.05); ax[1].set_xlim(30, 100)
    fig.tight_layout(); save(fig, "rival_visual.png")
    print("forecast MAE season", season, round(mae, 2), "picks", picks, [np.round(FS[p - 1][[60, 90, 100]], 2) for p, _ in picks])
    fig, ax = plt.subplots(2, 1, figsize=(15, 6.6), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    ours = np.where(Lf[s] > 0, P[s], np.nan)
    ax[0].plot(days, riv, color=SOFT, lw=2, label="rival (logged)")
    ax[0].plot(days, ours, color=TEAL, lw=3, label="our price")
    ax[0].set_ylabel("Price ($)"); ax[0].legend(loc="lower left", ncol=2); ax[0].set_title(f"Test bed, market A, season {season}: our algorithm against the logged rival")
    left_end = Lf[s][-1] - 0
    ax[1].fill_between(days, Lf[s], color=CORAL, alpha=0.2); ax[1].plot(days, Lf[s], color=CORAL, lw=3)
    ax[1].set_ylabel("Seats left (start of day)"); ax[1].set_xlabel("Day of the season"); ax[1].set_ylim(0, 85); ax[1].set_xlim(1, 100)
    fig.tight_layout(); save(fig, "trajectory.png")
    gap = np.nanmean(ours[:60] - riv[:60]); print("season", season, "revenue", z["rev"][s], "seats left start of day 100", Lf[s][-1], "mean gap days1-60", round(gap, 2),
          "last day with seats", int(np.max(np.where(Lf[s] > 0)[0]) + 1))


def oos_figures():
    """Observed vs predicted on unseen seasons (fit on seasons 1-50, test 51-100), from demand_oos.csv.gz."""
    T = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "demand_oos.csv.gz"))
    a = T[T.key.str.endswith("QJUrrM")]
    s = a[a.selling_season == 88]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.4))
    ax[0].bar(s.selling_period, s.demand, color=TEAL, alpha=0.55, width=0.8, label="seats we sold that day (observed)")
    ax[0].plot(s.selling_period, s.pred, color=CORAL, lw=3, label="model forecast λ_t")
    ax[0].set_title("Market A, season 88 (unseen, typical error): daily sales vs forecast"); ax[0].set_xlabel("Day of the season"); ax[0].set_ylabel("Seats")
    ax[0].legend(loc="upper left"); ax[0].set_ylim(0, max(s.demand.max(), 4) + 1.5)
    m = a.groupby("selling_period").agg(obs=("demand", "mean"), pred=("pred", "mean")).reset_index()
    ax[1].plot(m.selling_period, m.obs, color=TEAL, lw=2.5, label="observed: mean of seasons 51-100")
    ax[1].plot(m.selling_period, m.pred, color=CORAL, lw=3, ls="--", label="forecast: mean of seasons 51-100")
    ax[1].set_title("Market A, seasons 51-100 (unseen): mean by day"); ax[1].set_xlabel("Day of the season"); ax[1].set_ylabel("Seats per day")
    ax[1].legend(loc="upper left"); ax[1].set_ylim(0, m[["obs", "pred"]].values.max() * 1.45)
    fig.tight_layout(); save(fig, "randomness.png")
    print("market A unseen: days", len(a), "season88 sold", s.demand.sum(), "pred", round(s.pred.sum(), 1))
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.4))
    g = T.groupby("selling_period").agg(obs=("demand", "mean"), pred=("pred", "mean"), n=("demand", "size")).reset_index()
    ax[0].plot(g.selling_period, g.obs, color=TEAL, lw=2.5, label="observed: our seats sold per day")
    ax[0].plot(g.selling_period, g.pred, color=CORAL, lw=3, ls="--", label="forecast for the same days")
    ax[0].set_title("Observed: our sales per day, 56 matches"); ax[0].set_xlabel("Day of the season"); ax[0].set_ylabel("Our seats sold per day (mean)")
    ax[0].legend(loc="upper left", fontsize=13); ax[0].set_ylim(0, g[["obs", "pred"]].values.max() * 1.45); ax[0].set_xlim(1, 100)
    days = np.arange(1, 101); tau = (days - 1) / 99
    Cc = np.array([np.exp(np.array(f["theta"])[0] + np.array(f["theta"])[3] * tau) for f in FITS.values()])
    lo, med, hi = np.percentile(Cc, [10, 50, 90], axis=0)
    ax[1].fill_between(days, lo, hi, color=BLUE, alpha=0.13, label="10%-90% of the 60 matches")
    ax[1].plot(days, med, color=BLUE, lw=3, ls=(0, (6, 3)), label="median match")
    for x_, y_, ha in [(1.5, med[0], "left"), (99, med[-1], "right"), (99, hi[-1], "right"), (1.5, hi[0], "left")]:
        ax[1].text(x_, y_ + 0.12, f"{y_:.1f}", color=BLUE, ha=ha, fontsize=13)
    ax[1].set_title("Inferred, not observed: all buyers per day"); ax[1].set_xlabel("Day of the season"); ax[1].set_ylabel("Estimated buyers per day, all options")
    ax[1].legend(loc="upper left", fontsize=13); ax[1].set_xlim(1, 100); ax[1].set_ylim(0, hi.max() * 1.3)
    fig.tight_layout(); save(fig, "demand_visual.png")
    print("all matches obs day1-5", g.obs[:5].mean().round(3), "day96-100", g.obs[95:].mean().round(3), "pred", g.pred[:5].mean().round(3), g.pred[95:].mean().round(3), "max nek", Cc[:, -1].max().round(2))


def observed_only():
    T = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "demand_oos.csv.gz"))
    g = T.groupby("selling_period").agg(obs=("demand", "mean"), pred=("pred", "mean")).reset_index()
    fig, ax = plt.subplots(figsize=(9.5, 6.8))
    ax.plot(g.selling_period, g.obs, color=TEAL, lw=2.5, label="observed: our seats sold per day")
    ax.plot(g.selling_period, g.pred, color=CORAL, lw=3, ls="--", label="our forecast for the same days")
    ax.set_title("Our sales, 56 matches, seasons the model never saw"); ax.set_xlabel("Day of the season"); ax.set_ylabel("Our seats sold per day (mean)")
    ax.legend(loc="upper left", fontsize=14); ax.set_ylim(0, g[["obs", "pred"]].values.max() * 1.35); ax.set_xlim(1, 100)
    fig.tight_layout(); save(fig, "observed_only.png")


def noise_band():
    T = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "demand_oos.csv.gz"))
    a = T[T.key.str.endswith("QJUrrM")]
    s = a[a.selling_season == 88]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.4))
    ax[0].bar(s.selling_period, s.demand, color=TEAL, alpha=0.55, width=0.8, label="seats we sold that day")
    ax[0].plot(s.selling_period, s.pred, color=CORAL, lw=3, label="forecast")
    ax[0].set_title("One unseen season (88): single days are noisy"); ax[0].set_xlabel("Day of the season"); ax[0].set_ylabel("Seats")
    ax[0].legend(loc="upper left"); ax[0].set_ylim(0, 5)
    g = a.groupby("selling_period").agg(o=("demand", "sum"), p=("pred", "sum"), n=("demand", "size")).reset_index()
    obs, pred, se = g.o / g.n, g.p / g.n, np.sqrt(g.p) / g.n
    ax[1].fill_between(g.selling_period, pred - 2 * se, pred + 2 * se, color=CORAL, alpha=0.15, label="range pure chance allows (±2 SE)")
    ax[1].plot(g.selling_period, pred, color=CORAL, lw=2.5, ls="--", label="forecast")
    ax[1].plot(g.selling_period, obs, color=TEAL, lw=2.2, label="observed")
    inside = np.mean(np.abs(obs - pred) <= 2 * se)
    ax[1].set_title(f"Mean of seasons 51-100: {inside:.0%} of days inside the chance range"); ax[1].set_xlabel("Day of the season"); ax[1].set_ylabel("Seats per day")
    ax[1].legend(loc="upper left", fontsize=13); ax[1].set_ylim(0, (pred + 2 * se).max() * 1.35)
    fig.tight_layout(); save(fig, "randomness.png"); print("inside", inside)


def rival_B():
    z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "deck_sim_B.npz"))
    C, FS = z["cap"], z["fc_share"]
    seasons = range(10, 100)
    out = np.array([int(np.argmin(C[s])) + 1 if not C[s][-1] else 101 for s in seasons])
    days = np.arange(30, 101)
    actual = np.array([(out > d).mean() for d in days])
    pred = np.array([np.mean([FS[s][d] for s in seasons]) for d in days])
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.4))
    ax[0].hist(out[out <= 100], bins=np.arange(30, 75, 2), color=TEAL, alpha=0.8)
    ax[0].set_title("Market B: day the rival ran out of seats (observed)"); ax[0].set_xlabel("Day of the season"); ax[0].set_ylabel("Seasons")
    ax[1].plot(days, actual, color=TEAL, lw=3, label="observed: share of seasons rival still selling")
    ax[1].plot(days, pred, color=CORAL, lw=3, ls="--", label="our estimate on day 30 (average)")
    ax[1].set_title("Our estimate vs what happened, seasons 11-100"); ax[1].set_xlabel("Day of the season"); ax[1].set_ylabel("Probability rival still has seats")
    ax[1].legend(loc="upper right", fontsize=13); ax[1].set_ylim(0, 1.05); ax[1].set_xlim(30, 80)
    fig.tight_layout(); save(fig, "rival_B.png")
    print("rival B sellout day median", np.median(out), "range", out.min(), out.max(), "pred=0.5 at day", days[np.argmin(np.abs(pred - 0.5))], "actual 0.5 at", days[np.argmin(np.abs(actual - 0.5))])


def bellman_real():
    from scipy.stats import poisson as po
    V, P = D._dp_values(TH, 51.0, 1, floor=18.0)
    t, s = 90, 10; tau = (t - 1) / 99
    def val(p):
        lam = D._logit_rate(TH, p, 51.0, tau); rows = []
        for d in range(0, s + 1):
            pr = po.pmf(d, lam) if d < s else 1 - po.cdf(s - 1, lam)
            rows.append((d, pr, p * min(d, s) + V[t + 1][s - min(d, s)]))
        return sum(pr * v for _, pr, v in rows), lam, rows
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1.35, 1]})
    ev, lam, rows = val(50.0)
    a = ax[0]; a.set_xlim(0, 10); a.set_ylim(0, 5.6); a.axis("off")
    box(a, 0.1, 2.3, 2.4, 1.1, "Day 90, 10 seats\ntry $50", "#E3EDFB", BLUE, fs=15, bold=True)
    p3 = sum(pr for d, pr, _ in rows if d >= 3); v3 = sum(pr * v for d, pr, v in rows if d >= 3) / p3
    outs = [("sell 0", rows[0][1], f"V(91, 10) = ${rows[0][2]:.0f}"), ("sell 1", rows[1][1], f"$50 + V(91, 9) = ${rows[1][2]:.0f}"),
            ("sell 2", rows[2][1], f"$100 + V(91, 8) = ${rows[2][2]:.0f}"), ("sell 3+", p3, f"on average ${v3:.0f}")]
    for i, (lab, pr, txt) in enumerate(outs):
        y = 4.6 - i * 1.25
        arrow(a, (2.55, 2.85), (3.45, y + 0.35))
        box(a, 3.5, y, 6.4, 0.72, f"{lab} · chance {pr:.0%}  →  {txt}", "#F5F2EC", "#C9C3B8", fs=13)
    a.set_title(f"Expected value of $50 = ${ev:.0f}", fontsize=17, color=INK, fontweight="bold")
    prices = np.arange(30, 71, 1.0); vals = np.array([val(p)[0] for p in prices])
    b = ax[1]; b.plot(prices, vals, color=BLUE, lw=3); k = int(np.argmax(vals))
    b.scatter([prices[k]], [vals[k]], color=CORAL, s=120, zorder=4)
    b.annotate(f"best: ${prices[k]:.0f} → ${vals[k]:.0f}\n= V(90, 10)", xy=(prices[k], vals[k]), xytext=(prices[k] + 6, vals[k] - 20), fontsize=14, color=INK, arrowprops=dict(arrowstyle="->", color=SOFT))
    b.set_title("Same calculation for every price"); b.set_xlabel("Price tried today ($)"); b.set_ylabel("Expected revenue, day 90 to departure ($)")
    fig.tight_layout(); save(fig, "bellman_real.png"); print("bellman", ev, P[t][s], prices[k], vals[k], [(o[0], round(o[1], 3)) for o in outs])


def oracle_groups():
    o = pd.read_csv(os.path.join(ROOT, "analytics", "oracle_v6.9.csv"))
    m = o.groupby("key").agg(actual=("actual", "sum"), o1=("o1", "sum")).reset_index()
    m["gap"] = (m.o1 - m.actual).clip(lower=0); m = m.sort_values("gap", ascending=False).reset_index(drop=True)
    grp = {"3pgwBd": 0, "3pkyDP": 0, "PC_8/3wMHES": 1, "AT_2/3wMHES": 1, "3gW9NM": 1, "hZbibw": 2, "3VYUGQ": 2, "N8Masp": 3, "4JwgSR": 4, "QJUrrM": 4}
    def g_of(k):
        for kk, v in grp.items():
            a_, b_ = (kk.split("/") + [None])[:2]
            if b_ is None and k.endswith(a_): return v
            if b_ and k.endswith(b_) and (("ProficientCivet_8" in k) if a_ == "PC_8" else ("AirborneTody_2" in k)): return v
        return 5
    m["g"] = [g_of(k) for k in m.key]
    tot = m.gap.sum(); share = m.groupby("g").gap.sum() / tot
    names = ["Rival sells out often", "Low-price market, at our $18 floor", "Old rules overrode the DP", "Near-dead market (oracle unreliable)", "No single clear cause", "Other 50 matches"]
    cols = [CORAL, GOLD, BLUE, "#8A94A6", "#4C5A70", "#D5D0C6"]
    fig, ax = plt.subplots(figsize=(15, 5.6)); ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
    x = np.arange(1, len(m) + 1)
    ax.bar(x, m.gap / 1000, color=[cols[g] for g in m.g], width=0.8)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=cols[i], label=f"{names[i]}: {share.get(i, 0):.0%}") for i in range(6)], loc="upper right", fontsize=13, title="Share of the revenue missed", title_fontsize=13)
    ax.set_xlabel("Matches, sorted by revenue missed vs the oracle"); ax.set_ylabel("Revenue missed over 100 seasons ($k)")
    ax.set_title(f"Latest tournament: we earned {100 * m.actual.sum() / m.o1.sum():.1f}% of the oracle; where the rest went"); ax.set_xlim(0, len(m) + 1)
    fig.tight_layout(); save(fig, "oracle_groups.png"); print(share.round(3).to_dict(), "rest eff", (m[m.g == 5].actual.sum() / m[m.g == 5].o1.sum()).round(4))


def calibration_only():
    T = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "demand_oos.csv.gz"))
    T["bin"] = pd.qcut(T.pred.rank(method="first"), 10, labels=False)
    c = T.groupby("bin").agg(pred=("pred", "mean"), obs=("demand", "mean")).reset_index()
    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    mx = max(c.pred.max(), c.obs.max()) * 1.1
    ax.plot([0, mx], [0, mx], color="#94A3B8", lw=1.5, ls="--", label="perfect: forecast = reality")
    ax.plot(c.pred, c.obs, "o-", color=TEAL, lw=2.5, ms=10, label="our model, 10 groups of days")
    ax.set_xlabel("Forecast seats per day (group average)"); ax.set_ylabel("Seats actually sold per day (group average)")
    ax.set_title("Calibration on unseen seasons"); ax.legend(loc="upper left", fontsize=13); ax.set_xlim(0, mx); ax.set_ylim(0, mx)
    fig.tight_layout(); save(fig, "calibration_only.png")


def oracle_groups_v7():
    o = pd.read_csv(os.path.join(ROOT, "analytics", "oracle_v7.csv"))
    m = o.groupby("key").agg(actual=("actual", "sum"), o1=("o1", "sum")).reset_index()
    m["gap"] = (m.o1 - m.actual).clip(lower=0); m = m.sort_values("gap", ascending=False).reset_index(drop=True)
    def g_of(k):
        if "MqQ6B6" in k or "43FGLC" in k: return 0
        if any(c in k for c in ("3jGsU3", "4Wfx4d", "36yStM", "XC4TGx")): return 1
        if "3STMaq" in k: return 2
        if "ANEBrw" in k: return 3
        return 4
    m["g"] = [g_of(k) for k in m.key]
    share = m.groupby("g").gap.sum() / m.gap.sum()
    names = ["Our own accounts met each other", "Priced above the oracle", "Slow learning, low-price market", "No single clear cause", "Other 44 matches"]
    cols = [CORAL, BLUE, GOLD, "#4C5A70", "#D5D0C6"]
    fig, ax = plt.subplots(figsize=(15, 5.6)); ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
    x = np.arange(1, len(m) + 1)
    ax.bar(x, m.gap / 1000, color=[cols[g] for g in m.g], width=0.8)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=cols[i], label=f"{names[i]}: {share.get(i, 0):.0%}") for i in range(5)], loc="upper right", fontsize=13,
              title="Share of the revenue missed", title_fontsize=13)
    ax.set_xlabel("Matches, sorted by revenue missed vs the oracle"); ax.set_ylabel("Revenue missed over 100 seasons ($k)")
    ax.set_title(f"Latest tournament (54 matches): we earned {100 * m.actual.sum() / m.o1.sum():.1f}% of the oracle; where the rest went"); ax.set_xlim(0, len(m) + 1)
    fig.tight_layout(); save(fig, "oracle_groups_v7.png"); print(share.round(3).to_dict())


def own_accounts_v7():
    d = pd.read_csv(os.path.join(ROOT, "data", "v7", "ProficientCivet_3.csv")); g = d[d.competition_id == "MqQ6B6"]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.4))
    for s, c, ls in [(1, BLUE, "-"), (3, CORAL, "-")]:
        x = g[g.selling_season == s]
        ax[0].plot(x.selling_period, x.price, color=c, lw=3, ls=ls, label=f"season {s}: account 1")
        ax[0].plot(x.selling_period, x.price_competitor, color=c, lw=1.6, ls="--", label=f"season {s}: account 2")
    ax[0].axhline(18, color=SOFT, lw=1, ls=":"); ax[0].text(99, 19, "$18 floor", ha="right", color=SOFT, fontsize=13)
    ax[0].set_title("Match MqQ6B6: our two accounts against each other"); ax[0].set_xlabel("Day of the season"); ax[0].set_ylabel("Price ($)")
    ax[0].legend(loc="upper right", fontsize=12); ax[0].set_ylim(0, 60)
    s = g.groupby("selling_season").price.apply(lambda p: ((p > 17.5) & (p < 18.5)).mean())
    ax[1].bar(s.index, 100 * s.values, color=CORAL, width=0.8)
    ax[1].set_title(f"Share of days at the $18 floor, per season (mean {100 * s.mean():.0f}%)"); ax[1].set_xlabel("Season"); ax[1].set_ylabel("% of days at $18")
    ax[1].set_ylim(0, 105); ax[1].set_axisbelow(True)
    fig.tight_layout(); save(fig, "own_accounts_v7.png")


def dd_figures():
    o = pd.read_csv(os.path.join(ROOT, "analytics", "oracle_v7.csv")); o = o[o.key.str.contains("DeftDalmatian_2")]
    m = o.groupby("key").agg(actual=("actual", "sum"), o1=("o1", "sum")).reset_index()
    m["gap"] = (m.o1 - m.actual).clip(lower=0); m = m.sort_values("gap", ascending=False).reset_index(drop=True)
    m["cid"] = m.key.str.split("/").str[-1]
    own = {"MqQ6B6", "43FGLC"}
    share_own = m[m.cid.isin(own)].gap.sum() / m.gap.sum()
    fig, ax = plt.subplots(figsize=(15, 5.4)); ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
    x = np.arange(1, len(m) + 1)
    ax.bar(x, m.gap / 1000, color=[CORAL if c in own else "#B8C2CC" for c in m.cid], width=0.75)
    for i, c in enumerate(m.cid[:2]): ax.text(i + 1, m.gap[i] / 1000 + 2, c, ha="center", fontsize=13, color=INK)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=CORAL, label=f"met our own other account and got stuck low: {share_own:.0%} of lost revenue"), Patch(color="#B8C2CC", label=f"other 16 matches: {1 - share_own:.0%}")], loc="upper right", fontsize=14)
    ax.set_xticks(x); ax.set_xlabel("DeftDalmatian_2's 18 matches, sorted by revenue lost vs the oracle"); ax.set_ylabel("Revenue lost over 100 seasons ($k)")
    ax.set_title(f"Competition run, DeftDalmatian_2: {100 * m.actual.sum() / m.o1.sum():.1f}% of the oracle overall"); ax.set_xlim(0.3, len(m) + 0.7)
    fig.tight_layout(); save(fig, "dd_gap.png")
    d = pd.read_csv(os.path.join(ROOT, "data", "v7", "DeftDalmatian_2.csv")); g = d[d.competition_id == "MqQ6B6"]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.4))
    for s, c in [(1, BLUE), (3, CORAL)]:
        x_ = g[g.selling_season == s]
        ax[0].plot(x_.selling_period, x_.price, color=c, lw=3, label=f"season {s}: DeftDalmatian_2 (us)")
        ax[0].plot(x_.selling_period, x_.price_competitor, color=c, lw=1.6, ls="--", label=f"season {s}: ProficientCivet (also us)")
    ax[0].axhline(18, color=SOFT, lw=1, ls=":"); ax[0].text(3, 19.5, "$18 floor", color=SOFT, fontsize=13)
    ax[0].set_title("Match MqQ6B6: two copies of our algorithm"); ax[0].set_xlabel("Day of the season"); ax[0].set_ylabel("Price ($)")
    ax[0].legend(loc="upper right", fontsize=11); ax[0].set_ylim(0, 62)
    s = g.groupby("selling_season").price.apply(lambda p: ((p > 17.5) & (p < 18.5)).mean())
    ax[1].bar(s.index, 100 * s.values, color=CORAL, width=0.8); ax[1].set_axisbelow(True)
    ax[1].set_title(f"Days at the $18 floor, per season (mean {100 * s.mean():.0f}%)"); ax[1].set_xlabel("Season"); ax[1].set_ylabel("% of days at $18"); ax[1].set_ylim(0, 105)
    fig.tight_layout(); save(fig, "dd_own.png"); print("share own", share_own)


def fix_figure():
    rd = lambda a, b: pd.concat([pd.read_csv(os.path.join(ROOT, "work", a)).query("not pair.str.startswith('duopoly.py')", engine="python"),
                                 pd.read_csv(os.path.join(ROOT, "work", "e71", b))])
    m = rd("sp_mirror_v70.csv", "sp_mirror.csv"); f = rd("sp_follow_v70.csv", "sp_follow.csv")
    m["rev"] = (m.rev_a + m.rev_b) / 2; f["rev"] = f.rev_a
    m["mk"] = m.market.str.split("/").str[-1]; f["mk"] = f.market.str.split("/").str[-1]
    after = lambda d: d.pair.str.startswith("duopoly.py")
    rows = []
    for mk in ["MqQ6B6", "43FGLC", "4EFnAM", "swD6LR", "3Jikgy"]:
        g = m[m.mk == mk]; rows.append((f"Copy of us\n{mk}", g[~after(g)].rev.mean(), g[after(g)].rev.mean()))
    for mk in ["35T2ke", "4EFnAM", "MqQ6B6", "swD6LR"]:
        g = f[f.mk == mk]; rows.append((f"Undercutter\n{mk}", g[~after(g)].rev.mean(), g[after(g)].rev.mean()))
    fig, ax = plt.subplots(figsize=(15, 5.4)); ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
    x = np.arange(len(rows)); w = 0.38
    ax.bar(x - w / 2 - 0.01, [r[1] for r in rows], w, color="#B8C2CC", label="before the fix")
    ax.bar(x + w / 2 + 0.01, [r[2] for r in rows], w, color=BLUE, label="after the fix")
    for i, r in enumerate(rows):
        ax.text(i + w / 2, r[2] + 60, (f"{100 * (r[2] / r[1] - 1):+.0f}%").replace("-0%", "0%"), ha="center", fontsize=14, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], fontsize=13)
    ax.set_ylabel("Our revenue per season ($)"); ax.legend(loc="upper left", fontsize=14)
    ax.set_title("Simulator with rivals that react: same markets and buyers, before vs after the fix")
    fig.tight_layout(); save(fig, "fix_selfplay.png")
    for r in rows: print(r)


def deck15_figures():
    # 1) single-day optimal price, market A, day 90, rival $51
    t, r = 90, 51.0; tau = (t - 1) / 99; P = np.arange(5, 101, 0.5)
    lam = np.array([D._logit_rate(TH, p, r, tau) for p in P]); rev = P * lam
    i = int(np.argmax(rev))
    V, POL = D._dp_values(TH, r, 1, floor=18.0)
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.2))
    ax[0].plot(P, lam, color=BLUE, lw=3); ax[0].set_title("Step 1: expected seats sold today, λ(p)")
    ax[0].set_xlabel("Our price p ($)"); ax[0].set_ylabel("Expected seats today")
    ax[0].axvline(r, color=SOFT, ls=":", lw=1.5); ax[0].text(r + 1, lam.max() * 0.92, f"rival ${r:.0f}", color=SOFT, fontsize=13)
    ax[1].plot(P, rev, color=TEAL, lw=3); ax[1].set_title("Step 2: expected revenue today, p × λ(p)")
    ax[1].set_xlabel("Our price p ($)"); ax[1].set_ylabel("Expected revenue today ($)")
    ax[1].plot(P[i], rev[i], "o", color=INK, ms=10); ax[1].annotate(f"best single-day price ${P[i]:.2f}", (P[i], rev[i]), xytext=(P[i] + 6, rev[i] * 1.02), fontsize=14, color=INK)
    ax[1].set_ylim(0, rev.max() * 1.12)
    fig.tight_layout(); save(fig, "single_day.png")
    print("single-day best", P[i], "DP day90 10 seats", POL[t][10], "70 seats", POL[t][70], "day20 70", POL[20][70], "day20 10", POL[20][10])
    # 2) R2: integers vs decimals
    T = pd.read_csv(os.path.join(ROOT, "analytics", "evaluations", "v6.9", "demand_oos_v7dd.csv.gz"))
    y, mu = T.demand.values, T.pred.values
    r2 = lambda a, m: 1 - ((a - m) ** 2).sum() / ((a - a.mean()) ** 2).sum()
    rng = np.random.default_rng(0)
    perf_d = np.mean([r2(rng.poisson(mu), mu) for _ in range(20)])
    S = T.groupby(["key", "selling_season"]).agg(y=("demand", "sum"), m=("pred", "sum")).reset_index()
    perf_s = []
    for _ in range(20):
        T["sim"] = rng.poisson(mu); perf_s.append(r2(T.groupby(["key", "selling_season"]).sim.sum().values, S.m.values))
    ours_d, ours_s, perf_s = r2(y, mu), r2(S.y.values, S.m.values), np.mean(perf_s)
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw={"width_ratios": [1.1, 1, 1]})
    j = rng.choice(len(T), 3000, replace=False)
    ax[0].scatter(mu[j], y[j] + rng.uniform(-0.12, 0.12, 3000), s=8, alpha=0.35, color=BLUE)
    ax[0].plot([0, 3], [0, 3], color=CORAL, lw=2); ax[0].set_xlim(0, 3); ax[0].set_ylim(-0.4, 5)
    ax[0].set_title("Sales are whole seats, forecasts are not"); ax[0].set_xlabel("Forecast for the day (seats)"); ax[0].set_ylabel("Seats actually sold")
    ax[0].text(1.55, 0.25, f"{100 * (y == 0).mean():.0f}% of days: 0 seats", fontsize=13, color=INK)
    for k, (title, o, pf) in enumerate([("R² per day", ours_d, perf_d), ("R² per season (sum of 100 days)", ours_s, perf_s)]):
        a = ax[k + 1]; a.set_axisbelow(True); a.grid(axis="x", visible=False)
        a.bar([0, 1], [o, pf], color=[TEAL, "#B8C2CC"], width=0.6)
        for x, v in zip([0, 1], [o, pf]): a.text(x, v + 0.02, f"{v:.2f}", ha="center", fontsize=16, color=INK)
        a.set_xticks([0, 1]); a.set_xticklabels(["our model", "perfect model*"]); a.set_ylim(0, 1.05); a.set_title(title)
    fig.tight_layout(); save(fig, "r2.png")
    print("R2 day", ours_d, perf_d, "season", ours_s, perf_s)
    # 3) with vs without DP, test bed, DeftDalmatian_2 matches
    d = pd.read_csv(os.path.join(ROOT, "work", "tb_nodp.csv"))
    d["gain"] = 100 * (d["duopoly.py"] / d["nodp.py"] - 1); d["k"] = d.key.str.split("/").str[-1]; d = d.sort_values("gain")
    fig, ax = plt.subplots(figsize=(15, 5.0)); ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
    x = np.arange(len(d)); ax.bar(x, d.gain, color=[TEAL if g > 0.5 else "#B8C2CC" for g in d.gain], width=0.75)
    for xi, g in zip(x, d.gain):
        if g > 0.5: ax.text(xi, g + 1.2, f"+{g:.0f}%", ha="center", fontsize=13, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(d.k, rotation=45, ha="right", fontsize=11)
    ax.set_ylabel("Revenue with DP vs without (%)"); ax.set_ylim(0, d.gain.max() * 1.15)
    nz = int((d.gain <= 0.5).sum())
    ax.text((nz - 1) / 2, 8, f"{nz} matches: within 0.5%\n(with and without DP\nearn the same there)", ha="center", fontsize=14, color=SOFT)
    tot = 100 * (d["duopoly.py"].sum() / d["nodp.py"].sum() - 1)
    ax.set_title(f"Test bed, DeftDalmatian_2's 18 matches, same buyers and rival prices: +{tot:.1f}% with DP")
    fig.tight_layout(); save(fig, "with_without_dp.png")


def deck15b_figures():
    from matplotlib.patches import Patch
    # A) before data: one real season 1 (v7.1, DeftDalmatian_4, match UbkncK), replayed through the algorithm
    d = pd.read_csv(os.path.join(ROOT, "work", "s1_UbkncK.csv")); s = d[d.season == 1]
    f0 = int(s[s.fitted].day.min()); dp0 = int(s[s.dp].day.min())
    fig, ax = plt.subplots(2, 1, figsize=(15, 6.4), sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
    for a in ax:
        a.axvspan(0.5, f0 - 0.5, color="#EEF2F7", zorder=0); a.axvspan(f0 - 0.5, dp0 - 0.5, color="#F6F1E4", zorder=0)
        a.axvspan(dp0 - 0.5, 100.5, color="#E3F2EF", zorder=0)
    r = s.rival.where(s.rival < 200)
    ax[0].plot(s.day, s.logged, color=BLUE, lw=2.6, label="our price"); ax[0].plot(s.day, r, color=SOFT, lw=1.4, ls="--", label="rival's price")
    ax[0].set_ylabel("Price ($)"); ax[0].legend(loc="lower left", fontsize=13, ncol=2, framealpha=0.9); ax[0].set_ylim(0, 95)
    for x0, x1, txt in [(1, f0, "no demand model yet:\nbooking curve + rules"), (f0, dp0, "model fitted,\nseats not scarce:\nbest single-day price"), (dp0, 100, "seats scarce:\ndynamic programming")]:
        ax[0].text((x0 + x1) / 2, 88, txt, ha="center", va="top", fontsize=13, color=INK)
    ax[1].plot(s.day, s.left, color=TEAL, lw=2.6); ax[1].set_ylabel("Seats left"); ax[1].set_xlabel("Day of season 1")
    ax[1].set_ylim(0, 85); ax[0].set_xlim(0.5, 100.5)
    ax[0].set_title("Competition run v7.1, DeftDalmatian_4, match UbkncK, season 1 (logged prices; phases from replaying the algorithm)", fontsize=15)
    fig.tight_layout(); save(fig, "season1.png"); print("fitted", f0, "dp", dp0)
    # B) with data: share of the oracle per season, both runs
    o = pd.concat([pd.read_csv(os.path.join(ROOT, "analytics", "oracle_v7_DeftDalmatian_2.csv")),
                   pd.read_csv(os.path.join(ROOT, "analytics", "oracle_v7.1_DeftDalmatian_4.csv"))])
    e = o.groupby("season").apply(lambda g: g.actual.sum() / g.o1_floor1.sum())
    fig, ax = plt.subplots(figsize=(15, 5.0)); ax.set_axisbelow(True)
    ax.plot(e.index, 100 * e.values, color="#B8C2CC", lw=1.2, label="each season")
    ax.plot(e.index, 100 * e.rolling(5, min_periods=1).mean().values, color=TEAL, lw=3, label="5-season average")
    ax.plot([1], [100 * e.iloc[0]], "o", color=CORAL, ms=10); ax.annotate(f"season 1: {100 * e.iloc[0]:.0f}%", (1, 100 * e.iloc[0]), xytext=(6, 100 * e.iloc[0] - 4), fontsize=14, color=INK)
    late = o[o.season > 1]; lv = 100 * late.actual.sum() / late.o1_floor1.sum()
    ax.axhline(lv, color=INK, lw=1, ls=":"); ax.text(99, lv + 1.2, f"seasons 2-100: {lv:.0f}%", ha="right", fontsize=14, color=INK)
    ax.set_xlabel("Season"); ax.set_ylabel("Our revenue / oracle (%)"); ax.set_ylim(50, 105); ax.set_xlim(0, 101)
    ax.legend(loc="lower right", fontsize=13)
    ax.set_title("DeftDalmatian, both competition runs (25 matches): learning from our own sales", fontsize=16)
    fig.tight_layout(); save(fig, "learning.png"); print("season1", e.iloc[0], "late", lv)
    # C) R2, simplified: one unseen season + bars
    T = pd.concat([pd.read_csv(os.path.join(ROOT, "analytics", "evaluations", "v6.9", "demand_oos_v7dd.csv.gz")),
                   pd.read_csv(os.path.join(ROOT, "analytics", "evaluations", "v6.9", "demand_oos_v71dd.csv.gz"))])
    y, mu = T.demand.values, T.pred.values
    r2 = lambda a, m: 1 - ((a - m) ** 2).sum() / ((a - a.mean()) ** 2).sum()
    rng = np.random.default_rng(0)
    best_d = np.mean([r2(rng.poisson(mu), mu) for _ in range(20)])
    S = T.groupby(["key", "selling_season"]).agg(y=("demand", "sum"), m=("pred", "sum"))
    bs = []
    for _ in range(20):
        bs.append(r2(T.assign(sim=rng.poisson(mu)).groupby(["key", "selling_season"]).sim.sum().values, S.m.values))
    ours_d, ours_s, best_s = r2(y, mu), r2(S.y.values, S.m.values), np.mean(bs)
    ex = T[(T.key.str.endswith("UbkncK")) & (T.selling_season == 60)]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.0), gridspec_kw={"width_ratios": [1.25, 1]})
    ax[0].bar(ex.selling_period, ex.demand, color="#B8C2CC", width=0.8, label="seats sold (whole numbers)")
    ax[0].plot(ex.selling_period, ex.pred, color=TEAL, lw=3, label="model forecast (average)")
    ax[0].set_title("One season the model never saw (UbkncK, season 60)"); ax[0].set_xlabel("Day"); ax[0].set_ylabel("Seats")
    ax[0].legend(loc="upper left", fontsize=13); ax[0].set_ylim(0, max(4, ex.demand.max()) + 1.5)
    a = ax[1]; a.set_axisbelow(True); a.grid(axis="x", visible=False); w = 0.36; x = np.array([0, 1])
    a.bar(x - w / 2 - 0.01, [ours_d, ours_s], w, color=TEAL, label="our model")
    a.bar(x + w / 2 + 0.01, [best_d, best_s], w, color="#B8C2CC", label="best possible")
    for xi, v in zip(list(x - w / 2) + list(x + w / 2), [ours_d, ours_s, best_d, best_s]): a.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=15, color=INK)
    a.set_xticks(x); a.set_xticklabels(["per day", "per season\n(sum of 100 days)"]); a.set_ylim(0, 1.08); a.set_title("R² on unseen seasons, 25 matches")
    a.legend(loc="upper left", fontsize=13)
    fig.tight_layout(); save(fig, "r2b.png"); print("R2", ours_d, best_d, ours_s, best_s, "zero", (y == 0).mean(), "bias", mu.sum() / y.sum() - 1)


def deck15c_figures():
    runs = [("Run v7 · DeftDalmatian_2 · 18 matches", "oracle_v7_DeftDalmatian_2.csv", {"MqQ6B6": "copy of us", "43FGLC": "copy of us"}),
            ("Run v7.1 · DeftDalmatian_4 · 7 matches", "oracle_v7.1_DeftDalmatian_4.csv", {"3FJLpg": "copier,\n$25 clamp"})]
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [18, 9]})
    for a, (title, f, mark) in zip(ax, runs):
        o = pd.read_csv(os.path.join(ROOT, "analytics", f)); m = o.groupby("key")[["actual", "o1_floor1"]].sum()
        m.index = m.index.str.split("/").str[-1]; m["gap"] = (m.o1_floor1 - m.actual).clip(lower=0) / 1000; m = m.sort_values("gap", ascending=False)
        x = np.arange(len(m)); a.set_axisbelow(True); a.grid(axis="x", visible=False)
        a.bar(x, m.gap, color=[CORAL if k in mark else "#B8C2CC" for k in m.index], width=0.75)
        for i, k in enumerate(m.index):
            if k in mark: a.text(i + (0.9 if len(m) < 10 else 0), m.gap.iloc[i] + 2, f"{k}\n{mark[k]}", ha="center", fontsize=12, color=INK)
        a.set_xticks(x); a.set_xticklabels([""] * len(m)); a.set_title(f"{title}: {100 * m.actual.sum() / m.o1_floor1.sum():.1f}%", fontsize=15)
        a.set_ylim(0, 150); a.set_xlabel("matches, sorted by revenue lost")
    ax[0].set_ylabel("Revenue lost vs oracle,\n100 seasons ($k)")
    fig.tight_layout(); save(fig, "gap_runs.png")
    # failures
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))
    d = pd.read_csv(os.path.join(ROOT, "data", "v7", "DeftDalmatian_2.csv")); g = d[d.competition_id == "MqQ6B6"]
    s = g.groupby("selling_season").price.apply(lambda p: ((p > 17.5) & (p < 18.5)).mean())
    ax[0].bar(s.index, 100 * s.values, color=CORAL, width=0.8); ax[0].set_axisbelow(True)
    ax[0].set_title(f"Run v7, MqQ6B6 (a copy of us): days at $18, mean {100 * s.mean():.0f}%", fontsize=15)
    ax[0].set_xlabel("Season"); ax[0].set_ylabel("% of days at $18"); ax[0].set_ylim(0, 105)
    d = pd.read_csv(os.path.join(ROOT, "data", "v7.1", "DeftDalmatian_4.csv")); g = d[d.competition_id == "3FJLpg"]
    b = g.groupby(pd.cut(g.price, [0, 18.5, 26], labels=["$18", "$25"]), observed=True).agg(sold=("demand", "mean"), n=("demand", "size"))
    a = ax[1]; a.set_axisbelow(True); a.grid(axis="x", visible=False)
    a.bar([0, 1], b.sold.values, color=[TEAL, CORAL], width=0.55)
    for i, (v, n) in enumerate(zip(b.sold.values, b.n.values)): a.text(i, v + 0.02, f"{v:.2f} seats/day\non {100 * n / len(g):.0f}% of days", ha="center", fontsize=14, color=INK)
    a.set_xticks([0, 1]); a.set_xticklabels(["our price $18", "our price $25"]); a.set_ylim(0, 0.85); a.set_ylabel("Seats sold per day")
    a.set_title("Run v7.1, 3FJLpg (a copier; fitted willingness to pay $17)", fontsize=15)
    fig.tight_layout(); save(fig, "failures.png"); print(b)


def withwithout_both():
    d = pd.concat([pd.read_csv(os.path.join(ROOT, "work", "tb_nodp7.csv")), pd.read_csv(os.path.join(ROOT, "work", "tb_nodp71.csv"))])
    d["gain"] = 100 * (d["duopoly.py"] / d["nodp72.py"] - 1); d["k"] = d.key.str.split("/").str[-1]; d = d.sort_values("gain")
    fig, ax = plt.subplots(figsize=(15, 5.0)); ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
    x = np.arange(len(d)); ax.bar(x, d.gain, color=[TEAL if g > 0.5 else "#B8C2CC" for g in d.gain], width=0.75)
    for xi, g in zip(x, d.gain):
        if g > 0.5: ax.text(xi, g + 1.2, f"+{g:.0f}%", ha="center", fontsize=13, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(d.k, rotation=45, ha="right", fontsize=11)
    ax.set_ylabel("Revenue with DP vs without (%)"); ax.set_ylim(0, d.gain.max() * 1.15)
    nz = int((d.gain <= 0.5).sum())
    ax.text((nz - 1) / 2, 10, f"{nz} matches: within 0.5%\n(with and without DP\nearn the same there)", ha="center", fontsize=14, color=SOFT)
    tot = 100 * (d["duopoly.py"].sum() / d["nodp72.py"].sum() - 1)
    ax.set_title(f"Test bed, DeftDalmatian's 25 matches of both runs, same buyers and rival prices: +{tot:.1f}% with DP")
    fig.tight_layout(); save(fig, "with_without_dp2.png"); print(tot, (d.gain < -0.5).sum(), d.gain.min(), nz)


OWN_MATCHES = {"3Vmrhx", "43FGLC", "MqQ6B6", "vaBm78"}      # DeftDalmatian vs our own accounts (ProficientCivet, AirborneTody)


def _no_own(df, col="key"):
    return df[~df[col].astype(str).str.split("/").str[-1].isin(OWN_MATCHES)]


def deck16_figures():
    """v7 deck (Dec 2026): run 1 = data/v7, run 2 = data/v7.1; matches against our own accounts left out."""
    from scipy.stats import poisson
    # season 1 (same data, new title)
    d = pd.read_csv(os.path.join(PRES, "s1_UbkncK.csv")); s = d[d.season == 1]
    od = pd.read_csv(os.path.join(ROOT, "analytics", "oracle_days_v7.1_DeftDalmatian_4.csv.gz"))
    od = od[od.key.str.endswith("UbkncK") & (od.season == 1)]
    f0 = int(s[s.fitted].day.min()); dp0 = int(s[s.dp].day.min())
    fig, ax = plt.subplots(2, 1, figsize=(15, 6.4), sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
    for a in ax:
        a.axvspan(0.5, f0 - 0.5, color="#EEF2F7", zorder=0); a.axvspan(f0 - 0.5, dp0 - 0.5, color="#F6F1E4", zorder=0)
        a.axvspan(dp0 - 0.5, 100.5, color="#E3F2EF", zorder=0)
    r = s.rival.where(s.rival < 200)
    ax[0].plot(s.day, s.logged, color=BLUE, lw=2.6, label="our price")
    ax[0].plot(s.day, r, color=SOFT, lw=1.4, ls="--", label="rival's price")
    ax[0].plot(od.day, od.o1_price, color=GOLD, lw=2.4, ls=(0, (1, 1.2)), label="oracle's price (same seats left)")
    ax[0].set_ylabel("Price ($)"); ax[0].legend(loc="lower left", fontsize=13, ncol=3, framealpha=0.9); ax[0].set_ylim(0, 95)
    for x0, x1, txt in [(1, f0, "no demand model yet:\nbooking curve + rules"), (f0, dp0, "model fitted,\nseats not scarce:\nbest single-day price"), (dp0, 100, "seats scarce:\ndynamic programming")]:
        ax[0].text((x0 + x1) / 2, 88, txt, ha="center", va="top", fontsize=13, color=INK)
    ax[1].plot(s.day, s.left, color=TEAL, lw=2.6); ax[1].set_ylabel("Seats left"); ax[1].set_xlabel("Day of season 1")
    ax[1].text(99, 40, f"{80 - int(s.sold.sum())} seats unsold\n(oracle: about 2)", ha="right", fontsize=13, color=INK)
    ax[1].set_ylim(0, 85); ax[0].set_xlim(0.5, 100.5)
    ax[0].set_title("Run 2, match UbkncK, season 1 (logged prices; phases from replaying the algorithm)", fontsize=15)
    fig.tight_layout(); save(fig, "season1_v7.png")
    # learning curve without own accounts
    o = _no_own(pd.concat([pd.read_csv(os.path.join(ROOT, "analytics", "oracle_v7_DeftDalmatian_2.csv")),
                           pd.read_csv(os.path.join(ROOT, "analytics", "oracle_v7.1_DeftDalmatian_4.csv"))]))
    nm = o.key.nunique()
    e = o.groupby("season").apply(lambda g: g.actual.sum() / g.o1_floor1.sum())
    fig, ax = plt.subplots(figsize=(15, 5.0)); ax.set_axisbelow(True)
    ax.plot(e.index, 100 * e.values, color="#B8C2CC", lw=1.2, label="each season")
    ax.plot(e.index, 100 * e.rolling(5, min_periods=1).mean().values, color=TEAL, lw=3, label="5-season average")
    ax.plot([1], [100 * e.iloc[0]], "o", color=CORAL, ms=10)
    ax.annotate(f"season 1: {100 * e.iloc[0]:.0f}%", (1, 100 * e.iloc[0]), xytext=(6, 100 * e.iloc[0] - 4), fontsize=14, color=INK)
    late = o[o.season > 1]; lv = 100 * late.actual.sum() / late.o1_floor1.sum()
    ax.axhline(lv, color=INK, lw=1, ls=":"); ax.text(99, lv + 1.2, f"seasons 2-100: {lv:.0f}%", ha="right", fontsize=14, color=INK)
    ax.set_xlabel("Season"); ax.set_ylabel("Our revenue / oracle (%)"); ax.set_ylim(50, 108); ax.set_xlim(0, 101)
    ax.legend(loc="lower right", fontsize=13)
    ax.set_title(f"DeftDalmatian, both competition runs ({nm} matches): learning from our own sales", fontsize=16)
    fig.tight_layout(); save(fig, "learning_v7.png"); print("season1", e.iloc[0], "late", lv, "matches", nm)
    # R2: one season with its 90% range, calibration, R2 bars
    T = _no_own(pd.concat([pd.read_csv(os.path.join(ROOT, "analytics", "evaluations", "v6.9", "demand_oos_v7dd.csv.gz")),
                           pd.read_csv(os.path.join(ROOT, "analytics", "evaluations", "v6.9", "demand_oos_v71dd.csv.gz"))]))
    y, mu = T.demand.values, T.pred.values
    r2 = lambda a, m: 1 - ((a - m) ** 2).sum() / ((a - a.mean()) ** 2).sum()
    rng = np.random.default_rng(0)
    best_d = np.mean([r2(rng.poisson(mu), mu) for _ in range(20)])
    S = T.groupby(["key", "selling_season"]).agg(y=("demand", "sum"), m=("pred", "sum"))
    bs = [r2(T.assign(sim=rng.poisson(mu)).groupby(["key", "selling_season"]).sim.sum().values, S.m.values) for _ in range(20)]
    ours_d, ours_s, best_s = r2(y, mu), r2(S.y.values, S.m.values), np.mean(bs)
    lo, hi = poisson.ppf(0.05, mu), poisson.ppf(0.95, mu); cover = ((y >= lo) & (y <= hi)).mean()
    ex = T[(T.key.str.endswith("UbkncK")) & (T.selling_season == 60)]
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.0), gridspec_kw={"width_ratios": [1.35, 0.9, 0.9]})
    a = ax[0]
    a.fill_between(ex.selling_period, poisson.ppf(0.05, ex.pred), poisson.ppf(0.95, ex.pred), step="mid", color="#D8EFEA", label="90% range of the model")
    a.bar(ex.selling_period, ex.demand, color="#8C96A3", width=0.7, label="seats sold")
    a.plot(ex.selling_period, ex.pred, color=TEAL, lw=3, label="forecast (average)")
    a.set_title("One unseen season (UbkncK, season 60)"); a.set_xlabel("Day"); a.set_ylabel("Seats")
    a.legend(loc="upper left", fontsize=12, ncol=1); a.set_ylim(0, max(4, ex.demand.max()) + 2.2)
    b = ax[1]; bins = np.r_[0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 10]
    c = pd.DataFrame({"mu": mu, "y": y}).groupby(pd.cut(mu, bins), observed=True).agg(f=("mu", "mean"), s=("y", "mean"), n=("y", "size"))
    c = c[c.n > 200]
    b.plot([0, 3], [0, 3], color="#B8C2CC", lw=2, ls="--"); b.plot(c.f, c.s, "o-", color=TEAL, lw=2.5, ms=8)
    b.set_xlim(0, 3); b.set_ylim(0, 3); b.set_xlabel("Forecast (seats/day)"); b.set_ylabel("Actually sold, average")
    b.set_title("Right on average"); b.text(1.55, 0.35, "dashed: forecast = sold", fontsize=12, color=SOFT)
    a = ax[2]; a.set_axisbelow(True); a.grid(axis="x", visible=False); w = 0.36; x = np.array([0, 1])
    a.bar(x - w / 2 - 0.01, [ours_d, ours_s], w, color=TEAL, label="our model")
    a.bar(x + w / 2 + 0.01, [best_d, best_s], w, color="#B8C2CC", label="best possible")
    for xi, v in zip(list(x - w / 2) + list(x + w / 2), [ours_d, ours_s, best_d, best_s]): a.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=14, color=INK)
    a.set_xticks(x); a.set_xticklabels(["per day", "per season"]); a.set_ylim(0, 1.12); a.set_title(f"R², unseen seasons")
    a.legend(loc="upper left", fontsize=12)
    fig.tight_layout(); save(fig, "r2_v7.png")
    print("R2", ours_d, best_d, ours_s, best_s, "zero", (y == 0).mean(), "bias", mu.sum() / y.sum() - 1, "cover90", cover, "matches", T.key.nunique())
    print(c)
    # gap per match
    runs = [("Run 1", "oracle_v7_DeftDalmatian_2.csv"), ("Run 2", "oracle_v7.1_DeftDalmatian_4.csv")]
    mark = {"3FJLpg": "copier", "3anhei": "rival below\nour $18 floor"}
    sizes = []
    for title, f in runs:
        o = _no_own(pd.read_csv(os.path.join(ROOT, "analytics", f))); sizes.append(o.key.nunique())
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": sizes})
    for a, (title, f) in zip(ax, runs):
        o = _no_own(pd.read_csv(os.path.join(ROOT, "analytics", f))); m = o.groupby("key")[["actual", "o1_floor1"]].sum()
        m.index = m.index.str.split("/").str[-1]; m["gap"] = (m.o1_floor1 - m.actual).clip(lower=0) / 1000; m = m.sort_values("gap", ascending=False)
        x = np.arange(len(m)); a.set_axisbelow(True); a.grid(axis="x", visible=False)
        a.bar(x, m.gap, color=[CORAL if k in mark else "#B8C2CC" for k in m.index], width=0.75)
        for i, k in enumerate(m.index):
            if k in mark: a.text(i + (0.9 if len(m) < 10 else 0.6), m.gap.iloc[i] - 6, f"{k}\n{mark[k]}", ha="left" if len(m) >= 10 else "center", fontsize=12, color=INK)
        a.set_xticks(x); a.set_xticklabels([""] * len(m))
        a.set_title(f"{title} · {len(m)} matches: {100 * m.actual.sum() / m.o1_floor1.sum():.1f}% of the oracle", fontsize=15)
        a.set_ylim(0, 90); a.set_xlabel("matches, sorted by revenue lost")
    ax[0].set_ylabel("Revenue lost vs oracle,\n100 seasons ($k)")
    fig.tight_layout(); save(fig, "gap_runs_v7.png")
    # failures: copier (run 2) and rival below our floor (run 1)
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))
    d = pd.read_csv(os.path.join(ROOT, "data", "v7.1", "DeftDalmatian_4.csv")); g = d[d.competition_id == "3FJLpg"]
    b = g.groupby(pd.cut(g.price, [0, 18.5, 26], labels=["$18", "$25"]), observed=True).agg(sold=("demand", "mean"), n=("demand", "size"))
    a = ax[0]; a.set_axisbelow(True); a.grid(axis="x", visible=False)
    a.bar([0, 1], b.sold.values, color=[TEAL, CORAL], width=0.55)
    for i, (v, n) in enumerate(zip(b.sold.values, b.n.values)): a.text(i, v + 0.02, f"{v:.2f} seats/day\non {100 * n / len(g):.0f}% of days", ha="center", fontsize=14, color=INK)
    a.set_xticks([0, 1]); a.set_xticklabels(["our price $18", "our price $25"]); a.set_ylim(0, 0.85); a.set_ylabel("Seats sold per day")
    a.set_title("Run 2, 3FJLpg: a copier, buyers pay about $17", fontsize=15)
    d = pd.read_csv(os.path.join(ROOT, "data", "v7", "DeftDalmatian_2.csv")); g = d[d.competition_id == "3anhei"]
    q = g.groupby("selling_season").agg(us=("price", lambda p: p[p < 120].median()), rv=("price_competitor", lambda p: p[p < 200].median()))
    a = ax[1]; a.plot(q.index, q.rv, color=SOFT, lw=1.6, ls="--", label="rival (median per season)"); a.plot(q.index, q.us, color=BLUE, lw=2.6, label="us")
    a.axhline(18, color=CORAL, lw=1, ls=":"); a.text(100, 18.6, "our floor $18", ha="right", fontsize=13, color=CORAL)
    a.set_ylim(0, 35); a.set_xlabel("Season"); a.set_ylabel("Price ($)"); a.legend(loc="upper right", fontsize=13)
    a.set_title("Run 1, 3anhei: the rival prices $10–$15, below our floor", fontsize=15)
    fig.tight_layout(); save(fig, "failures_v7.png"); print(b, q.us.eq(18).mean())
    # offline DP: with vs without, same model
    o = pd.read_csv(os.path.join(PRES, "dp_offline.csv"))
    m = o.groupby("match")[["dp", "sd"]].sum(); m["gain"] = 100 * (m.dp / m.sd - 1); m = m.sort_values("gain")
    fig, ax = plt.subplots(figsize=(15, 5.0)); ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
    x = np.arange(len(m)); ax.bar(x, m.gain, color=[TEAL if g > 0.5 else "#B8C2CC" for g in m.gain], width=0.75)
    for xi, g in zip(x, m.gain):
        if g > 0.5: ax.text(xi, g + 0.6, f"+{g:.0f}%", ha="center", fontsize=13, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(m.index, rotation=45, ha="right", fontsize=11)
    nz = int((m.gain <= 0.5).sum())
    ax.text((nz - 1) / 2, 8, f"{nz} matches: the single-day price never runs\nout of seats, so the DP picks the same price", ha="center", fontsize=14, color=SOFT)
    tot = 100 * (o.dp.sum() / o.sd.sum() - 1)
    ax.set_ylabel("Revenue with DP vs without (%)"); ax.set_ylim(0, m.gain.max() * 1.18)
    ax.set_title(f"Offline, each match's fitted demand model, same rival forecast: +{tot:.1f}% with DP", fontsize=16)
    fig.tight_layout(); save(fig, "dp_offline.png")
    print("dp offline", tot, "better", (o.dp > o.sd + 0.5).mean(), "worse", (o.dp < o.sd - 0.5).mean(), "nz", nz)


def withwithout_v7():
    d = pd.concat([pd.read_csv(os.path.join(PRES, "tb_nodp73_v7.csv")), pd.read_csv(os.path.join(PRES, "tb_nodp73_v71.csv"))])
    d["gain"] = 100 * (d["duopoly.py"] / d["nodp73.py"] - 1); d["k"] = d.key.str.split("/").str[-1]; d = d.sort_values("gain")
    fig, ax = plt.subplots(figsize=(15, 5.0)); ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
    x = np.arange(len(d)); ax.bar(x, d.gain, color=[TEAL if g > 0.5 else "#B8C2CC" for g in d.gain], width=0.75)
    for xi, g in zip(x, d.gain):
        if g > 0.5: ax.text(xi, g + 1.2, f"+{g:.0f}%", ha="center", fontsize=13, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(d.k, rotation=45, ha="right", fontsize=11)
    ax.set_ylabel("Revenue with DP vs without (%)"); ax.set_ylim(0, d.gain.max() * 1.15)
    nz = int((d.gain <= 0.5).sum())
    ax.text((nz - 1) / 2, 12, f"{nz} matches: within 0.5%", ha="center", fontsize=14, color=SOFT)
    tot = 100 * (d["duopoly.py"].sum() / d["nodp73.py"].sum() - 1)
    ax.set_title(f"Test bed, {len(d)} matches of both runs, same buyers and logged rival prices: +{tot:.1f}% with DP", fontsize=16)
    fig.tight_layout(); save(fig, "with_without_v7.png"); print("ww", tot, (d.gain < -0.5).sum(), nz, d["duopoly.py"].sum(), d.actual.sum())


if __name__ == "__main__" and "deck16" in sys.argv:
    withwithout_v7()
    deck16_figures()
