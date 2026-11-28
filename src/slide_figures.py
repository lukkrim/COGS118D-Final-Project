"""Slide-sized versions of the key figures, styled to match the team's Google Slides deck.

Each figure is drawn at the exact size of its box on the slide (inches), so text renders at
true point size. Slide titles carry the message, so the figures have no titles of their own.

Usage:  python src/slide_figures.py      -> figures/slides/*.png
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from helpers import (add_features, center_within_person, participant_folds, grouped_cv_predict,  # noqa: E402
                     summarize_cv)

warnings.filterwarnings("ignore")
OUT = ROOT / "figures" / "slides"
OUT.mkdir(parents=True, exist_ok=True)

# Deck palette (read from the slides)
BG = "#F7FAF9"
INK = "#102D3A"
MUTED = "#465F65"
TEAL = "#006E71"       # highlight (awake / uses heart rate / the series that matters)
GRAY = "#8A9AA0"       # secondary (asleep / no heart rate / context)
GRID = "#DDE5E4"
TWO_COL = (4.7, 3.3)   # right-hand figure box on a text + figure slide
WIDE = (9.0, 3.25)     # full-width figure box

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "font.family": "Arial", "font.size": 12, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "lines.linewidth": 2.2, "legend.frameon": False,
    "legend.fontsize": 11, "savefig.dpi": 220,
})
TIME = " + bs(hours, df=4, lower_bound=0, upper_bound=8.5)"


def save(fig, name):
    fig.savefig(OUT / name)   # no bbox="tight": keep the exact slide-box size
    plt.close(fig)
    print("wrote", OUT / name)


def load():
    raw = pd.read_csv(ROOT / "data" / "processed" / "epochs.csv", dtype={"subject": str})
    d = add_features(raw)
    d = d[(d["stage"] >= 0) & (d["n_acc"] > 0) & (d["n_hr"] > 0)].copy()
    d = center_within_person(d, ["hr", "log_motion", "hr_ctx"])
    d["hr5_c"] = d["hr_c"] / 5
    thr = d.loc[d["wake"] == 0, "log_motion"].quantile(0.75)
    d["low_motion"] = (d["log_motion"] <= thr).astype(int)
    d["wake"] = d["wake"].astype(int)
    return d


def fig_hr_gap(d):
    fig, axes = plt.subplots(1, 2, figsize=TWO_COL, sharey=True)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.83, bottom=0.1, wspace=0.12)
    for ax, (title, sub) in zip(axes, [("All intervals", d), ("Lying still", d[d.low_motion == 1])]):
        m = sub.groupby(["subject", "wake"])["hr"].median().unstack().dropna()
        for _, r in m.iterrows():
            ax.plot([0, 1], [r[1], r[0]], color=GRAY, alpha=0.55, lw=1, marker="o", ms=2.5)
        ax.plot([0, 1], [m[1].mean(), m[0].mean()], color=TEAL, lw=3.2, marker="o", ms=6)
        gap = (m[1] - m[0]).mean()
        ax.set_title(f"{title}\navg gap {gap:+.1f} bpm", fontsize=12, color=INK, loc="left")
        ax.set_xticks([0, 1], ["Awake", "Asleep"]); ax.set_xlim(-0.25, 1.25)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Median heart rate (beats/min)")
    save(fig, "describe_hr_gap.png")


def fig_wake_by_hour(d):
    hb = d.assign(hour=d["hours"].astype(int).clip(upper=7)).groupby("hour")["wake"].mean() * 100
    fig, ax = plt.subplots(figsize=TWO_COL)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.95, bottom=0.17)
    ax.bar(hb.index, hb.values, color=[TEAL] + [GRAY] * (len(hb) - 1), width=0.68)
    for h, v in hb.items():
        ax.text(h, v + 0.7, f"{v:.0f}%", ha="center", color=INK if h == 0 else MUTED, fontsize=11,
                fontweight="bold" if h == 0 else "normal")
    ax.set_xticks(hb.index, [f"{h}–{h+1}" if h < 7 else "7+" for h in hb.index])
    ax.set_xlabel("Hours since lab recording started")
    ax.set_ylabel("Intervals scored awake (%)")
    ax.grid(axis="x", visible=False)
    save(fig, "describe_wake_by_hour.png")


def glm_cv(d):
    lm_lo, lm_hi = d["log_motion"].min() - 0.01, d["log_motion"].max() + 0.01
    hr_lo, hr_hi = np.floor(d["hr_c"].min()) - 1, np.ceil(d["hr_c"].max()) + 1
    s_mot = f"bs(log_motion, df=4, lower_bound={lm_lo:.3f}, upper_bound={lm_hi:.3f})"
    s_hr = f"bs(hr_c, df=4, lower_bound={hr_lo:.0f}, upper_bound={hr_hi:.0f})"
    forms = {
        ("M0", "Time of night only", False): "wake ~ 1" + TIME,
        ("M1", "Motion", False): "wake ~ log_motion" + TIME,
        ("M2", "Motion + HR", True): "wake ~ log_motion + hr5_c" + TIME,
        ("M3", "Motion × HR", True): "wake ~ log_motion * hr5_c" + TIME,
        ("M4", "Curved motion + 4.5-min context", False): f"wake ~ {s_mot} + log_motion_ctx" + TIME,
        ("M5", "M4 + curved HR + HR context", True):
            f"wake ~ {s_mot} + log_motion_ctx + {s_hr} + log_motion:hr5_c + hr_ctx_c" + TIME,
    }
    folds = participant_folds(d["subject"], k=5, seed=118)
    y, quiet = d["wake"].to_numpy(), d["low_motion"].to_numpy() == 1
    rows = []
    for (mid, label, uses_hr), f in forms.items():
        p = grouped_cv_predict(d, f, folds)
        rows.append({"id": mid, "label": label, "uses_hr": uses_hr, **summarize_cv(y, p, quiet)})
    return pd.DataFrame(rows)


def fig_quiet_wake(cv):
    fig, ax = plt.subplots(figsize=WIDE)
    fig.subplots_adjust(left=0.34, right=0.95, top=0.97, bottom=0.2)
    ypos = np.arange(len(cv))[::-1]
    vals = cv["quiet-wake sensitivity"].to_numpy() * 100
    ax.barh(ypos, vals, color=[TEAL if u else GRAY for u in cv["uses_hr"]], height=0.66)
    for yy, v in zip(ypos, vals):
        ax.text(v + 0.6, yy, f"{v:.0f}%", va="center", color=INK, fontsize=11)
    ax.set_yticks(ypos, [f"{i}  {l}" for i, l in zip(cv["id"], cv["label"])], fontsize=11)
    ax.set_xlim(0, 60)
    ax.set_xlabel("Quiet-wake intervals detected (%), held-out participants, at 90% sleep specificity")
    ax.grid(axis="y", visible=False)
    ax.text(59.5, ypos[1], "teal = uses heart rate", ha="right", va="center", color=TEAL, fontsize=11, fontweight="bold")
    save(fig, "compare_quiet_wake.png")


def fig_predicted_prob(d):
    m3 = smf.glm("wake ~ log_motion * hr5_c" + TIME, data=d, family=sm.families.Binomial()).fit()
    still = d.loc[(d.wake == 1) & (d.low_motion == 1), "log_motion"].median()
    moving = d.loc[d.wake == 1, "log_motion"].quantile(0.75)
    grid = np.linspace(-10, 15, 100)
    fig, ax = plt.subplots(figsize=TWO_COL)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.95, bottom=0.17)
    for lm, col, lab, ly in [(moving, TEAL, "Wrist moving", 36), (still, GRAY, "Wrist still", 9)]:
        pr = m3.get_prediction(pd.DataFrame({"hr5_c": grid / 5, "log_motion": lm, "hours": 4.0})).summary_frame()
        ax.plot(grid, pr["mean"] * 100, color=col)
        ax.fill_between(grid, pr["mean_ci_lower"] * 100, pr["mean_ci_upper"] * 100, color=col, alpha=0.2, lw=0)
        ax.text(-9.8, ly, lab, color=col, fontsize=11, va="bottom", ha="left", fontweight="bold")
    ax.set_xlabel("Heart rate vs own night average (beats/min)")
    ax.set_ylabel("Predicted chance awake (%)")
    ax.set_ylim(0, 65)
    ax.text(-9.6, 62, "4 h into the night · bands = 95% CI", color=MUTED, fontsize=10, va="top")
    save(fig, "results_predicted_prob.png")
    return m3


def fig_person_slopes(d):
    m_rs = smf.mixedlm("hr ~ wake + log_motion" + TIME, data=d, groups=d["subject"], re_formula="~wake").fit(reml=False)
    b = m_rs.fe_params["wake"]
    gaps = (b + pd.DataFrame(m_rs.random_effects).T["wake"]).sort_values()
    fig, ax = plt.subplots(figsize=TWO_COL)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.95, bottom=0.17)
    ax.axvline(0, color=MUTED, lw=1)
    ax.axvline(b, color=TEAL, lw=1.6, ls="--")
    ax.text(b + 0.3, len(gaps) - 0.5, f"average {b:.1f} bpm", color=TEAL, fontsize=11, va="top")
    ax.scatter(gaps.values, range(len(gaps)), color=[GRAY if g <= 0 else TEAL for g in gaps], s=26, zorder=3)
    ax.set_yticks([]); ax.set_ylabel("31 participants, sorted")
    ax.set_xlabel("Heart rate awake − asleep (beats/min)")
    ax.grid(axis="y", visible=False)
    save(fig, "results_person_slopes.png")
    return int((gaps <= 0).sum()), len(gaps)


def fig_binned_residuals(d):
    m3 = smf.glm("wake ~ log_motion * hr5_c" + TIME, data=d, family=sm.families.Binomial()).fit()
    p = m3.predict(d)
    fig, axes = plt.subplots(1, 2, figsize=TWO_COL, sharey=True)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.95, bottom=0.2, wspace=0.12)
    out = 0
    for ax, (col, lab) in zip(axes, [("log_motion", "Motion (log10 g)"), ("hr_c", "HR vs own avg (bpm)")]):
        df = pd.DataFrame({"x": d[col], "r": d["wake"] - p, "p": p})
        df["bin"] = pd.qcut(df["x"], 20, duplicates="drop")
        b = df.groupby("bin", observed=True).agg(x=("x", "mean"), r=("r", "mean"), p=("p", "mean"), n=("r", "size"))
        se = 2 * np.sqrt(b["p"] * (1 - b["p"]) / b["n"])
        outside = b["r"].abs() > se
        out += int(outside.sum())
        ax.fill_between(b["x"], -se, se, color=GRID, lw=0)
        ax.axhline(0, color=MUTED, lw=1)
        ax.plot(b["x"], b["r"], "-", color=GRAY, lw=1.4)
        ax.scatter(b["x"], b["r"], color=np.where(outside, TEAL, GRAY), s=18, zorder=3)
        ax.set_xlabel(lab, fontsize=11)
    axes[0].set_ylabel("Mean residual (obs − pred)")
    save(fig, "check_binned_residuals.png")
    return out


if __name__ == "__main__":
    d = load()
    fig_hr_gap(d)
    fig_wake_by_hour(d)
    cv = glm_cv(d)
    print(cv.round(4).to_string())
    fig_quiet_wake(cv)
    fig_predicted_prob(d)
    n_le0, n = fig_person_slopes(d)
    print(f"participants with no HR rise when awake (gap <= 0): {n_le0} of {n}")
    print("binned-residual bins outside band (M3):", fig_binned_residuals(d))
