"""Helper functions for analysis.ipynb (plotting style, metrics, bootstrap, diagnostics)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score

# ---------- Plot style ----------
# Categorical slots 1-2 of a colorblind-validated palette; asleep/awake keep these colors everywhere.
ASLEEP = "#2a78d6"   # blue
AWAKE = "#eb6834"    # orange
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "lines.linewidth": 2, "font.size": 11, "axes.titlesize": 12, "legend.frameon": False,
    })


# ---------- Feature building ----------
def add_features(raw: pd.DataFrame, roll_epochs: int = 9) -> pd.DataFrame:
    """Add analysis columns to the per-interval table from src/preprocess.py.

    Rolling (context) features are computed on each person's full interval grid *before*
    rows are dropped, so a missing sensor reading does not shift the window.
    roll_epochs=9 -> a centered window of 9 x 30 s = 4.5 minutes.
    """
    d = raw.sort_values(["subject", "t_start"]).copy()
    d["log_motion"] = np.log10(d["motion_sd"])
    g = d.groupby("subject")
    d["log_motion_ctx"] = g["log_motion"].transform(
        lambda s: s.rolling(roll_epochs, center=True, min_periods=1).mean())
    d["hr_ctx"] = g["hr"].transform(lambda s: s.rolling(roll_epochs, center=True, min_periods=1).mean())
    return d


def center_within_person(d: pd.DataFrame, cols: list[str], by: str = "subject") -> pd.DataFrame:
    """x_c = x - that person's own mean (uses only the person's own watch data, no lab labels)."""
    d = d.copy()
    for c in cols:
        pm = d.groupby(by)[c].transform("mean")
        d[c + "_pm"] = pm
        d[c + "_c"] = d[c] - pm
    return d


# ---------- Prediction metrics ----------
def log_loss(y, p, eps: float = 1e-12) -> float:
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def threshold_at_specificity(y, p, spec: float = 0.90) -> float:
    """Probability cutoff where `spec` of true-asleep intervals are called asleep."""
    return float(np.quantile(p[y == 0], spec))


def sensitivity(y, p, thr: float, mask=None) -> float:
    m = (y == 1) if mask is None else ((y == 1) & mask)
    return float(np.mean(p[m] > thr))


def grouped_cv_predict(data: pd.DataFrame, formula: str, folds: np.ndarray) -> np.ndarray:
    """Out-of-fold predictions from a binomial GLM, holding out whole participants per fold."""
    oof = np.full(len(data), np.nan)
    for k in np.unique(folds):
        train, test = data[folds != k], data[folds == k]
        fit = smf.glm(formula, data=train, family=sm.families.Binomial()).fit()
        oof[folds == k] = fit.predict(test)
    return oof


def participant_folds(subjects: pd.Series, k: int = 5, seed: int = 118) -> np.ndarray:
    """Assign each participant (not each row) to one of k folds."""
    ids = np.array(sorted(subjects.unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    fold_of = {sid: i % k for i, sid in enumerate(ids)}
    return subjects.map(fold_of).to_numpy()


def summarize_cv(y, p, low_mask, spec: float = 0.90) -> dict:
    thr = threshold_at_specificity(y, p, spec)
    return {"CV log loss": log_loss(y, p), "AUC": roc_auc_score(y, p),
            f"wake sensitivity @ {int(spec*100)}% spec": sensitivity(y, p, thr),
            "quiet-wake sensitivity": sensitivity(y, p, thr, low_mask)}


# ---------- Mixed effects ----------
def icc(m) -> float:
    """Random-intercept ICC = tau^2 / (tau^2 + sigma^2)."""
    tau2 = float(m.cov_re.iloc[0, 0])
    return tau2 / (tau2 + float(m.scale))


# ---------- Diagnostics ----------
def binned_residuals(ax, x, y, p, n_bins: int = 20, xlabel: str = "", color: str = INK2):
    """Average (observed - predicted) in quantile bins of x, with a +/-2 SE band (binary outcomes)."""
    df = pd.DataFrame({"x": x, "r": y - p, "p": p})
    df["bin"] = pd.qcut(df["x"], n_bins, duplicates="drop")
    b = df.groupby("bin", observed=True).agg(x=("x", "mean"), r=("r", "mean"), p=("p", "mean"), n=("r", "size"))
    se = 2 * np.sqrt(b["p"] * (1 - b["p"]) / b["n"])
    b["outside"] = b["r"].abs() > se
    ax.fill_between(b["x"], -se, se, color=GRID, alpha=0.9, lw=0, label="±2 SE")
    ax.axhline(0, color=INK2, lw=1)
    ax.plot(b["x"], b["r"], "o-", color=color, ms=5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Mean residual (observed − predicted)")
    return b


def within_person_acf(resid: pd.Series, groups: pd.Series, max_lag: int = 20) -> pd.Series:
    """Average lag-k autocorrelation of residuals, computed within each person then averaged."""
    out = {}
    for k in range(1, max_lag + 1):
        vals = [s.autocorr(k) for _, s in resid.groupby(groups) if len(s) > k + 10]
        out[k] = np.nanmean(vals)
    return pd.Series(out, name="acf")


# ---------- Mediation ----------
def mediation_paths(d: pd.DataFrame, x: str, m: str, y: str, covariates: str = "") -> dict:
    a = smf.ols(f"{m} ~ {x}{covariates}", data=d).fit().params[x]
    fit_y = smf.ols(f"{y} ~ {x} + {m}{covariates}", data=d).fit()
    b, c_prime = fit_y.params[m], fit_y.params[x]
    c_total = smf.ols(f"{y} ~ {x}{covariates}", data=d).fit().params[x]
    return {"a": a, "b": b, "indirect (a*b)": a * b, "direct (c')": c_prime, "total (c)": c_total}


def cluster_bootstrap_mediation(d: pd.DataFrame, x: str, m: str, y: str, covariates: str = "",
                                group: str = "subject", n_boot: int = 500, seed: int = 118) -> pd.DataFrame:
    """Resample whole participants with replacement (not rows), refit the paths each time.

    Resampling rows would treat ~800 correlated intervals per person as independent and
    make the CI far too narrow.
    """
    rng = np.random.default_rng(seed)
    ids = d[group].unique()
    by_id = {sid: g for sid, g in d.groupby(group)}
    rows = []
    for _ in range(n_boot):
        pick = rng.choice(ids, size=len(ids), replace=True)
        s = pd.concat([by_id[sid] for sid in pick], ignore_index=True)
        rows.append(mediation_paths(s, x, m, y, covariates))
    return pd.DataFrame(rows)
