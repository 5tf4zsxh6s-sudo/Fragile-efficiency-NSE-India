from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import kurtosis, norm, skew


def evaluate_phd_metrics(
    r_strat: pd.Series,
    r_bench: pd.Series,
    rf_annual: float = 0.06,
    gamma_cer: float = 3.0,
    turnover_daily: pd.Series | None = None,
    post_liq_cagr: float | None = None,
) -> dict:
    df = pd.DataFrame({"s": r_strat, "b": r_bench}).dropna()
    n = len(df)
    if n < 60:
        return {}

    rf_d = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0
    ex_s, ex_b = df["s"] - rf_d, df["b"] - rf_d

    cagr = (1.0 + df["s"]).prod() ** (252.0 / n) - 1.0
    vol = df["s"].std() * np.sqrt(252.0)
    sr_s = (ex_s.mean() / ex_s.std()) * np.sqrt(252.0)
    sr_b = (ex_b.mean() / ex_b.std()) * np.sqrt(252.0)

    cum = (1.0 + df["s"]).cumprod()
    max_dd = float((cum / cum.cummax() - 1.0).min())
    calmar = cagr / abs(max_dd) if max_dd < 0 else np.nan

    w_stat = float(ex_s.std() / max(ex_b.std(), 1e-12))
    r_stat = w_stat * df["b"] + (1.0 - w_stat) * rf_d

    # Ledoit & Wolf (2008) HAC Delta-Sharpe test (avoid degenerate 0/0 when strat == bench)
    if np.allclose(ex_s.values, ex_b.values, atol=1e-12):
        lw_p = 1.0
        alpha_ann, alpha_t = 0.0, 0.0
        hm_t = 0.0
    else:
        m1, m2 = ex_s.mean(), ex_b.mean()
        s1, s2 = ex_s.std(ddof=1), ex_b.std(ddof=1)
        if1 = (ex_s - m1) / s1 - 0.5 * (m1 / s1) * (((ex_s - m1) ** 2) / (s1 ** 2) - 1.0)
        if2 = (ex_b - m2) / s2 - 0.5 * (m2 / s2) * (((ex_b - m2) ** 2) / (s2 ** 2) - 1.0)
        ols_if = sm.OLS((if1 - if2).values, np.ones(n)).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
        se_dsr = float(ols_if.bse[0]) * np.sqrt(252.0)
        lw_p = float(2.0 * (1.0 - norm.cdf(abs((sr_s - sr_b) / max(se_dsr, 1e-12)))))

        capm = sm.OLS(ex_s, sm.add_constant(ex_b)).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
        alpha_ann = float(capm.params.iloc[0]) * 25200.0
        alpha_t = float(capm.tvalues.iloc[0])

        X_hm = sm.add_constant(pd.DataFrame({"mkt": ex_b, "put": np.maximum(0.0, -ex_b)}))
        hm = sm.OLS(ex_s, X_hm).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
        hm_t = float(hm.tvalues["put"])

    cer_s = (df["s"].mean() * 252.0) - 0.5 * gamma_cer * (df["s"].var() * 252.0)
    cer_stat = (r_stat.mean() * 252.0) - 0.5 * gamma_cer * (r_stat.var() * 252.0)
    ann_to = float(turnover_daily.reindex(df.index).sum() * (252.0 / n)) if turnover_daily is not None else 0.0

    row = {
        "CAGR_%": round(cagr * 100, 2),
        "Vol_%": round(vol * 100, 2),
        "Sharpe": round(sr_s, 3),
        "dSR_vs_BH": round(sr_s - sr_b, 3),
        "LW_p": round(lw_p, 4),
        "MaxDD_%": round(max_dd * 100, 2),
        "Calmar": round(calmar, 3),
        "Alpha_%": round(alpha_ann, 2),
        "Alpha_t": round(alpha_t, 2),
        "dCER_Static_bps": round((cer_s - cer_stat) * 10000, 1),
        "HM_t": round(hm_t, 2),
        "Turnover_x": round(ann_to, 2),
    }
    if post_liq_cagr is not None:
        row["PostLiq_CAGR_%"] = round(post_liq_cagr * 100, 2)
    return row


def run_spanning_regression(
    r_managed: pd.Series,
    r_mkt: pd.Series,
    r_static_mom: pd.Series,
    rf_annual: float = 0.06,
) -> dict:
    """Factor Spanning Test: Does Fragility-Managed Momentum generate positive alpha over BOTH Market + Static Momentum?"""
    df = pd.DataFrame({"y": r_managed, "mkt": r_mkt, "mom": r_static_mom}).dropna()
    rf_d = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0
    y = df["y"] - rf_d
    X = sm.add_constant(pd.DataFrame({"mkt": df["mkt"] - rf_d, "mom_ex_mkt": df["mom"] - df["mkt"]}))
    fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
    return {
        "Spanning_Alpha_Ann_%": round(float(fit.params["const"]) * 25200.0, 2),
        "Alpha_tstat": round(float(fit.tvalues["const"]), 2),
        "Alpha_pval": round(float(fit.pvalues["const"]), 4),
        "Beta_Mkt": round(float(fit.params["mkt"]), 3),
        "Beta_MomSpread": round(float(fit.params["mom_ex_mkt"]), 3),
        "Adj_R2": round(float(fit.rsquared_adj), 4),
    }


def honest_deflated_sharpe(r_strat: pd.Series, n_trials: int, rf_annual: float = 0.06) -> float:
    rf_d = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0
    ex = (r_strat.dropna() - rf_d).values
    n = len(ex)
    sr = ex.mean() / ex.std(ddof=1)
    sk, ku = skew(ex), kurtosis(ex, fisher=False)
    euler = 0.5772156649
    sr_0 = (1.0 / np.sqrt(n)) * (
        (1.0 - euler) * norm.ppf(1.0 - 1.0 / max(n_trials, 2))
        + euler * norm.ppf(1.0 - 1.0 / (max(n_trials, 2) * np.e))
    )
    denom = np.sqrt(max(1e-12, 1.0 - sk * sr + ((ku - 1.0) / 4.0) * (sr ** 2)))
    return float(norm.cdf((sr - sr_0) * np.sqrt(n - 1) / denom))


def compute_cpcv_pbo(ret_matrix: pd.DataFrame, n_blocks: int = 8, purge: int = 10, rf_annual: float = 0.06) -> dict:
    rf_d = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0
    ex = ret_matrix.dropna() - rf_d
    T, M = ex.shape
    b_sz = T // n_blocks
    blocks = [ex.iloc[i * b_sz : (i + 1) * b_sz] for i in range(n_blocks)]
    k = n_blocks // 2

    logits, oos_srs = [], []
    for tr_idx in combinations(range(n_blocks), k):
        te_idx = [i for i in range(n_blocks) if i not in tr_idx]
        tr = pd.concat([blocks[i].iloc[purge:-purge] for i in tr_idx])
        te = pd.concat([blocks[i] for i in te_idx])
        is_sr = (tr.mean() / tr.std()) * np.sqrt(252.0)
        oos_sr = (te.mean() / te.std()) * np.sqrt(252.0)
        best = is_sr.idxmax()
        b_oos = float(oos_sr[best])
        oos_srs.append(b_oos)
        w_bar = np.clip(((oos_sr < b_oos).sum() + 0.5) / M, 1e-4, 1.0 - 1e-4)
        logits.append(np.log(w_bar / (1.0 - w_bar)))

    logits = np.array(logits)
    return {
        "CPCV_Paths": len(logits),
        "Variants_M": M,
        "PBO": round(float((logits <= 0.0).mean()), 4),
        "Median_OOS_Sharpe": round(float(np.median(oos_srs)), 3),
        "P10_OOS_Sharpe": round(float(np.percentile(oos_srs, 10)), 3),
    }


def save_publication_figures(
    scaler_df: pd.DataFrame,
    curves: dict[str, pd.Series],
    oos_start: str,
    out_dir: str = "results/figures",
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.2, 0.9]})
    colors = ["#7f7f7f", "#ff7f0e", "#1f77b4", "#2ca02c"]
    for (label, s), col in zip(curves.items(), colors):
        eq = (1.0 + s.dropna()).cumprod() * 100.0
        dd = (eq / eq.cummax() - 1.0) * 100.0
        ax1.plot(eq.index, eq, label=label, color=col, lw=1.7)
        ax2.plot(dd.index, dd, color=col, lw=1.2)

    ax1.set_yscale("log")
    ax1.set_ylabel("Ongoing Post-Tax NAV (Log)")
    ax1.set_title("Fragile Efficiency v3.3: Fragility-Managed Indian Momentum vs. Benchmarks (After-Tax FIFO)")
    ax1.legend(loc="upper left")
    ax2.set_ylabel("Drawdown (%)")

    w_s = scaler_df["w_scale"].reindex(next(iter(curves.values())).index) * 100.0
    ax3.fill_between(w_s.index, 0, w_s, color="#1f77b4", alpha=0.35, label="Fragility Equity Scale (%)")
    ax3.set_ylabel("Equity Wt (%)")
    ax3.set_ylim(20, 105)
    ax3.legend(loc="lower left")

    for ax in (ax1, ax2, ax3):
        ax.axvline(pd.Timestamp(oos_start), color="crimson", ls="-.", lw=1.0)
    plt.tight_layout()
    fig.savefig(out / "fig_v33_fragility_momentum.png", dpi=300)
    plt.close(fig)
