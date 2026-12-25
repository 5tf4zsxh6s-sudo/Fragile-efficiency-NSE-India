from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

from fe_v3.backtest.execution import (
    backtest_multistock_fifo,
    backtest_single_asset_fifo,
)
from fe_v3.data.loader import load_all_data, load_config, sanitize_etf_against_proxy
from fe_v3.signals.causal_factor_timing import (
    backtest_dollar_neutral_factor_timing,
    compute_daily_mmd_spread,
    compute_two_speed_equity_scale,
    expanding_causal_mmd_forecast,
)
from fe_v3.signals.cross_sectional import build_momentum_portfolio_weights
from fe_v3.signals.v3_engine import build_v3_features
from fe_v3.validation.phd_suite import evaluate_phd_metrics, run_spanning_regression


def eval_dollar_neutral(r_s: pd.Series, r_static: pd.Series, r_mkt: pd.Series) -> dict:
    """Evaluates zero-investment long-short spread (rf = 0 for self-financing leg)."""
    df = pd.DataFrame({"s": r_s, "b": r_static, "m": r_mkt}).dropna()
    n = len(df)
    cagr = (1.0 + df["s"]).prod() ** (252.0 / n) - 1.0
    vol = df["s"].std() * np.sqrt(252.0)
    sr_s = (df["s"].mean() / df["s"].std()) * np.sqrt(252.0)
    sr_b = (df["b"].mean() / df["b"].std()) * np.sqrt(252.0)
    cum = (1.0 + df["s"]).cumprod()
    mdd = float((cum / cum.cummax() - 1.0).min())

    # Spanning regression vs Static MMD + Market
    if np.allclose(df["s"].values, df["b"].values, atol=1e-12):
        sp_a, sp_t, lw_p = 0.0, 0.0, 1.0
    else:
        X = sm.add_constant(df[["b", "m"]])
        fit = sm.OLS(df["s"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
        sp_a = float(fit.params["const"]) * 25200.0
        sp_t = float(fit.tvalues["const"])

        m1, m2 = df["s"].mean(), df["b"].mean()
        s1, s2 = df["s"].std(ddof=1), df["b"].std(ddof=1)
        if1 = (df["s"] - m1) / s1 - 0.5 * (m1 / s1) * (((df["s"] - m1) ** 2) / (s1 ** 2) - 1.0)
        if2 = (df["b"] - m2) / s2 - 0.5 * (m2 / s2) * (((df["b"] - m2) ** 2) / (s2 ** 2) - 1.0)
        se = float(sm.OLS((if1 - if2).values, np.ones(n)).fit(cov_type="HAC", cov_kwds={"maxlags": 10}).bse[0]) * np.sqrt(252.0)
        lw_p = float(2.0 * (1.0 - norm.cdf(abs((sr_s - sr_b) / max(se, 1e-12)))))

    return {
        "AnnRet_%": round(cagr * 100, 2),
        "Vol_%": round(vol * 100, 2),
        "Sharpe": round(sr_s, 3),
        "dSR_vs_Static": round(sr_s - sr_b, 3),
        "LW_p": round(lw_p, 4),
        "MaxDD_%": round(mdd * 100, 2),
        "SpanAlpha_%": round(sp_a, 2),
        "SpanAlpha_t": round(sp_t, 2),
    }


def main():
    cfg = load_config("configs/v3.yaml")
    rf = cfg["data"]["risk_free_annual"]
    oos_start = cfg["data"]["oos_start"]
    out_tbl = Path("results/tables")
    out_tbl.mkdir(parents=True, exist_ok=True)

    bundle = load_all_data(cfg)
    universes, controls = bundle["universes"], bundle["controls"]

    n50_idx = controls["NIFTY50_IDX"].pct_change(fill_method=None)
    n50_etf = controls["NIFTYBEES"].pct_change(fill_method=None) if "NIFTYBEES" in controls else pd.Series(dtype=float)
    r_n50_full = sanitize_etf_against_proxy(n50_etf, n50_idx).fillna(0.0)

    # =========================================================================
    # PART A: DOLLAR-NEUTRAL EXPANDING-WINDOW FACTOR TIMING (MIDCAP & SMALLCAP)
    # =========================================================================
    for u_name in ["midcap150", "smallcap250"]:
        u = universes[u_name]
        feats = build_v3_features(u["close"], u["ret"], u["traded_val_cr"], u["deliv_per"], cfg=cfg)
        mmd = compute_daily_mmd_spread(u["close"], u["ret"], u["traded_val_cr"], cfg)
        fc = expanding_causal_mmd_forecast(feats, mmd, horizon=21, min_train_obs=252, ridge_lambda=25.0)
        dn = backtest_dollar_neutral_factor_timing(fc, feats["z_amihud"], cost_bps_oneway=20.0)

        print(f"\n=== EXPANDING CAUSAL RIDGE BETAS ({u_name.upper()}) ===")
        print(f"Latest Causal Beta(Breadth): {fc['beta_breadth'].iloc[-1]:+.4f} | Beta(Amihud): {fc['beta_amihud'].iloc[-1]:+.4f} | % Days Pred < 0: {(fc['mmd_pred_21d'] < 0).mean()*100:.1f}%")

        for lbl, slc in [("FULL_OOS_EXPANDING", slice(None)), ("POST_2024_STRICT_OOS", slice(oos_start, None))]:
            sub = dn.loc[slc]
            rm_sub = feats["rm"].reindex(sub.index).fillna(0.0)
            tbl = pd.DataFrame({
                k: eval_dollar_neutral(sub[k], sub["Static_MMD"], rm_sub)
                for k in ["Static_MMD", "LongOnly_Timed_MMD", "LongShort_Timed_MMD"]
            }).T
            print(f"\n--- STRATEGY A: DOLLAR-NEUTRAL FACTOR TIMING [{u_name.upper()} | {lbl}] ---")
            print(tbl.to_string())

    # =========================================================================
    # PART B: ZERO-CASH-DRAG TWO-SPEED ROTATION (100% EQUITY: MIDCAP MOM <-> NIFTY 50)
    # =========================================================================
    # Set defensive sleeve to 100% Nifty 50 (zero 6% cash drag!)
    cfg_twospeed = {
        **cfg,
        "fragility_momentum_scaler": {**cfg["fragility_momentum_scaler"], "defensive_n50_share": 1.00},
    }

    for u_name, n_st, buf in [("midcap150", 30, 55), ("smallcap250", 40, 75)]:
        u = universes[u_name]
        cfg_u = {**cfg_twospeed, "cross_sectional": {**cfg_twospeed["cross_sectional"], "n_stocks": n_st, "rank_exit_buffer": buf}}
        feats = build_v3_features(u["close"], u["ret"], u["traded_val_cr"], u["deliv_per"], cfg=cfg_u)
        mmd = compute_daily_mmd_spread(u["close"], u["ret"], u["traded_val_cr"], cfg_u)
        fc = expanding_causal_mmd_forecast(feats, mmd, horizon=21, min_train_obs=252, ridge_lambda=25.0)
        w_ts = compute_two_speed_equity_scale(fc, feats["z_ar"], min_midcap_share=0.40)

        idx = fc.dropna(subset=["mmd_pred_21d"]).index
        r_n50 = r_n50_full.reindex(idx).fillna(0.0)
        rm_ew = feats["rm"].reindex(idx)
        r_bench = rm_ew.fillna(0.0)  # Strictly zero-survivorship PIT equal-weight benchmark

        bt_bh = backtest_single_asset_fifo(pd.Series(1.0, index=idx), r_bench, r_n50, feats["z_amihud"], feats["breadth"], cfg_u)
        w_pure = build_momentum_portfolio_weights(u["close"], u["ret"], u["traded_val_cr"], cfg_u).reindex(idx)
        w_rot = build_momentum_portfolio_weights(
            u["close"], u["ret"], u["traded_val_cr"], cfg_u, equity_scale=w_ts
        ).reindex(idx)

        bt_pure = backtest_multistock_fifo(w_pure, u["close"], r_n50, feats["z_amihud"], cfg_u)
        bt_rot = backtest_multistock_fifo(w_rot, u["close"], r_n50, feats["z_amihud"], cfg_u)

        cols_f = ["CAGR_%", "PostLiq_CAGR_%", "Vol_%", "Sharpe", "dSR_vs_BH", "LW_p", "MaxDD_%", "Calmar", "Alpha_%", "Alpha_t", "dCER_Static_bps", "Turnover_x"]
        cols_s = ["CAGR_%", "Vol_%", "Sharpe", "dSR_vs_BH", "LW_p", "MaxDD_%", "Calmar", "Alpha_%", "Alpha_t", "dCER_Static_bps", "Turnover_x"]

        for lbl, slc, is_f in [("FULL_EXPANDING_OOS", slice(None), True), ("STRICT_OOS_2024_2026", slice(oos_start, None), False)]:
            t_b = pd.DataFrame({
                f"BuyHold_{u_name}": evaluate_phd_metrics(
                    bt_bh["r_aftertax"].loc[slc], bt_bh["r_aftertax"].loc[slc], rf_annual=rf,
                    post_liq_cagr=bt_bh.attrs["post_liq_cagr"] if is_f else None,
                ),
                "Pure_RiskAdj_Mom_AT": evaluate_phd_metrics(
                    bt_pure["r_aftertax"].loc[slc], bt_bh["r_aftertax"].loc[slc], rf_annual=rf,
                    turnover_daily=bt_pure["turnover_daily"].loc[slc],
                    post_liq_cagr=bt_pure.attrs["post_liq_cagr"] if is_f else None,
                ),
                "v3.4_TwoSpeed_ZeroCash_AT": evaluate_phd_metrics(
                    bt_rot["r_aftertax"].loc[slc], bt_bh["r_aftertax"].loc[slc], rf_annual=rf,
                    turnover_daily=bt_rot["turnover_daily"].loc[slc],
                    post_liq_cagr=bt_rot.attrs["post_liq_cagr"] if is_f else None,
                ),
            }).T
            print(f"\n--- STRATEGY B: ZERO-CASH TWO-SPEED ROTATION [{u_name.upper()} | {lbl}] ---")
            print(t_b[cols_f if is_f else cols_s].to_string())

        sp = run_spanning_regression(bt_rot["r_aftertax"], bt_bh["r_aftertax"], bt_pure["r_aftertax"], rf)
        print(f"Two-Speed Spanning Alpha over (BH + Pure Mom) [{u_name.upper()}]: {sp}")


if __name__ == "__main__":
    main()
