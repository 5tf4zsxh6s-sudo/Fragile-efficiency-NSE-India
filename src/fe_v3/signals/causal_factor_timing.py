from __future__ import annotations

import numpy as np
import pandas as pd

from fe_v3.signals.cross_sectional import compute_stock_factor_scores


def compute_daily_mmd_spread(
    close_df: pd.DataFrame,
    ret_df: pd.DataFrame,
    traded_val_cr_df: pd.DataFrame,
    cfg: dict,
    quantile: float = 0.80,
) -> pd.Series:
    """
    Strictly causal daily return of Top-Quintile Risk-Adjusted Momentum minus
    Top-Quintile Low-DownVol/High-Liquidity inside the universe (scores lagged 1 day).
    """
    fac = compute_stock_factor_scores(close_df, ret_df, traded_val_cr_df, cfg)
    ret_c = ret_df.clip(-0.25, 0.25)
    z_m = fac["z_mom_vol"].shift(1)
    z_d = fac["z_defensive"].shift(1)

    top_m = z_m.ge(z_m.quantile(quantile, axis=1), axis=0)
    top_d = z_d.ge(z_d.quantile(quantile, axis=1), axis=0)
    spread = ret_c.where(top_m).mean(axis=1) - ret_c.where(top_d).mean(axis=1)
    return spread.rename("mmd_daily")


def expanding_causal_mmd_forecast(
    feats: pd.DataFrame,
    mmd_daily: pd.Series,
    horizon: int = 21,
    min_train_obs: int = 252,
    ridge_lambda: float = 25.0,
) -> pd.DataFrame:
    """
    Zero-Magic-Number, Strictly Causal Expanding-Window Ridge Regression predicting
    21-day forward Momentum-minus-Defensive spread from Table 1B's two validated
    structural fragility predictors: [breadth_smooth, z_amihud].

    ZERO LOOK-AHEAD GUARANTEE:
      On day t, the training set ONLY adds observation s = t - horizon - 1, whose
      21-day forward label y_s = prod(1 + mmd[s+1 : s+21]) - 1 is 100% realized by day t-1.
      Feature standardization (mean/std) is also strictly expanding up to day t-1.
    """
    idx = feats.index.intersection(mmd_daily.index)
    mmd = mmd_daily.reindex(idx).fillna(0.0)
    x_raw = feats.reindex(idx)[["breadth_smooth", "z_amihud"]].astype(float)

    # Expanding causal standardization (strictly lagged by 1 day)
    x_mu = x_raw.expanding(min_periods=60).mean().shift(1)
    x_sd = x_raw.expanding(min_periods=60).std().shift(1).replace(0.0, np.nan)
    X_std = ((x_raw - x_mu) / x_sd).clip(-4.0, 4.0)

    # Realized 21-day forward compounded return assigned to origin day s
    # (Only revealed at day s + horizon!)
    fwd_y = (1.0 + mmd).rolling(horizon).apply(np.prod, raw=True).shift(-horizon) - 1.0

    X_arr = X_std.to_numpy(dtype=float)
    y_arr = fwd_y.to_numpy(dtype=float)
    n = len(idx)

    # Incremental sufficient statistics for O(1) daily Ridge updates
    k = 3  # [1, breadth_std, z_amihud_std]
    XtX = np.zeros((k, k), dtype=float)
    Xty = np.zeros(k, dtype=float)
    pen = np.diag([0.0, ridge_lambda, ridge_lambda])
    n_train = 0

    pred = np.full(n, np.nan)
    b_breadth = np.full(n, np.nan)
    b_amihud = np.full(n, np.nan)

    for t in range(n):
        # Reveal training sample s = t - horizon - 1 (its forward return ended at t - 1!)
        s = t - horizon - 1
        if s >= 0:
            xs = X_arr[s]
            ys = y_arr[s]
            if np.isfinite(ys) and np.all(np.isfinite(xs)):
                v = np.array([1.0, xs[0], xs[1]], dtype=float)
                XtX += np.outer(v, v)
                Xty += v * ys
                n_train += 1

        if n_train >= min_train_obs and np.all(np.isfinite(X_arr[t])):
            beta = np.linalg.solve(XtX + pen, Xty)
            vt = np.array([1.0, X_arr[t, 0], X_arr[t, 1]], dtype=float)
            pred[t] = float(vt @ beta)
            b_breadth[t] = float(beta[1])
            b_amihud[t] = float(beta[2])

    out = pd.DataFrame(
        {
            "mmd_daily": mmd,
            "mmd_pred_21d": pred,
            "beta_breadth": b_breadth,
            "beta_amihud": b_amihud,
        },
        index=idx,
    )
    # Causal z-score of the forecast itself for smooth position sizing
    p_mu = out["mmd_pred_21d"].expanding(min_periods=60).mean().shift(1)
    p_sd = out["mmd_pred_21d"].expanding(min_periods=60).std().shift(1).replace(0.0, np.nan)
    out["mmd_pred_z"] = ((out["mmd_pred_21d"] - p_mu) / p_sd).clip(-3.0, 3.0)
    return out


def backtest_dollar_neutral_factor_timing(
    forecast_df: pd.DataFrame,
    z_amihud: pd.Series,
    cost_bps_oneway: float = 20.0,
) -> pd.DataFrame:
    """
    Strategy A: Dollar-Neutral Factor Timing on the Midcap Momentum-minus-Defensive (MMD) Spread.
    Compares:
      - Static_MMD:          constant 1.0x Long Mom / Short Def
      - LongOnly_Timed_MMD:  scales exposure in [0.0, 1.5] based on causal forecast mmd_pred_21d
      - LongShort_Timed_MMD: scales exposure in [-0.75, +1.25] (flips defensive when forecast < 0)
    Evaluated strictly monthly (month-end close t -> execute t+1) to keep turnover realistic.
    """
    df = forecast_df.dropna(subset=["mmd_pred_21d"]).copy()
    idx = df.index
    months = idx.month.to_numpy()
    is_me = np.zeros(len(idx), dtype=bool)
    is_me[:-1] = months[:-1] != months[1:]
    is_me[-1] = True

    pred = df["mmd_pred_21d"].to_numpy(dtype=float)
    w_lo = np.ones(len(idx))
    w_ls = np.ones(len(idx))
    c_lo, c_ls = 1.0, 1.0

    for i in range(len(idx)):
        if is_me[i]:
            # Map predicted 21-day spread (typical scale ~ +/- 2%) smoothly into weight
            sig = pred[i] / 0.015
            c_lo = float(np.clip(0.75 + 0.75 * sig, 0.0, 1.50))
            c_ls = float(np.clip(0.50 + 0.75 * sig, -0.75, 1.25))
        w_lo[i] = c_lo
        w_ls[i] = c_ls

    w_lo_ex = pd.Series(w_lo, index=idx).shift(1).fillna(1.0)
    w_ls_ex = pd.Series(w_ls, index=idx).shift(1).fillna(1.0)
    mmd = df["mmd_daily"]

    za = z_amihud.reindex(idx).shift(1).fillna(0.0)
    tc = (cost_bps_oneway + 15.0 * np.maximum(0.0, za)) / 10000.0

    # Static MMD pays realistic ~1.5x/yr monthly rebalance cost; timed strategies pay incremental timing cost
    base_drag_daily = (1.5 * 2.0 * (cost_bps_oneway / 10000.0)) / 252.0
    r_static = mmd - base_drag_daily
    r_lo = w_lo_ex * mmd - (w_lo_ex.abs() * base_drag_daily) - (w_lo_ex.diff().abs().fillna(0.0) * 2.0 * tc)
    r_ls = w_ls_ex * mmd - (w_ls_ex.abs() * base_drag_daily) - (w_ls_ex.diff().abs().fillna(0.0) * 2.0 * tc)

    return pd.DataFrame({
        "Static_MMD": r_static,
        "LongOnly_Timed_MMD": r_lo,
        "LongShort_Timed_MMD": r_ls,
        "w_lo": w_lo_ex,
        "w_ls": w_ls_ex,
    })


def compute_two_speed_equity_scale(
    forecast_df: pd.DataFrame,
    z_ar: pd.Series,
    min_midcap_share: float = 0.40,
) -> pd.Series:
    """
    Strategy B (Real-World Indian Long-Only, ZERO CASH DRAG):
      - Evaluated strictly at month-end (syncs with Momentum 30 rebalance -> ultra-low turnover!).
      - Holds 100% Midcap Momentum 30 whenever causal forecast mmd_pred_21d >= 0.
      - When causal forecast predicts a Momentum Crash (mmd_pred_21d < 0) AND we are NOT at a
        z_ar >= 1.5 panic-bottom capitulation, shifts a fraction (1 - w_mid) into 100% NIFTY 50
        (the institutional stabilizer from the Two-Speed Market Structure, zero 6% cash drag!).
    """
    idx = forecast_df.index
    months = idx.month.to_numpy()
    is_me = np.zeros(len(idx), dtype=bool)
    is_me[:-1] = months[:-1] != months[1:]
    is_me[-1] = True

    pred = forecast_df["mmd_pred_21d"].to_numpy(dtype=float)
    zar = z_ar.reindex(idx).fillna(0.0).to_numpy(dtype=float)

    w_mid = np.ones(len(idx), dtype=float)
    curr = 1.0
    for i in range(len(idx)):
        if is_me[i] and np.isfinite(pred[i]):
            if pred[i] < 0.0 and zar[i] < 1.50:
                # Smoothly rotate into Nifty 50 proportional to predicted momentum crash severity
                cut = np.clip(-pred[i] / 0.015, 0.0, 1.0 - min_midcap_share)
                curr = float(1.0 - cut)
            else:
                curr = 1.0
        w_mid[i] = curr

    return pd.Series(w_mid, index=idx, name="w_mid_twospeed")
