from __future__ import annotations

import numpy as np
import pandas as pd


def _cs_zscore(df: pd.DataFrame) -> pd.DataFrame:
    mu = df.mean(axis=1)
    sd = df.std(axis=1).replace(0.0, np.nan)
    return df.sub(mu, axis=0).div(sd, axis=0).clip(-3.0, 3.0)


def compute_stock_factor_scores(
    close_df: pd.DataFrame,
    ret_df: pd.DataFrame,
    traded_val_cr_df: pd.DataFrame,
    cfg: dict,
) -> dict[str, pd.DataFrame]:
    """Strictly causal stock-level Risk-Adjusted Momentum (12-1M) & Liquidity/Vol scores."""
    cc = cfg["cross_sectional"]
    lb_m, skip, lb_v = cc["mom_lookback"], cc["mom_skip"], cc["vol_lookback"]

    ret_c = ret_df.clip(-0.25, 0.25)
    close_ff = close_df.ffill(limit=5)
    mom_12_1 = (close_ff.shift(skip) / close_ff.shift(lb_m) - 1.0).where(close_df.notna())
    vol_6m = ret_c.rolling(lb_v, min_periods=60).std() * np.sqrt(252.0)
    down_vol_6m = np.sqrt((np.minimum(ret_c, 0.0) ** 2).rolling(lb_v, min_periods=60).mean() * 252.0)

    amihud_i = np.log((ret_c.abs() / traded_val_cr_df.replace(0.0, np.nan)).replace(0.0, np.nan))
    amihud_63 = amihud_i.rolling(63, min_periods=30).median()

    z_mom_vol = _cs_zscore(mom_12_1 / vol_6m.replace(0.0, np.nan))
    z_low_vol = _cs_zscore(-down_vol_6m)
    z_high_liq = _cs_zscore(-amihud_63)
    z_defensive = _cs_zscore(0.65 * z_low_vol + 0.35 * z_high_liq)

    # Liquid-Momentum Quality score: filters out illiquid high-beta traps during stress
    z_mom_liq = _cs_zscore(0.70 * z_mom_vol + 0.30 * z_high_liq)

    return {
        "z_mom_vol": z_mom_vol,
        "z_defensive": z_defensive,
        "z_mom_liq": z_mom_liq,
        "vol_6m": vol_6m,
    }


def build_momentum_portfolio_weights(
    close_df: pd.DataFrame,
    ret_df: pd.DataFrame,
    traded_val_cr_df: pd.DataFrame,
    cfg: dict,
    crash_severity: pd.Series | None = None,
    equity_scale: pd.Series | None = None,
    liquidity_filter_in_stress: bool = False,
) -> pd.DataFrame:
    """
    Monthly-rebalanced 30-stock Risk-Adjusted Momentum portfolio with rank-exit buffer (55):
      - Rational regime: 100% Risk-Adjusted Momentum (zero permanent dilution into laggards!)
      - Optional stress liquidity tilt: shifts up to 35% of selection score toward High-Liquidity
        ONLY during confirmed fragile stress (never holding pure dead-money LowVol laggards).
      - Optional `equity_scale` (from Table 1B Fragility Scaler): scales total equity exposure
        into Nifty 50 + Liquid T-Bills during momentum-crash regimes.
    """
    cc = cfg["cross_sectional"]
    n_hold = cc["n_stocks"]
    exit_buf = cc["rank_exit_buffer"]
    max_w = cc.get("max_stock_weight", 0.06)

    fac = compute_stock_factor_scores(close_df, ret_df, traded_val_cr_df, cfg)
    z_m, z_ml, vol_6m = fac["z_mom_vol"], fac["z_mom_liq"], fac["vol_6m"]

    idx = close_df.index
    if liquidity_filter_in_stress and crash_severity is not None:
        sev = crash_severity.reindex(idx).fillna(0.0).clip(0.0, 1.0)
        score_df = z_m.mul(1.0 - sev, axis=0).add(z_ml.mul(sev, axis=0))
    else:
        score_df = z_m

    months = idx.month.to_numpy()
    is_me = np.zeros(len(idx), dtype=bool)
    is_me[:-1] = months[:-1] != months[1:]
    is_me[-1] = True

    eq_s_arr = (
        equity_scale.reindex(idx).fillna(1.0).to_numpy(dtype=float)
        if equity_scale is not None
        else np.ones(len(idx), dtype=float)
    )

    weights = np.zeros((len(idx), close_df.shape[1]), dtype=float)
    cols = close_df.columns
    col_to_pos = {c: j for j, c in enumerate(cols)}
    held: set[str] = set()
    curr_w = np.zeros(close_df.shape[1], dtype=float)

    for i in range(len(idx)):
        if is_me[i]:
            row_s = score_df.iloc[i].dropna()
            row_v = vol_6m.iloc[i].reindex(row_s.index).dropna()
            row_px = close_df.iloc[i].reindex(row_v.index).dropna()
            valid_syms = row_px.index
            if len(valid_syms) >= n_hold:
                ranked = row_s.reindex(valid_syms).sort_values(ascending=False)
                ranks = pd.Series(np.arange(1, len(ranked) + 1), index=ranked.index)

                survivors = [s for s in held if s in ranks.index and ranks[s] <= exit_buf]
                new_picks = [s for s in ranked.index if s not in survivors][: max(0, n_hold - len(survivors))]
                selected = (survivors + new_picks)[:n_hold]
                held = set(selected)

                inv_v = (1.0 / row_v.reindex(selected).clip(lower=0.10)).to_numpy(dtype=float)
                inv_v = inv_v / inv_v.sum()
                inv_v = np.minimum(inv_v, max_w)
                inv_v = inv_v / inv_v.sum()

                curr_w = np.zeros(close_df.shape[1], dtype=float)
                for s, wv in zip(selected, inv_v):
                    curr_w[col_to_pos[s]] = wv

        weights[i] = curr_w * eq_s_arr[i]

    return pd.DataFrame(weights, index=idx, columns=cols)
