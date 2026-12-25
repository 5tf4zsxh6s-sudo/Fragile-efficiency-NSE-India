from __future__ import annotations

import warnings
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

from fe_v3.backtest.execution import backtest_multistock_fifo, backtest_single_asset_fifo
from fe_v3.data.loader import load_all_data, load_config, sanitize_etf_against_proxy
from fe_v3.signals.v3_engine import build_v3_features
from fe_v3.validation.phd_suite import compute_cpcv_pbo, evaluate_phd_metrics, honest_deflated_sharpe

warnings.filterwarnings("ignore", category=FutureWarning)


def _cs_z(df: pd.DataFrame) -> pd.DataFrame:
    mu = df.mean(axis=1)
    sd = df.std(axis=1).replace(0.0, np.nan)
    return df.sub(mu, axis=0).div(sd, axis=0).clip(-3.0, 3.0)


# =============================================================================
# 1. STOCK-LEVEL FRAGILITY-FILTERED MOMENTUM (100% INVESTED, ZERO CASH DRAG)
# =============================================================================
def build_v4_stock_fragility_weights(
    close_df: pd.DataFrame,
    ret_df: pd.DataFrame,
    val_cr_df: pd.DataFrame,
    deliv_per_df: pd.DataFrame | None,
    n_hold: int = 30,
    exit_buf: int = 55,
    w_deliv: float = 0.20,
    w_low_herd: float = 0.20,
    w_liq: float = 0.10,
    max_w: float = 0.06,
    rebal_months: int = 1,
) -> pd.DataFrame:
    """
    Zero-cash-drag, 100%-invested Fragility-Filtered Cross-Sectional Momentum:
      Score_{i,t} = (1 - w_d - w_h - w_l) * Z(Mom_12_1 / DownVol_6M)
                  + w_d * Z(DELIV_PER_63D)           [Institutional conviction vs retail churn]
                  + w_h * Z(-Downside_Herd_Beta_126) [Low panic-herding sensitivity on Rm < 0]
                  + w_l * Z(-Log_Amihud_63D)         [Order-book liquidity guard]
    Strict month-end signal -> t+1 execution in backtester. Rank buffer minimizes STCG.
    """
    ret_c = ret_df.clip(-0.25, 0.25)
    close_ff = close_df.ffill(limit=5)
    rm = ret_c.mean(axis=1)

    # 1) Downside-Risk-Adjusted 12-1M Momentum (penalizes downside vol, NOT upside breakouts!)
    mom_12_1 = (close_ff.shift(21) / close_ff.shift(252) - 1.0).where(close_df.notna())
    vol_6m = ret_c.rolling(126, min_periods=60).std() * np.sqrt(252.0)
    down_vol_6m = np.sqrt((np.minimum(ret_c, 0.0) ** 2).rolling(126, min_periods=60).mean() * 252.0)
    z_mom = _cs_z(mom_12_1 / down_vol_6m.replace(0.0, np.nan))

    # 2) Stock-Level Downside Herding Sensitivity (causal covariance with Rm strictly on down-days)
    is_down = rm < 0.0
    r_down = ret_c.where(is_down, 0.0)
    rm_down = rm.where(is_down, 0.0)
    cov_down = r_down.mul(rm_down, axis=0).rolling(126, min_periods=40).mean()
    var_down = (rm_down ** 2).rolling(126, min_periods=40).mean().replace(0.0, np.nan)
    down_beta = cov_down.div(var_down, axis=0).where(close_df.notna())
    z_low_herd = _cs_z(-down_beta)

    # 3) Stock-Level Amihud Order-Book Liquidity Guard (63D median)
    amihud_i = np.log((ret_c.abs() / val_cr_df.replace(0.0, np.nan)).replace(0.0, np.nan))
    z_liq = _cs_z(-amihud_i.rolling(63, min_periods=30).median())

    # 4) Stock-Level NSE Institutional Delivery Conviction (63D median DELIV_PER)
    if deliv_per_df is not None and not deliv_per_df.dropna(how="all").empty and w_deliv > 0:
        deliv_63 = deliv_per_df.reindex(close_df.index).rolling(63, min_periods=20).median()
        z_deliv = _cs_z(deliv_63).fillna(0.0)
    else:
        z_deliv = pd.DataFrame(0.0, index=close_df.index, columns=close_df.columns)
        w_deliv = 0.0

    w_mom = max(0.0, 1.0 - w_deliv - w_low_herd - w_liq)
    score_df = (
        w_mom * z_mom
        + w_deliv * z_deliv
        + w_low_herd * z_low_herd.fillna(0.0)
        + w_liq * z_liq.fillna(0.0)
    )

    idx = close_df.index
    months = idx.month.to_numpy()
    is_me = np.zeros(len(idx), dtype=bool)
    is_me[:-1] = months[:-1] != months[1:]
    is_me[-1] = True

    weights = np.zeros((len(idx), close_df.shape[1]), dtype=float)
    cols = close_df.columns
    col_to_pos = {c: j for j, c in enumerate(cols)}
    held: set[str] = set()
    curr_w = np.zeros(close_df.shape[1], dtype=float)
    me_count = 0

    for i in range(len(idx)):
        if is_me[i]:
            me_count += 1
            if me_count % rebal_months == 0:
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
        weights[i] = curr_w

    return pd.DataFrame(weights, index=idx, columns=cols)


# =============================================================================
# 2. ZERO-SURVIVORSHIP INDIAN 4-FACTOR SPANNING MODEL (MKT, SMB, LIQ, WML)
# =============================================================================
def build_indian_pit_factors(universes: dict, rf_annual: float = 0.06) -> pd.DataFrame:
    """
    Constructs strictly point-in-time Indian pricing factors from the zero-survivorship Bhavcopy panels:
      - MKT_ex: Nifty 50 PIT equal-weighted excess return
      - SMB:    Smallcap 250 PIT minus Nifty 50 PIT
      - LIQ:    Illiquid (top 30% Amihud) minus Liquid (bottom 30% Amihud) across Midcap+Smallcap
      - WML:    Winners (top 30% 12-1M) minus Losers (bottom 30% 12-1M) across Midcap+Smallcap
    """
    rf_d = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0
    r_n50 = universes["nifty50"]["ret"].clip(-0.25, 0.25).mean(axis=1)
    r_sc = universes["smallcap250"]["ret"].clip(-0.25, 0.25).mean(axis=1)

    # Combine Midcap + Smallcap for cross-sectional LIQ and WML factors
    mc_u, sc_u = universes["midcap150"], universes["smallcap250"]
    all_ret = pd.concat([mc_u["ret"], sc_u["ret"]], axis=1).groupby(level=0, axis=1).first().clip(-0.25, 0.25)
    all_px = pd.concat([mc_u["close"], sc_u["close"]], axis=1).groupby(level=0, axis=1).first()
    all_val = pd.concat([mc_u["traded_val_cr"], sc_u["traded_val_cr"]], axis=1).groupby(level=0, axis=1).first()

    # Causal 12-1M momentum (lagged 1 day for daily factor return)
    px_ff = all_px.ffill(limit=5)
    mom = (px_ff.shift(21) / px_ff.shift(252) - 1.0).where(all_px.notna()).shift(1)
    w_mask = mom.ge(mom.quantile(0.70, axis=1), axis=0)
    l_mask = mom.le(mom.quantile(0.30, axis=1), axis=0)
    wml = all_ret.where(w_mask).mean(axis=1) - all_ret.where(l_mask).mean(axis=1)

    # Causal 63D Amihud illiquidity factor (Illiquid minus Liquid)
    am = np.log((all_ret.abs() / all_val.replace(0.0, np.nan)).replace(0.0, np.nan)).rolling(63, min_periods=30).median().shift(1)
    ill_mask = am.ge(am.quantile(0.70, axis=1), axis=0)
    liq_mask = am.le(am.quantile(0.30, axis=1), axis=0)
    liq = all_ret.where(ill_mask).mean(axis=1) - all_ret.where(liq_mask).mean(axis=1)

    return pd.DataFrame({
        "MKT_ex": r_n50 - rf_d,
        "SMB": r_sc - r_n50,
        "LIQ": liq,
        "WML": wml,
    }).dropna()


def run_4factor_spanning(r_strat: pd.Series, factors: pd.DataFrame, rf_annual: float = 0.06) -> dict:
    rf_d = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0
    df = pd.concat([r_strat.rename("y") - rf_d, factors], axis=1).dropna()
    X = sm.add_constant(df[["MKT_ex", "SMB", "LIQ", "WML"]])
    fit = sm.OLS(df["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
    return {
        "Alpha_4F_Ann_%": round(float(fit.params["const"]) * 25200.0, 2),
        "Alpha_4F_t": round(float(fit.tvalues["const"]), 2),
        "Alpha_4F_p": round(float(fit.pvalues["const"]), 4),
        "b_MKT": round(float(fit.params["MKT_ex"]), 3),
        "b_SMB": round(float(fit.params["SMB"]), 3),
        "b_LIQ": round(float(fit.params["LIQ"]), 3),
        "b_WML": round(float(fit.params["WML"]), 3),
        "Adj_R2": round(float(fit.rsquared_adj), 4),
    }


# =============================================================================
# 3. REAL-WORLD AUM CAPACITY & SQUARE-ROOT MARKET IMPACT CURVE (INR CRORES)
# =============================================================================
def estimate_aum_capacity(
    w_df: pd.DataFrame,
    r_aftertax_base: pd.Series,
    r_bench: pd.Series,
    ret_df: pd.DataFrame,
    val_cr_df: pd.DataFrame,
    rf_annual: float = 0.06,
    aum_list_cr: list[float] = (1.0, 10.0, 50.0, 150.0, 300.0, 500.0),
    impact_y: float = 0.50,
) -> pd.DataFrame:
    """
    Models realistic institutional market impact across AUM tiers using Almgren-Chriss /
    square-root impact law on actual NSE 20D Median Daily Traded Value (INR Crores):
        Impact_i = Y * sigma_{i, 60D} * sqrt(Trade_INR_Cr / ADV_i_Cr)
    """
    idx = r_aftertax_base.index
    W = w_df.reindex(idx).shift(1).fillna(0.0)
    dW = W.diff().abs().fillna(0.0)
    adv_cr = val_cr_df.reindex(idx).rolling(20, min_periods=10).median().shift(1).clip(lower=0.5)
    sig_d = ret_df.reindex(idx).clip(-0.25, 0.25).rolling(60, min_periods=20).std().shift(1).fillna(0.025)

    rows = []
    for aum_cr in aum_list_cr:
        trade_cr = dW * aum_cr
        pov = trade_cr / adv_cr
        # Square-root impact cost weighted by portfolio trade fraction dW
        impact_stock = (impact_y * sig_d * np.sqrt(pov)).clip(upper=0.05)
        daily_impact_drag = (dW * impact_stock).sum(axis=1)
        r_net = r_aftertax_base - daily_impact_drag

        m = evaluate_phd_metrics(r_net, r_bench, rf_annual=rf_annual)
        max_pov_pct = float(pov[trade_cr > 0].stack().quantile(0.95) * 100.0) if (trade_cr > 0).any().any() else 0.0
        rows.append({
            "AUM_INR_Cr": aum_cr,
            "ImpactDrag_bps_yr": round(float(daily_impact_drag.mean() * 252 * 10000), 1),
            "P95_Trade_vs_ADV_%": round(max_pov_pct, 2),
            "Net_AT_CAGR_%": m["CAGR_%"],
            "Net_AT_Sharpe": m["Sharpe"],
            "dSR_vs_BH": m["dSR_vs_BH"],
            "dCER_Static_bps": m["dCER_Static_bps"],
        })
    return pd.DataFrame(rows).set_index("AUM_INR_Cr")


def main():
    cfg = load_config("configs/v3.yaml")
    rf = cfg["data"]["risk_free_annual"]
    oos_start = cfg["data"]["oos_start"]
    out_tbl = Path("results/tables")
    out_fig = Path("results/figures")
    out_tbl.mkdir(parents=True, exist_ok=True)
    out_fig.mkdir(parents=True, exist_ok=True)

    bundle = load_all_data(cfg)
    universes, controls = bundle["universes"], bundle["controls"]
    n50_idx = controls["NIFTY50_IDX"].pct_change(fill_method=None)
    n50_etf = controls["NIFTYBEES"].pct_change(fill_method=None) if "NIFTYBEES" in controls else pd.Series(dtype=float)
    r_n50_full = sanitize_etf_against_proxy(n50_etf, n50_idx).fillna(0.0)

    # 1. Build Zero-Survivorship Indian 4-Factor Model
    pit_factors = build_indian_pit_factors(universes, rf_annual=rf)
    print("\n================ ZERO-SURVIVORSHIP INDIAN FACTOR SUMMARY (2016-2026) ================")
    fac_sum = pd.DataFrame({
        "AnnRet_%": (pit_factors.mean() * 252 * 100).round(2),
        "AnnVol_%": (pit_factors.std() * np.sqrt(252) * 100).round(2),
        "Sharpe": ((pit_factors.mean() / pit_factors.std()) * np.sqrt(252)).round(3),
    })
    print(fac_sum.to_string())

    # 2. Head-to-Head Comparison Across Nifty 50, Midcap 150, Smallcap 250 (100% Invested, After-Tax FIFO)
    cols_f = ["CAGR_%", "PostLiq_CAGR_%", "Vol_%", "Sharpe", "dSR_vs_BH", "LW_p", "MaxDD_%", "Calmar", "Alpha_%", "Alpha_t", "dCER_Static_bps", "Turnover_x"]
    cols_s = ["CAGR_%", "Vol_%", "Sharpe", "dSR_vs_BH", "LW_p", "MaxDD_%", "Calmar", "Alpha_%", "Alpha_t", "dCER_Static_bps", "Turnover_x"]

    all_curves = {}
    span_rows = []

    for u_name, n_st, buf in [("nifty50", 15, 25), ("midcap150", 30, 55), ("smallcap250", 40, 75)]:
        u = universes[u_name]
        feats = build_v3_features(u["close"], u["ret"], u["traded_val_cr"], u["deliv_per"], cfg=cfg)
        idx = feats.index[252:]
        r_bench = feats["rm"].reindex(idx).fillna(0.0)
        r_n50 = r_n50_full.reindex(idx).fillna(0.0)

        bt_bh = backtest_single_asset_fifo(pd.Series(1.0, index=idx), r_bench, r_n50, feats["z_amihud"], feats["breadth"], cfg)

        # Spec 1: Pure Downside-Vol-Adjusted Momentum (monthly, rank buffer)
        w_pure = build_v4_stock_fragility_weights(
            u["close"], u["ret"], u["traded_val_cr"], u["deliv_per"],
            n_hold=n_st, exit_buf=buf, w_deliv=0.0, w_low_herd=0.0, w_liq=0.0, rebal_months=1,
        ).reindex(idx)
        bt_pure = backtest_multistock_fifo(w_pure, u["close"], r_n50, feats["z_amihud"], cfg)

        # Spec 2: v4.0 Fragility-Filtered Momentum (DELIV_PER + Low Downside Herding + Amihud Liquidity)
        w_v4 = build_v4_stock_fragility_weights(
            u["close"], u["ret"], u["traded_val_cr"], u["deliv_per"],
            n_hold=n_st, exit_buf=buf, w_deliv=0.20, w_low_herd=0.20, w_liq=0.10, rebal_months=1,
        ).reindex(idx)
        bt_v4 = backtest_multistock_fifo(w_v4, u["close"], r_n50, feats["z_amihud"], cfg)

        # Spec 3: v4.0 Bi-Monthly LTCG-Optimized (rebal every 2 months -> cuts STCG even further)
        w_v4_2m = build_v4_stock_fragility_weights(
            u["close"], u["ret"], u["traded_val_cr"], u["deliv_per"],
            n_hold=n_st, exit_buf=buf, w_deliv=0.20, w_low_herd=0.20, w_liq=0.10, rebal_months=2,
        ).reindex(idx)
        bt_v4_2m = backtest_multistock_fifo(w_v4_2m, u["close"], r_n50, feats["z_amihud"], cfg)

        strats = {
            f"BuyHold_{u_name}_PIT": bt_bh,
            "Pure_DownVol_Mom_AT": bt_pure,
            "v4_FragilityFiltered_1M_AT": bt_v4,
            "v4_FragilityFiltered_2M_AT": bt_v4_2m,
        }

        for lbl, slc, is_f in [("FULL_2016_2026_PIT", slice(None), True), ("STRICT_OOS_2024_2026", slice(oos_start, None), False)]:
            tbl = pd.DataFrame({
                k: evaluate_phd_metrics(
                    bt["r_aftertax"].loc[slc], bt_bh["r_aftertax"].loc[slc], rf_annual=rf,
                    turnover_daily=bt["turnover_daily"].loc[slc] if "BuyHold" not in k else None,
                    post_liq_cagr=bt.attrs["post_liq_cagr"] if is_f else None,
                )
                for k, bt in strats.items()
            }).T
            print(f"\n================ {u_name.upper()} | {lbl} (ZERO-SURVIVORSHIP AFTER-TAX FIFO) ================")
            print(tbl[cols_f if is_f else cols_s].to_string())
            if is_f:
                tbl.to_csv(out_tbl / f"table_v4_{u_name}_full.csv")
                tbl[cols_f].to_latex(out_tbl / f"table_v4_{u_name}_full.tex")

        # 4-Factor Spanning Regression on v4_1M & Pure Mom
        for s_lbl, bt_obj in [("Pure_Mom", bt_pure), ("v4_FragMom_1M", bt_v4), ("v4_FragMom_2M", bt_v4_2m)]:
            sp = run_4factor_spanning(bt_obj["r_aftertax"], pit_factors, rf_annual=rf)
            sp["Strategy"] = f"{u_name}_{s_lbl}"
            span_rows.append(sp)

        if u_name == "smallcap250":
            all_curves["Smallcap 250 B&H (PIT)"] = bt_bh["r_aftertax"]
            all_curves["Smallcap Pure DownVol Mom (AT)"] = bt_pure["r_aftertax"]
            all_curves["Smallcap v4.0 Fragility-Filtered 1M (AT)"] = bt_v4["r_aftertax"]
            all_curves["Smallcap v4.0 Fragility-Filtered 2M (AT)"] = bt_v4_2m["r_aftertax"]

            # AUM Capacity Curve on flagship Smallcap 250 v4_1M
            print("\n================ AUM CAPACITY & MARKET IMPACT CURVE (SMALLCAP 250 v4.0 1M, AFTER-TAX) ================")
            cap_tbl = estimate_aum_capacity(w_v4, bt_v4["r_aftertax"], bt_bh["r_aftertax"], u["ret"], u["traded_val_cr"], rf_annual=rf)
            cap_tbl.to_csv(out_tbl / "table_v4_smallcap_capacity.csv")
            cap_tbl.to_latex(out_tbl / "table_v4_smallcap_capacity.tex")
            print(cap_tbl.to_string())

            # Honest CPCV / PBO across 27 v4.0 Smallcap 250 variants (After-Tax FIFO)
            print("\n================ CPCV / PBO & HONEST DSR (27 SMALLCAP 250 v4.0 VARIANTS, PIT AT) ================")
            grid = {}
            for nh in [30, 40, 50]:
                for wd in [0.10, 0.20, 0.30]:
                    for wh in [0.10, 0.20, 0.30]:
                        wg = build_v4_stock_fragility_weights(
                            u["close"], u["ret"], u["traded_val_cr"], u["deliv_per"],
                            n_hold=nh, exit_buf=int(nh * 1.85), w_deliv=wd, w_low_herd=wh, w_liq=0.10, rebal_months=1,
                        ).reindex(idx)
                        bg = backtest_multistock_fifo(wg, u["close"], r_n50, feats["z_amihud"], cfg)
                        grid[f"n{nh}_d{wd}_h{wh}"] = bg["r_aftertax"]
            cpcv = compute_cpcv_pbo(pd.DataFrame(grid), n_blocks=8, purge=10, rf_annual=rf)
            dsr = honest_deflated_sharpe(bt_v4["r_aftertax"], n_trials=len(grid), rf_annual=rf)
            print(f"CPCV / PBO Summary: {cpcv}")
            print(f"Honest After-Tax DSR (N={len(grid)} grid trials): {dsr:.4f}")

    # Print 4-Factor Spanning Table
    t_span = pd.DataFrame(span_rows).set_index("Strategy")
    t_span.to_csv(out_tbl / "table_v4_4factor_spanning.csv")
    t_span.to_latex(out_tbl / "table_v4_4factor_spanning.tex")
    print("\n================ ZERO-SURVIVORSHIP 4-FACTOR SPANNING (MKT + SMB + LIQ + WML) ================")
    print(t_span.to_string())

    # Publication Figure: Smallcap 250 Zero-Survivorship Wealth & Drawdowns
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.1]})
    colors = ["#7f7f7f", "#ff7f0e", "#1f77b4", "#2ca02c"]
    for (lbl, s), col in zip(all_curves.items(), colors):
        eq = (1.0 + s.dropna()).cumprod() * 100.0
        dd = (eq / eq.cummax() - 1.0) * 100.0
        ax1.plot(eq.index, eq, label=lbl, color=col, lw=1.7)
        ax2.plot(dd.index, dd, color=col, lw=1.2)
    ax1.set_yscale("log")
    ax1.set_ylabel("Ongoing Post-Tax NAV (Log)")
    ax1.set_title("Fragile Efficiency v4.0 (Zero-Survivorship NSE PIT, 2016-2026): Smallcap 250 After-Tax Wealth")
    ax1.legend(loc="upper left")
    ax2.set_ylabel("Drawdown (%)")
    for ax in (ax1, ax2):
        ax.axvline(pd.Timestamp(oos_start), color="crimson", ls="-.", lw=1.0)
    plt.tight_layout()
    fig.savefig(out_fig / "fig_v4_smallcap_pit_aftertax.png", dpi=300)
    plt.close(fig)
    print("\nExported LaTeX tables (.tex) to results/tables/ and 300-DPI figure to results/figures/.")


if __name__ == "__main__":
    main()
