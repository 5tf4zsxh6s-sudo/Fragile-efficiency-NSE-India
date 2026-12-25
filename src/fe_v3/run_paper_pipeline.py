from __future__ import annotations

from pathlib import Path
import pandas as pd

from fe_v3.backtest.execution import (
    backtest_multistock_fifo,
    backtest_single_asset_fifo,
    build_benchmark_weights,
)
from fe_v3.data.loader import load_all_data, load_config, sanitize_etf_against_proxy
from fe_v3.econometrics.csad_study import run_csad_econometric_table, run_predictive_hac_table
from fe_v3.signals.cross_sectional import build_momentum_portfolio_weights
from fe_v3.signals.v3_engine import build_v3_features, compute_fragility_momentum_scaler
from fe_v3.validation.phd_suite import (
    compute_cpcv_pbo,
    evaluate_phd_metrics,
    honest_deflated_sharpe,
    run_spanning_regression,
    save_publication_figures,
)


def main():
    cfg = load_config("configs/v3.yaml")
    rf = cfg["data"]["risk_free_annual"]
    oos_start = cfg["data"]["oos_start"]
    out_tbl = Path("results/tables")
    out_tbl.mkdir(parents=True, exist_ok=True)

    bundle = load_all_data(cfg)
    universes, controls = bundle["universes"], bundle["controls"]

    print("\n================ TABLE 1A: ASYMMETRIC CSAD & LIQUIDITY MASKING ================")
    t1a = run_csad_econometric_table(universes, controls)
    t1a.to_csv(out_tbl / "table1a_csad.csv")
    print(t1a.to_string())

    mid_u = universes["midcap150"]
    feats = build_v3_features(mid_u["close"], mid_u["ret"], mid_u["traded_val_cr"], mid_u["deliv_per"], cfg=cfg)
    scaler = compute_fragility_momentum_scaler(feats, cfg=cfg)

    print("\n================ TABLE 1B: 21-DAY PREDICTIVE HAC REGRESSIONS (MIDCAP 150) ================")
    t1b = run_predictive_hac_table(feats, mid_u, cfg, horizon=21)
    t1b.to_csv(out_tbl / "table1b_predictive_hac.csv")
    print(t1b.to_string())

    idx = scaler.index[252:]
    rm_ew = feats["rm"].reindex(idx)
    mid_etf = controls["MID150BEES"].pct_change().reindex(idx) if "MID150BEES" in controls else pd.Series(index=idx, dtype=float)
    r_mid = rm_ew.fillna(0.0)  # Strictly zero-survivorship PIT Midcap 150 equal-weighted benchmark

    n50_idx = controls["NIFTY50_IDX"].pct_change().reindex(idx)
    n50_etf = controls["NIFTYBEES"].pct_change().reindex(idx) if "NIFTYBEES" in controls else pd.Series(index=idx, dtype=float)
    r_n50 = sanitize_etf_against_proxy(n50_etf, n50_idx).fillna(0.0)

    # Benchmarks (Ongoing FIFO + separate exact Post-Liquidation CAGR)
    b_w = build_benchmark_weights(r_mid)
    bt_bh = backtest_single_asset_fifo(b_w["Buy_and_Hold"], r_mid, r_n50, feats["z_amihud"], feats["breadth"], cfg)
    bt_mm = backtest_single_asset_fifo(b_w["Moreira_Muir_Vol"], r_mid, r_n50, feats["z_amihud"], feats["breadth"], cfg)
    bt_idx_ov = backtest_single_asset_fifo(scaler["w_scale"].reindex(idx), r_mid, r_n50, feats["z_amihud"], feats["breadth"], cfg)

    # Core v3.3 Momentum Engines
    w_mom_pure = build_momentum_portfolio_weights(
        mid_u["close"], mid_u["ret"], mid_u["traded_val_cr"], cfg
    ).reindex(idx)
    w_mom_frag = build_momentum_portfolio_weights(
        mid_u["close"], mid_u["ret"], mid_u["traded_val_cr"], cfg,
        crash_severity=scaler["crash_severity"],
        equity_scale=scaler["w_scale"],
        liquidity_filter_in_stress=True,
    ).reindex(idx)
    w_mom_scale_only = build_momentum_portfolio_weights(
        mid_u["close"], mid_u["ret"], mid_u["traded_val_cr"], cfg,
        equity_scale=scaler["w_scale"],
        liquidity_filter_in_stress=False,
    ).reindex(idx)

    bt_mom_pure = backtest_multistock_fifo(w_mom_pure, mid_u["close"], r_n50, feats["z_amihud"], cfg)
    bt_mom_frag = backtest_multistock_fifo(w_mom_frag, mid_u["close"], r_n50, feats["z_amihud"], cfg)
    bt_mom_sc = backtest_multistock_fifo(w_mom_scale_only, mid_u["close"], r_n50, feats["z_amihud"], cfg)

    strats = {
        "Buy_and_Hold_Midcap150": bt_bh,
        "v3.3_Index_Fragility_Overlay": bt_idx_ov,
        "Pure_RiskAdj_Momentum_30": bt_mom_pure,
        "v3.3_FragManaged_Mom_ScaleOnly": bt_mom_sc,
        "v3.3_FragManaged_Mom_Full": bt_mom_frag,
        "Moreira_Muir_VolTiming": bt_mm,
    }

    bench_at = bt_bh["r_aftertax"]
    cols_full = ["CAGR_%", "PostLiq_CAGR_%", "Vol_%", "Sharpe", "dSR_vs_BH", "LW_p", "MaxDD_%", "Calmar", "Alpha_%", "Alpha_t", "dCER_Static_bps", "HM_t", "Turnover_x"]
    cols_sub = ["CAGR_%", "Vol_%", "Sharpe", "dSR_vs_BH", "LW_p", "MaxDD_%", "Calmar", "Alpha_%", "Alpha_t", "dCER_Static_bps", "HM_t", "Turnover_x"]

    for label, slc, is_full in [
        ("FULL_SAMPLE_AFTER_TAX", slice(None), True),
        ("IN_SAMPLE_PRE_2024_AT", slice(None, "2023-12-31"), False),
        ("OUT_OF_SAMPLE_2024_2026_AT", slice(oos_start, None), False),
    ]:
        tbl = pd.DataFrame({
            k: evaluate_phd_metrics(
                bt["r_aftertax"].loc[slc],
                bench_at.loc[slc],
                rf_annual=rf,
                turnover_daily=bt["turnover_daily"].loc[slc] if k != "Buy_and_Hold_Midcap150" else None,
                post_liq_cagr=bt.attrs["post_liq_cagr"] if is_full else None,
            )
            for k, bt in strats.items()
        }).T
        tbl.to_csv(out_tbl / f"table2_{label.lower()}.csv")
        print(f"\n================ TABLE 2 ({label} — CLEAN INDIAN FIFO) ================")
        print(tbl[cols_full if is_full else cols_sub].to_string())

    # TABLE 2B: Spanning Regression (Does Fragility Overlay add Alpha OVER Market + Static Momentum?)
    print("\n================ TABLE 2B: FACTOR SPANNING TEST (v3.3 FULL vs MKT + STATIC MOM) ================")
    span_full = run_spanning_regression(bt_mom_frag["r_aftertax"], bench_at, bt_mom_pure["r_aftertax"], rf)
    span_oos = run_spanning_regression(
        bt_mom_frag["r_aftertax"].loc[oos_start:], bench_at.loc[oos_start:], bt_mom_pure["r_aftertax"].loc[oos_start:], rf
    )
    print("Full Sample Spanning:", span_full)
    print("OOS 2024-26 Spanning:", span_oos)

    # TABLE 3: Leave-One-Out Pillar Ablation on v3.3 Fragility-Managed Momentum
    print("\n================ TABLE 3: PILLAR ABLATION (AFTER-TAX FIFO) ================")
    abl_specs = {
        "Full_v3.3_FragMom": dict(use_breadth=True, use_amihud=True, use_down_vol=True, use_ar_rebound=True),
        "Drop_Breadth": dict(use_breadth=False, use_amihud=True, use_down_vol=True, use_ar_rebound=True),
        "Drop_Amihud": dict(use_breadth=True, use_amihud=False, use_down_vol=True, use_ar_rebound=True),
        "Drop_DownVol": dict(use_breadth=True, use_amihud=True, use_down_vol=False, use_ar_rebound=True),
        "Drop_AR_Rebound": dict(use_breadth=True, use_amihud=True, use_down_vol=True, use_ar_rebound=False),
    }
    abl_rows = []
    for name, kw in abl_specs.items():
        sc_a = compute_fragility_momentum_scaler(feats, cfg=cfg, **kw)
        w_a = build_momentum_portfolio_weights(
            mid_u["close"], mid_u["ret"], mid_u["traded_val_cr"], cfg,
            crash_severity=sc_a["crash_severity"], equity_scale=sc_a["w_scale"], liquidity_filter_in_stress=True,
        ).reindex(idx)
        bt_a = backtest_multistock_fifo(w_a, mid_u["close"], r_n50, feats["z_amihud"], cfg)
        m = evaluate_phd_metrics(
            bt_a["r_aftertax"], bench_at, rf_annual=rf, turnover_daily=bt_a["turnover_daily"], post_liq_cagr=bt_a.attrs["post_liq_cagr"]
        )
        m["Specification"] = name
        abl_rows.append(m)
    t3 = pd.DataFrame(abl_rows).set_index("Specification")
    t3.to_csv(out_tbl / "table3_ablation.csv")
    print(t3[cols_full].to_string())

    # TABLE 4: Cross-Market Monotonicity Placebo (Nifty 50 vs Midcap 150 vs Smallcap 250)
    print("\n================ TABLE 4: CROSS-MARKET PLACEBO (v3.3 FULL AFTER-TAX) ================")
    p_rows = []
    for u_name, n_st, buf in [("nifty50", 15, 25), ("midcap150", 30, 55), ("smallcap250", 40, 75)]:
        u = universes[u_name]
        f_u = build_v3_features(u["close"], u["ret"], u["traded_val_cr"], u["deliv_per"], cfg=cfg)
        sc_u = compute_fragility_momentum_scaler(f_u, cfg=cfg)
        cfg_u = {**cfg, "cross_sectional": {**cfg["cross_sectional"], "n_stocks": n_st, "rank_exit_buffer": buf}}
        idx_u = sc_u.index[252:]
        w_u = build_momentum_portfolio_weights(
            u["close"], u["ret"], u["traded_val_cr"], cfg_u,
            crash_severity=sc_u["crash_severity"], equity_scale=sc_u["w_scale"], liquidity_filter_in_stress=True,
        ).reindex(idx_u)
        bt_u = backtest_multistock_fifo(w_u, u["close"], r_n50, f_u["z_amihud"], cfg_u)
        bh_u = backtest_single_asset_fifo(
            pd.Series(1.0, index=idx_u), f_u["rm"].reindex(idx_u).fillna(0.0), r_n50, f_u["z_amihud"], f_u["breadth"], cfg_u
        )
        m = evaluate_phd_metrics(
            bt_u["r_aftertax"], bh_u["r_aftertax"], rf_annual=rf, turnover_daily=bt_u["turnover_daily"], post_liq_cagr=bt_u.attrs["post_liq_cagr"]
        )
        m["Universe"] = u_name
        p_rows.append(m)
    t4 = pd.DataFrame(p_rows).set_index("Universe")
    t4.to_csv(out_tbl / "table4_cross_market_placebo.csv")
    print(t4[cols_full].to_string())

    # CPCV / PBO & Honest DSR (27 Variants — After-Tax)
    print("\n================ CPCV / PBO & HONEST DSR (27 VARIANTS, AFTER-TAX) ================")
    grid_rets = {}
    for tgt_v in [0.12, 0.14, 0.16]:
        for b_lvl in [0.40, 0.45, 0.50]:
            sc_g = compute_fragility_momentum_scaler(
                feats, cfg=cfg, overrides={"target_mom_down_vol": tgt_v, "breadth_stress_level": b_lvl}
            )
            for n_st in [25, 30, 35]:
                cfg_g = {**cfg, "cross_sectional": {**cfg["cross_sectional"], "n_stocks": n_st, "rank_exit_buffer": int(n_st * 1.8)}}
                w_g = build_momentum_portfolio_weights(
                    mid_u["close"], mid_u["ret"], mid_u["traded_val_cr"], cfg_g,
                    crash_severity=sc_g["crash_severity"], equity_scale=sc_g["w_scale"], liquidity_filter_in_stress=True,
                ).reindex(idx)
                bt_g = backtest_multistock_fifo(w_g, mid_u["close"], r_n50, feats["z_amihud"], cfg_g)
                grid_rets[f"v{tgt_v}_b{b_lvl}_n{n_st}"] = bt_g["r_aftertax"]

    cpcv = compute_cpcv_pbo(pd.DataFrame(grid_rets), n_blocks=8, purge=10, rf_annual=rf)
    dsr_h = honest_deflated_sharpe(bt_mom_frag["r_aftertax"], n_trials=len(grid_rets), rf_annual=rf)
    print(f"CPCV / PBO Summary: {cpcv}")
    print(f"Honest After-Tax DSR (N={len(grid_rets)} grid trials): {dsr_h:.4f}")

    save_publication_figures(
        scaler,
        {
            "Buy & Hold Midcap 150": bt_bh["r_aftertax"],
            "Pure Risk-Adj Momentum 30 (After-Tax)": bt_mom_pure["r_aftertax"],
            "v3.3 Fragility-Managed Momentum (After-Tax)": bt_mom_frag["r_aftertax"],
            "v3.3 Index Fragility Overlay (After-Tax)": bt_idx_ov["r_aftertax"],
        },
        oos_start=oos_start,
    )
    print("\nSaved v3.3 tables & clean 300-DPI figure.")


if __name__ == "__main__":
    main()
