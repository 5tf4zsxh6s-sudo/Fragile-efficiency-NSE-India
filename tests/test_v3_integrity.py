import numpy as np
import pandas as pd

from fe_v3.backtest.execution import backtest_single_asset_fifo
from fe_v3.data.loader import load_config, sanitize_etf_against_proxy
from fe_v3.signals.cross_sectional import build_momentum_portfolio_weights
from fe_v3.signals.v3_engine import build_v3_features, compute_fragility_momentum_scaler


def _synthetic_universe(n_days: int = 500, n_stocks: int = 45):
    rng = np.random.default_rng(123)
    idx = pd.bdate_range("2021-01-01", periods=n_days)
    mkt = rng.normal(0.0004, 0.012, size=(n_days, 1))
    mkt[270:295] = rng.normal(-0.018, 0.025, size=(25, 1))
    idio = rng.normal(0.0, 0.015, size=(n_days, n_stocks))
    cols = [f"STK_{i:02d}" for i in range(n_stocks)]
    close = pd.DataFrame(100.0 * np.cumprod(1.0 + mkt + idio, axis=0), index=idx, columns=cols)
    ret_df = close.pct_change()
    val_cr = pd.DataFrame(rng.uniform(20.0, 200.0, size=(n_days, n_stocks)), index=idx, columns=cols)
    return close, ret_df, val_cr


def test_zero_lookahead_v33_bit_for_bit():
    close, ret_df, val_cr = _synthetic_universe()
    test_cfg = {
        "data": {"risk_free_annual": 0.06},
        "signals": {"ewma_lambda": 0.94, "breadth_dma_window": 40, "breadth_smooth_span": 5, "amihud_smooth_window": 5, "ar_window": 25, "ar_top_k_pcs": 3, "zscore_window": 90, "zscore_min_periods": 30, "kalman_discount": 0.985, "kalman_obs_ewma": 0.05},
        "fragility_momentum_scaler": {"target_mom_down_vol": 0.14, "breadth_stress_level": 0.45, "amihud_stress_z": 0.50, "ar_capitulation_z": 1.50, "w_min_equity": 0.35, "drift_buffer": 0.15},
        "cross_sectional": {"n_stocks": 15, "rank_exit_buffer": 25, "mom_lookback": 120, "mom_skip": 10, "vol_lookback": 60, "max_stock_weight": 0.10},
    }

    cut = 380
    f1 = build_v3_features(close, ret_df, val_cr, cfg=test_cfg)
    s1 = compute_fragility_momentum_scaler(f1, cfg=test_cfg)
    w1 = build_momentum_portfolio_weights(
        close, ret_df, val_cr, test_cfg, crash_severity=s1["crash_severity"], equity_scale=s1["w_scale"], liquidity_filter_in_stress=True
    )
    assert w1.iloc[: cut - 1].sum(axis=1).max() > 0.35

    rng = np.random.default_rng(999)
    c_bad, r_bad, v_bad = close.copy(), ret_df.copy(), val_cr.copy()
    c_bad.iloc[cut:] *= rng.uniform(0.1, 4.0, size=c_bad.iloc[cut:].shape)
    r_bad.iloc[cut:] = rng.normal(-0.05, 0.18, size=r_bad.iloc[cut:].shape)
    v_bad.iloc[cut:] *= rng.uniform(0.01, 20.0, size=v_bad.iloc[cut:].shape)

    f2 = build_v3_features(c_bad, r_bad, v_bad, cfg=test_cfg)
    s2 = compute_fragility_momentum_scaler(f2, cfg=test_cfg)
    w2 = build_momentum_portfolio_weights(
        c_bad, r_bad, v_bad, test_cfg, crash_severity=s2["crash_severity"], equity_scale=s2["w_scale"], liquidity_filter_in_stress=True
    )

    for col in ["z_amihud", "z_ar", "H_down_tstat", "crash_severity", "w_scale"]:
        np.testing.assert_allclose(
            s1[col].iloc[: cut - 1].fillna(-999.0).values,
            s2[col].iloc[: cut - 1].fillna(-999.0).values,
            rtol=1e-12, atol=1e-12, err_msg=f"LOOK-AHEAD LEAK in {col}",
        )
    np.testing.assert_allclose(
        w1.iloc[: cut - 1].values, w2.iloc[: cut - 1].values,
        rtol=1e-12, atol=1e-12, err_msg="LOOK-AHEAD LEAK in momentum weights!",
    )


def test_proxy_divergence_preserves_crash_fixes_split():
    idx = pd.bdate_range("2020-03-01", periods=5)
    proxy = pd.Series([0.01, -0.13, 0.02, 0.01, 0.005], index=idx)
    etf = pd.Series([0.01, -0.125, -0.89, 0.01, 0.005], index=idx)
    clean = sanitize_etf_against_proxy(etf, proxy, max_tracking_diff=0.08)
    assert np.isclose(clean.iloc[1], -0.125)
    assert np.isclose(clean.iloc[2], 0.02)


def test_no_final_day_terminal_tax_cliff():
    cfg = load_config("configs/v3.yaml")
    idx = pd.bdate_range("2022-04-04", periods=400)
    r_mid = pd.Series(0.001, index=idx)
    bt = backtest_single_asset_fifo(
        pd.Series(1.0, index=idx), r_mid, pd.Series(0.0, index=idx), pd.Series(0.0, index=idx), pd.Series(0.6, index=idx), cfg
    )
    # Daily return on final day must match r_mid (no artificial -15% cliff), while post_liq_cagr reflects terminal LTCG
    assert np.isclose(bt["r_aftertax"].iloc[-1], 0.001, atol=1e-6)
    assert bt.attrs["post_liq_cagr"] < (1.0 + 0.001) ** 252 - 1.0


def test_zero_lookahead_expanding_ridge_factor_timing():
    from fe_v3.signals.causal_factor_timing import compute_daily_mmd_spread, expanding_causal_mmd_forecast

    close, ret_df, val_cr = _synthetic_universe(n_days=550, n_stocks=45)
    cfg = {
        "data": {"risk_free_annual": 0.06},
        "signals": {"ewma_lambda": 0.94, "breadth_dma_window": 40, "breadth_smooth_span": 5, "amihud_smooth_window": 5, "ar_window": 25, "ar_top_k_pcs": 3, "zscore_window": 90, "zscore_min_periods": 30, "kalman_discount": 0.985, "kalman_obs_ewma": 0.05},
        "cross_sectional": {"n_stocks": 15, "rank_exit_buffer": 25, "mom_lookback": 120, "mom_skip": 10, "vol_lookback": 60, "max_stock_weight": 0.10},
    }
    cut = 450
    f1 = build_v3_features(close, ret_df, val_cr, cfg=cfg)
    m1 = compute_daily_mmd_spread(close, ret_df, val_cr, cfg)
    fc1 = expanding_causal_mmd_forecast(f1, m1, horizon=21, min_train_obs=120, ridge_lambda=25.0)
    assert fc1["mmd_pred_21d"].iloc[: cut - 1].notna().sum() > 50

    rng = np.random.default_rng(777)
    c_bad, r_bad, v_bad = close.copy(), ret_df.copy(), val_cr.copy()
    c_bad.iloc[cut:] *= rng.uniform(0.1, 4.0, size=c_bad.iloc[cut:].shape)
    r_bad.iloc[cut:] = rng.normal(-0.05, 0.18, size=r_bad.iloc[cut:].shape)
    v_bad.iloc[cut:] *= rng.uniform(0.01, 20.0, size=v_bad.iloc[cut:].shape)

    f2 = build_v3_features(c_bad, r_bad, v_bad, cfg=cfg)
    m2 = compute_daily_mmd_spread(c_bad, r_bad, v_bad, cfg)
    fc2 = expanding_causal_mmd_forecast(f2, m2, horizon=21, min_train_obs=120, ridge_lambda=25.0)

    np.testing.assert_allclose(
        fc1["mmd_pred_21d"].iloc[: cut - 1].fillna(-999.0).values,
        fc2["mmd_pred_21d"].iloc[: cut - 1].fillna(-999.0).values,
        rtol=1e-12, atol=1e-12, err_msg="LOOK-AHEAD LEAK in expanding Ridge MMD forecast!",
    )
