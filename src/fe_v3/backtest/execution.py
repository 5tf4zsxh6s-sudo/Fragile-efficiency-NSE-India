from __future__ import annotations

import numpy as np
import pandas as pd


def _settle_indian_fy_tax(
    fy_stcg: float,
    fy_ltcg: float,
    cf_stcl: float,
    cf_ltcl: float,
    ec: dict,
) -> tuple[float, float, float]:
    """Exact Indian Income Tax Act (Sections 70-74) capital gains netting."""
    net_st = fy_stcg + cf_stcl
    net_lt = fy_ltcg + cf_ltcl
    if net_st < 0.0 and net_lt > 0.0:
        used = min(-net_st, net_lt)
        net_st += used
        net_lt -= used

    tax_st = max(0.0, net_st) * ec["stcg_rate"]
    tax_lt = max(0.0, net_lt - ec["ltcg_exemption_inr"]) * ec["ltcg_rate"]
    return tax_st + tax_lt, min(0.0, net_st), min(0.0, net_lt)


def backtest_single_asset_fifo(
    w_mid_target: pd.Series,
    r_mid: pd.Series,
    r_n50: pd.Series,
    z_amihud: pd.Series,
    breadth: pd.Series,
    cfg: dict,
) -> pd.DataFrame:
    """
    Ongoing Indian FY-Netted FIFO Backtester (NO fake single-day terminal drawdown cliff!).
    Stores exact post-liquidation full-sample CAGR in `df.attrs['post_liq_cagr']`
    for apples-to-apples terminal wealth comparison vs. Buy & Hold.
    """
    ec = cfg["execution_india_fy27"]
    fc = cfg["fragility_momentum_scaler"]
    rf_annual = cfg["data"]["risk_free_annual"]

    idx = w_mid_target.index.intersection(r_mid.index).intersection(r_n50.index)
    w_t = w_mid_target.reindex(idx).fillna(1.0)
    rm = r_mid.reindex(idx).fillna(0.0)
    rn = r_n50.reindex(idx).fillna(0.0)

    rf_d = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0
    n50_sh = fc["defensive_n50_share"]
    r_def = n50_sh * rn + (1.0 - n50_sh) * rf_d

    z_a = z_amihud.reindex(idx).shift(1).fillna(0.0)
    br = breadth.reindex(idx).shift(1).fillna(0.5)

    w_l1 = w_t.shift(1).fillna(1.0)
    w_l2 = w_t.shift(2).fillna(1.0)
    tail_flag = br < ec["tail_breadth_cutoff"]
    w_exec = pd.Series(np.where(tail_flag, 0.5 * w_l1 + 0.5 * w_l2, w_l1), index=idx)

    slip_bps = ec["slippage_base_bps"] + ec["slippage_amihud_slope_bps"] * np.maximum(0.0, z_a)
    slip_bps = np.where(tail_flag, slip_bps * ec["tail_slippage_mult"], slip_bps)
    slip_frac = pd.Series(slip_bps / 10000.0, index=idx)

    dw = w_exec.diff().abs().fillna(0.0)
    r_pretax = w_exec * rm + (1.0 - w_exec) * r_def - dw * slip_frac

    px_m = (1.0 + rm).cumprod() * 100.0
    px_d = (1.0 + r_def).cumprod() * 100.0
    init_cap = float(ec["initial_capital_inr"])
    lots = [[idx[0], init_cap / float(px_m.iloc[0]), float(px_m.iloc[0])]]
    def_u = 0.0
    nav_at = np.zeros(len(idx))

    fy_stcg, fy_ltcg = 0.0, 0.0
    cf_stcl, cf_ltcl = 0.0, 0.0
    fys = np.array([d.year if d.month >= 4 else d.year - 1 for d in idx])

    for i, dt in enumerate(idx):
        pm, pd_px = float(px_m.iloc[i]), float(px_d.iloc[i])
        m_val = sum(u * pm for _, u, _ in lots)
        d_val = def_u * pd_px
        tot = m_val + d_val
        trade = float(w_exec.iloc[i]) * tot - m_val

        if abs(trade) > 0.01 * tot:
            cost = abs(trade) * float(slip_frac.iloc[i])
            if trade > 0:
                lots.append([dt, (trade - cost) / pm, pm])
                def_u -= trade / pd_px
            else:
                u_sell = abs(trade) / pm
                while u_sell > 1e-9 and lots:
                    ldt, lu, lpx = lots[0]
                    su = min(lu, u_sell)
                    g = su * (pm - lpx)
                    if (dt - ldt).days > 365:
                        fy_ltcg += g
                    else:
                        fy_stcg += g
                    if su >= lu - 1e-9:
                        lots.pop(0)
                    else:
                        lots[0][1] -= su
                    u_sell -= su
                def_u += (abs(trade) - cost) / pd_px

        # Settle ongoing FY realized taxes on March 31 (strictly no terminal liquidation shock!)
        is_fy_end = (i < len(idx) - 1) and (fys[i] != fys[i + 1])
        if is_fy_end:
            tax_due, cf_stcl, cf_ltcl = _settle_indian_fy_tax(fy_stcg, fy_ltcg, cf_stcl, cf_ltcl, ec)
            fy_stcg, fy_ltcg = 0.0, 0.0
            cur_tot = sum(u * pm for _, u, _ in lots) + def_u * pd_px
            if tax_due > 0.0 and cur_tot > tax_due:
                sc = (cur_tot - tax_due) / cur_tot
                for lot in lots:
                    lot[1] *= sc
                def_u *= sc

        nav_at[i] = sum(u * pm for _, u, _ in lots) + def_u * pd_px

    # Compute separate terminal post-liquidation CAGR (for fair full-sample comparison)
    last_dt, last_pm = idx[-1], float(px_m.iloc[-1])
    for ldt, lu, lpx in lots:
        g = lu * (last_pm - lpx)
        if (last_dt - ldt).days > 365:
            fy_ltcg += g
        else:
            fy_stcg += g
    term_tax, _, _ = _settle_indian_fy_tax(fy_stcg, fy_ltcg, cf_stcl, cf_ltcl, ec)
    post_liq_nav = max(1.0, nav_at[-1] - term_tax)
    post_liq_cagr = (post_liq_nav / init_cap) ** (252.0 / len(idx)) - 1.0

    out = pd.DataFrame({
        "r_pretax": r_pretax,
        "r_aftertax": pd.Series(nav_at, index=idx).pct_change().fillna(0.0),
        "r_mid": rm,
        "w_exec": w_exec,
        "turnover_daily": dw,
    })
    out.attrs["post_liq_cagr"] = float(post_liq_cagr)
    return out


def backtest_multistock_fifo(
    target_w_df: pd.DataFrame,
    close_df: pd.DataFrame,
    r_n50: pd.Series,
    z_amihud: pd.Series,
    cfg: dict,
) -> pd.DataFrame:
    """Institutional Per-Stock Ongoing FY-Netted FIFO Backtester + Separate Post-Liquidation CAGR."""
    ec = cfg["execution_india_fy27"]
    fc = cfg["fragility_momentum_scaler"]
    rf_annual = cfg["data"]["risk_free_annual"]

    idx = target_w_df.index.intersection(close_df.index).intersection(r_n50.index)
    raw_active = close_df.reindex(idx).notna()
    W_exec = target_w_df.reindex(idx).shift(1).fillna(0.0).where(raw_active, 0.0)
    px_df = close_df.reindex(idx).ffill().bfill()
    ret_s = px_df.pct_change(fill_method=None).fillna(0.0).clip(-0.35, 0.35)

    rn = r_n50.reindex(idx).fillna(0.0)
    rf_d = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0
    r_def = fc["defensive_n50_share"] * rn + (1.0 - fc["defensive_n50_share"]) * rf_d
    px_def = (1.0 + r_def).cumprod() * 100.0

    z_a = z_amihud.reindex(idx).shift(1).fillna(0.0)
    slip_frac = (ec["slippage_base_bps"] + ec["slippage_amihud_slope_bps"] * np.maximum(0.0, z_a)) / 10000.0

    w_arr = W_exec.to_numpy(dtype=float)
    r_arr = ret_s.to_numpy(dtype=float)
    eq_w_sum = w_arr.sum(axis=1)
    dw_stock = np.abs(np.diff(w_arr, axis=0, prepend=w_arr[:1])).sum(axis=1)
    dw_def = np.abs(np.diff(1.0 - eq_w_sum, prepend=1.0 - eq_w_sum[0]))
    to_daily = pd.Series(0.5 * (dw_stock + dw_def), index=idx)
    r_pretax = pd.Series(
        (w_arr * r_arr).sum(axis=1) + (1.0 - eq_w_sum) * r_def.to_numpy(dtype=float), index=idx
    ) - to_daily * slip_frac

    init_cap = float(ec["initial_capital_inr"])
    lots: dict[int, list[list]] = {}
    def_u = init_cap / float(px_def.iloc[0])
    px_arr = px_df.to_numpy(dtype=float)
    pd_arr = px_def.to_numpy(dtype=float)
    sf_arr = slip_frac.to_numpy(dtype=float)
    nav_at = np.zeros(len(idx))

    fy_stcg, fy_ltcg = 0.0, 0.0
    cf_stcl, cf_ltcl = 0.0, 0.0
    fys = np.array([d.year if d.month >= 4 else d.year - 1 for d in idx])
    prev_w = np.zeros(w_arr.shape[1], dtype=float)

    for i, dt in enumerate(idx):
        p_row = px_arr[i]
        pd_px = float(pd_arr[i])
        sf = float(sf_arr[i])

        eq_val = sum(sum(u * p_row[c] for _, u, _ in c_lots) for c, c_lots in lots.items())
        tot = eq_val + def_u * pd_px

        w_row = w_arr[i]
        if np.abs(w_row - prev_w).sum() > 1e-4:
            prev_w = w_row.copy()
            active_cols = set(lots.keys()) | set(np.where(w_row > 1e-6)[0])
            net_cf = 0.0

            for c in active_cols:
                p_c = float(p_row[c])
                if p_c <= 0 or np.isnan(p_c):
                    continue
                cur_c_val = sum(u * p_c for _, u, _ in lots.get(c, []))
                delta = float(w_row[c]) * tot - cur_c_val
                if abs(delta) < 0.002 * tot:
                    continue
                cost = abs(delta) * sf
                if delta > 0:
                    lots.setdefault(c, []).append([dt, (delta - cost) / p_c, p_c])
                    net_cf -= delta
                else:
                    u_sell = abs(delta) / p_c
                    c_lots = lots.get(c, [])
                    while u_sell > 1e-9 and c_lots:
                        ldt, lu, lpx = c_lots[0]
                        su = min(lu, u_sell)
                        g = su * (p_c - lpx)
                        if (dt - ldt).days > 365:
                            fy_ltcg += g
                        else:
                            fy_stcg += g
                        if su >= lu - 1e-9:
                            c_lots.pop(0)
                        else:
                            c_lots[0][1] -= su
                        u_sell -= su
                    if not c_lots and c in lots:
                        del lots[c]
                    net_cf += abs(delta) - cost

            def_u += net_cf / pd_px

        is_fy_end = (i < len(idx) - 1) and (fys[i] != fys[i + 1])
        if is_fy_end:
            tax_due, cf_stcl, cf_ltcl = _settle_indian_fy_tax(fy_stcg, fy_ltcg, cf_stcl, cf_ltcl, ec)
            fy_stcg, fy_ltcg = 0.0, 0.0
            cur_tot = sum(sum(u * p_row[c] for _, u, _ in c_lots) for c, c_lots in lots.items()) + def_u * pd_px
            if tax_due > 0.0 and cur_tot > tax_due:
                sc = (cur_tot - tax_due) / cur_tot
                for c_lots in lots.values():
                    for lot in c_lots:
                        lot[1] *= sc
                def_u *= sc

        nav_at[i] = sum(sum(u * p_row[c] for _, u, _ in c_lots) for c, c_lots in lots.items()) + def_u * pd_px

    # Separate terminal liquidation CAGR (zero distortion on daily returns!)
    last_dt, last_row = idx[-1], px_arr[-1]
    for c, c_lots in lots.items():
        p_c = float(last_row[c])
        for ldt, lu, lpx in c_lots:
            g = lu * (p_c - lpx)
            if (last_dt - ldt).days > 365:
                fy_ltcg += g
            else:
                fy_stcg += g
    term_tax, _, _ = _settle_indian_fy_tax(fy_stcg, fy_ltcg, cf_stcl, cf_ltcl, ec)
    post_liq_nav = max(1.0, nav_at[-1] - term_tax)
    post_liq_cagr = (post_liq_nav / init_cap) ** (252.0 / len(idx)) - 1.0

    out = pd.DataFrame({
        "r_pretax": r_pretax,
        "r_aftertax": pd.Series(nav_at, index=idx).pct_change().fillna(0.0),
        "turnover_daily": to_daily,
        "equity_weight": pd.Series(eq_w_sum, index=idx),
    })
    out.attrs["post_liq_cagr"] = float(post_liq_cagr)
    return out


def build_benchmark_weights(r_mid: pd.Series) -> dict[str, pd.Series]:
    rv22 = r_mid.rolling(22).var().shift(1)
    c_scale = rv22.expanding(min_periods=60).median()
    w_mm = (c_scale / rv22.replace(0.0, np.nan)).clip(0.35, 1.0).fillna(1.0)
    return {
        "Buy_and_Hold": pd.Series(1.0, index=r_mid.index),
        "Moreira_Muir_Vol": w_mm,
    }
