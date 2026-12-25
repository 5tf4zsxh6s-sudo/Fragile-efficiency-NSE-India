from __future__ import annotations

import numpy as np
import pandas as pd


def causal_zscore(s: pd.Series, window: int = 252, min_periods: int = 60) -> pd.Series:
    """Strictly causal rolling Z-score (mean/std lagged by 1 day)."""
    mu = s.rolling(window, min_periods=min_periods).mean().shift(1)
    sd = s.rolling(window, min_periods=min_periods).std().shift(1)
    return ((s - mu) / sd.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)


def compute_kalman_csad(
    csad: pd.Series,
    rm: pd.Series,
    z_amihud: pd.Series,
    scale_window: int = 252,
    min_periods: int = 60,
    discount: float = 0.985,
    obs_ewma: float = 0.05,
) -> pd.DataFrame:
    """5-State Scale-Invariant West-Harrison Bayesian Dynamic Linear Model for Eq. (2.2)."""
    liq = -z_amihud.shift(1)
    df = pd.DataFrame({"csad": csad, "rm": rm, "liq": liq}).dropna()

    abs_rm = df["rm"].abs()
    rm_sq = df["rm"] ** 2
    down_rm_sq = (df["rm"] < 0.0).astype(float) * rm_sq
    rm_sq_liq = rm_sq * df["liq"]

    s_y = df["csad"].rolling(scale_window, min_periods=min_periods).std().shift(1).replace(0.0, np.nan)
    s_1 = abs_rm.rolling(scale_window, min_periods=min_periods).std().shift(1).replace(0.0, np.nan)
    s_2 = rm_sq.rolling(scale_window, min_periods=min_periods).std().shift(1).replace(0.0, np.nan)
    s_3 = down_rm_sq.rolling(scale_window, min_periods=min_periods).std().shift(1).replace(0.0, np.nan)
    s_4 = rm_sq_liq.rolling(scale_window, min_periods=min_periods).std().shift(1).replace(0.0, np.nan)

    Y = (df["csad"] / s_y).replace([np.inf, -np.inf], np.nan)
    X = pd.DataFrame(
        {
            "const": 1.0,
            "abs_rm": abs_rm / s_1,
            "rm_sq": rm_sq / s_2,
            "down_rm_sq": down_rm_sq / s_3,
            "rm_sq_liq": rm_sq_liq / s_4,
        },
        index=df.index,
    ).replace([np.inf, -np.inf], np.nan)

    valid = Y.notna() & X.notna().all(axis=1)
    Y, X = Y[valid], X[valid]

    n, k = X.shape
    theta = np.zeros(k)
    P = np.eye(k)
    R_var = 1.0
    res = np.full((n, 4), np.nan)

    for t in range(n):
        z = X.iloc[t].to_numpy(dtype=float)
        y = float(Y.iloc[t])
        P_prior = P / discount
        err = y - float(z @ theta)
        S = float(z @ P_prior @ z + R_var)
        K = (P_prior @ z) / S
        theta = theta + K * err
        I_Kz = np.eye(k) - np.outer(K, z)
        P = I_Kz @ P_prior @ I_Kz.T + np.outer(K, K) * R_var
        R_var = max((1.0 - obs_ewma) * R_var + obs_ewma * (err ** 2), 1e-4)

        se_g3 = np.sqrt(max(P[3, 3], 1e-12))
        se_g4 = np.sqrt(max(P[4, 4], 1e-12))
        res[t] = [theta[3], theta[4], -theta[3] / se_g3, -theta[4] / se_g4]

    return pd.DataFrame(
        res, index=Y.index, columns=["gamma3_hat", "gamma4_hat", "H_down_tstat", "H_mask_tstat"]
    )


def compute_pca_absorption_ratio(ret_df: pd.DataFrame, window: int = 25, top_k: int = 3) -> pd.Series:
    """Exact causal PCA Absorption Ratio via Gram-matrix duality."""
    arr = ret_df.to_numpy(dtype=float)
    n = len(ret_df)
    ar = np.full(n, np.nan)

    for t in range(window - 1, n):
        sub = arr[t - window + 1 : t + 1]
        valid_col = np.isnan(sub).mean(axis=0) <= 0.20
        sub_v = sub[:, valid_col]
        if sub_v.shape[1] < max(top_k + 5, 15):
            continue
        sub_v = sub_v.copy()
        c_means = np.nanmean(sub_v, axis=0)
        inds = np.where(np.isnan(sub_v))
        sub_v[inds] = np.take(c_means, inds[1])
        stds = sub_v.std(axis=0)
        keep = stds > 1e-8
        n_k = int(keep.sum())
        if n_k < max(top_k + 5, 15):
            continue
        Z = (sub_v[:, keep] - c_means[keep]) / stds[keep]
        gram = (Z @ Z.T) / Z.shape[0] if Z.shape[0] <= n_k else (Z.T @ Z) / Z.shape[0]
        eigs = np.maximum(np.linalg.eigvalsh(gram), 0.0)
        ar[t] = eigs[-top_k:].sum() / float(n_k)

    return pd.Series(ar, index=ret_df.index, name="pca_ar")


def build_v3_features(
    close_df: pd.DataFrame,
    ret_df: pd.DataFrame,
    traded_val_cr_df: pd.DataFrame,
    deliv_per_df: pd.DataFrame | None = None,
    cfg: dict | None = None,
) -> pd.DataFrame:
    sc = (cfg or {}).get("signals", cfg or {})
    lam = sc.get("ewma_lambda", 0.94)
    dma_w = sc.get("breadth_dma_window", 100)
    br_span = sc.get("breadth_smooth_span", 10)
    z_w = sc.get("zscore_window", 252)
    z_min = sc.get("zscore_min_periods", 60)

    min_valid = 25
    ok = ret_df.notna().sum(axis=1) >= min_valid
    close_df = close_df.loc[ok]
    ret_clean = ret_df.loc[ok].clip(-0.25, 0.25)
    val_df = traded_val_cr_df.reindex(ret_clean.index)

    rm = ret_clean.mean(axis=1)
    csad = ret_clean.sub(rm, axis=0).abs().mean(axis=1)

    neg_sq = np.minimum(rm.fillna(0.0), 0.0) ** 2
    down_semi_vol = np.sqrt(neg_sq.ewm(alpha=1.0 - lam, adjust=False).mean() * 252.0)

    dma = close_df.rolling(dma_w, min_periods=int(dma_w * 0.6)).mean()
    breadth = (close_df > dma).astype(float).where(close_df.notna() & dma.notna()).mean(axis=1).astype(float)
    breadth_smooth = breadth.ewm(span=br_span, adjust=False).mean()

    amihud_stock = ret_clean.abs() / val_df.replace(0.0, np.nan)
    amihud_log = np.log(amihud_stock.median(axis=1).replace(0.0, np.nan))
    amihud_smooth = amihud_log.rolling(sc.get("amihud_smooth_window", 5), min_periods=2).mean()
    z_amihud = causal_zscore(amihud_smooth, z_w, z_min)

    pca_ar = compute_pca_absorption_ratio(
        ret_clean, window=sc.get("ar_window", 25), top_k=sc.get("ar_top_k_pcs", 3)
    )
    z_ar = causal_zscore(pca_ar, z_w, z_min)

    k_df = compute_kalman_csad(
        csad=csad,
        rm=rm,
        z_amihud=z_amihud,
        scale_window=z_w,
        min_periods=z_min,
        discount=sc.get("kalman_discount", 0.985),
        obs_ewma=sc.get("kalman_obs_ewma", 0.05),
    )

    feats = pd.DataFrame({
        "rm": rm,
        "csad": csad,
        "down_semi_vol": down_semi_vol,
        "z_down_vol": causal_zscore(down_semi_vol, z_w, z_min),
        "breadth": breadth,
        "breadth_smooth": breadth_smooth,
        "amihud_log": amihud_smooth,
        "z_amihud": z_amihud,
        "pca_ar": pca_ar,
        "z_ar": z_ar,
    }).join(k_df, how="left")

    if deliv_per_df is not None and not deliv_per_df.dropna(how="all").empty:
        deliv_f = (deliv_per_df.reindex(ret_clean.index) / 100.0).clip(0.0, 1.0)
        inst_sell = (np.minimum(ret_clean, 0.0).abs() * deliv_f).mean(axis=1)
        feats["z_deliv_sell"] = causal_zscore(inst_sell.rolling(5, min_periods=2).mean(), z_w, z_min)
    else:
        feats["z_deliv_sell"] = np.nan

    return feats


def compute_fragility_momentum_scaler(
    feats: pd.DataFrame,
    cfg: dict | None = None,
    use_breadth: bool = True,
    use_amihud: bool = True,
    use_down_vol: bool = True,
    use_ar_rebound: bool = True,
    overrides: dict | None = None,
) -> pd.DataFrame:
    """
    v3.3 Fragility-Managed Momentum Scaler (Daniel & Moskowitz 2016 + Barroso & Santa-Clara 2015
    meets Indian Liquidity Masking). Driven strictly by Table 1B significant HAC predictors:
      - breadth_smooth (t = +4.11 on Fwd21D Mom-Def)
      - z_amihud       (t = -2.33 on Fwd21D Mom-Def; t = +2.29 on Fwd21D DownVol)
      - down_semi_vol  (t = +2.70 on Fwd21D DownVol)
      - z_ar           (t = +2.27 on Fwd21D Return -> contrarian panic-bottom recovery override!)
    """
    fc = dict((cfg or {}).get("fragility_momentum_scaler", {}))
    if overrides:
        fc.update(overrides)

    tgt_dvol = fc.get("target_mom_down_vol", 0.14)
    b_lvl = fc.get("breadth_stress_level", 0.45)
    a_z = fc.get("amihud_stress_z", 0.50)
    ar_cap_z = fc.get("ar_capitulation_z", 1.50)
    w_min = fc.get("w_min_equity", 0.35)
    buf = fc.get("drift_buffer", 0.15)

    df = feats.copy()
    n = len(df)

    br = pd.to_numeric(df["breadth_smooth"], errors="coerce").fillna(0.55).to_numpy(dtype=float)
    br_5d_chg = pd.Series(br, index=df.index).diff(5).fillna(0.0).to_numpy(dtype=float)
    za = pd.to_numeric(df["z_amihud"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    dvol = pd.to_numeric(df["down_semi_vol"], errors="coerce").fillna(tgt_dvol).to_numpy(dtype=float)
    zar = pd.to_numeric(df["z_ar"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    # 1) Barroso-Santa-Clara downside-vol scaling (active ONLY when vol exceeds target)
    w_vol = np.clip(tgt_dvol / np.maximum(dvol, 1e-4), w_min, 1.0) if use_down_vol else np.ones(n)

    # 2) Breadth Momentum-Crash Gate (Table 1B: t = +4.11)
    #    No penalty when breadth >= b_lvl; linear stress ramp below b_lvl
    b_stress = np.clip((b_lvl - br) / 0.25, 0.0, 1.0) if use_breadth else np.zeros(n)

    # 3) Amihud Liquidity-Masking Breakdown Penalty (Table 1B: t = -2.33 / +2.29)
    #    Activates asymmetrically ONLY when breadth is already weak (br < b_lvl + 0.05)
    weak_gate = (br < (b_lvl + 0.05)).astype(float) if use_breadth else np.ones(n)
    a_stress = weak_gate * np.clip((za - a_z) / 2.0, 0.0, 1.0) if use_amihud else np.zeros(n)

    # Composite Crash Severity in [0, 1] -> raw Momentum equity scale
    crash_pen = np.clip(0.40 * b_stress + 0.35 * a_stress, 0.0, 0.65)
    raw_scale = np.clip(w_vol * (1.0 - crash_pen), w_min, 1.0)

    # 4) Contrarian Capitulation Re-entry Override (Table 1B: z_ar t = +2.27 on Fwd21D Return)
    #    When systemic correlation spikes into capitulation AND 5-day breadth turns upward,
    #    do NOT stay pinned in cash — release defensive brake toward 1.0!
    if use_ar_rebound:
        cap_rebound = (zar >= ar_cap_z) & (br_5d_chg > 0.0)
        raw_scale = np.where(cap_rebound, np.maximum(raw_scale, 0.85), raw_scale)

    # Weekly ISO evaluation + drift buffer to keep cash/FIFO turnover minimal
    iso_wk = df.index.isocalendar().week.to_numpy(dtype=int)
    is_wk_end = np.zeros(n, dtype=bool)
    is_wk_end[:-1] = iso_wk[:-1] != iso_wk[1:]
    is_wk_end[-1] = True

    w_exec = np.ones(n, dtype=float)
    curr = 1.0
    for t in range(n):
        if is_wk_end[t]:
            # Snap cleanly back to 1.0 whenever stress fully clears
            if raw_scale[t] >= 0.95 and curr < 1.0:
                curr = 1.0
            elif abs(raw_scale[t] - curr) >= buf:
                curr = float(raw_scale[t])
        w_exec[t] = curr

    df["crash_severity"] = crash_pen
    df["w_scale_raw"] = raw_scale
    df["w_scale"] = w_exec
    return df
