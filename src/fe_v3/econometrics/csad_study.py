from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller

from fe_v3.signals.cross_sectional import compute_stock_factor_scores


def run_csad_econometric_table(
    universes: dict[str, dict[str, pd.DataFrame]],
    controls: pd.DataFrame,
    hac_lags: int = 5,
) -> pd.DataFrame:
    """Table 1A: Full-Sample Asymmetric CSAD + Liquidity Masking Regressions (HAC)."""
    rows = []
    for name, u in universes.items():
        ret = u["ret"].clip(-0.25, 0.25)
        val = u["traded_val_cr"]
        valid = ret.notna().sum(axis=1) >= 25
        ret, val = ret.loc[valid], val.reindex(ret.loc[valid].index)

        rm = ret.mean(axis=1)
        csad = ret.sub(rm, axis=0).abs().mean(axis=1)

        log_tv = np.log(val.sum(axis=1).replace(0.0, np.nan))
        liq_z = (log_tv - log_tv.rolling(252, min_periods=60).mean().shift(1)) / (
            log_tv.rolling(252, min_periods=60).std().shift(1)
        )

        df = pd.DataFrame({
            "csad": csad,
            "abs_rm": rm.abs(),
            "rm_sq": rm ** 2,
            "down_rm_sq": (rm < 0).astype(float) * (rm ** 2),
            "liq_rm_sq": liq_z * (rm ** 2),
        }).dropna()

        X = sm.add_constant(df[["abs_rm", "rm_sq", "down_rm_sq", "liq_rm_sq"]])
        res = sm.OLS(df["csad"], X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
        adf_p = adfuller(df["csad"].values, autolag="AIC")[1]

        rows.append({
            "Universe": name,
            "N_obs": int(res.nobs),
            "ADF_p": round(float(adf_p), 4),
            "g2_UpRm2": round(float(res.params["rm_sq"]), 3),
            "g2_t": round(float(res.tvalues["rm_sq"]), 2),
            "g3_DownRm2": round(float(res.params["down_rm_sq"]), 3),
            "g3_t": round(float(res.tvalues["down_rm_sq"]), 2),
            "g4_LiqMask": round(float(res.params["liq_rm_sq"]), 3),
            "g4_t": round(float(res.tvalues["liq_rm_sq"]), 2),
            "g4_p": round(float(res.pvalues["liq_rm_sq"]), 4),
            "Adj_R2": round(float(res.rsquared_adj), 4),
        })

    return pd.DataFrame(rows).set_index("Universe")


def run_predictive_hac_table(
    feats: pd.DataFrame,
    mid_u: dict[str, pd.DataFrame],
    cfg: dict,
    horizon: int = 21,
) -> pd.DataFrame:
    """Table 1B: Strictly Causal 21-Day Predictive Regressions (Newey-West HAC, maxlags=21)."""
    rm = feats["rm"]
    fwd_ret = (1.0 + rm).rolling(horizon).apply(np.prod, raw=True).shift(-horizon) - 1.0
    neg_sq = np.minimum(rm, 0.0) ** 2
    fwd_dvol = np.sqrt(neg_sq.rolling(horizon).mean().shift(-horizon) * 252.0)

    fac = compute_stock_factor_scores(mid_u["close"], mid_u["ret"], mid_u["traded_val_cr"], cfg)
    ret_c = mid_u["ret"].reindex(feats.index).clip(-0.25, 0.25)
    z_m = fac["z_mom_vol"].reindex(feats.index).shift(1)
    z_d = fac["z_defensive"].reindex(feats.index).shift(1)
    top_m = z_m.ge(z_m.quantile(0.80, axis=1), axis=0)
    top_d = z_d.ge(z_d.quantile(0.80, axis=1), axis=0)
    spread_daily = ret_c.where(top_m).mean(axis=1) - ret_c.where(top_d).mean(axis=1)
    fwd_spread = (1.0 + spread_daily).rolling(horizon).apply(np.prod, raw=True).shift(-horizon) - 1.0

    predictors = ["z_down_vol", "breadth_smooth", "z_amihud", "z_ar", "H_down_tstat", "z_deliv_sell"]
    targets = {
        "Fwd21D_Return": fwd_ret,
        "Fwd21D_DownVol": fwd_dvol,
        "Fwd21D_MomMinusDef": fwd_spread,
    }

    rows = []
    for pred in predictors:
        row = {"Predictor": pred}
        for t_name, y in targets.items():
            sub = pd.DataFrame({"y": y, "x": feats[pred]}).dropna()
            x_std = (sub["x"] - sub["x"].mean()) / max(sub["x"].std(), 1e-9)
            fit = sm.OLS(sub["y"], sm.add_constant(x_std)).fit(cov_type="HAC", cov_kwds={"maxlags": horizon})
            row[f"{t_name}_beta"] = round(float(fit.params.iloc[1]) * 100.0, 2)
            row[f"{t_name}_t"] = round(float(fit.tvalues.iloc[1]), 2)
        rows.append(row)

    return pd.DataFrame(rows).set_index("Predictor")
