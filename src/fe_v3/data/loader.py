from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

PIT_DIR = Path(r"/content/drive/MyDrive/fragile_efficiency_nse_cache/processed_nse_pit")

def load_config(path: str | Path = "configs/v3.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def sanitize_etf_against_proxy(
    etf_ret: pd.Series, proxy_ret: pd.Series, max_tracking_diff: float = 0.08
) -> pd.Series:
    aligned_proxy = proxy_ret.reindex(etf_ret.index)
    is_glitch = (etf_ret - aligned_proxy).abs() > max_tracking_diff
    return etf_ret.mask(is_glitch, np.nan).combine_first(aligned_proxy)

def load_all_data(cfg: dict) -> dict:
    universes = {}
    for name in ["nifty50", "midcap150", "smallcap250"]:
        close = pd.read_parquet(PIT_DIR / f"{name}_close.parquet")
        ret = pd.read_parquet(PIT_DIR / f"{name}_ret.parquet")
        val = pd.read_parquet(PIT_DIR / f"{name}_val_cr.parquet")
        deliv = pd.read_parquet(PIT_DIR / f"{name}_deliv_per.parquet")
        universes[name] = {
            "close": close,
            "ret": ret,
            "traded_val_cr": val,
            "deliv_per": deliv,
        }
        print(f"  [ZERO-SURVIVORSHIP PIT] {name:11s}: {close.shape[0]} days x {close.shape[1]} historical stocks")
    controls = pd.read_parquet(PIT_DIR / "market_controls.parquet")
    return {"universes": universes, "controls": controls}
