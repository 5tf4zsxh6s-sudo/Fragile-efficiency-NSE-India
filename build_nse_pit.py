from __future__ import annotations

import argparse
import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

UDIFF_CUTOFF = pd.Timestamp("2024-07-08")
FULL_BHAV_START = pd.Timestamp("2019-10-01")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/all-reports",
}


def _fetch_bytes(session: requests.Session, url: str) -> bytes | None:
    for attempt in range(3):
        try:
            r = session.get(url, timeout=15)
            if r.status_code == 200 and len(r.content) > 200:
                return r.content
            if r.status_code == 404:
                return None
        except Exception:
            pass
        time.sleep(0.4 * (attempt + 1))
    return None


def _fetch_mto_deliv(session: requests.Session, ddmmyyyy: str) -> dict[str, float]:
    raw = _fetch_bytes(session, f"https://nsearchives.nseindia.com/archives/equities/mto/MTO_{ddmmyyyy}.DAT")
    if not raw:
        return {}
    lines = raw.decode("utf-8", errors="ignore").splitlines()
    rows = [ln.split(",") for ln in lines if ln.startswith("20,")]
    if not rows:
        return {}
    mto = pd.DataFrame(rows)
    mto = mto[mto[3].astype(str).str.strip() == "EQ"]
    return dict(zip(mto[2].astype(str).str.strip(), pd.to_numeric(mto[6], errors="coerce")))


def download_single_day(dt: pd.Timestamp, cache_dir: Path) -> str:
    fpath = cache_dir / f"{dt.strftime('%Y-%m-%d')}.parquet"
    if fpath.exists():
        return "cached"

    s = requests.Session()
    s.headers.update(HEADERS)
    ddmmyyyy = dt.strftime("%d%m%Y")
    yyyymmdd = dt.strftime("%Y%m%d")
    df = None

    # 1) Oct 2019 - Present: sec_bhavdata_full (OHLCV + DELIV_PER in a single CSV)
    if dt >= FULL_BHAV_START:
        raw = _fetch_bytes(s, f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{ddmmyyyy}.csv")
        if raw:
            try:
                tmp = pd.read_csv(io.BytesIO(raw))
                tmp.columns = [c.strip() for c in tmp.columns]
                tmp = tmp[tmp["SERIES"].astype(str).str.strip() == "EQ"].copy()
                if not tmp.empty:
                    open_p = pd.to_numeric(tmp["OPEN_PRICE"], errors="coerce")
                    close_p = pd.to_numeric(tmp["CLOSE_PRICE"], errors="coerce")
                    prev_p = pd.to_numeric(tmp["PREV_CLOSE"], errors="coerce")
                    if "TURNOVER_LACS" in tmp.columns:
                        tv_cr = pd.to_numeric(tmp["TURNOVER_LACS"], errors="coerce") / 100.0
                    else:
                        vol = pd.to_numeric(tmp["TTL_TRD_QNTY"], errors="coerce")
                        tv_cr = (close_p * vol) / 1e7
                    df = pd.DataFrame({
                        "date": dt,
                        "symbol": tmp["SYMBOL"].astype(str).str.strip(),
                        "open": open_p,
                        "close": close_p,
                        "prev_close": prev_p,
                        "traded_val_cr": tv_cr,
                        "deliv_per": pd.to_numeric(tmp.get("DELIV_PER", np.nan), errors="coerce"),
                    })
            except Exception:
                df = None

    # 2) Post-July 2024 fallback: UDiFF Bhavcopy + MTO Delivery %
    if df is None and dt >= UDIFF_CUTOFF:
        raw = _fetch_bytes(s, f"https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{yyyymmdd}_F_0000.csv.zip")
        if raw:
            try:
                with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                    tmp = pd.read_csv(zf.open(zf.namelist()[0]))
                tmp = tmp[tmp["SctySrs"].astype(str).str.strip() == "EQ"].copy()
                dmap = _fetch_mto_deliv(s, ddmmyyyy)
                df = pd.DataFrame({
                    "date": dt,
                    "symbol": tmp["TckrSymb"].astype(str).str.strip(),
                    "open": pd.to_numeric(tmp["OpnPric"], errors="coerce"),
                    "close": pd.to_numeric(tmp["ClsPric"], errors="coerce"),
                    "prev_close": pd.to_numeric(tmp["PrvsClsgPric"], errors="coerce"),
                    "traded_val_cr": pd.to_numeric(tmp["TtlTrfVal"], errors="coerce") / 1e7,
                    "deliv_per": tmp["TckrSymb"].astype(str).str.strip().map(dmap),
                })
            except Exception:
                df = None

    # 3) Pre-Oct 2019: Legacy cmDDMMMYYYYbhav.csv.zip + MTO Delivery %
    if df is None and dt < FULL_BHAV_START:
        mon, dd, yyyy = dt.strftime("%b").upper(), dt.strftime("%d"), dt.strftime("%Y")
        raw = _fetch_bytes(s, f"https://nsearchives.nseindia.com/content/historical/EQUITIES/{yyyy}/{mon}/cm{dd}{mon}{yyyy}bhav.csv.zip")
        if raw:
            try:
                with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                    tmp = pd.read_csv(zf.open(zf.namelist()[0]))
                tmp = tmp[tmp["SERIES"].astype(str).str.strip() == "EQ"].copy()
                dmap = _fetch_mto_deliv(s, ddmmyyyy)
                df = pd.DataFrame({
                    "date": dt,
                    "symbol": tmp["SYMBOL"].astype(str).str.strip(),
                    "open": pd.to_numeric(tmp["OPEN"], errors="coerce"),
                    "close": pd.to_numeric(tmp["CLOSE"], errors="coerce"),
                    "prev_close": pd.to_numeric(tmp["PREVCLOSE"], errors="coerce"),
                    "traded_val_cr": pd.to_numeric(tmp["TOTTRDVAL"], errors="coerce") / 1e7,
                    "deliv_per": tmp["SYMBOL"].astype(str).str.strip().map(dmap),
                })
            except Exception:
                df = None

    if df is not None and not df.empty:
        df.to_parquet(fpath, index=False)
        return "downloaded"
    return "holiday_or_missing"


def build_zero_survivorship_parquets(
    start_date: str,
    end_date: str,
    cache_dir: Path,
    out_dir: Path,
    max_workers: int = 6,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    dates = pd.bdate_range(start_date, end_date)
    counts = {"downloaded": 0, "cached": 0, "holiday_or_missing": 0}
    print(f"Downloading NSE Cash Bhavcopies + DELIV_PER ({start_date} -> {end_date}, {len(dates)} weekdays)...")

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(download_single_day, dt, cache_dir): dt for dt in dates}
        for i, fut in enumerate(as_completed(futs), 1):
            counts[fut.result()] += 1
            if i % 300 == 0 or i == len(dates):
                print(f"  Progress: {i}/{len(dates)} | {counts}")

    files = sorted(cache_dir.glob("*.parquet"))
    if len(files) < 500:
        raise RuntimeError(f"Only {len(files)} trading days cached. Check network connectivity.")

    print(f"\nMerging {len(files)} NSE trading days into Point-in-Time zero-survivorship matrices...")
    panel = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    panel = panel.sort_values(["date", "symbol"]).drop_duplicates(["date", "symbol"])

    # Safe division & split-ex-date splicing (preserves genuine intraday collapses like Yes Bank)
    prev_c = panel["prev_close"].replace(0.0, np.nan)
    open_p = panel["open"].replace(0.0, np.nan)
    raw_ret = panel["close"] / prev_c - 1.0
    overnight = open_p / prev_c - 1.0
    intraday = panel["close"] / open_p - 1.0
    is_split = (overnight < -0.35) & (intraday.abs() < 0.15)
    panel["ret"] = np.where(is_split, intraday, raw_ret).clip(-0.40, 0.40)

    ret_w = panel.pivot(index="date", columns="symbol", values="ret")
    val_w = panel.pivot(index="date", columns="symbol", values="traded_val_cr")
    deliv_w = panel.pivot(index="date", columns="symbol", values="deliv_per")
    adj_close_w = (1.0 + ret_w.fillna(0.0)).cumprod().where(ret_w.notna()) * 100.0

    # Semi-annual March & September point-in-time reconstitution (trailing 126D median traded value)
    idx = ret_w.index
    rebal_mask = idx.month.isin([3, 9]) & (idx.to_series().dt.month.diff(-1).fillna(-1) != 0)
    rebal_dates = idx[rebal_mask]

    audit_names = ["DHFL", "YESBANK", "RELCAPITAL", "JETAIRWAYS", "PCJEWELLER", "IDEA", "IBULHSGFIN", "RCOM"]
    tiers = {"nifty50": (0, 50), "midcap150": (100, 250), "smallcap250": (250, 500)}

    print("\n================ ZERO-SURVIVORSHIP AUDIT RECEIPT ================")
    for name, (r0, r1) in tiers.items():
        member = pd.DataFrame(False, index=idx, columns=ret_w.columns)
        for i, rdt in enumerate(rebal_dates):
            loc = idx.get_loc(rdt)
            if loc < 60:
                continue
            win = val_w.iloc[max(0, loc - 126) : loc + 1]
            score = win.median(axis=0).where(win.notna().mean(axis=0) >= 0.80).dropna()
            ranked = score.sort_values(ascending=False).index[r0:r1]
            next_loc = idx.get_loc(rebal_dates[i + 1]) + 1 if i + 1 < len(rebal_dates) else len(idx)
            if loc + 1 < len(idx):
                member.iloc[loc + 1 : next_loc, member.columns.get_indexer(ranked)] = True

        # Start panel after first valid reconstitution date
        first_valid = member.any(axis=1).idxmax()
        member = member.loc[first_valid:]
        ever_in = member.any(axis=0)
        m_sub = member.loc[:, ever_in]

        adj_close_w.loc[first_valid:, ever_in].where(m_sub).to_parquet(out_dir / f"{name}_close.parquet")
        ret_w.loc[first_valid:, ever_in].where(m_sub).to_parquet(out_dir / f"{name}_ret.parquet")
        val_w.loc[first_valid:, ever_in].where(m_sub).to_parquet(out_dir / f"{name}_val_cr.parquet")
        deliv_w.loc[first_valid:, ever_in].where(m_sub).to_parquet(out_dir / f"{name}_deliv_per.parquet")

        found_dead = [s for s in audit_names if s in m_sub.columns]
        deliv_cov = deliv_w.loc[first_valid:, ever_in].where(m_sub).notna().sum().sum() / max(1, m_sub.sum().sum())
        print(
            f"  {name:11s} | {len(m_sub)} days ({m_sub.index.min().date()} -> {m_sub.index.max().date()}) | "
            f"{int(ever_in.sum()):3d} unique historical stocks | DELIV_PER cov: {deliv_cov*100:.1f}% | "
            f"Ejected/Distressed present: {found_dead}"
        )

    # Save market controls aligned to 2015-present
    ctrl = yf.download(
        ["^INDIAVIX", "^NSEI", "NIFTYBEES.NS", "MID150BEES.NS"],
        start=start_date, end=end_date, auto_adjust=True, progress=False, group_by="column",
    )["Close"].rename(columns={
        "^INDIAVIX": "INDIA_VIX",
        "^NSEI": "NIFTY50_IDX",
        "NIFTYBEES.NS": "NIFTYBEES",
        "MID150BEES.NS": "MID150BEES",
    })
    ctrl.to_parquet(out_dir / "market_controls.parquet")
    print(f"\nSaved all zero-survivorship PIT files & controls to: {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default=datetime.today().strftime("%Y-%m-%d"))
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    build_zero_survivorship_parquets(
        start_date=args.start,
        end_date=args.end,
        cache_dir=Path(args.cache_dir),
        out_dir=Path(args.out_dir),
        max_workers=args.workers,
    )
