# Fragile Efficiency, Liquidity Masking, and the Post-Tax Limits of Volatility Timing in Emerging Equities

**Survivorship-Free Evidence from NSE India (2015–2026)**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests: Zero Look-Ahead](https://img.shields.io/badge/look--ahead%20audit-bit--for--bit%20verified-brightgreen.svg)](tests/test_v3_integrity.py)

📄 **[Read the Full Research Manuscript (PDF)](Paper/Fragile_Efficiency_NSE_2015_2026.pdf)**

---

## Overview

This repository contains the complete data reconstruction pipeline, econometric validation suite, FY 2026–27 Indian FIFO tax-lot engine, and manuscript for an 11-year (**2015–2026**, **2,984 active trading days**) survivorship-free empirical study of the **National Stock Exchange of India (NSE)**.

Rather than relying on backward-projected current index constituents, the codebase reconstructs three semi-annually reconstituted **Liquidity-Ranked Point-in-Time (PIT)** equity tiers directly from official daily NSE Cash Market Bhavcopy archives and Market-Wide Deliverable Quantity files (`DELIV_PER`):

- **Large-50 PIT (Ranks 1–50):** 2,984 trading days × **168** unique historical stocks
- **Mid-150 PIT (Ranks 101–250):** 2,984 trading days × **599** unique historical stocks
- **Small-250 PIT (Ranks 251–500):** 2,984 trading days × **1,169** unique historical stocks

Every signal, Bayesian state-space filter, portfolio weight, and tax lot is verified bit-for-bit free of look-ahead bias (`rtol = 1e-12`, `atol = 1e-12`) via automated perturbation unit tests.

---

## Headline Empirical Findings

1. **Same-Source Quantification of Indian Survivorship & Reconstitution Bias:**
   Projecting official 2026 NSE constituents backward onto the identical 2016–2026 Bhavcopy price panel (equal-weighted) overstates annualized buy-and-hold CAGR by **+9.08%/yr** relative to the actual historical Nifty 50 index (`20.58%` vs. `11.50%`), **+8.51%/yr** in Mid-150 (`23.02%` vs. `14.51%`, concealing `16.97` percentage points of drawdown), and **+11.56%/yr** in Small-250 (`26.37%` vs. `14.81%`), while manufacturing phantom cross-sectional timing signals (`t = +2.79` for breadth; `t = -2.89` for Amihud illiquidity) that evaporate (`t = +0.80` and `-1.01`) once ejected losers are restored.
2. **Monotonic Asymmetric Fragile Efficiency & Liquidity Masking ($N = 2,924$):**
   Up-market dispersion curvature ($\gamma_2$) is absent in Large-50 PIT (`0.900`, $t = 0.99$) but strongly positive (anti-herding) in Mid-150 (`+5.461`, $t = 6.11$) and Small-250 (`+5.526`, $t = 7.88$). Asymmetric panic herding during downturns ($\gamma_3$) deepens monotonically from Large-50 (`-2.077`, $t = -3.96$) $\to$ Mid-150 (`-4.164`, $t = -6.05$) $\to$ Small-250 (`-4.646`, $t = -8.25$), while liquidity masking ($\gamma_4 > 0$) is significant across all tiers and peaks in Small-250 (`+0.773`, $t = 4.59$, $p < 0.0001$).
3. **Why Macro Volatility Timing Fails After Indian FIFO Taxes:**
   Although NSE institutional delivery selling (`z_deliv_sell`, $t = 2.75$), Amihud illiquidity ($t = 2.71$), and downside semi-volatility ($t = 2.66$) strongly forecast 21-day forward downside risk, systemic stress spikes mean-revert positively over the following month ($t = +1.81$). Under prospective FY 2026–27 Indian FIFO taxes (`20.8%` STCG / `13.0%` LTCG above INR 1.25 Lakh), Moreira & Muir (2017) volatility timing significantly destroys wealth on Mid-150 PIT (`8.83%` vs. `14.51%` CAGR, Ledoit–Wolf $p = 0.0499$; `-2.99%` strict OOS 2024–2026, $p = 0.0113$).
4. **The Indian Illiquidity Fragility Discount & Cross-Sectional Dispersion Capture:**
   On zero-survivorship NSE data (2016–2026), cross-sectional Momentum (`WML`) earns **+19.11%/yr** (Sharpe `1.725`), whereas Illiquidity (`LIQ`) earns **-4.22%/yr** (Sharpe `-0.420`). Staying 100% invested in rank-buffered cross-sectional strategies monetizes this structure cleanly in **Small-250 PIT** after Indian FIFO taxes (passing CPCV with **PBO = 0.40**, median OOS Sharpe `0.712`, and remaining net value-additive up to INR 150–300 Cr under square-root market-impact constraints, with INR 1–50 Cr as the clean short-horizon execution zone).

---

## Summary Results (Zero-Survivorship Small-250 PIT, After-Tax FIFO)

| Specification (Small-250 PIT, FY-Netted FIFO) | Full CAGR (Post-Liq) | Full Vol | Full Sharpe (LW *p*) | Full MaxDD | Turnover | OOS 2024–26 CAGR | OOS Sharpe | OOS MaxDD | OOS ΔCER |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Buy & Hold Small-250 PIT** | 14.81% (13.69%) | 19.35% | 0.510 (1.000) | -66.72% | 0.00x | 6.97% | 0.145 | -24.45% | 0.0 bps |
| **Pure DownVol Mom (1M)** | **18.53% (18.35%)** | 17.09% | **0.740** (0.134) | -47.05% | 2.28x | 11.33% | 0.362 | -21.72% | +393.5 bps |
| **v4.0 Fragility-Filtered (1M)** | 15.34% (15.19%) | 14.25% | 0.665 (0.386) | -45.67% | 2.02x | 9.39% | 0.291 | -18.99% | +210.0 bps |
| **v4.0 Fragility-Filtered (2M)** | 15.37% (15.15%) | **14.21%** | 0.668 (0.364) | **-44.84%** | **1.77x** | **11.94%** | **0.451** | **-16.40%** | **+440.9 bps** |

*Note: Two-sided Ledoit–Wolf Sharpe tests reflect 10-year finite-sample power ($p = 0.134\text{--}0.364$; 27-trial DSR $= 0.561$). Four-factor spanning regressions (`MKT_ex`, `SMB`, `LIQ`, `WML`) explain 81%–87% of variance, confirming clean `WML` and liquid-quality (`-LIQ`) factor capture.*

### Key Figures

**Figure 1 — Post-Tax Failure of Macro Cash Overlays on Mid-150 PIT (2016–2026)**
![Mid-150 PIT Macro Overlays vs Unscaled Momentum](results/figures/fig_v33_fragility_momentum.png)

**Figure 2 — Cross-Sectional Dispersion & Stock-Level Fragility Filtering on Small-250 PIT (2016–2026)**
![Small-250 PIT Cross-Sectional After-Tax Wealth](results/figures/fig_v4_smallcap_pit_aftertax.png)

---

## Repository Structure

```text
.
├── Paper/
│   └── Fragile_Efficiency_NSE_2015_2026.pdf   # Final 27-page research manuscript
├── build_nse_pit.py                           # Resumable NSE Bhavcopy + MTO DELIV_PER PIT builder
├── configs/
│   └── v3.yaml                                # Centralized signal, portfolio & FY 2026-27 tax config
├── pyproject.toml                             # Editable Python package definition (fe_v3)
├── results/
│   ├── figures/                               # 300-DPI publication charts
│   └── tables/                                # CSV and LaTeX (.tex) empirical tables
├── src/fe_v3/
│   ├── data/loader.py                         # Zero-survivorship PIT parquet loader & proxy hygiene
│   ├── econometrics/csad_study.py             # Asymmetric CSAD, liquidity masking & 21D HAC regressions
│   ├── signals/
│   │   ├── v3_engine.py                       # Scale-invariant Kalman CSAD, Gram PCA AR & DELIV_PER shocks
│   │   ├── cross_sectional.py                 # Rank-buffered cross-sectional momentum portfolios
│   │   └── causal_factor_timing.py            # Strictly causal expanding-window Ridge factor timing
│   ├── backtest/execution.py                  # Exact Indian FIFO lot engine (FY-end netting & Amihud slippage)
│   ├── validation/phd_suite.py                # Ledoit-Wolf, ΔCER, Henriksson-Merton, CPCV/PBO & DSR
│   ├── run_paper_pipeline.py                  # Reproduces Tables 1A, 1B, 2, 3, 4 & Figure 1
│   ├── run_v34_factor_timing.py               # Reproduces expanding-window factor timing & two-speed rotation
│   └── run_v4_phd_final.py                    # Reproduces v4.0, 4-factor spanning, capacity curve & Figure 2
└── tests/
    └── test_v3_integrity.py                   # 4 automated zero-look-ahead & tax-accounting unit tests
```

---

## Quickstart & Reproduction

### 1. Install Dependencies & Package
```bash
pip install numpy pandas pyarrow pyyaml scipy statsmodels scikit-learn matplotlib pytest requests yfinance
pip install -e .
```

### 2. Run Automated Zero-Look-Ahead & Tax Integrity Tests
```bash
pytest -v
```
*(Runs 4 integrity tests verifying bit-for-bit causality under future-data corruption, crash-preserving split sanitization, absence of terminal-day tax cliffs, and causal expanding-window Ridge updates.)*

### 3. Build the Zero-Survivorship NSE PIT Dataset (2015–2026)
Raw exchange archives are excluded from version control and reconstructed deterministically from official NSE archives:
```bash
python build_nse_pit.py \
  --start "2015-01-01" \
  --cache-dir "data/raw/nse_daily" \
  --out-dir "data/processed/nse_pit" \
  --workers 6
```
Before running the empirical pipelines locally, update `PIT_DIR` in `src/fe_v3/data/loader.py` to point to `data/processed/nse_pit`.

### 4. Reproduce All Empirical Tables & Figures
```bash
python -m fe_v3.run_paper_pipeline
python -m fe_v3.run_v34_factor_timing
python -m fe_v3.run_v4_phd_final
```

---

## Citation

If you use this codebase or dataset reconstruction methodology in your research, please cite:

```bibtex
@misc{lakshay2026fragile,
  author       = {Lakshay},
  title        = {Fragile Efficiency, Liquidity Masking, and the Post-Tax Limits of Volatility Timing in Emerging Equities: Survivorship-Free Evidence from NSE India (2015--2026)},
  year         = {2026},
  month        = {December},
  howpublished = {GitHub Working Paper Repository},
  url          = {https://github.com/5tf4zsxh6s-sudo/Fragile-efficiency-NSE-India}
}
```

## Contact & License

- **Author:** Lakshay ([lakshayl17@outlook.com](mailto:lakshayl17@outlook.com))
- **License:** Released under the [MIT License](LICENSE). This repository is for academic and empirical research purposes only and does not constitute investment or tax advice.
