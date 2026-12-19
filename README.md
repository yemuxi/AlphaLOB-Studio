# AlphaLOB-Studio — Multi-Level Alpha Mining & L2 Optimal Execution Platform

> **高性能多层级量价/订单簿 Alpha 挖掘与最优执行量化平台** — Pure-Python high-performance quantitative research (QR) and quantitative development (QD) platform unifying **A-Share multi-frequency alpha research & convex portfolio optimization** with a **Numba-accelerated L2 limit order book matching engine & RL optimal execution** suite.

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-blue)](#reproduction--testing)
[![Python](https://img.shields.io/badge/Python-3.11%2B-green)](#quickstart)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Stack](https://img.shields.io/badge/Stack-Polars%20%7C%20Numba%20%7C%20PyTorch%20%7C%20CVXPY-orange)](#architecture)

---

## Architecture

```mermaid
flowchart LR
    subgraph TrackA["Track 1: A-Share Alpha & Portfolio"]
        A1["BaoStock Daily & 5-Min\n+ PIT Constituents"] --> A2["Causal Polars ETL\n(adj_factor, limits, suspension)"]
        A2 --> A3["17 Registered Factors\n+ 5-Min Intraday\n+ AlphaGen PPO Mining"]
        A3 --> A4["Purged Walk-Forward\nRidge / LightGBM / CUDA GRU\n+ Val-IC Ensemble"]
        A4 --> A5["CVXPY Enhanced Index\n(power-1.5 impact, neutral)"]
        A5 --> A6["Event Backtest (T+1, 30bps)\n+ CNE Barra Attribution"]
    end

    subgraph TrackB["Track 2: Crypto L2 Matching & Execution (Simulated L2)"]
        B1["Real Binance aggTrades\n+ bookDepth (Train Only)"] --> B2["Calibrated Hybrid L2 Sim\n(simulated=true)"]
        B2 --> B3["Numba @njit LOB Engine\n(3 Queue Models + Latency)"]
        B3 --> B4["Optimal Execution\nTWAP / VWAP / A-C / PPO RL"]
        B4 --> B5["Paired IS & Bootstrap CI\n+ Latency/Queue Sweeps"]
    end

    A6 --> M["scripts/make_metrics.py\n-> reports/metrics.json"]
    B5 --> M
    M --> D["Read-Only Streamlit Dashboard\n& Resume Renderer"]
```

## Dual-Track Honest Design

1. **A-Share Research Track (`alphalob/data`, `factors`, `mining`, `models`, `portfolio`, `backtest`, `analytics`)**:
   - **Data**: Real BaoStock daily OHLCV, causal backward adjustment factors (`adj_factor`), historical CSI 300 / CSI 500 point-in-time (PIT) constituents, optional 5-minute intraday bars, and AKShare daily unadjusted close cross-checks.
   - **Research Pipeline**: 17 strictly causal registered daily factors (all verified via automated future-data perturbation tests in [test_perturbation.py](tests/lookahead/test_perturbation.py)), 42 GPU/CPU causal PyTorch operators, AlphaGen-style grammar-constrained PPO symbolic factor mining with orthogonal deduplication (`max_corr <= 0.70`) and Holm-Bonferroni / Deflated Sharpe Ratio (DSR) multiple-testing accounting, Purged Walk-Forward modeling (`Ridge`, `LightGBM`, CUDA `GRU`, validation-IC ensemble), CVXPY enhanced-index optimization (`power(1.5)` impact cone), and realistic A-share backtesting (next-day VWAP execution, `T+1`, board-aware limit-up/down, suspension, 5% daily amount cap, cost sensitivity sweep, and CNE-like Barra style attribution).
2. **Crypto L2 Matching & Optimal Execution Track (`alphalob/sim`, `engine`, `execution`)**:
   - **Data & Calibration**: Real Binance Futures `BTCUSDT` `aggTrades` and `bookDepth` strictly separated into train (`2024-12-01`..`2024-12-07`) and locked test (`2024-12-08`..`2024-12-10`) dates.
   - **Simulation Disclosure (`simulated: true`)**: Limit-order additions and cancellations are **simulated, calibrated on real Binance trades and bookDepth**, while market trades replay real Binance `aggTrades` verbatim.
   - **Matching Engine & Execution**: Bit-exact Numba `@njit` and pure-Python event-driven L2 matching engine supporting Risk-Averse, Proportional, and Prob-Power (`hftbacktest`-style) queue-position models with bidirectional uplink/downlink latency, paired evaluation of `TWAP`, `VWAP` (train-fitted profile only), closed-form `Almgren-Chriss`, and `PPOExecutionAgent` with 95% paired bootstrap confidence intervals.

---

## Quickstart

### 1. Environment Setup (Windows PowerShell 5.1)
```powershell
.\scripts\setup_env.ps1
```

### 2. Download Market Data (Resumable)
```powershell
.venv\Scripts\python scripts\download_ashare.py --profile mvp
.venv\Scripts\python scripts\download_crypto.py
```

### 3. Train & Validate (Strictly `allow_test=False`)
```powershell
.venv\Scripts\python scripts\run_pipeline.py --profile mvp --seed 42
```

### 4. Single-Pass Out-of-Sample Final Evaluation (Locked Test Split)
```powershell
.venv\Scripts\python scripts\final_eval.py --profile mvp --seed 42
```

### 5. Run Performance Benchmarks
```powershell
.venv\Scripts\python benchmarks\bench_polars_vs_pandas.py
.venv\Scripts\python benchmarks\bench_numba_vs_python.py
```

### 6. Aggregate & Verify Single-Source-of-Truth Metrics + Resume Copy
```powershell
.venv\Scripts\python scripts\make_metrics.py --check --render-resume resume_final.md
```

### 7. Launch Read-Only Research Dashboard
```powershell
.venv\Scripts\streamlit run dashboard\app.py
```

---

## Metrics Provenance Table (Zero Hardcoded Numbers)

All reported metrics are generated strictly by `scripts/make_metrics.py` into `reports/metrics.json` with `MetricProvenance` (`value`, `source_file`, `git_commit`, `config_hash`, `data_range`, `n_trials`, `provisional`, `simulated`).

| Metric Key (`reports/metrics.json`) | Source Artifact | Track | Simulated L2 |
|---|---|---|---|
| `bench.polars_vs_pandas.speedup_median` | `reports/bench_polars_vs_pandas.json` | Data / QR | `false` |
| `bench.polars_vs_pandas.peak_rss_reduction_pct` | `reports/bench_polars_vs_pandas.json` | Data / QR | `false` |
| `factor_pool.oos_mean_rankic` | `reports/factor_pool_summary.json` | A-Share RL Mining | `false` |
| `factor_pool.oos_icir` | `reports/factor_pool_summary.json` | A-Share RL Mining | `false` |
| `backtest.cost_bps_two_side` | `reports/backtest_summary.json` | A-Share Backtest | `false` |
| `backtest.oos_ann_excess` | `reports/backtest_summary.json` | A-Share Backtest | `false` |
| `backtest.oos_ir` | `reports/backtest_summary.json` | A-Share Backtest | `false` |
| `backtest.oos_max_dd` | `reports/backtest_summary.json` | A-Share Backtest | `false` |
| `bench.numba_vs_python.speedup` | `reports/bench_numba_vs_python.json` | Crypto L2 Engine | `true` |
| `bench.numba_vs_python.ticks_per_sec_wan` | `reports/bench_numba_vs_python.json` | Crypto L2 Engine | `true` |
| `execution.is_reduction_bps_vs_twap` | `reports/execution_summary.json` | Crypto L2 Execution | `true` |
| `execution.is_reduction_bps_vs_vwap` | `reports/execution_summary.json` | Crypto L2 Execution | `true` |

---

## Reproduction & Testing

Run the full unit, look-ahead perturbation, anti-test-leakage, and acceptance suites:

```powershell
.venv\Scripts\python -m pytest -q
```

Fast end-to-end synthetic smoke test of the full pipeline without large raw downloads:

```powershell
.venv\Scripts\python scripts\run_pipeline.py --profile mvp --fast-smoke
.venv\Scripts\python scripts\final_eval.py --profile mvp --fast-smoke
```

See [docs/design.md](docs/design.md) for detailed mathematical and systems architecture documentation.

---

## Limitations & Transparency Disclosures

- **Simulated L2 Order Book**: Public Binance Vision archives provide `aggTrades` and coarse `bookDepth` snapshots rather than raw exchange order-by-order ITCH feeds. All L2 matching benchmarks and optimal execution evaluations explicitly declare `simulated: true` (`"simulated, calibrated on Binance trades and bookDepth"`).
- **MVP Sample Scope (`provisional: true`)**: MVP runs use a reduced universe and update budget for local workstation reproducibility and carry `provisional: true` until promoted to `--profile full`.
- **Self-Constructed Style Attribution**: Barra-style attribution uses self-constructed CNE-like style factors (`size`, `momentum`, `volatility`, `liquidity`, `value_bp`) rather than commercial MSCI Barra risk files.
- **No OOS Cherry-Picking**: Test splits (`2024-01-01`..`2025-12-31` A-share and `2024-12-08`..`2024-12-10` Crypto) are mechanically locked behind `allow_test=False` and statically verified by `tests/test_no_test_leak.py`. Weak or negative out-of-sample results are reported verbatim.
