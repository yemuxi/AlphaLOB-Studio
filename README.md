<div align="center">

<img src="assets/hero_banner.svg" alt="AlphaLOB-Studio Hero Banner" width="100%" />

<p align="center">
  <a href="https://github.com/yemuxi/AlphaLOB-Studio/actions/workflows/ci.yml"><img src="https://github.com/yemuxi/AlphaLOB-Studio/actions/workflows/ci.yml/badge.svg" alt="CI Status" /></a>
  <a href="#quickstart"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat&logo=python&logoColor=white" alt="Python 3.11+" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-10B981?style=flat" alt="License: MIT" /></a>
  <a href="#architecture"><img src="https://img.shields.io/badge/Stack-Polars%20%7C%20PyTorch%20CUDA%20%7C%20CVXPY%20%7C%20Numba-0EA5E9?style=flat" alt="Tech Stack" /></a>
  <a href="#metrics-provenance-table"><img src="https://img.shields.io/badge/Provenance-Zero%20Hardcoded%20Metrics-8B5CF6?style=flat" alt="Zero Hardcoded Metrics" /></a>
</p>

<p align="center">🌐 <b>English</b> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a></p>

<p align="center">
  <b><a href="#why--how--impact">Why · How · Impact</a></b> &nbsp;·&nbsp;
  <b><a href="#verified-results-showcase">Verified Results</a></b> &nbsp;·&nbsp;
  <b><a href="#dual-track-engineering">Dual-Track Design</a></b> &nbsp;·&nbsp;
  <b><a href="#architecture">Architecture</a></b> &nbsp;·&nbsp;
  <b><a href="#quickstart">Quickstart</a></b> &nbsp;·&nbsp;
  <b><a href="#metrics-provenance-table">Provenance</a></b> &nbsp;·&nbsp;
  <b><a href="docs/design.md">Design Doc</a></b>
</p>

</div>

---

## Why · How · Impact

> **AlphaLOB-Studio** is a pure-Python, high-performance quantitative research (QR) and quantitative development (QD) platform that unifies **CSI 800 multi-frequency alpha mining and CVXPY convex portfolio optimization** with a **Numba `@njit` L2 limit order book matching engine and reinforcement-learning optimal execution**—all governed by strict zero look-ahead causality, a mechanically enforced single-read test-period lock, and end-to-end metric provenance.

<div align="center">
  <img src="assets/why_and_architecture.svg" alt="Why We Built It, How We Engineered It, and Verified Impact" width="100%" />
</div>

---

## Verified Results Showcase

> All numbers below are **dynamically rendered from `reports/` artifacts** via `scripts/render_readme_visuals.py` — **zero hardcoded metrics** exist in source code, dashboard pages, or this README. Crypto L2 benchmarks and execution evaluations explicitly carry `simulated=true` (`calibrated on real Binance trades and bookDepth`), and Barra attribution uses self-constructed CNE-like style factors.

<div align="center">
  <img src="assets/results_showcase.svg" alt="AlphaLOB-Studio Verified Research and Execution Showcase" width="100%" />
</div>

---

## Dual-Track Engineering

<table>
  <tr>
    <th width="50%" align="left">Track 1 · A-Share Alpha Mining &amp; Convex Portfolio</th>
    <th width="50%" align="left">Track 2 · Crypto L2 LOB Engine &amp; RL Execution (<code>simulated=true</code>)</th>
  </tr>
  <tr>
    <td valign="top">
      <ul>
        <li><b>Point-in-Time Universe &amp; Causal ETL</b>: BaoStock daily/5-min OHLCV + historical CSI 300 / CSI 500 PIT constituents via backward <code>join_asof</code>, strictly causal backward <code>adj_factor</code>, board-aware limit/suspension flags, and AKShare daily cross-checks.</li>
        <li><b>AlphaGen RL Mining + Multiple Testing</b>: 17 perturbation-verified daily factors + 42 causal PyTorch operators + grammar-constrained RPN PPO mining with orthogonal deduplication (<code>max_corr &lt;= 0.70</code>), Holm-Bonferroni, and Deflated Sharpe Ratio (DSR).</li>
        <li><b>Purged Walk-Forward &amp; Memory-Optimized GRU</b>: Zero-overlap purge+embargo splits across <code>Ridge</code>, <code>LightGBM</code>, and 2D <code>flat_x</code> causal CUDA <code>GRU</code> combined via validation-only IC-weighted ensemble.</li>
        <li><b>Weekly CVXPY Enhanced Index &amp; CNE Attribution</b>: Exact conic <code>power(1.5)</code> market-impact optimization, 5-day weekly rebalance, 2023 validation-only <code>kappa</code> grid search, realistic <code>T+1</code>/limit/5%-liquidity-cap backtester, and self-constructed CNE-like Barra style attribution.</li>
      </ul>
    </td>
    <td valign="top">
      <ul>
        <li><b>Real Binance Calibration (Train Only)</b>: Uses real Binance Futures <code>BTCUSDT</code> <code>aggTrades</code> and <code>bookDepth</code> strictly split into train (<code>2024-12-01..2024-12-07</code>) and locked test (<code>2024-12-08..2024-12-10</code>).</li>
        <li><b>Honest Hybrid L2 Simulator (<code>simulated=true</code>)</b>: Replays real Binance market trades verbatim while simulating limit adds/cancellations calibrated on empirical depth decay and signed-volume impact (<code>simulated, calibrated on Binance trades and bookDepth</code>).</li>
        <li><b>Bit-Exact Numba <code>@njit</code> LOB Engine</b>: Flat-array order book with zero Python dicts inside <code>@njit</code>, verified bit-exact against a pure-Python reference, supporting Risk-Averse, Proportional, and Prob-Power (<code>hftbacktest</code>-style) queue models + bidirectional feed/order latency.</li>
        <li><b>Optimal Execution &amp; Paired Bootstrap</b>: Head-to-head paired evaluation of <code>TWAP</code>, train-fitted <code>VWAP</code>, closed-form <code>Almgren-Chriss</code>, and <code>PPOExecutionAgent</code> with anti-gaming IS and 95% paired bootstrap confidence intervals.</li>
      </ul>
    </td>
  </tr>
</table>

---

## Architecture

```mermaid
flowchart LR
    subgraph TrackA["Track 1: A-Share Alpha & Weekly Portfolio"]
        A1["BaoStock Daily & 5-Min\n+ PIT CSI 800 Constituents"] --> A2["Causal Polars ETL\n(adj_factor, limits, suspension)"]
        A2 --> A3["17 Registered Factors\n+ 5-Min Intraday\n+ AlphaGen PPO Mining"]
        A3 --> A4["Purged Walk-Forward\nRidge / LightGBM / 2D-flat CUDA GRU\n+ Val-IC Ensemble"]
        A4 --> A5["Val-Only kappa Grid Search\n-> Weekly CVXPY Enhanced Index\n(power-1.5 cone, neutral)"]
        A5 --> A6["Event Backtest (T+1, 30bps)\n+ CNE-Like Barra Attribution"]
    end

    subgraph TrackB["Track 2: Crypto L2 Matching & Execution (Simulated L2)"]
        B1["Real Binance aggTrades\n+ bookDepth (Train Only)"] --> B2["Calibrated Hybrid L2 Sim\n(simulated=true)"]
        B2 --> B3["Numba @njit LOB Engine\n(3 Queue Models + Latency)"]
        B3 --> B4["Optimal Execution\nTWAP / VWAP / A-C / PPO RL"]
        B4 --> B5["Paired IS & Bootstrap CI\n+ Latency/Queue Sweeps"]
    end

    A6 --> M["scripts/make_metrics.py\n-> reports/metrics.json"]
    B5 --> M
    M --> V["scripts/render_readme_visuals.py\n-> assets/*.svg"]
    M --> D["Read-Only Streamlit Dashboard\n& Resume Renderer"]
```

---

## Quickstart

<details open>
<summary><b>1. Full CSI 800 End-to-End Reproduction (Recommended · <code>--profile full</code>)</b></summary>

```powershell
# 1. Setup isolated virtualenv (Windows PowerShell 5.1)
.\scripts\setup_env.ps1

# 2. Download real A-Share (CSI 300 + CSI 500) & Binance Futures BTCUSDT data (resumable)
.venv\Scripts\python scripts\download_ashare.py --profile full
.venv\Scripts\python scripts\download_crypto.py

# 3. Train, mine factors, run Purged WF & 2023 val-only kappa grid search (strictly allow_test=False)
.venv\Scripts\python scripts\run_pipeline.py --profile full --seed 42
# Optional: reuse an already-mined frozen train/val factor pool (guard checks test_ic is None)
# .venv\Scripts\python scripts\run_pipeline.py --profile full --seed 42 --reuse-factor-pool

# 4. Single-pass frozen out-of-sample evaluation on locked test splits
.venv\Scripts\python scripts\final_eval.py --profile full --seed 42

# 5. Run isolated Polars-vs-Pandas & Numba-vs-Python benchmarks
.venv\Scripts\python benchmarks\bench_polars_vs_pandas.py
.venv\Scripts\python benchmarks\bench_numba_vs_python.py

# 6. Aggregate & verify single-source-of-truth metrics + resume templates + animated README SVGs
.venv\Scripts\python scripts\make_metrics.py --check --render-resume resume_final.md
.venv\Scripts\python scripts\render_readme_visuals.py

# 7. Launch read-only Streamlit research dashboard
.venv\Scripts\streamlit run dashboard\app.py
```

</details>

<details>
<summary><b>2. Fast Synthetic Smoke Run &amp; Verification Suite (<code>--profile mvp --fast-smoke</code>)</b></summary>

```powershell
# Fast end-to-end synthetic smoke test (no large downloads required; emits provisional=true)
.venv\Scripts\python scripts\run_pipeline.py --profile mvp --fast-smoke --seed 42
.venv\Scripts\python scripts\final_eval.py --profile mvp --fast-smoke --seed 42

# Run full unit, look-ahead perturbation, anti-test-leakage, and Wave 1-4 acceptance suites
.venv\Scripts\python -m pytest -q
```

</details>

---

## Metrics Provenance Table

All headline figures are produced exclusively by `scripts/make_metrics.py` into `reports/metrics.json` as `MetricProvenance` records (`value`, `source_file`, `git_commit`, `config_hash`, `data_range`, `n_trials`, `provisional`, `simulated`) and visualized by `scripts/render_readme_visuals.py`.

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

## Governance, Validation Discipline &amp; Disclosures

<details>
<summary><b>Validation-Only Governance &amp; Anti-Leakage Architecture</b></summary>

- **Test-Period Single-Read Lock**: All data loaders, splitters, mining evaluators, and execution suites default to `allow_test=False` and raise `PermissionError` on test-split access. `tests/test_no_test_leak.py` statically audits every `.py` file via AST to prove `allow_test=True` appears **exclusively** in `scripts/final_eval.py`.
- **Automated Future-Data Perturbation Gate**: Every registered factor in `alphalob/factors/` declares its `lookback` and passes `tests/lookahead/test_perturbation.py`, verifying that arbitrary perturbations to dates `> t` leave all historical outputs at `<= t` bit-for-bit identical.
- **Validation-Only `kappa` Freezing**: Turnover penalty `kappa` in CVXPY is selected strictly on the 2023 validation split (`reports/val_kappa_search.json`, maximizing net validation IR under weekly 5-day rebalance) and frozen into `artifacts/models_bundle.pkl` before `scripts/final_eval.py` reads the locked test split once.
- **Full Technical Specification & Audit**: See [docs/design.md](docs/design.md) ([Simplified Chinese](docs/design.zh-CN.md)) for mathematical formulations, memory-optimized 2D `flat_x` GRU windowing, conic optimization details, and queue-position mechanics, and inspect [reports/metrics.json](reports/metrics.json) and [reports/audit.md](reports/audit.md) for machine-verified provenance and read-only audit records.

</details>

<details open>
<summary><b>Limitations &amp; Transparency Disclosures</b></summary>

- **Simulated L2 Order Book (`simulated: true`)**: Public Binance Vision archives publish `aggTrades` and coarse `bookDepth` snapshots rather than raw exchange order-by-order ITCH feeds. Every L2 matching benchmark and optimal execution result explicitly carries `simulated: true` (`"simulated, calibrated on Binance trades and bookDepth"`).
- **MVP vs. Full Scope (`provisional` flag)**: Small-sample `--profile mvp` runs carry `provisional: true` to distinguish local smoke/MVP results from full CSI 800 `--profile full` runs (`provisional: false`).
- **Self-Constructed CNE-Like Style Attribution**: Barra-style active return attribution uses self-constructed CNE-like style factors (`size`, `momentum`, `volatility`, `liquidity`, `value_bp`) rather than commercial MSCI Barra risk files.
- **Honest Memory &amp; OOS Reporting**: Polars multi-threaded execution trades higher peak RSS buffer memory for faster wall-clock speed; peak RSS deltas are reported sign-accurately without obscuring memory trade-offs. Weak or negative out-of-sample results are reported verbatim without OOS re-tuning.

</details>
