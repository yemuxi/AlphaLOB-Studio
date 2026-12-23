# AlphaLOB-Studio Technical Design Document

> 🌐 **English** | [简体中文](design.zh-CN.md) &nbsp;·&nbsp; [Back to README](../README.md)

This document summarizes the engineering invariants, mathematical formulations, and anti-cheating safeguards implemented across AlphaLOB-Studio.

---

## 1. Strict Causality & Zero Look-Ahead Architecture

1. **Causal Backward Adjustment (`adj_factor`)**:
   - Standard forward adjustment rescales historical prices whenever a future corporate action occurs, which violates perturbation invariance.
   - AlphaLOB-Studio normalizes `adj_factor` to `1.0` at each security's first observed trading day and multiplies forward (`adj_close_t = close_t * adj_factor_t`). Any modification to dates `> t` leaves all adjusted prices at `<= t` bit-for-bit identical.
2. **Point-in-Time (PIT) Constituents**:
   - `build_universe` expands semi-annual CSI 300 / CSI 500 constituent snapshots strictly via backward `join_asof(strategy="backward")` (`query_date <= date`), eliminating survivorship bias.
3. **Factor Registry & Automated Perturbation Gate**:
   - Every daily factor registered via `@register_factor(name, lookback=...)` is automatically tested by `tests/lookahead/test_perturbation.py`: future prices/volumes after cut-off date `t` are heavily perturbed, and every factor value at `<= t` must remain invariant.
   - `cross_sectional_normalize` computes per-date median, MAD winsorization (`k = 5.0`), and z-score standardization strictly within `over("date")`.
4. **Next-Day VWAP Label Alignment**:
   - Signals formed after close on day `t` execute at day `t + 1` VWAP (`adj_vwap_{t+1}`) and exit at day `t + 1 + horizon` VWAP (`adj_vwap_{t+1+horizon}`), matching the event-driven backtester's execution timing.

---

## 2. Purged Walk-Forward Validation & Multiple-Testing Control

1. **Purge + Embargo Separation (`alphalob/models/splits.py`)**:
   - Because each observation at trading-day index `i` carries a forward return label spanning `[i, i + horizon]`, any split boundary starting at `boundary_idx` retains only earlier observations satisfying:
     $$i + \text{horizon} + \text{embargo} < \text{boundary\_idx}$$
   - `verify_fold_zero_overlap` asserts strict chronological ordering, disjointness, zero label overlap, and embargo separation on every generated fold.
2. **Train-Only Preprocessing**:
   - `RidgeAlphaModel` (`StandardScaler` + median imputer) and `GRUAlphaModel` (per-feature median + z-score normalizer) fit exclusively on `train_dates` rows.
   - `ICWeightedEnsemble` learns non-negative normalized model weights strictly on `val` predictions (`max(val_ic, 0)` with equal-weight fallback).
3. **AlphaGen RL Factor Mining & Multiple-Testing Correction (`alphalob/mining/`)**:
   - Grammar-constrained Reverse Polish Notation (RPN) environment (`RPNExpressionEnv`) masks invalid actions at every step so 100% of sampled expressions are syntactically valid.
   - `AlphaFactorPool` tracks `n_trials` monotonically across EVERY candidate evaluated (never reset), enforces orthogonal deduplication (`max_abs_corr <= 0.70`), fits synergistic Ridge pool weights on train, and computes:
     - **Holm-Bonferroni** step-down adjusted p-values over `n_trials` total trials.
     - **Deflated Sharpe Ratio (DSR)** following Bailey & López de Prado (2014) with skewness/kurtosis-adjusted standard error and Euler-Mascheroni expected maximum Sharpe null.

### 2.4 Memory-Optimized Causal 2D `flat_x` GRU Windowing (`alphalob/models/gru.py`)
- Naive per-sample sequence materialization builds a dense 3D tensor of shape $(N_{\text{samples}}, L, F)$ in host RAM. On the full 1,553-stock CSI 800 panel (~2.1M active stock-days, $L = 20$, $F \approx 30$), a materialized 3D tensor plus intermediate copies requires gigabytes of redundant memory and risks OOM on workstation GPUs/hosts.
- `GRUAlphaModel._build_causal_sequence_index` replaces the 3D tensor with a compact 2D `float32` array `flat_x` of shape $(N_{\text{padded}}, F)$ and a 1D `int64` index array `end_indices`:
  1. The panel is filtered strictly to `date <= max(target_dates)` and sorted deterministically by `(code, date)`.
  2. Contiguous per-stock slices are located via Polars run-length encoding (`rle()`). For each stock, only the exact causal history spanning `[first_sel - (seq_len - 1), last_sel]` is retained and preceded by `seq_len - 1` explicit zero-padding rows.
  3. Mini-batches gather sliding windows on the fly via vectorized indexing `flat_x[batch_end_idx[:, None] + offsets[None, :]]` where `offsets = np.arange(-seq_len + 1, 1)`.
- Because each stock's block is separated by `seq_len - 1` zero rows, gathered windows **never bleed across stock boundaries** and remain bit-exact with standard per-stock left-padded causal sequences while reducing peak memory footprint by ~40x (~`seq_len`x sequence deduplication plus column-wise $O(N)$ train-only normalization).

---

## 3. CVXPY Enhanced-Index Convex Portfolio Optimization

For each rebalance date $t$, `EnhancedIndexOptimizer` solves:

$$\max_{w \in \mathbb{R}^N} \quad \alpha_t^\top w - \gamma w^\top \Sigma_t w - \kappa \|w - w_{t-1}\|_1 - c \sum_{i=1}^N |w_i - w_{t-1,i}|^{1.5}$$

subject to:
- Full investment: $\mathbf{1}^\top w = 1$
- Box & A-share tradability locks: $\text{lb}_t \le w \le \text{ub}_t$ (locking suspended stocks at $w_{t-1}$, capping one-word limit-up stocks at $w \le w_{t-1}$, and flooring one-word limit-down stocks at $w \ge w_{t-1}$)
- Industry active neutrality: $|A_t (w - w_b)| \le 0.02$
- Size active neutrality: $|s_t^\top (w - w_b)| \le 0.10$
- One-way turnover cap: $\frac{1}{2} \|w - w_{t-1}\|_1 \le 0.30$

**Conic Solver Strategy**:
- The market-impact term $\sum |w_i - w_{t-1,i}|^{1.5}$ is formulated as a disciplined convex power cone (`cp.power(t, 1.5)` with epigraph $|w - w_{t-1}| \le t$).
- Conic solvers (`CLARABEL`, `SCS`) are executed first for the exact power-1.5 cone; QP-only fallback (`OSQP`) uses a convex quadratic surrogate only if conic solvers fail; an L1 soft-slack relaxation pass and bounded simplex projection ensure graceful feasibility under extreme tradability lock regimes.
- Covariance $\Sigma_t$ is estimated causally via `estimate_multifactor_cov` using strictly historical returns $\le t$ and projected to symmetric positive semi-definite form (`_ensure_psd`).

### 3.1 Weekly 5-Day Rebalance Cadence & 2023 Validation-Only `kappa` Grid Search
- Because the prediction target is a 5-trading-day forward excess return (`label_horizon_days: 5`), daily rebalancing turns over stale signal noise and incurs severe A-share transaction cost drag (`cost_bps_two_side: 30.0`).
- `configs/portfolio.yaml` aligns portfolio execution to a weekly trading cadence (`backtest.rebalance_freq_days: 5`), holding drifted weights between scheduled rebalance dates while still enforcing daily mark-to-market NAV accounting, `T+1`, board-aware limit-up/down locks, suspension locks, and the 5% daily turnover participation cap.
- **Stage 4b Validation-Only `kappa` Selection (`scripts/run_pipeline.py`)**:
  - Strictly under `allow_test=False` on `tv_fold.val_dates` (the 2023 validation split), Stage 4b sweeps `portfolio.kappa_grid` (`[0.003, 0.02, 0.05, 0.15, 0.30, 0.60, 1.00]`) through `optimize_portfolio_series` and `AShareBacktester` (`end_date=val_end_date`), recording every candidate's net excess return, IR, Sharpe, Max DD, daily turnover, and cost drag into `reports/val_kappa_search.json`.
  - The winning turnover penalty `selected_kappa` is chosen by `max_val_net_ir` (with tie-breakers on net validation excess return and higher `kappa`) and frozen into `artifacts/models_bundle.pkl` alongside `rebalance_freq_days`.
- **Single-Pass Frozen Consumption (`scripts/final_eval.py`)**:
  - `scripts/final_eval.py` loads `selected_kappa` and `rebalance_freq_days` directly from `artifacts/models_bundle.pkl` without re-searching or re-fitting on test dates, guaranteeing zero hyperparameter leakage into the locked 2024–2025 out-of-sample test period.

---

## 4. Calibrated Hybrid L2 LOB Simulator & hftbacktest Queue Models

1. **Hybrid Calibration (`alphalob/data/calibrate.py`, `alphalob/sim/lob_sim.py`)**:
   - Calibrated strictly on Binance `train_dates` (`allow_test=False`).
   - Fits exponential depth decay $\alpha$ from empirical `bookDepth` cumulative bands and signed-volume short-horizon price impact from 1-second `aggTrades` buckets; solves equilibrium Cont-Stoikov-Talreja arrival/cancellation rates $q_k = \lambda_k / \theta$.
   - Replays real Binance `aggTrades` verbatim as `EVENT_TRADE_MARKET` while simulating limit adds and cancellations around the live trade anchor with zero crossed-book artifacts.
2. **Flat-Array Numba `@njit` Matching Engine (`alphalob/engine/lob_engine.py`)**:
   - Maintains flat `np.float64` depth arrays (`bid_depth`, `ask_depth`) indexed by `price_tick - base_tick`, plus pre-allocated active resting-order slots — zero Python dicts inside `@njit`.
   - Bit-exact parity between `run_matching_numba` and pure-Python `run_matching_python` is mechanically verified in unit tests and `benchmarks/bench_numba_vs_python.py`.
3. **Queue-Position Models (`alphalob/engine/queue_models.py`)**:
   - When market depth at a resting order's price level decreases from $Q_{\text{prev}}$ to $Q_{\text{new}}$ via cancellation (`EVENT_LIMIT_CANCEL` / `EVENT_LEVEL_SET`), `ahead_qty` $q_a$ updates according to the selected `hftbacktest`-style model:
     - **Risk-Averse (`risk_averse`)**: all cancellations assumed behind our order ($q_a' = \min(q_a, Q_{\text{new}})$).
     - **Proportional (`proportional`)**: cancellations proportional to queue position ($q_a' = q_a \cdot \frac{Q_{\text{new}}}{Q_{\text{prev}}}$).
     - **Prob-Power (`prob_power`, default $\alpha = 2.0$)**: convex probability weighting $f(x) = x^\alpha$ modeling higher cancellation propensity near the back of the queue.
4. **Bidirectional Latency (`alphalob/engine/latency.py`)**:
   - `InteractiveLOBEnv` maintains two synchronized book views: the exchange book at `current_ts_ns` and a delayed market-data feed book at `current_ts_ns - feed_latency_ns`. Strategy order submissions and cancellations incur uplink `order_latency_ns` (+ optional seeded jitter) before arriving at the exchange book.
5. **Anti-Gaming Implementation Shortfall (`alphalob/execution/is_metrics.py`)**:
   - Positive `is_bps` denotes execution cost; negative denotes price improvement.
   - Any unfilled remainder at horizon end is charged `max(raw_opp_bps, 0.0) + unfilled_penalty_bps`, preventing agents from gaming IS by leaving orders unfilled during favorable price moves.

---

## 5. Anti-Cheating Provenance & Test-Period Lock

1. **Test-Period Single-Read Lock**:
   - `load_ashare_split`, `load_crypto_split`, `AlphaFactorPool.evaluate_on_split`, `fixed_date_split`, `run_ablation_study`, and `evaluate_execution_suite` default to `allow_test=False` and raise `PermissionError` on test access unless `allow_test=True`.
   - `tests/test_no_test_leak.py` performs a static AST audit over all `.py` files in `alphalob/`, `scripts/`, and `benchmarks/` verifying that `allow_test=True` appears **exclusively** in `scripts/final_eval.py` and that locked test-date literals never appear in training/benchmark paths.
2. **Single Source of Truth (`reports/metrics.json`)**:
   - `scripts/make_metrics.py` aggregates all report JSON artifacts into `MetricProvenance` records (`alphalob/schema.py`).
   - `--check` verifies key completeness, numerical finiteness, on-disk `source_file` existence, valid `git_commit` / `config_hash` / `data_range` / `n_trials`, `simulated: true` on all synthetic L2/execution keys, and zero hardcoded numeric metric literals in `dashboard/` or `scripts/make_metrics.py`.
   - `--render-resume` generates Templates A/B/C strictly from `reports/metrics.json` with automatic `PROVISIONAL` warnings, L2 simulation disclosures, and honest robustness/decay framing when out-of-sample excess return or IR is non-positive.
   - `scripts/render_readme_visuals.py` (standard-library-only CLI) renders the animated README SVG dashboards (`assets/hero_banner.svg`, `assets/why_and_architecture.svg`, `assets/results_showcase.svg`) strictly from `reports/` artifacts (`metrics.json`, `backtest_summary.json`, `val_kappa_search.json`, `barra_summary.json`, `execution_summary.json`, `factor_pool_summary.json`, `ablation.csv`) with zero hardcoded metrics, XML well-formedness validation, and automatic provenance/disclosure footers.
