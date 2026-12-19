# AlphaLOB-Studio Technical Design Document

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
