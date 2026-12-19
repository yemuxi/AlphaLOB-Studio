# Wave 1 Independent Verification Report — W1-M2a (Crypto Calibration & LOB Simulator) & W1-M2b (L2 Matching Engine)

- **VERDICT: PASS** *(Round 2 Re-Verification after Fix Round 1 `f2abbae`)*
- **Round 1 Verdict**: `FAIL` (2 P0, 1 P1, 1 P2 — all resolved and independently re-verified in Round 2)
- **Round 2 Verifier**: `Verifier-Sim-Engine-R2` (Independent Fresh Context)
- **Scope**:
  - W1-M2a: `alphalob/data/crypto.py`, `alphalob/data/calibrate.py`, `alphalob/sim/lob_sim.py`
  - W1-M2b: `alphalob/engine/queue_models.py`, `alphalob/engine/latency.py`, `alphalob/engine/lob_engine.py`
- **Acceptance Test Suite**: `tests/acceptance/test_w1_engine.py` (24 independent adversarial tests, strengthened in Round 2 to check all 20 initial depth levels, all 133,549 unique timestamps across 5,000 real `2024-12-01` trades with zero subsampling, `reset(start_idx > 0)` + own-taker-fill `t0` feed isolation, and `_fit_depth_profile` 8-tuple annotation)
- **Open Defects**: **0 P0, 0 P1, 0 P2**

---

## 1. Round 2 Re-Verification Executive Summary

Commit `f2abbae` (*"fix(wave1): resolve P0-1/P0-2 sim-engine contract mismatch and P1-1 feed latency leak"*) was independently audited line-by-line and adversarially re-tested from a fresh context:

1. **No Tests Weakened**: `git show f2abbae` confirms `tests/acceptance/test_w1_engine.py` was untouched by the Builder, `tests/engine/test_lob_engine.py` added a 57-line regression test for P1-1, and `tests/sim/test_lob_sim.py` aligned its local replay oracle with the unified `lob_engine` contract while tightening tolerance (`1e-9` -> `1e-12`) and adding exact `EVENT_SNAPSHOT_RESET` side/qty assertions.
2. **P0-1 Resolved (`EVENT_SNAPSHOT_RESET` double-counting)**: `alphalob/sim/lob_sim.py` now emits `EVENT_SNAPSHOT_RESET` at `best_bid` with `qty = initial_level_qty[0]` and starts bid `EVENT_LIMIT_ADD` at `k = 1`, matching `lob_engine.py`'s exact reset semantics while keeping all emitted `qty > 0`. At `InteractiveLOBEnv.reset(..., start_idx=0)`, all 20 bid levels and all 20 ask levels match `params.initial_level_qty` with `max_abs_err = 0.00e+00`.
3. **P0-2 Resolved (`EVENT_TRADE_MARKET` multi-level sweep crossed book)**: `alphalob/sim/lob_sim.py` now deducts only level `k = 0` (`p_i >= best_ask` / `p_i <= best_bid`) on `EVENT_TRADE_MARKET`, matching `lob_engine.py`'s price-capped sweep semantics. Exhaustive replay across **5,000 real `2024-12-01` trades** (`173,902` events, `133,549` unique timestamps, seeds `42` and `1337`) and **10,000 real trades** (`372,152` events, `287,115` unique timestamps, seed `99`) yields **0 crossed books** (`min_spread = 1 tick`) and **0 phantom resting levels** (`max_active_levels = 20 / 20`).
4. **P1-1 Resolved (`InteractiveLOBEnv` `t0` feed latency causal leak)**: `InteractiveLOBEnv.reset` (for `start_idx > 0`) and `InteractiveLOBEnv.advance_to` now pass unclamped `raw_feed_cutoff = current_ts_ns - feed_latency_ns` to `_advance_book_only_njit` and `_apply_delayed_taker_fills_to_feed`, keeping `observed_ts_ns = max(self._init_ts_ns, raw_feed_cutoff)`. Verified across `reset(start_idx=0)`, `reset(start_idx > 0)`, post-snapshot `t0` trades, and own immediate `t0` taker fills: zero premature leakage before `t0 + feed_latency_ns`, exact visibility at `t0 + feed_latency_ns`.
5. **P2 Resolved (`_fit_depth_profile` return type annotation)**: `alphalob/data/calibrate.py:106` now accurately annotates the 8-tuple `tuple[float, float, float, float, float, list[float], list[float], list[float]]`, verified at runtime via `typing.get_type_hints`.
6. **Bit-Exact Parity & Warm Speedup on Fixed Stream**: On 60,000 events from the fixed simulator stream with 300 mixed orders, `run_matching_numba` vs `run_matching_python` is **100% bit-exact** across all 3 queue models (`risk_averse`, `proportional`, `prob_power`) with both scalar and jittered latencies, and post-JIT warm Numba achieves **23.04x speedup** (`2.38 ms` vs `54.73 ms`; cold first call `24.56 ms`), exceeding the `>= 5x` requirement.

---

## 2. Exact Commands Executed (Round 2) & Key Outputs

### Command 1 — Full Wave 1 Suite (Builder + Strengthened Independent Acceptance Tests)
```powershell
.venv\Scripts\python -m pytest tests/sim tests/engine tests/acceptance/test_w1_engine.py -v
```
- **Exit Code**: `0`
- **Summary**: **`61 passed in 6.04s`** (initial pre-strengthening run: `61 passed in 4.26s`)
  - `tests/sim/test_lob_sim.py`: **11/11 PASSED**
  - `tests/engine/test_lob_engine.py`: **26/26 PASSED** (includes new P1-1 regression test)
  - `tests/acceptance/test_w1_engine.py`: **24/24 PASSED** (strengthened in Round 2)

### Command 2 — Exhaustive Sim-to-Engine Book Coherence Diagnostic (5,000 & 10,000 Real `2024-12-01` Trades)
```powershell
.venv\Scripts\python -c "... InteractiveLOBEnv(feed_latency_ns=0) checked at EVERY unique timestamp ..."
```
- **Exit Code**: `0`
- **Key Output**:
  - `n_tr=5000 seed=42 n_ev=173902 n_ts=133549 snap0_err=(0.00e+00,0.00e+00) crossed=0 min_spread=1 max_active_levels=20/20`
  - `n_tr=5000 seed=1337 n_ev=173763 n_ts=133434 snap0_err=(0.00e+00,0.00e+00) crossed=0 min_spread=1 max_active_levels=20/20`
  - `n_tr=10000 seed=99 n_ev=372152 n_ts=287115 snap0_err=(0.00e+00,0.00e+00) crossed=0 min_spread=1 max_active_levels=20/20`

### Command 3 — P2 Type Annotation, 60k Bit-Exact Parity, and Cold/Warm Speedup Benchmark on Fixed Stream
```powershell
.venv\Scripts\python -c "... P2 get_type_hints check + 60,000 fixed-stream events, 300 mixed orders ..."
```
- **Exit Code**: `0`
- **Key Output**:
  - `P2 _fit_depth_profile: annotation_len=8 actual_len=8 types_match=True` / `P2 element runtime types: ALL MATCH`
  - `Benchmark 60k fixed stream: n_fills=419 cold=24.56ms warm_numba=2.38ms python=54.73ms speedup=23.04x bit_exact=True`
  - `Parity 60k jittered [risk_averse]: n_fills=416 bit_exact=True`
  - `Parity 60k jittered [proportional]: n_fills=420 bit_exact=True`
  - `Parity 60k jittered [prob_power]: n_fills=419 bit_exact=True`

### Command 4 — Verifier Write-Scope Audit
```powershell
git diff --name-only
```
- Only allowed verifier files modified: `tests/acceptance/test_w1_engine.py`, `reports/verifications/W1_engine.md`. Zero production files modified.

---

## 3. Acceptance Criteria Checklist (Round 2)

| # | Criterion | Status | Evidence |
|---|-----------|--------|----------|
| 1 | **Crypto Test-Period Lock**: `load_crypto_split(..., split="test", allow_test=False)` raises `PermissionError`; `run_calibration` reads only `train_dates` (`2024-12-01`..`2024-12-07`), never `test_dates` (`2024-12-08`..`2024-12-10`) | **PASS** | `TestCryptoTestPeriodLock` (2/2 PASSED). Exact train dates accessed, 0 test dates touched. |
| 2 | **Real Binance Calibration & P2 Annotation**: `calibrate_simulator_params` on real `2024-12-01` slice has `simulated=True`, disclosure string, finite positive params, finite non-negative `depth_profile_mape`; `_fit_depth_profile` 8-tuple annotation matches runtime | **PASS** | `TestRealBinanceCalibration` PASSED. `typing.get_type_hints(_fit_depth_profile)['return']` has 8 elements matching runtime tuple types. |
| 3 | **Simulator Standalone Fidelity**: 5,000 real `2024-12-01` trades -> `LOB_EVENT_DTYPE`, non-decreasing `ts_ns`, all `qty > 0`, valid `side in {-1, 1}`, deterministic, exact `(ts_ns, side, qty, price_tick)` match for all `EVENT_TRADE_MARKET` | **PASS** | `test_5000_real_trades_fidelity_determinism_and_exact_trade_replay` PASSED (`173,902` events, all 5,000 trades bit-exact). |
| 4 | **Sim-to-Engine Initial Depth Coherence (P0-1 Fix)**: `EVENT_SNAPSHOT_RESET` + `EVENT_LIMIT_ADD` does not double-count initial depth across all `n_levels` | **PASS** | `test_sim_to_engine_initial_snapshot_depth_not_double_counted` PASSED: all 20 bid and 20 ask levels match `params.initial_level_qty` with `max_abs_err = 0.00e+00`. |
| 5 | **Sim-to-Engine Zero Crossed Book & Zero Phantom Depth (P0-2 Fix)**: Replaying `>= 5,000` real `2024-12-01` trades in `InteractiveLOBEnv` never crosses and accumulates no phantom resting levels | **PASS** | `test_sim_to_engine_book_never_crosses_on_real_trades` PASSED across all 133,549 unique timestamps of 5,000 real trades (`crossed=0`, `min_spread=1`, `active_levels <= 20`). Independently confirmed on 10,000 real trades (`287,115` unique timestamps, `crossed=0`). |
| 6 | **Numba vs Pure Python Bit-Exact Parity**: Synthetic corner cases + 20,000 & 60,000 fixed-simulator events across all 3 queue models and scalar/jittered latencies | **PASS** | `TestNumbaPythonBitExactParity` (12/12 PASSED) + 60,000-event jittered parity script: 100% bit-exact on all fill fields and `order_status`. |
| 7 | **Adversarial Invariant — Single-Side Book Exhaustion**: Huge market orders > total depth produce no phantom fills on either side | **PASS** | `test_single_side_book_exhaustion_both_sides_no_phantom_fills` PASSED. |
| 8 | **Adversarial Invariant — Queue Priority & Cancellation Monotonicity**: Order waits behind `ahead_qty`; `RiskAverse <= Proportional` and `<= ProbPower` across 15 randomized cancel trials | **PASS** | `test_queue_priority_and_cancellation_monotonicity` PASSED. |
| 9 | **Adversarial Invariant — Latency Front-Running**: Order at `t0` with `order_latency_ns = L` does not fill at `t0 + L/2` or exact tie `t0 + L`, fills at `t0 + L + 1` | **PASS** | `test_latency_prevents_front_running_at_half_latency` PASSED. |
| 10 | **Adversarial Invariant — `InteractiveLOBEnv` Feed Latency Causal Isolation (P1-1 Fix)**: Neither mid-stream updates, post-snapshot `t0` trades (`start_idx=0` and `start_idx > 0`), nor own `t0` taker fills leak before `t0 + feed_latency_ns` | **PASS** | `test_interactive_env_feed_latency_causal_isolation` PASSED (Cases A, B, and C) + `test_interactive_env_feed_latency_isolates_post_snapshot_t0_events` PASSED. |
| 11 | **Adversarial Invariant — Conservation & Maker/Taker Flags**: Per-order filled `<= submitted qty`, positive finite fills, accurate `is_maker`, monotonic fill timestamps `>= arrival_ts`, consistent `order_status` | **PASS** | `test_conservation_and_maker_taker_accuracy` PASSED. |
| 12 | **Warm Speedup Sanity**: Post-JIT Numba vs Python on 50,000+ fixed-simulator events `>= 5x` with bit-exact parity | **PASS** | `test_numba_warm_speedup_50k_plus_events_with_bit_exact_parity` PASSED; standalone 60,000-event benchmark measured **`23.04x`** warm speedup (`2.38 ms` vs `54.73 ms`, cold `24.56 ms`, bit-exact). |

---

## 4. Defect Resolution Audit Log (Round 1 -> Round 2)

| Defect ID | Severity | Summary | Fix Location | Round 2 Status |
|-----------|----------|---------|--------------|----------------|
| **P0-1** | P0 (Critical) | `EVENT_SNAPSHOT_RESET` depth double-count at `best_bid` | `alphalob/sim/lob_sim.py:202-236` | **CLOSED (VERIFIED)** — 0.00e+00 error across all 20 bid & 20 ask levels |
| **P0-2** | P0 (Critical) | `EVENT_TRADE_MARKET` multi-level sweep mismatch causing crossed books | `alphalob/sim/lob_sim.py:552-566` | **CLOSED (VERIFIED)** — 0 crossed books across 5,000 & 10,000 real `2024-12-01` trades |
| **P1-1** | P1 (High) | `InteractiveLOBEnv` `t0` feed latency causal leak | `alphalob/engine/lob_engine.py:2148-2188`, `2461-2480` | **CLOSED (VERIFIED)** — isolated for `start_idx=0`, `start_idx > 0`, and own `t0` taker fills |
| **P2-1** | P2 (Minor) | `_fit_depth_profile` 7-tuple annotation for 8-tuple return | `alphalob/data/calibrate.py:106` | **CLOSED (VERIFIED)** — 8-tuple annotation matches runtime types |

## CI portability note
Added skip guards (pytest.skip when gitignored raw Binance parquet absent) to the real-data tests in this report's test file (test_w1_engine calibration train-date test; test_w2_exec real 2024-12-01 integration). Assertions unchanged; with data present they run identically. Verified: skipped in a data-less cwd copy, passed locally.

