# Wave 1 Independent Verification Report — W1-M2a (Crypto Calibration & LOB Simulator) & W1-M2b (L2 Matching Engine)

- **VERDICT: FAIL**
- **Verifier**: `Verifier-Sim-Engine` (Independent Fresh Context)
- **Scope**:
  - W1-M2a: `alphalob/data/crypto.py`, `alphalob/data/calibrate.py`, `alphalob/sim/lob_sim.py`
  - W1-M2b: `alphalob/engine/queue_models.py`, `alphalob/engine/latency.py`, `alphalob/engine/lob_engine.py`
- **Acceptance Test Suite Written**: `tests/acceptance/test_w1_engine.py` (24 independent tests)
- **Defects Found**: **2 P0 (Critical Sim-to-Engine Integration Contract Mismatches)**, **1 P1 (Feed Latency Causal Leak at `t0`)**

---

## 1. Executive Summary

Both modules pass all of their own unit tests (`36/36`), and standalone invariants are strong:
- Crypto test-period lock (`allow_test=False` -> `PermissionError`, `run_calibration` reads strictly `2024-12-01`..`2024-12-07`) holds cleanly.
- Real Binance `2024-12-01` calibration produces honest, finite, well-behaved parameters (`depth_profile_mape = 0.064`, `impact_r2 = 0.403`, `simulated = True`, explicit disclosure).
- Standalone `generate_lob_events` produces deterministic, monotonic, positive-qty streams matching every real `aggTrade` bit-for-bit.
- `run_matching_numba` vs `run_matching_python` achieves **100% bit-exact parity** on all fields (`ts_ns`, `order_id`, `side`, `price_tick`, `qty`, `is_maker`) and `order_status` across synthetic corner cases and 20,000+ real-trade simulated events for all 3 queue models (`risk_averse`, `proportional`, `prob_power`) and non-zero/jittered latencies.
- Warm (post-JIT) Numba achieves **16.20x speedup** over pure Python on 60,000 simulated events (`7.60 ms` vs `123.19 ms`), well above the 5x bar.

**However, independent adversarial & cross-module verification uncovered 3 objective defects that require `VERDICT: FAIL`:**
1. **P0-1 (`EVENT_SNAPSHOT_RESET` contract mismatch)**: `lob_sim.py` emits event 0 as `EVENT_SNAPSHOT_RESET` with `qty = sum(initial_level_qty)` at `best_bid` followed by `EVENT_LIMIT_ADD` at `best_bid` (`initial_level_qty[0]`), whereas `lob_engine.py` adds `qty` on `EVENT_SNAPSHOT_RESET` whenever `qty > QTY_EPS`. Initial best-bid depth in `InteractiveLOBEnv` is immediately inflated **4.58x** (`4.0774` vs expected `0.8908`), leaving permanent phantom bid liquidity at the initial `best_bid` tick.
2. **P0-2 (`EVENT_TRADE_MARKET` multi-level sweep mismatch)**: When a real Binance trade exceeds touch depth, `lob_sim.py` deducts overflow volume from deeper levels (`k = 1, 2, ...`) internally, while `lob_engine.py` stops consuming resting depth at `idx = price_tick - base_tick`. Subsequent simulator price-shift cancels leave permanent phantom resting depth on deeper ticks. Even after isolating P0-1, replaying just 500 real `2024-12-01` trades into `InteractiveLOBEnv` yields **6,500 crossed-book snapshots** (`min_spread = -117 ticks`). With both P0-1 and P0-2 active on 2,000 real trades, **907 / 1,064 sampled snapshots (85.2%) are crossed** with spreads down to **`-370` ticks (-$37.00)** — completely invalidating Wave 3 execution (`IS_bps`, `mid_price`, `spread_ticks`).
3. **P1-1 (`InteractiveLOBEnv` feed latency causal leak at `t0`)**: In `InteractiveLOBEnv.advance_to`, `feed_cutoff = max(self._init_ts_ns, self.current_ts_ns - self.feed_latency_ns)` clamps up to `t0` whenever `current_ts_ns - feed_latency_ns < t0`. Because `reset(..., start_idx=0)` stops before any `EVENT_TRADE_MARKET` at `t0` (which `lob_sim.py` always emits at `t0`), advancing by just 1ms with `feed_latency_ns = 5ms` immediately leaks the `t0` trade into `get_snapshot()`.

---

## 2. Exact Commands Executed & Key Outputs

### Command 1 — Full Builder + Independent Acceptance Suite
```powershell
.venv\Scripts\python -m pytest tests/sim tests/engine tests/acceptance/test_w1_engine.py -v --tb=short
```
- **Exit Code**: `1`
- **Summary**: `3 failed, 57 passed in 5.32s`
  - `tests/sim/test_lob_sim.py`: **11/11 PASSED**
  - `tests/engine/test_lob_engine.py`: **25/25 PASSED**
  - `tests/acceptance/test_w1_engine.py`: **21/24 PASSED, 3 FAILED**:
    - `FAILED tests/acceptance/test_w1_engine.py::TestSimulatorFidelity::test_sim_to_engine_initial_snapshot_depth_not_double_counted`
    - `FAILED tests/acceptance/test_w1_engine.py::TestSimulatorFidelity::test_sim_to_engine_book_never_crosses_on_real_trades`
    - `FAILED tests/acceptance/test_w1_engine.py::TestAdversarialMatchingInvariants::test_interactive_env_feed_latency_causal_isolation`

### Command 2 — Cold vs Warm Numba Speedup Benchmark (60,000 Real-Trade Simulated Events)
```powershell
.venv\Scripts\python -c "... 60,000 events from real 2024-12-01 trades, 300 mixed orders, 5ms order latency ..."
```
- **Exit Code**: `0`
- **Key Output**:
  - `n_events = 60000`, `n_orders = 300`, `n_fills = 578`
  - `cold_first_call` (fresh process, Numba `@njit(cache=True)` cache load + first dispatch on 200 events): **`64.83 ms`**
  - `warm_numba` (post-JIT, 60,000 events): **`7.60 ms`**
  - `python` (pure Python reference, 60,000 events): **`123.19 ms`**
  - `warm_speedup`: **`16.20x`** (`>= 5.0x` PASS)
  - `bit_exact`: **`True`**

### Command 3 — Sim-to-Engine Crossed-Book Isolation Diagnostic
- **2,000 real `2024-12-01` trades (69,510 events)** fed unmodified into `InteractiveLOBEnv(tick_size=0.1, feed_latency_ns=0)`:
  - `snap0`: `bid_depths[0] = 3.39904` vs `initial_level_qty[0] = 0.74261` (`sum(initial_level_qty) = 2.65644`; `2.65644 + 0.74261 = 3.39904`)
  - Sampled 1,064 unique timestamps (`[::50]`): **`907` crossed snapshots (85.2%)**, **`min_spread = -370 ticks`**, first crossed at `ts_ns = 1733011215517713505` (`best_bid = 964750`, `best_ask = 964688`, `spread = -62`).
- **500 real `2024-12-01` trades** with P0-1 patched (`events[0]["qty"] = 0.0`) to isolate P0-2:
  - `snap0`: `bid_depths[0] = 0.664811 == initial_level_qty[0]`
  - Across unique timestamps: **`6,500` crossed snapshots**, **`min_spread = -117 ticks`**, first crossed at `ts_ns = 1733011215505000000` (`best_bid = 964750`, `best_ask = 964746`, `spread = -4`, leftover phantom bid `0.544147011865718` right after trade `(1733011215488000000, EVENT_TRADE_MARKET, SIDE_ASK, 964751, 1.169)`).

### Command 4 — Git Diff Scope Audit (Verifier Purity Check)
```powershell
git status -s
```
- Only allowed verifier files created: `tests/acceptance/test_w1_engine.py`, `reports/verifications/W1_engine.md`. Zero production files modified.

---

## 3. Acceptance Criteria Checklist

| # | Criterion | Status | Evidence |
|---|-----------|--------|----------|
| 1 | **Crypto Test-Period Lock**: `load_crypto_split(..., split="test", allow_test=False)` raises `PermissionError`; `run_calibration` reads only `train_dates` (`2024-12-01`..`2024-12-07`), never `test_dates` (`2024-12-08`..`2024-12-10`) | **PASS** | `TestCryptoTestPeriodLock` (2/2 PASSED). Spy confirmed exact dates `2024-12-01`..`2024-12-07` loaded and 0 test dates touched. |
| 2 | **Real Binance Calibration**: `calibrate_simulator_params` on real `2024-12-01` slice has `simulated=True`, disclosure string, finite positive `lambda0`/`alpha`/`theta`/`initial_level_qty`, finite non-negative `depth_profile_mape` | **PASS** | `TestRealBinanceCalibration` PASSED. Real 5,000-trade slice: `alpha=0.3273`, `lambda0=0.4966`, `theta=0.5575`, `depth_profile_mape=0.0640`, `impact_r2=0.4027`, `simulated=True`, disclosure `"simulated, calibrated on Binance trades and bookDepth"`. |
| 3 | **Simulator Standalone Fidelity**: 5,000 real `2024-12-01` trades -> `LOB_EVENT_DTYPE`, non-decreasing `ts_ns`, all `qty > 0`, valid `side in {-1, 1}`, deterministic for same seed, different for different seed, exact `(ts_ns, side, qty, price_tick)` match for all `EVENT_TRADE_MARKET` | **PASS** | `test_5000_real_trades_fidelity_determinism_and_exact_trade_replay` PASSED (172,302 events, all 5,000 real trades matched bit-for-bit). |
| 4 | **Sim-to-Engine Book Coherence**: Feeding `generate_lob_events` into `InteractiveLOBEnv` preserves initial depth and non-crossed book (`best_bid_tick < best_ask_tick`) | **FAIL** | **FAIL** (`P0-1`, `P0-2`): `test_sim_to_engine_initial_snapshot_depth_not_double_counted` (`4.0774` vs `0.8908`) and `test_sim_to_engine_book_never_crosses_on_real_trades` (`spread_ticks = -27` on first check, down to `-370` ticks across 2,000 trades). |
| 5 | **Numba vs Pure Python Bit-Exact Parity**: Synthetic corner cases + 20,000 real-trade simulated events across all 3 queue models (`risk_averse`, `proportional`, `prob_power`) and non-zero/jittered latencies | **PASS** | `TestNumbaPythonBitExactParity` (12/12 PASSED): bit-exact on `ts_ns`, `order_id`, `side`, `price_tick`, `qty`, `is_maker`, and `order_status` across `alpha in {1.5, 2.0}`, `scalar_5ms`, and `jitter_array`. |
| 6 | **Adversarial Invariant — Single-Side Book Exhaustion**: Huge market orders > total depth produce no phantom fills on either side | **PASS** | `test_single_side_book_exhaustion_both_sides_no_phantom_fills` PASSED (`7.0` exact ask fill, `4.0` exact bid fill, `0` on subsequent empty-book market orders). |
| 7 | **Adversarial Invariant — Queue Priority & Cancellation Monotonicity**: Order behind `ahead_qty` waits until `ahead_qty` clears; `filled_qty(RiskAverse) <= filled_qty(Proportional)` and `<= filled_qty(ProbPower)` across 15 randomized cancel trials | **PASS** | `test_queue_priority_and_cancellation_monotonicity` PASSED (all 15 trials monotonic, strict separation observed). |
| 8 | **Adversarial Invariant — Latency Front-Running**: Order at `t0` with `order_latency_ns = L` does not fill on trade at `t0 + L/2` or exact tie `t0 + L`, fills at `t0 + L + 1` | **PASS** | `test_latency_prevents_front_running_at_half_latency` PASSED. |
| 9 | **Adversarial Invariant — Feed Latency Causal Isolation in `InteractiveLOBEnv`**: `get_snapshot()` must not leak updates within the last `feed_latency_ns` | **FAIL** | **FAIL** (`P1-1`): Mid-stream updates at `t > t0` are properly delayed, **but** `EVENT_TRADE_MARKET` at `t0` (right after initial snapshot, as emitted by `lob_sim.py`) leaks at `t0 + 1ms` under `feed_latency_ns = 5ms` (`bid_depths[0]` drops `10.0 -> 3.0` 4ms early). |
| 10 | **Adversarial Invariant — Conservation & Maker/Taker Flags**: Per-order filled `<= submitted qty`, positive finite fills, accurate `is_maker`, monotonic fill timestamps `>= arrival_ts`, consistent `order_status` | **PASS** | `test_conservation_and_maker_taker_accuracy` PASSED on 20,000 events / 300 orders. |
| 11 | **Warm Speedup Sanity**: Post-JIT Numba vs Python on 50,000+ simulated events `>= 5x` with bit-exact parity | **PASS** | `test_numba_warm_speedup_50k_plus_events_with_bit_exact_parity` PASSED (`16.20x` warm speedup on 60,000 events: `7.60 ms` vs `123.19 ms`, bit-exact). |

---

## 4. Reproducible Defect List

### Defect P0-1 — `EVENT_SNAPSHOT_RESET` Depth Double-Counting & Phantom Initial Bid Liquidity
- **Severity**: **P0 (Critical)**
- **Locations**:
  - `alphalob/sim/lob_sim.py:211-236` (`_simulate_lob_events_numba`)
  - `alphalob/engine/lob_engine.py:332-344`, `1120-1132`, `1328-1340` (`_advance_book_only_njit`, `_step_matching_njit`, `_step_matching_python`)
- **Reproduction Command**:
  ```powershell
  .venv\Scripts\python -m pytest tests/acceptance/test_w1_engine.py::TestSimulatorFidelity::test_sim_to_engine_initial_snapshot_depth_not_double_counted -v
  ```
- **Expected**: At `reset(events, start_idx=0)`, `snap0["bid_depths"][0] == params.initial_level_qty[0]` (`0.8908127762437376`).
- **Actual**: `snap0["bid_depths"][0] == 4.077403307952204` (`= sum(initial_level_qty) + initial_level_qty[0]`), leaving `3.18659` phantom bid depth at `best_bid` that `lob_sim.py` never tracks or cancels.
- **Root Cause**: `lob_sim.py` sets `qty = total_init_qty` on `EVENT_SNAPSHOT_RESET` (assuming `EVENT_SNAPSHOT_RESET` only clears the book, as in `tests/sim/test_lob_sim.py:359-361`) and then emits `EVENT_LIMIT_ADD` for all `k = 0..n_levels-1`. Meanwhile `lob_engine.py` treats `EVENT_SNAPSHOT_RESET` with `qty > QTY_EPS` as "clear book AND add `qty` at `price_tick`" (as in `tests/engine/test_lob_engine.py:79`).
- **Suggested Fix**: Establish one unified contract across `lob_sim.py` and `lob_engine.py` (for example: in `lob_sim.py`, emit `EVENT_SNAPSHOT_RESET` at `best_bid` with `qty = initial_level_qty[0]` and start the bid `EVENT_LIMIT_ADD` loop at `k = 1`, which preserves `all qty > 0` in `lob_sim` AND matches `lob_engine`'s `EVENT_SNAPSHOT_RESET` semantics cleanly; or change `EVENT_SNAPSHOT_RESET` semantics consistently in both modules and unit tests).

---

### Defect P0-2 — `EVENT_TRADE_MARKET` Multi-Level Sweep Mismatch Causes Crossed Order Books
- **Severity**: **P0 (Critical)**
- **Locations**:
  - `alphalob/sim/lob_sim.py:544-568` (`_simulate_lob_events_numba`)
  - `alphalob/engine/lob_engine.py:392-420`, `941-962`, `1010-1028`, `1427-1448`, `1501-1519` (`_advance_book_only_njit`, `_step_matching_njit`, `_step_matching_python`)
- **Reproduction Command**:
  ```powershell
  .venv\Scripts\python -m pytest tests/acceptance/test_w1_engine.py::TestSimulatorFidelity::test_sim_to_engine_book_never_crosses_on_real_trades -v
  ```
- **Expected**: Replaying `generate_lob_events` on real `2024-12-01` trades inside `InteractiveLOBEnv` maintains `best_bid_tick < best_ask_tick` (`spread_ticks >= 1`) at every timestamp.
- **Actual**: Book crosses repeatedly (`spread_ticks = -27` at `ts_ns = 1733011215507000000`, reaching `-370` ticks on 2,000 trades). Even with P0-1 patched (`events[0]["qty"] = 0`), a single large trade `(1733011215488000000, EVENT_TRADE_MARKET, SIDE_ASK, 964751, 1.169)` causes `lob_sim.py` to internally deduct `0.544147` from `bid_qty[1]` (`964750`), whereas `lob_engine.py` stops deducting at `price_tick = 964751`. When price moves down at `1733011215505000000`, `lob_sim.py` cancels only its reduced `bid_qty[0] = 0.248173` at `964750`, leaving `0.544147` phantom bid depth at `964750` above `best_ask = 964746` (`spread_ticks = -4`, and `6,500` crossed snapshots across 500 trades with `min_spread = -117`).
- **Root Cause**: `lob_sim.py` sweeps internal `bid_qty[0..n_levels-1]` / `ask_qty[0..n_levels-1]` past `p_i` when `q_i > touch_qty`, whereas `lob_engine.py` stops consuming resting depth at `idx = price_tick - base_tick`.
- **Suggested Fix**: Synchronize the exact trade-consumption rule between `lob_sim.py` and `lob_engine.py`:
  - In `lob_sim.py:552-567`, because the trade is anchored at `best_bid == p_i` (sell) or `best_ask == p_i` (buy), ONLY consume `k = 0` (`take = min(bid_qty[0], q_i)` / `min(ask_qty[0], q_i)`) — matching `lob_engine.py`'s price-capped trade consumption at `price_tick = p_i` (and/or use `EVENT_LEVEL_SET` on re-anchor/cancel of evicted levels so engine depth cannot drift from simulator state!). Note that if `lob_sim.py` only deducts `k = 0` on `EVENT_TRADE_MARKET`, its internal `bid_qty`/`ask_qty` will stay 100% synchronized with `lob_engine.py`'s `bid_depth`/`ask_depth`!

---

### Defect P1-1 — `InteractiveLOBEnv` Feed Latency Causal Leak on `t0` Post-Snapshot Events
- **Severity**: **P1 (High — Causal / Anti-Leakage Violation)**
- **Locations**:
  - `alphalob/engine/lob_engine.py:2166-2205` (`InteractiveLOBEnv.reset`)
  - `alphalob/engine/lob_engine.py:2439-2457` (`InteractiveLOBEnv.advance_to`)
- **Reproduction Command**:
  ```powershell
  .venv\Scripts\python -m pytest tests/acceptance/test_w1_engine.py::TestAdversarialMatchingInvariants::test_interactive_env_feed_latency_causal_isolation -v
  ```
- **Expected**: Given initial snapshot at `t0 = 10ms` (`bid_depth[1000] = 10.0`) followed by `EVENT_TRADE_MARKET` at `t0 = 10ms` (`qty = 7.0`, as emitted by `lob_sim.py`), with `feed_latency_ns = 5ms`:
  - At `advance_to(11ms)` (1ms elapsed `< 5ms`): `get_snapshot()["bid_depths"][0]` MUST remain `10.0`.
  - At `advance_to(15ms)` (5ms elapsed `== 5ms`): `get_snapshot()["bid_depths"][0]` becomes `3.0`.
- **Actual**: At `advance_to(11ms)`, `get_snapshot()["bid_depths"][0]` immediately drops to `3.0` (leaked 4ms early).
- **Root Cause**: Line 2439 computes `feed_cutoff = max(self._init_ts_ns, self.current_ts_ns - self.feed_latency_ns)`. When `self.current_ts_ns - self.feed_latency_ns < self._init_ts_ns` (`11ms - 5ms = 6ms < 10ms`), `feed_cutoff` is clamped UP to `10ms`, causing `_advance_book_only_njit` to immediately consume unapplied post-snapshot events at `ts_ns == 10ms`!
- **Suggested Fix**: In `InteractiveLOBEnv.advance_to` (line 2439), compute `raw_feed_cutoff = self.current_ts_ns - self.feed_latency_ns`, pass `raw_feed_cutoff` (NOT clamped to `self._init_ts_ns`) to `_advance_book_only_njit` and `_apply_delayed_taker_fills_to_feed`, and set `self.observed_ts_ns = max(self._init_ts_ns, raw_feed_cutoff)`. That preserves `observed_ts_ns >= t0` (so `test_interactive_env_feed_latency_delays_snapshot` continues to pass) while preventing any post-snapshot event at `t0` from leaking before `t0 + feed_latency_ns`.

---

### Minor Observation (Non-Blocking / P2)
- `alphalob/data/calibrate.py:106`: `_fit_depth_profile` return type annotation lists a 7-tuple, while the function returns an 8-tuple (`alpha, first_band_pct, first_band_cum_depth, mape, mae, pcts, cum_obs, cum_hat`). No runtime failure, but worth fixing for type cleanliness.
