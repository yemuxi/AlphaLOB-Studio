# PROGRESS.md — AlphaLOB-Studio Task State Machine

> **Status**: `GOAL_COMPLETE (ALL WAVES 0–5 & FINAL AUDIT PASS)` at `2026-12-19 10:18 +08:00`
> **Last Verified Code Baseline (Wave 0–Wave 4)**: `ab198bb` (`master`)
> **Architecture Constitution**: `AGENTS.md` & frozen `alphalob/schema.py`.
> **Quota-Safe Checkpointing**: Coordinator checkpoints `PROGRESS.md` + git commits at every Builder/Verifier milestone.

Status Legend: `PENDING` | `BUILDING` | `PAUSED_WIP` | `READY_FOR_VERIFY` | `VERIFYING` | `REJECTED` | `VERIFIED_DONE` | `BLOCKED`

---

## 1. Dataset Download Status

| Script | Status | Disk Progress | Notes |
|---|---|---|---|
| `scripts/download_crypto.py` | **DONE** | **10/10 dates** BTCUSDT `aggTrades` (~18M rows) & `bookDepth` (288k rows) in `data/raw/crypto/` (`2024-12-01..10`; test lock `12-08..10`) | Complete (`logs/download_crypto.log`) |
| `scripts/download_ashare.py --profile mvp` | **MVP_READY (Resumable)** | Constituents (`18,399` rows), industry (`5,565` rows), indices DONE; **657/657** historical HS300 daily stocks **100% DONE** (`failed=0`); **49/200** ZZ500 5-min stocks (`2022–2025`) cached on disk | Resume full 200 min5 later via `.venv\Scripts\python scripts\download_ashare.py --profile mvp` |

---

## 2. Wave Task Table

| ID | Wave | Task | Builder | Verifier | Status | Fix Rounds | Verification Report | Last Verified Commit |
|---|---|---|---|---|---|---|---|---|
| W0 | 0 | Env setup (`.venv` Py3.11 + PyTorch CUDA 12.4 + Polars/Numba/CVXPY), frozen `schema.py`, configs, `AGENTS.md`, download scripts | Coordinator | Verifier-0 | **VERIFIED_DONE** | 0 | `reports/verifications/W0.md` | `2fe6609` |
| W1-M1 | 1 | A-share causal ETL (`clean.py`, `ashare.py`), board limits, PIT universe, AKShare cross-check + reusable lookahead perturbation suite | Builder-DataAShare | Verifier-Data-AntiLeak | **VERIFIED_DONE** | 0 | `reports/verifications/W1_data.md` | `8b353fd` |
| W1-M2a | 1 | Crypto ETL, train-only Binance calibration (`calibrate.py`), Numba hybrid L2 simulator (`sim/lob_sim.py`) | Builder-DataCryptoSim | Verifier-Sim-Engine | **VERIFIED_DONE** | 1 | `reports/verifications/W1_engine.md` | `e84d237` |
| W1-M2b | 1 | Numba `@njit` & pure-Python bit-exact L2 matching engine (`queue_models.py`, `latency.py`, `lob_engine.py`, `InteractiveLOBEnv`) | Builder-Engine | Verifier-Sim-Engine | **VERIFIED_DONE** | 1 | `reports/verifications/W1_engine.md` | `e84d237` |
| W2-M3a | 2 | Factor registry (17 daily factors), 5-min intraday features, 42 GPU/CPU causal ops (`ops.py`), L2 microstructure (`OFI/VPIN/depth_skew/micro_price`) | Builder-Factors | Verifier-Factors-Splits | **VERIFIED_DONE** | 0 | `reports/verifications/W2_quant.md` | `8a538fb` |
| W2-M4 | 2 | Purged Walk-Forward splits + embargo, Ridge, LightGBM, CUDA GRU, IC-weighted ensemble & 4-config ablation | Builder-Models | Verifier-Factors-Splits | **VERIFIED_DONE** | 1 | `reports/verifications/W2_quant.md` | `890d9a9` |
| W2-M5a | 2 | Multi-factor causal covariance (`constraints.py`), A-share cost model (`costs.py`), CVXPY enhanced-index optimizer (`optimizer.py`) | Builder-Portfolio | Verifier-Portfolio-Exec | **VERIFIED_DONE** | 0 | `reports/verifications/W2_exec.md` | `8a538fb` |
| W2-M6 | 2 | Optimal execution (`TWAP`, `VWAP`, `Almgren-Chriss`, `OptimalExecutionEnv`, `PPOExecutionAgent`), paired IS bootstrap CI & latency/queue sweeps | Builder-Execution | Verifier-Portfolio-Exec | **VERIFIED_DONE** | 0 | `reports/verifications/W2_exec.md` | `8a538fb` |
| W3-M3b | 3 | AlphaGen PPO RL factor mining (`stats.py`, `pool.py`, `rl_env.py`, `policy.py`, `ppo.py`), orthogonal dedup, Holm/DSR | Builder-RLMining | Verifier-Mining-Backtest | **VERIFIED_DONE** | 0 | `reports/verifications/W3_core.md` | `0647dc1` |
| W3-M5b | 3 | A-share event backtest (`T+1`, limits, suspension, 5% liquidity cap, costs) & CNE-like Barra style attribution (`analytics/`, `backtest/`) | Builder-BacktestAttr | Verifier-Mining-Backtest | **VERIFIED_DONE** | 1 | `reports/verifications/W3_core.md` | `6f1dc0d` |
| W4-M7a | 4 | Streamlit 6-page read-only dashboard (`dashboard/app.py`, `dashboard/pages/`) | Builder-Dashboard | Verifier-UI-Benchmarks | **VERIFIED_DONE** | 1 | `reports/verifications/W4_delivery.md` | `ab198bb` |
| W4-M7b | 4 | Polars/Numba benchmarks, `run_pipeline.py`, `final_eval.py`, `make_metrics.py`, `test_no_test_leak.py`, `README.md`, `docs/design.md`, GitHub CI | Builder-BenchDocs | Verifier-UI-Benchmarks | **VERIFIED_DONE** | 1 | `reports/verifications/W4_delivery.md` | `ab198bb` |
| FINAL | Final | Real MVP E2E run (`run_pipeline` + `final_eval` + dual benchmarks + `make_metrics --check` + `resume_final.md` + 7/7 Streamlit pages OK + `P1-1`/`P2-1` fixed) | Coordinator / Builder-BenchDocs | Auditor (Read-Only) | **VERIFIED_DONE** | 1 | `reports/audit.md` | `8291d4a` |
| W5-AUD | 5 | Read-only Final Audit Round 2 (`AUDIT_VERDICT: PASS` — **0 P0 / 0 P1**) | - | Auditor (Read-Only) | **VERIFIED_DONE** | 1 | `reports/audit.md` | `8291d4a` |

---

## 3. Verification & Real MVP Execution Summary

- **Independent Verification Gates (Wave 0–Wave 4)**: All 7 verification reports (`W0.md`, `W1_data.md`, `W1_engine.md`, `W2_quant.md`, `W2_exec.md`, `W3_core.md`, `W4_delivery.md`) carry explicit `VERDICT: PASS`. Full test suite: **285+ passed, 0 failed**.
- **Real MVP Pipeline & Single-Pass OOS Evaluation**:
  - `scripts/run_pipeline.py --profile mvp` (strictly `allow_test=False`): processed 657 HS300 daily stocks + 49 ZZ500 5-min stocks + 7-day Binance `aggTrades`/`bookDepth` calibration (`depth_profile_mape=0.0074`), ran 1,280 RL PPO factor trials (`10` orthogonal factors), and fitted frozen Ridge/LightGBM/CUDA GRU + PPO execution artifacts.
  - `scripts/final_eval.py --profile mvp` (single-pass `allow_test=True` on frozen artifacts): evaluated `2024-01-02..2025-12-31` A-share and `2024-12-08..10` Crypto L2 test splits.
  - `benchmarks/bench_polars_vs_pandas.py` & `benchmarks/bench_numba_vs_python.py`: verified bit-exact / `<1e-12` parity with isolated subprocess RSS polling & separate cold JIT timing.
  - `scripts/make_metrics.py --check --render-resume resume_final.md`: all 12 required resume metrics verified with full provenance in `reports/metrics.json`.
  - `streamlit run dashboard/app.py`: live health probe `200 ok` + all 7 pages verified 0 exceptions on real `reports/`.
- **Wave 5 Audit Round 1 -> Round 2**:
  - Round 1 certified **0 P0**, **1 P1 (`P1-1`: Polars negative RSS reduction wording in `make_metrics.py` / `resume_final.md`)**, and **5 P2**.
  - Round 2 certified **`AUDIT_VERDICT: PASS` (0 P0, 0 P1, 3 non-blocking advisory P2)** — full report archived at `reports/audit.md`.
