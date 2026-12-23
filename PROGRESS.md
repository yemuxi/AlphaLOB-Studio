# PROGRESS.md — AlphaLOB-Studio Task State Machine

> **Status**: `FULL_CSI800_BILINGUAL_DOCS_SYNCED` at `2026-12-23 19:10 +08:00`
> **Last Verified Code Baseline (Full CSI 800 + Weekly 5-Day Rebalance + Val-Only Kappa + Animated Bilingual Docs)**: `ce963c7` (`main`, 295 passed, CI green)
> **Architecture Constitution**: `AGENTS.md` & frozen `alphalob/schema.py`.
> **Quota-Safe Checkpointing**: Coordinator checkpoints `PROGRESS.md` + git commits at every Builder/Verifier milestone.

Status Legend: `PENDING` | `BUILDING` | `PAUSED_WIP` | `READY_FOR_VERIFY` | `VERIFYING` | `REJECTED` | `VERIFIED_DONE` | `BLOCKED`

---

## 1. Dataset Download Status

| Script | Status | Disk Progress | Notes |
|---|---|---|---|
| `scripts/download_crypto.py` | **DONE** | **10/10 dates** BTCUSDT `aggTrades` (~18M rows) & `bookDepth` (288k rows) in `data/raw/crypto/` (`2024-12-01..10`; test lock `12-08..10`) | Complete (`logs/download_crypto.log`) |
| `scripts/download_ashare.py --profile full --skip-min5` | **DONE** | Constituents (`18,399` rows), industry (`5,565` rows), indices DONE; **1,553/1,553** historical CSI 800 (`hs300+zz500`) daily stocks **100% DONE** (`failed=0`); **49** ZZ500 5-min stocks cached | Complete (`logs/download_ashare.log`) |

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
| UPG-1 | Upgrade | Weekly 5-day rebalance (`rebalance_freq_days=5`) + 2023 val-only `kappa` grid search (`configs/portfolio.yaml`, `optimizer.py`, `ashare_bt.py`, `run_pipeline.py`, `final_eval.py`) | Builders (Portfolio / Backtest / Pipeline) | Independent Verifier | **VERIFIED_DONE** | 0 | `reports/verifications/UPGRADE_WEEKLY_CSI800.md` | `89e0318` |
| UPG-2 | Upgrade | Full CSI 800 download (`1,553/1,553` daily stocks) + GRU 2D `flat_x` memory refactor + `--reuse-factor-pool` test-lock guard + full E2E pipeline & single-pass OOS eval | Builders (GRU / Pipeline) / Coordinator | Read-Only Final Auditor | **VERIFIED_DONE** | 0 | `reports/audit.md` | `2f4ca0a` |
| DOC-VIS | Docs | Data-driven animated SVG showcase generator (`scripts/render_readme_visuals.py` -> `assets/*.svg`), HTML-enhanced `README.md`, and synced `docs/design.md` | Builder (README Visuals & Docs) | Automated Gates (`test_w4_delivery` + `test_no_test_leak`) | **VERIFIED_DONE** | 0 | `tests/acceptance/test_w4_delivery.py` | `ce963c7` |
| DOC-I18N | Docs | Bilingual EN/ZH documentation suite (`README.md` ↔ `README.zh-CN.md`, `docs/design.md` ↔ `docs/design.zh-CN.md`) with top language switchers and full provenance compliance | Builder (Bilingual Docs) | Automated Gates (`test_w4_delivery` + anchor/link audit) | **VERIFIED_DONE** | 0 | `tests/acceptance/test_w4_delivery.py` | `pending_commit` |

---

## 3. Verification & Full CSI 800 Weekly-Rebalance Execution Summary

- **Independent Verification Gates**: All Wave 0–4 reports, `FINAL_E2E_CHECK.md`, `UPGRADE_WEEKLY_CSI800.md`, and the upgraded Full CSI 800 Read-Only Audit (`reports/audit.md`) carry explicit `VERDICT: PASS` (**0 P0 / 0 P1**). Full test suite: **295/295 PASS** (`294/295` in sandbox + `1/1` SCS DLL test confirmed on host).
- **Full CSI 800 Pipeline (`scripts/run_pipeline.py --profile full --reuse-factor-pool`, strictly `allow_test=False`)**:
  - Processed **1,553** historical CSI 800 (`HS300 + ZZ500`, `3,642,731` daily rows, `2015-01-05..2025-12-31`, `provisional=false`) + 49 ZZ500 5-min stocks + 7-day Binance `aggTrades`/`bookDepth` calibration.
  - Mined 12 orthogonal Alpha factors over **3,840** PPO trials; trained Ridge / LightGBM / CUDA GRU ensemble (`val` weights `0.189 / 0.430 / 0.381`).
  - Stage 4b **2023 validation-only `kappa` grid search** (`reports/val_kappa_search.json`, `rebalance_freq_days=5`): selected **`kappa=0.6`** (val net IR `+1.05`, val net ann excess `+4.24%`, val daily turnover `2.50%`), frozen prior to test evaluation.
- **Single-Pass Locked OOS Evaluation (`scripts/final_eval.py --profile full`, single `allow_test=True`)**:
  - **A-Share OOS (`2024-01-02..2025-12-31`, 484 days, 30 bps two-side cost, full T+1/limits/suspension/5% ADV cap)**:
    - RL Factor Pool OOS RankIC **`0.0737`**, ICIR **`0.5007`** (t-stat `10.91`, DSR prob `1.0000`).
    - Ensemble OOS RankIC **`0.0526`**, ICIR **`0.3746`**, Long-Short Sharpe **`3.99`**.
    - Enhanced Index Net OOS Ann Excess **`+3.78%`** (Portfolio `+22.20%` vs CSI 800 `+17.64%`), OOS IR **`0.75`**, Sharpe **`1.22`**, Calmar **`1.92`**, Max DD **`11.55%`** (Excess Max DD **`9.09%`**), Avg Daily Turnover **`2.22%`** (97 weekly rebalance days, 2-year cost drag **`3.19%`**), `max_nav_conservation_error=0.0`.
    - CNE-like Barra Attribution: Specific Alpha **`+7.19%`** (**`68.4%`** of gross active return), identity error `4.16e-17`.
  - **Crypto L2 OOS (`2024-12-08..2024-12-10`, 72 paired episodes, `simulated=true`)**:
    - RL PPO IS **`0.27 bps`** vs TWAP **`0.71 bps`** / VWAP **`0.71 bps`** / Almgren-Chriss **`0.65 bps`** -> paired IS reduction **`+0.44 bps`** (95% CI `[+0.37, +0.52]` bps, fill ratio `87.0%`).
- **Engineering Benchmarks (`git_commit: 2f4ca0a`, `config_hash: f89cfe8de11f`)**:
  - Polars vs Pandas (2M full CSI 800 rows): median speedup **`2.93x`**, parity `1.77e-11`, peak RSS reduction `-32.38%` (disclosed sign-accurately).
  - Numba `@njit` vs Python L2 engine (`simulated=true`, 200k events, `bit_exact_parity=true`): warm speedup **`24.84x`**, throughput **`3,156.72 万 Tick/秒`**.
- **Provenance & Dashboard**:
  - `scripts/make_metrics.py --check --render-resume resume_final.md`: **12/12 metrics PASS** (`provisional=false`, local-only `resume_final.md` gitignored).
  - Streamlit 7-page `AppTest` (`PAGES_CHECKED: 7 ERRORS: []`) + live server probe (`200 ok`).
