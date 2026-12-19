# PROGRESS.md — AlphaLOB-Studio Task State Machine & Pause Handoff

> **Status**: `RUNNING (Resumed Wave 3)` at `2026-12-19 08:33 +08:00`
> **Last Verified Git Commit (Wave 0–Wave 2)**: `890d9a9` (`master`); pause snapshot `c26bed5`
> **Architecture Constitution**: Read `AGENTS.md` and `alphalob/schema.py` before resuming.
> **Quota-Safe Checkpointing**: Agents cannot read platform 5h quota %, so Coordinator checkpoints `PROGRESS.md` + git commit at every single Builder/Verifier milestone.

Status Legend: `PENDING` | `BUILDING` | `PAUSED_WIP` | `READY_FOR_VERIFY` | `VERIFYING` | `REJECTED` | `VERIFIED_DONE` | `BLOCKED`

---

## 1. Background Dataset Download Status

| Script | Status | Disk Progress | Log / Resume Command |
|---|---|---|---|
| `scripts/download_crypto.py` | **DONE** | **10/10 dates** BTCUSDT `aggTrades` (~18M rows) & `bookDepth` (288k rows) in `data/raw/crypto/` (`2024-12-01`..`2024-12-10`; test lock on `12-08`..`12-10`) | `logs/download_crypto.log` (complete) |
| `scripts/download_ashare.py --profile mvp` | **PAUSED_FOR_MVP_RUN (Resumable)** | Constituents (`18,399` rows), industry (`5,565` rows), indices DONE; **657/657** historical HS300 daily stocks **100% DONE** (`failed=0`); **49/200** ZZ500 5-min stocks (`2022–2025`) cached cleanly for MVP run | Resume full 200 min5 later via `.venv\Scripts\python scripts\download_ashare.py --profile mvp` |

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
| W3-M5b | 3 | A-share event backtest (`T+1`, limits, suspension, 5% liquidity cap, costs) & CNE-like Barra style attribution (`analytics/`, `backtest/`) | Builder-BacktestAttr | Verifier-Mining-Backtest | **VERIFIED_DONE** | 1 | `reports/verifications/W3_core.md` | `e34c208` |
| W4-M7a | 4 | Streamlit multi-page read-only dashboard (`dashboard/app.py`, `dashboard/pages/`) | Builder-Dashboard | Verifier-UI-Benchmarks | **VERIFIED_DONE** | 1 | `reports/verifications/W4_delivery.md` | `c4ea058` |
| W4-M7b | 4 | Polars vs Pandas RSS/speed & Numba vs Python benchmarks, `scripts/run_pipeline.py`, `scripts/final_eval.py`, `scripts/make_metrics.py`, `README.md`, `docs/design.md`, GitHub CI | Builder-BenchDocs | Verifier-UI-Benchmarks | **VERIFIED_DONE** | 1 | `reports/verifications/W4_delivery.md` | `c4ea058` |
| W5-AUD | 5 | Read-only Final Audit (anti-leakage, test-period single-read lock, `metrics.json` provenance, zero hardcoded numbers, disclosures) | - | Auditor (Read-Only) | **PENDING** | 0 | `reports/audit.md` | - |
| FINAL | Final | End-to-end MVP pipeline run on real data, `make_metrics.py --check`, `resume_final.md` (with `provisional: true`) | Coordinator | Auditor | **BUILDING** | 0 | `reports/audit.md` | - |

---

## 3. 已完成并通过独立验收的工作（Wave 0 – Wave 2）

所有 Wave 0、Wave 1、Wave 2 模块均严格通过「Builder 实现 → Coordinator `git diff` 越权审计 → 全新上下文独立 Verifier 验收 →（若 FAIL 打回修复并二次复验）」闭环，累计已通过 **180+ 项单测与独立对抗验收测试**：

1. **Wave 0（环境与冻结契约 — `W0.md` PASS, 36/36）**：
   - `.venv`（Python 3.11.5 + PyTorch `2.6.0+cu124` RTX 3060 CUDA + Polars `2.2.0` + Numba `0.68.1` + LightGBM `4.7.0` + CVXPY `1.9.4`/CLARABEL/OSQP + Streamlit/Plotly + BaoStock/AKShare）。
   - 冻结契约 `alphalob/schema.py`、`alphalob/config.py`、5 份 `configs/*.yaml`、`AGENTS.md`、可断点续传下载脚本 `scripts/download_ashare.py` 与 `scripts/download_crypto.py`。
2. **Wave 1（数据底座、L2 仿真器与撮合引擎 — `W1_data.md` PASS 31/31 + `W1_engine.md` R2 PASS 61/61）**：
   - `alphalob/data/clean.py`, `ashare.py`：严格因果后复权、流通市值因果前填、停牌/分板块涨跌停（含创业板 2020-08-24 10%→20%、科创板 20%、ST 5%、一字板）、5 分钟异常跳价、PIT 历史成分股、AKShare 校验函数、测试期锁。
   - `tests/lookahead/test_perturbation.py`：由独立 Verifier 构建的可复用未来数据扰动套件（自动覆盖 `FACTOR_REGISTRY` 全部因子）。
   - `alphalob/data/crypto.py`, `calibrate.py`, `alphalob/sim/lob_sim.py`：基于真实 Binance 训练日（`12-01..12-07`）校准（`depth_profile_mape=0.0074`），`simulated=True` 声明，Numba 生成 `LOB_EVENT_DTYPE` 事件流（~327 万笔/秒）。
   - `alphalob/engine/queue_models.py`, `latency.py`, `lob_engine.py`：Numba `@njit` 与纯 Python 逐笔对拍 100% 一致，支持 3 种队列模型、双向延迟与 `InteractiveLOBEnv`；Fix Round 1 已彻底修复初始快照重复计数、多档扫盘交叉盘口（10,000 笔真实成交 287,115 时间戳 0 次交叉）与 `t0` feed 延迟泄露；预热后 60k 事件提速 **23.04x**。
3. **Wave 2（特征与算子、滚动模型、CVXPY 组合优化、最优执行 — `W2_quant.md` R2 PASS 58/58 + `W2_exec.md` PASS 33/33）**：
   - `alphalob/factors/`：17 个注册日频因子（全部通过自动未来扰动测试）、6 个 5 分钟日内聚合特征、42 个 CPU/CUDA 一致且严格因果的 PyTorch 算子（`OP_REGISTRY`）、OFI/VPIN/盘口偏度/micro-price 微结构特征。
   - `alphalob/models/`：Purged Walk-Forward（严格 `i + horizon + embargo < boundary` 零重叠）、Ridge、LightGBM、RTX 3060 CUDA GRU、验证集 IC 加权融合与 4 组消融；Fix Round 1 已修复多折 `allow_test=False` 下后续折验证集被误删缺陷（经 `±1e9` 未来扰动验证逐位隔离）。
   - `alphalob/portfolio/`：因果多因子协方差（对称正定）、双边千分之 3 交易成本核算、`EnhancedIndexOptimizer`（`power(1.5)` 凸冲击项 + 行业/市值中性 + 换手/可交易锁 + 不可行软松弛降级）。
   - `alphalob/execution/`：TWAP、VWAP（仅训练日拟合）、Almgren-Chriss（精确 `sinh` 闭式轨迹）、`OptimalExecutionEnv`（遵循 `feed_latency_ns` 因果隔离）、`PPOExecutionAgent`（训练/测试日严格硬锁）、配对 IS 95% Bootstrap CI 与延迟/队列敏感性扫描。

---

## 4. 未完成的待办事项（含当前未提交 WIP 文件清单）

### A. Wave 3（进行中，已暂停 — 本地存在以下未提交 WIP 文件）
- **W3-M3b (`alphalob/mining/`)** — WIP 文件已写完，单测在暂停时正在运行中尚未确认通过：
  - 未提交文件：`alphalob/mining/stats.py`, `alphalob/mining/pool.py`, `alphalob/mining/rl_env.py`, `alphalob/mining/policy.py`, `alphalob/mining/ppo.py`, `tests/mining/test_mining.py`
  - 剩余工作：跑通 `.venv\Scripts\python -m pytest tests/mining/test_mining.py -v`，修复可能报错后交独立 `Verifier-Mining-Backtest` 验收。
- **W3-M5b (`alphalob/analytics/` + `alphalob/backtest/`)** — 仅完成前半部分：
  - 未提交 WIP 文件：`alphalob/analytics/ic.py`, `alphalob/analytics/perf.py`, `alphalob/analytics/barra.py`
  - **尚未创建的文件**：`alphalob/backtest/ashare_bt.py`（T+1/涨跌停/停牌/5%成交上限/成本核算事件回测）、`alphalob/backtest/attribution.py`、`tests/backtest/test_backtest.py`
  - 剩余工作：补齐上述 3 个文件并跑通单测，交独立 `Verifier-Mining-Backtest` 验收。

### B. Wave 4（待启动）
- **W4-M7a (`dashboard/`)**：Streamlit 多页纯只读看板（仅读 `reports/`，展示净值/超额/回撤、因子池、模型消融、Barra 风格归因、最优执行与延迟/队列敏感性、Polars/Numba 压测，并明确显示 `provisional` 与 `simulated` 标识）。
- **W4-M7b (`benchmarks/`, `scripts/`, `docs/`, `README.md`, `.github/`)**：
  - `benchmarks/bench_polars_vs_pandas.py`（子进程 + `psutil` 测真实峰值 RSS，多次取中位数）
  - `benchmarks/bench_numba_vs_python.py`（排除首次 JIT 编译时间并单独报告）
  - `scripts/run_pipeline.py --profile mvp`（训练/验证期端到端流水线）
  - `scripts/final_eval.py`（唯一允许读取测试期的评估脚本，`allow_test=True`）
  - `scripts/make_metrics.py`（聚合 `reports/metrics.json` 与溯源校验 `--check`）
  - `tests/test_no_test_leak.py`、`README.md`、`docs/design.md`、GitHub Actions CI。
- **独立验收**：`Verifier-UI-Benchmarks` 产出 `tests/acceptance/test_w4_delivery.py` 与 `reports/verifications/W4_delivery.md`。

### C. Wave 5 & Final（待启动）
- **后台数据补完**：恢复 `scripts/download_ashare.py --profile mvp` 下载剩余 140 只沪深 300 日线（约 15–20 分钟）与 200 只中证 500 5 分钟线（若赶时间可先加 `--skip-min5` 用全量 657 只日线跑完初版，再补分钟线）。
- **端到端实测运行**：执行 `run_pipeline.py --profile mvp` → `final_eval.py` → `make_metrics.py --check` → 两个压测脚本。
- **W5-AUD**：派发只读 `auditor` 子智能体全局审计，输出 `reports/audit.md`（必须 0 P0 / 0 P1）。
- **最终交付**：严格依据 `reports/metrics.json` 生成 `resume_final.md`（标注 `provisional: true` 与 L2 `simulated: true`），完成全部交付与 walkthrough。

---

## 5. 下一步恢复执行计划（Resume Checklist）

下次继续（无论使用 Claude 还是 Gemini）只需按以下顺序执行：

1. **恢复后台数据下载（可选同时进行）**：
   - 在沙箱外运行 `.venv\Scripts\python scripts\download_ashare.py --profile mvp`（断点续传，从第 518/657 只日线继续；如想最快跑通初版可先加 `--skip-min5`）。
2. **收尾 Wave 3 执行层（先不删已有 WIP 文件）**：
   - 派发 `Builder-RLMining` 检查并跑通已有 `alphalob/mining/*` + `tests/mining/test_mining.py`。
   - 派发 `Builder-BacktestAttr` 审阅已有 `alphalob/analytics/{ic,perf,barra}.py`，并补齐 `alphalob/backtest/ashare_bt.py`、`attribution.py` 与 `tests/backtest/test_backtest.py`。
   - 协调者核查 `git status/diff` 无越权后提交，派发全新上下文 `Verifier-Mining-Backtest` 写入 `tests/acceptance/test_w3_core.py` 与 `reports/verifications/W3_core.md`。
3. **执行并验收 Wave 4**：并行派发 `Builder-Dashboard` 与 `Builder-BenchDocs`，越权审计后派发 `Verifier-UI-Benchmarks` 验收。
4. **运行真实 MVP 端到端链路与压测**：执行全量 `pytest`、Polars/Numba 压测、`run_pipeline.py --profile mvp`、`final_eval.py`、`make_metrics.py --check` 并验证 `streamlit run dashboard/app.py` 可正常启动。
5. **Wave 5 只读 Auditor 终审 & 生成 `resume_final.md`**：0 P0 / 0 P1 通过后输出最终简历实测回填稿。
