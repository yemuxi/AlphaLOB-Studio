# AGENTS.md — AlphaLOB-Studio Multi-Agent Engineering Constitution

This file is the single source of truth for Coordinator, Builder, Verifier, and Auditor agents, including across model handoffs (e.g., Claude Sonnet <-> Gemini 4 Neon).

## 1. Project Mission
Build **AlphaLOB-Studio**, a pure-Python high-performance quantitative research (QR) & development (QD) platform:
- Stack: Python 3.11+, Polars/Parquet, Numba `@njit`, PyTorch (CUDA), LightGBM, CVXPY, Streamlit/Plotly, Pytest.
- Two tracks sharing unified schemas & interfaces:
  1. **A-Share Track**: BaoStock daily/5-min + historical HS300/ZZ500 constituents (AKShare daily cross-check), daily rebalance predicting 5-day excess return vs CSI 800, next-day VWAP execution, CVXPY enhanced-index optimization, CNE-like style attribution.
  2. **Crypto L2 Track**: Real Binance `aggTrades` + `bookDepth` calibrating a synthetic L2 LOB simulator (`simulated, calibrated on Binance trades`), Numba `@njit` queue-position & latency matching engine, TWAP/VWAP/Almgren-Chriss/RL optimal execution.

## 2. Strict Separation of Execution (Builder) vs. Verification (Verifier)
Every wave enforces strict three-way separation:
1. **Coordinator**: Orchestrates waves, checks `git diff --name-only` after every agent run, updates `PROGRESS.md`, commits verified work. Does NOT write module business logic or bypass Verifiers.
2. **Builder Agents (`builder`)**:
   - May ONLY write inside their assigned `alphalob/<module>/` and `tests/<module>/` (or `dashboard/` / `benchmarks/` / `docs/` in Wave 4).
   - FORBIDDEN from modifying `alphalob/schema.py`, `configs/*.yaml`, `tests/acceptance/`, `tests/lookahead/`, `reports/verifications/`, `AGENTS.md`, or `PROGRESS.md`.
   - Cannot mark any task `VERIFIED_DONE`; reports `READY_FOR_VERIFY`.
3. **Independent Verifier Agents (`verifier`)**:
   - Always launched in a FRESH context (never shares Builder history).
   - FORBIDDEN from modifying any production source code (`alphalob/`, `dashboard/`, `scripts/`, `benchmarks/`, `configs/`, `README.md`, `docs/`).
   - Writes independent adversarial/black-box tests in `tests/acceptance/` (and `tests/lookahead/` in Wave 1) and writes `reports/verifications/<task_id>.md` with explicit `VERDICT: PASS` or `VERDICT: FAIL`.
4. **Wave 5 Final Auditor (`auditor`)**: Strictly read-only. Must certify 0 P0 and 0 P1 issues.

## 3. Anti-Cheating & Provenance Rules (NON-NEGOTIABLE)
1. **Single Source of Truth for Metrics**: All resume numbers MUST come exclusively from `scripts/make_metrics.py` -> `reports/metrics.json`, with `source_file`, `git_commit`, `config_hash`, `data_range`, `n_trials`, `provisional`, `simulated`.
2. **Zero Hardcoded Metrics**: Never hardcode backtest returns, IC, speedup, or IS reduction numbers in code, dashboard, or resume templates.
3. **Test-Period Lock**: A-share test split (`2024-01-01` to `2025-12-31`) and Crypto test dates (`2024-12-08`..`2024-12-10`) MUST NEVER be read during factor mining, hyperparameter search, or RL training. Only `scripts/final_eval.py` may evaluate test splits once.
4. **Zero Look-Ahead Bias**:
   - Causal backward-adjustment (`adj_factor`) only.
   - Every registered factor declares `lookback` and MUST pass future-data perturbation tests (`tests/lookahead/test_perturbation.py`).
   - Cross-sectional normalization uses day `t` only; model scalers fit on training window only; Purged Walk-Forward removes overlapping label windows + embargo.
5. **Honesty Disclosures**:
   - Synthetic L2 results MUST carry `simulated: true` ("based on L2 simulation calibrated on real Binance trades").
   - MVP small-sample runs MUST carry `provisional: true`.
   - If OOS metrics are weak or negative, report them truthfully — NEVER tune on OOS or cherry-pick windows.

## 4. Frozen Contracts
- `alphalob/schema.py`: All Polars schemas, NumPy structured `LOB_EVENT_DTYPE`, `FILL_RECORD_DTYPE`, and `MetricProvenance`.
- `configs/*.yaml`: All hyperparameters, splits, and cost models.

## 5. Runtime Environment
- OS: Windows, Shell: Windows PowerShell 5.1 (use `;`, never `&&` or `||`).
- Python: `.venv\Scripts\python.exe` (Python 3.11.5 + RTX 3060 CUDA).
- Every task state transition is recorded in `PROGRESS.md` so any model can resume seamlessly.
