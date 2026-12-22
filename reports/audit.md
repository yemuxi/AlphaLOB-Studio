# AlphaLOB-Studio Final Read-Only Audit Report (Full CSI 800 + Weekly 5-Day Rebalance + Val-Only Kappa Release)

- **Audit Role**: Wave 5 Strictly Read-Only Global Final Auditor
- **Release Audited**: Full CSI 800 (`1,553` historical HS300 + ZZ500 stocks, `3,642,731` daily rows) + Weekly 5-Day Rebalance (`rebalance_freq_days=5`) + 2023 Validation-Only `kappa` Grid Search (`selected_kappa=0.6`)
- **Evaluated Commit & Config Baseline**: `git_commit: 2f4ca0a` | `config_hash: f89cfe8de11f`
- **Audit Scope**: Full read-only inspection of `scripts/run_pipeline.py`, `scripts/final_eval.py`, `scripts/make_metrics.py`, `scripts/download_ashare.py`, `scripts/download_crypto.py`, `configs/*.yaml`, `alphalob/models/gru.py`, `alphalob/mining/pool.py`, `alphalob/portfolio/optimizer.py`, `alphalob/backtest/ashare_bt.py`, `alphalob/backtest/attribution.py`, `benchmarks/bench_*.py`, `dashboard/**/*.py` (all 8 files), `tests/test_no_test_leak.py`, `.gitignore`, `README.md`, `PROGRESS.md`, `data/processed/artifacts/pipeline_manifest.json`, `reports/*.json`, `reports/ablation.csv`, and `resume_final.md`.
- **Coordinator-Verified Automated Gates**:
  - Full `pytest`: **295/295 PASS** (`294/295` in sandbox + `1/1` `test_optimizer_solver_cascade_scs_and_osqp` outside sandbox due to Windows sandbox DLL restriction on `scs`).
  - Streamlit 7-page `AppTest` on full `reports/`: `PAGES_CHECKED: 7 ERRORS: []`; live probe `http://127.0.0.1:8501/_stcore/health` -> `200 ok`.
  - `scripts/make_metrics.py --check --render-resume resume_final.md`: exit code `0` (`[METRICS CHECK PASS] 12 required metrics verified`).
- **Open Defects**: **0 P0 (Critical) | 0 P1 (Major) | 6 Advisory Non-Blocking P2 (Minor)**

---

## 1. P0 (Critical) Anti-Leakage, Causality & Single-Source-of-Truth Audit — 0 Issues Found

### 1.1 Strict Test-Period Lock (`allow_test=True`) & Zero Test Leakage
1. **`allow_test=True` Isolation**:
   - `scripts/final_eval.py` is the **sole** production script invoking `allow_test=True` (`L293`, `L362`, `L527`, `L577`). It strictly loads frozen serialized artifacts (`factor_pool.pkl`, `models_bundle.pkl`, `exec_bundle.pkl`, `rl_exec_agent.pt` at `L252-275`) with **zero** retraining, refitting, factor selection, or hyperparameter tuning on test splits.
   - `scripts/run_pipeline.py` passes `allow_test=False` on every split loader, split builder, and ablation call (`L455`, `L456`, `L483`, `L484`, `L534`, `L647-648`, `L847`), filters `universe.parquet` and `min5/*.parquet` strictly `<= val_end` (`L491`, `L503`, `L507`), and calibrates the Crypto L2 simulator strictly on `train_dates` (`2024-12-01..2024-12-07`, confirmed in `reports/sim_calibration.json:7,78-86`).
   - `benchmarks/bench_polars_vs_pandas.py:116-122` filters `daily.parquet` strictly `<= val_end` (`2015-01-05..2023-12-29`, verified in `reports/bench_polars_vs_pandas.json:27`).
   - `benchmarks/bench_numba_vs_python.py:106-127` reads only `train_dates[0]` (`2024-12-01`, verified in `reports/bench_numba_vs_python.json:27`).
   - Enforced continuously by the static AST test suite in `tests/test_no_test_leak.py:114-152`.

2. **2023 Validation-Only `kappa` Search & Pre-Test Freeze Proof**:
   - `configs/portfolio.yaml:13-14,20` configures `rebalance_freq_days: 5` and `kappa_grid: [0.003, 0.02, 0.05, 0.15, 0.30, 0.60, 1.00]`.
   - `scripts/run_pipeline.py:726-798` executes Stage 4b strictly on `val_ens_df` (`tv_fold.val_dates`) and `tv_daily` (`train+val` only, `<= val_end`), with `end_date=val_end_date`, selecting the argmax of `(val_ir, val_ann_excess, kappa)` and freezing `selected_kappa` into `models_bundle.pkl` (`L811`) and `pipeline_manifest.json` (`L927`).
   - Direct audit of `reports/val_kappa_search.json:1-73` confirms:
     - `val_range`: `"2023-01-03..2023-12-29"` (strictly inside 2023 validation split; zero 2024–2025 test dates).
     - `rebalance_freq_days`: `5`; `selection_criterion`: `"max_val_net_ir"`.
     - Across all 7 grid candidates, `kappa = 0.6` is the unique maximum (`val_ir = 1.0512`, `val_ann_excess = +4.24%`, `val_avg_daily_turnover = 2.50%`), beating `0.003` (`-0.5553`), `0.02` (`-0.5558`), `0.05` (`-0.5555`), `0.15` (`-0.3369`), `0.3` (`+0.1650`), and `1.0` (`+0.7815`).
   - **Chronological Freeze Verification**:
     - `data/processed/artifacts/pipeline_manifest.json:17,20`: `selected_kappa: 0.6`, frozen at `2026-12-22T19:22:10.386259+00:00` (`git_commit: 2f4ca0a`, `config_hash: f89cfe8de11f`, `profile: full`, `provisional: false`).
     - `reports/final_eval_manifest.json:9,13`: `selected_kappa: 0.6`, evaluated once on `2024-01-02..2025-12-31` & `2024-12-08..2024-12-10` at `2026-12-22T19:49:39.484940+00:00` (**27m 29s after** train+val freeze).
     - `scripts/final_eval.py:264-272` injects frozen `models_bundle["selected_kappa"]` (`0.6`) into `portfolio_cfg` prior to single-pass test optimization (`L458-463`).

3. **`--reuse-factor-pool` Anti-Leakage Guard Verification**:
   - `scripts/run_pipeline.py:343-373` (`_load_and_validate_reused_factor_pool`), invoked eagerly at `L427-428`, enforces:
     - `FileNotFoundError` if `factor_pool.pkl` is missing (`L345-348`);
     - `ValueError` if `n_trials < 1` or `factors` is empty (`L353-360`);
     - `PermissionError("Test-period lock violation: ...")` if ANY factor has `test_ic is not None` or `test_icir is not None` (`L361-371`).
   - Checked against `alphalob/mining/pool.py:134-149` (`MinedFactor`): `test_ic` and `test_icir` are the ONLY test-evaluation fields on `MinedFactor`. Moreover, `scripts/final_eval.py:358-365` writes only `reports/factor_pool.parquet` and NEVER overwrites `data/processed/artifacts/factor_pool.pkl`.
   - Covered by adversarial unit tests in `tests/test_no_test_leak.py:570-730`.

### 1.2 Causal Audit of Refactored `alphalob/models/gru.py` (Memory-Optimized `flat_x` Index)
Line-by-line mathematical audit of `alphalob/models/gru.py:113-523` confirms **zero look-ahead or cross-stock leakage**:
- **Train-Only Normalization (`L113-146`)**: `_fit_normalizer` filters strictly to `train_dates_set` and computes per-feature median imputation and `(mean, std)` column-by-column in O(N) peak RAM.
- **Strict Temporal Upper Bound (`L190-201`, `L362-364`)**: `_build_causal_sequence_index` filters `panel_df.filter(pl.col("date") <= max_target_date)` and sorts deterministically by `["code", "date"]`; `fit_panel` additionally restricts training history to `date <= max(train_dates)`.
- **Zero Cross-Stock Bleed & Causal Window Alignment (`L227-277`, `L313-317`, `L330-339`, `L407`, `L427-430`)**:
  - Contiguous stock spans `[starts[m], ends[m])` are computed via `sub["code"].rle()` on `["code", "date"]`-sorted rows (`L227-233`).
  - For each stock `m` with selected target positions `s_pos = sel_positions[sel_lo[m]:sel_hi[m]]`, `win_start = max(starts[m], s_pos[0] - pad)` and `win_end = s_pos[-1] + 1` (`pad = seq_len - 1`, `L238-254`), strictly bounded inside `[starts[m], ends[m])`.
  - Each stock's normalized slice is copied into `flat_x[dest_start:dest_end]` where `dest_start = base + pad` (`L256-263`), leaving `pad` exact `0.0` padding rows immediately before `dest_start` in zero-initialized `flat_x`.
  - For any sample position `p` in `s_pos`, `end_idx = dest_start + (p - win_start)`. Gathering with `offsets = np.arange(-seq_len + 1, 1)` accesses `[end_idx - pad .. end_idx]`:
    - Lower index `end_idx - pad = base + (p - win_start) >= base` (never reads index `base - 1` of the prior stock; left-pads with `0.0` when `p - starts[m] < pad`).
    - Upper index `end_idx` maps identically to `sub[p]` (date `t`), NEVER reading `p + 1` (date `t + 1`).
  - Label and `(date, code)` metadata (`L278-285`) align 1-to-1 with `sel_positions` in identical `(code, date)` order.

### 1.3 Exhaustive Numerical Cross-Check: `reports/metrics.json` ↔ Source Artifacts ↔ `resume_final.md`
All **12/12** required metrics in `reports/metrics.json` were verified to full precision against their underlying source JSONs and line-by-line against `resume_final.md`:

| # | Metric Key (`reports/metrics.json`) | `metrics.json` Raw Value | Source Artifact & Raw Value | `resume_final.md` Rendered Value & Lines | Provenance (`commit` / `hash` / `prov` / `sim`) | Result |
|---|---|---|---|---|---|---|
| 1 | `bench.polars_vs_pandas.speedup_median` | `2.9318862019268552` | `reports/bench_polars_vs_pandas.json:2`: `2.9318862019268552` (`2.3725s / 0.8092s`, `n=2,000,000`, `parity=1.77e-11`) | `2.93x` (L10, L19, L28); `< 1e-5` (L19) | `2f4ca0a` / `f89cfe8de11f` / `false` / `false` | **EXACT** |
| 2 | `bench.polars_vs_pandas.peak_rss_reduction_pct` | `-32.37614191116052` | `reports/bench_polars_vs_pandas.json:5-7`: `polars=1069.82 MB`, `pandas=808.16 MB`, `-32.3761%` | `峰值 RSS 较 Pandas 增加 +32.4%（降幅 -32.4%...）` (L10, L19, L28) | `2f4ca0a` / `f89cfe8de11f` / `false` / `false` | **EXACT** |
| 3 | `factor_pool.oos_mean_rankic` | `0.07367339142492862` | `reports/factor_pool_summary.json:2,8-10`: `0.07367339142492862` (`n_factors=12`, `n_trials=3840`, `dsr_prob=0.999999999998`) | `0.0737`, `3840` trials (L11, L29, L40) | `2f4ca0a` / `f89cfe8de11f` / `false` / `false` | **EXACT** |
| 4 | `factor_pool.oos_icir` | `0.5007385634752604` | `reports/factor_pool_summary.json:4`: `0.5007385634752604` | `0.50` (L11, L29) | `2f4ca0a` / `f89cfe8de11f` / `false` / `false` | **EXACT** |
| 5 | `backtest.cost_bps_two_side` | `30.0` | `reports/backtest_summary.json:15,36-39`: `30.0` (`2×2.5 + 5.0 + 2×10.0`) | `30 bps` (L12, L29) | `2f4ca0a` / `f89cfe8de11f` / `false` / `false` | **EXACT** |
| 6 | `backtest.oos_ann_excess` | `0.03782872185418418` | `reports/backtest_summary.json:4`: `0.03782872185418418` (`ann=22.20%`, `bench=17.64%`) | `3.78%` on `2024-01-02..2025-12-31` (L12, L29, L38) | `2f4ca0a` / `f89cfe8de11f` / `false` / `false` | **EXACT** |
| 7 | `backtest.oos_ir` | `0.7495334864934557` | `reports/backtest_summary.json:6`: `0.7495334864934557` (`TE=5.13%`) | `0.75` (L12, L29) | `2f4ca0a` / `f89cfe8de11f` / `false` / `false` | **EXACT** |
| 8 | `backtest.oos_max_dd` | `0.11546483162193877` | `reports/backtest_summary.json:8`: `0.11546483162193877` (`excess_max_dd=9.09%`) | `11.55%` (L12, L29) | `2f4ca0a` / `f89cfe8de11f` / `false` / `false` | **EXACT** |
| 9 | `bench.numba_vs_python.speedup` | `24.84445284825185` | `reports/bench_numba_vs_python.json:2-6,22-23`: `24.84445284825185` (`157.41ms / 6.3357ms`, cold `496.29ms`, `bit_exact_parity=true`) | `24.84x` w/ L2 simulation disclosure (L20, L28) | `2f4ca0a` / `f89cfe8de11f` / `false` / **`true`** | **EXACT** |
| 10 | `bench.numba_vs_python.ticks_per_sec_wan` | `3156.715120476695` | `reports/bench_numba_vs_python.json:3`: `3156.715120476695` (`200k / 6.3357ms / 1e4`) | `3156.72 万笔/秒` w/ L2 simulation disclosure (L20, L28) | `2f4ca0a` / `f89cfe8de11f` / `false` / **`true`** | **EXACT** |
| 11 | `execution.is_reduction_bps_vs_twap` | `0.4427322916981407` | `reports/execution_summary.json:63-71`: `0.442732`, CI `[0.3687, 0.5171]`, fill `0.8703` (`n_episodes=72`) | `0.44 bps`, CI `[0.37, 0.52]`, fill `87.0%`, `simulated=true` (L21, L30, L39) | `2f4ca0a` / `f89cfe8de11f` / `false` / **`true`** | **EXACT** |
| 12 | `execution.is_reduction_bps_vs_vwap` | `0.44205665373371233` | `reports/execution_summary.json:91-99`: `0.442057`, CI `[0.3680, 0.5157]`, fill `0.8703` (`n_episodes=72`) | `0.44 bps`, CI `[0.37, 0.52]`, fill `87.0%`, `simulated=true` (L21, L30) | `2f4ca0a` / `f89cfe8de11f` / `false` / **`true`** | **EXACT** |

- **Zero Hardcoded Metrics**: Confirmed across `scripts/make_metrics.py`, all 8 files in `dashboard/`, `README.md`, and `resume_final.md`.
- **Mandatory Disclosures**:
  - `simulated: true` is set on all 4/4 Crypto L2 benchmark & execution metrics and disclosed prominently in `resume_final.md:3,20,21,28,30,39`, `README.md:43,131`, and `dashboard/pages/5_Optimal_Execution.py:189-194`.
  - `provisional: false` is uniform across all 12/12 metrics (full 1,553-stock CSI 800 run) and faithfully rendered at `resume_final.md:41`.
  - Self-constructed CNE attribution qualifier (`"自建类 CNE 风格归因"`) is explicitly retained at `resume_final.md:12,29`.
  - Sign-aware negative Polars RSS reduction (`-32.4%` -> Polars used `+32.4%` MORE peak RSS than Pandas) is unambiguously stated at `resume_final.md:10,19,28`.

---

## 2. P1 (Major) Provenance, Weekly Backtest Realism, Dashboard & Privacy Audit — 0 Issues Found

### 2.1 100% Uniform Provenance Integrity
- Every single one of the 12 metrics in `reports/metrics.json` carries valid `value`, existing relative `source_file`, `git_commit: "2f4ca0a"`, `config_hash: "f89cfe8de11f"`, explicit `data_range`, integer `n_trials >= 1`, and boolean `provisional`/`simulated`.
- All supporting artifacts (`reports/val_kappa_search.json`, `reports/final_eval_manifest.json`, `reports/barra_summary.json`, `reports/sim_calibration.json`, `reports/data_quality.json`, `data/processed/artifacts/pipeline_manifest.json`) match `git_commit: "2f4ca0a"` and `config_hash: "f89cfe8de11f"` 100%.

### 2.2 Weekly Rebalance & A-Share Execution Realism Audit (`reports/backtest_summary.json`)
- **Weekly Rebalance Cadence**: `rebalance_freq_days = 5` (`L17`), `n_days = 484` (`L14`), `rebalance_days = 97` (`L46, L63`; exact `ceil(484/5) = 97`).
- **Turnover Reconciliation**: `avg_daily_turnover = 2.2170%` (`0.022170372057112395`, `L12`), `avg_rebalance_turnover = 11.0623%` (`0.11062329974889072`, `L47`). Exact identity: `97 * 0.11062329974889072 / 484 = 0.022170372057112395` (zero trading on non-rebalance holding days).
- **A-Share Microstructure Rules**:
  - `enforce_t_plus_1: true`, `n_blocked_t_plus_1: 0` (`L50, L58` — expected under 5-day weekly cadence since shares settle on `t+1`; same-day T+1 sell blocking verified in unit tests).
  - `enforce_limit_up_down: true`: `n_blocked_limit_up: 210`, `n_blocked_limit_down: 42` (`L51-52, L59`).
  - `enforce_suspension: true`: `n_blocked_suspended: 800` (`L53, L60`).
  - Exact block count reconciliation: `n_blocked_buys (344) + n_blocked_sells (708) = 1,052 == 210 + 42 + 800`.
  - Liquidity cap (`max_participation_of_amount: 0.05`): `n_liquidity_clipped: 178`, `max_realized_participation: 0.05000000000000001` (`<= 5.0%` within `1e-17` IEEE-754 rounding).
- **Accounting & Cost Conservation**:
  - `max_nav_conservation_error: 0.0` (`L56`), `min_cash: 4.32e-06 >= 0` (`L57`).
  - Two-sided `30.0 bps` cost breakdown (`commission: 2.5 bps/side`, `stamp_duty_sell: 5.0 bps`, `slippage: 10.0 bps/side`): `660,866.88 + 636,852.18 + 2,643,467.54 = 3,941,186.60 CNY` matches `total_cost_cny: 3941186.601172513` (`L40-45`) to machine precision.
  - CNE-like Barra additive identity (`reports/barra_summary.json:11-23`): `cum_identity_error = 4.16e-17`, `max_daily_identity_error = 9.11e-18`, Specific Alpha share `68.42%` (`49.06%` abs share).

### 2.3 Strict Read-Only Dashboard (`dashboard/`)
- Inspected all 8 files (`dashboard/app.py`, `dashboard/data_loader.py`, `dashboard/pages/1_Overview.py` .. `6_Benchmarks.py`): **zero** imports from `alphalob.*` compute/data/model/engine/portfolio/backtest modules. Every page strictly reads pre-generated `reports/` artifacts, handles missing files gracefully, and renders provenance footers and mandatory disclosures.

### 2.4 Public Repo Privacy & Hygiene (`.gitignore`)
- `.gitignore:38-39` explicitly ignores `reports/ablation_val.csv` and `resume_final.md`, preventing local-only validation intermediates and personal resume copy from being committed to public GitHub.
- `.gitignore:16-25` excludes `data/raw/`, `data/processed/`, `logs/`, `*.parquet`, `*.pt`, `*.pkl`, while preserving compact JSON/CSV provenance reports under `reports/`.

---

## 3. Non-Blocking P2 (Minor / Advisory) Findings — 6 Items

1. **`P2-1` (`PROGRESS.md:3-4,42-53`)**: Synced to completed Full CSI 800 `2f4ca0a` release state upon closing this audit.
2. **`P2-2` (`scripts/run_pipeline.py:934-937`)**: `pipeline_manifest.json` is written to gitignored `data/processed/artifacts/pipeline_manifest.json`; provenance remains intact via tracked `reports/val_kappa_search.json` and `reports/final_eval_manifest.json`.
3. **`P2-3` (`reports/data_quality.json:52-54`)**: Upstream `akshare==1.20.81` renamed `stock_zh_a_hist` to `stock_zh_a_hist_em`; the cross-check gracefully degraded to `status: "offline_skipped"` without failing the pipeline.
4. **`P2-4` (`scripts/final_eval.py:349-364`)**: Stage 1a evaluates `AlphaFactorPool` on `test_dates` without prepending pre-test warmup rows (`oos_n_days=475` vs `484` backtest days) — strictly conservative with zero look-ahead.
5. **`P2-5` (`reports/data_quality.json:33,43-50`, `configs/data.yaml:2`)**: Static BaoStock industry snapshot yields `4.44%` `industry_unknown` across the 1,553 historical CSI 800 stocks; 5-min intraday features cover the 49 cached ZZ500 stocks (`--skip-min5` used for full daily run, safely left-joined and train-imputed); `configs/data.yaml:2` defaults to `profile: mvp` (overridden by CLI `--profile full`).
6. **`P2-6` (`dashboard/data_loader.py:39-55`, `resume_final.md:28`)**: Cosmetic — `KNOWN_REPORT_FILES` does not list `val_kappa_search.json` / `final_eval_manifest.json`, and `resume_final.md:28` has nested Chinese parentheses.

---

## 4. Final Audit Certification

- **P0 (Critical) Findings**: `0`
- **P1 (Major) Findings**: `0`
- **P2 (Advisory / Non-Blocking) Findings**: `6` (`P2-1`–`P2-6`)

VERDICT: PASS
AUDIT_VERDICT: PASS
