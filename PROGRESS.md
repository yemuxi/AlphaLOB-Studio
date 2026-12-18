# PROGRESS.md — AlphaLOB-Studio Task State Machine

Status Legend: `PENDING` | `BUILDING` | `READY_FOR_VERIFY` | `VERIFYING` | `REJECTED` | `VERIFIED_DONE` | `BLOCKED`

## Background Downloads
| Script | Status | Log | Notes |
|---|---|---|---|
| `scripts/download_ashare.py --profile mvp` | RUNNING | `logs/download_ashare.log` | Constituents/industry/indices done; downloading 657 HS300 daily + 200 ZZ500 5min |
| `scripts/download_crypto.py` | DONE | `logs/download_crypto.log` | All 10 dates BTCUSDT aggTrades (~18M rows) + bookDepth (288k rows) saved |

## Wave Task Table
| ID | Wave | Task | Builder | Verifier | Status | Fix Rounds | Verification Report | Last Commit |
|---|---|---|---|---|---|---|---|---|
| W0 | 0 | Env setup, frozen schema, configs, AGENTS/PROGRESS, download scripts | Coordinator | Verifier-0 | VERIFIED_DONE | 0 | `reports/verifications/W0.md` | 7872b2b |
| W1-M1 | 1 | A-share ETL, cleaning rules, AKShare cross-check | Builder-DataAShare | Verifier-Data-AntiLeak | VERIFIED_DONE | 0 | `reports/verifications/W1_data.md` | ee4de1f |
| W1-M2a | 1 | Crypto ETL, L2 calibrated simulator | Builder-DataCryptoSim | Verifier-Sim-Engine | VERIFIED_DONE | 1 | `reports/verifications/W1_engine.md` | f2abbae |
| W1-M2b | 1 | Numba @njit & pure-Python L2 matching engine (queue + latency) | Builder-Engine | Verifier-Sim-Engine | VERIFIED_DONE | 1 | `reports/verifications/W1_engine.md` | f2abbae |
| W2-M3a | 2 | Factor registry, daily/5min/microstructure features, GPU ops | Builder-Factors | Verifier-Factors-Splits | VERIFIED_DONE | 0 | `reports/verifications/W2_quant.md` | af0b193 |
| W2-M4 | 2 | Purged Walk-Forward splits, Ridge/LightGBM/GRU + ensemble | Builder-Models | Verifier-Factors-Splits | VERIFIED_DONE | 1 | `reports/verifications/W2_quant.md` | 053a03a |
| W2-M5a | 2 | CVXPY enhanced-index optimizer & multi-factor covariance | Builder-Portfolio | Verifier-Portfolio-Exec | VERIFIED_DONE | 0 | `reports/verifications/W2_exec.md` | af0b193 |
| W2-M6 | 2 | Optimal execution (TWAP/VWAP/AC/RL PPO) & IS evaluation | Builder-Execution | Verifier-Portfolio-Exec | VERIFIED_DONE | 0 | `reports/verifications/W2_exec.md` | af0b193 |
| W3-M3b | 3 | AlphaGen PPO RL factor mining, orthogonalization, Holm/DSR | Builder-RLMining | Verifier-Mining-Backtest | BUILDING | 0 | `reports/verifications/W3_core.md` | - |
| W3-M5b | 3 | A-share event backtest (T+1/limits/costs) & CNE style attribution | Builder-BacktestAttr | Verifier-Mining-Backtest | BUILDING | 0 | `reports/verifications/W3_core.md` | - |
| W4-M7a | 4 | Streamlit multi-page read-only dashboard | Builder-Dashboard | Verifier-UI-Benchmarks | PENDING | 0 | `reports/verifications/W4_delivery.md` | - |
| W4-M7b | 4 | Polars/Numba benchmarks, pipeline/final_eval/make_metrics, README/CI | Builder-BenchDocs | Verifier-UI-Benchmarks | PENDING | 0 | `reports/verifications/W4_delivery.md` | - |
| W5-AUD | 5 | Read-only final audit (anti-leak, test-lock, provenance, resume) | - | Auditor (Read-Only) | PENDING | 0 | `reports/audit.md` | - |
| FINAL | Final | End-to-end MVP run, metrics.json check, resume_final.md | Coordinator | Auditor | PENDING | 0 | `reports/audit.md` | - |

## Handoff Notes
- Active model can resume at any time by inspecting the first non-`VERIFIED_DONE` row above and reading its verification report if `REJECTED`.
