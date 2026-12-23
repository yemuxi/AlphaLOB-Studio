<div align="center">

<img src="assets/hero_banner.svg" alt="AlphaLOB-Studio 项目横幅" width="100%" />

<p align="center">
  <a href="https://github.com/yemuxi/AlphaLOB-Studio/actions/workflows/ci.yml"><img src="https://github.com/yemuxi/AlphaLOB-Studio/actions/workflows/ci.yml/badge.svg" alt="CI 构建状态" /></a>
  <a href="#快速复现"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat&logo=python&logoColor=white" alt="Python 3.11+" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-10B981?style=flat" alt="MIT 开源协议" /></a>
  <a href="#系统架构"><img src="https://img.shields.io/badge/Stack-Polars%20%7C%20PyTorch%20CUDA%20%7C%20CVXPY%20%7C%20Numba-0EA5E9?style=flat" alt="技术栈" /></a>
  <a href="#指标溯源清单"><img src="https://img.shields.io/badge/Provenance-Zero%20Hardcoded%20Metrics-8B5CF6?style=flat" alt="零硬编码指标溯源" /></a>
</p>

<p align="center">🌐 <a href="README.md">English</a> &nbsp;|&nbsp; <b>简体中文</b></p>

<p align="center">
  <b><a href="#为什么做--如何实现--核心价值">为什么做 · 如何实现 · 核心价值</a></b> &nbsp;·&nbsp;
  <b><a href="#实测效果看板">实测效果看板</a></b> &nbsp;·&nbsp;
  <b><a href="#双轨工程设计">双轨工程设计</a></b> &nbsp;·&nbsp;
  <b><a href="#系统架构">系统架构</a></b> &nbsp;·&nbsp;
  <b><a href="#快速复现">快速复现</a></b> &nbsp;·&nbsp;
  <b><a href="#指标溯源清单">指标溯源</a></b> &nbsp;·&nbsp;
  <b><a href="docs/design.zh-CN.md">技术设计文档</a></b>
</p>

</div>

---

## 为什么做 · 如何实现 · 核心价值

> **AlphaLOB-Studio** 是一个纯 Python 高性能多层级量化研究（QR）与量化开发（QD）一体化平台：将 **A 股中证 800 多频量价 Alpha 挖掘与 CVXPY 凸优化组合管理** 与 **Numba `@njit` L2 限价订单簿撮合引擎及强化学习最优执行** 统一在同一套严格防未来函数（Zero Look-Ahead）、测试集机械加锁（Single-Read Test Lock）与端到端指标溯源体系之下。

<div align="center">
  <img src="assets/why_and_architecture.svg" alt="项目动机、工程架构与核心价值总览" width="100%" />
</div>

---

## 实测效果看板

> 下方所有展示数据均由 `scripts/render_readme_visuals.py` **从 `reports/` 产出的实测工件动态渲染生成**——源码、看板页面与本 README 中均**不存在任何硬编码指标**。加密货币 L2 引擎基准测试与最优执行评估均显式标注 `simulated=true`（`calibrated on real Binance trades and bookDepth`），Barra 风格归因采用自建 CNE-like 风格因子体系。

<div align="center">
  <img src="assets/results_showcase.svg" alt="AlphaLOB-Studio 实测研究与执行效果看板" width="100%" />
</div>

---

## 双轨工程设计

<table>
  <tr>
    <th width="50%" align="left">轨道 1 · A 股多频 Alpha 挖掘与凸优化组合管理</th>
    <th width="50%" align="left">轨道 2 · 加密货币 L2 撮合引擎与 RL 最优执行（<code>simulated=true</code>）</th>
  </tr>
  <tr>
    <td valign="top">
      <ul>
        <li><b>时点成分股（PIT）与因果 ETL</b>：基于 BaoStock 日频 / 5 分钟 OHLCV 与历史沪深 300 / 中证 500 成分股，采用向后 <code>join_asof</code> 消除幸存者偏差，配合严格因果向后复权 <code>adj_factor</code>、分板块涨跌停 / 停牌标记与 AKShare 日频交叉核验。</li>
        <li><b>AlphaGen 强化学习挖掘与多重检验控制</b>：17 个通过未来数据扰动门禁验证的日频基础因子 + 42 个因果 PyTorch 算子 + 语法受限逆波兰表达式（RPN）PPO 挖掘，集成正交去重（<code>max_corr &lt;= 0.70</code>）、Holm-Bonferroni 校正与 Deflated Sharpe Ratio（DSR）。</li>
        <li><b>Purged Walk-Forward 与内存优化 GRU</b>：在 <code>Ridge</code>、<code>LightGBM</code> 与 2D <code>flat_x</code> 因果 CUDA <code>GRU</code> 上执行零标签重叠 Purge + Embargo 滚动切分，并通过纯验证集 IC 加权集成模型输出。</li>
        <li><b>周频 CVXPY 指数增强与 CNE 风格归因</b>：精确圆锥规划 <code>power(1.5)</code> 冲击成本优化、5 交易日周频调仓、仅在 2023 验证集执行的 <code>kappa</code> 网格寻优、贴近实盘的 <code>T+1</code> / 涨跌停 / 5% 流动性上限事件驱动回测，以及自建 CNE-like Barra 风格归因。</li>
      </ul>
    </td>
    <td valign="top">
      <ul>
        <li><b>真实 Binance 数据校准（仅限训练集）</b>：基于真实 Binance 永续合约 <code>BTCUSDT</code> <code>aggTrades</code> 与 <code>bookDepth</code>，严格划分为训练集（<code>2024-12-01..2024-12-07</code>）与加锁测试集（<code>2024-12-08..2024-12-10</code>）。</li>
        <li><b>诚实透明的混合 L2 仿真器（<code>simulated=true</code>）</b>：原样重放真实 Binance 市价成交，同时基于实证盘口深度衰减与有向成交量冲击校准限价挂单与撤单过程（<code>simulated, calibrated on Binance trades and bookDepth</code>）。</li>
        <li><b>比特精确 Numba <code>@njit</code> 撮合引擎</b>：采用扁平数组订单簿结构（<code>@njit</code> 内部零 Python 字典），与纯 Python 参考实现逐笔比特一致，支持 Risk-Averse、Proportional 与 Prob-Power（<code>hftbacktest</code> 风格）三种排队模型及双向行情 / 报单延迟。</li>
        <li><b>最优执行评估与配对 Bootstrap 检验</b>：在同一随机样本对上头对头评估 <code>TWAP</code>、训练集拟合 <code>VWAP</code>、解析解 <code>Almgren-Chriss</code> 与 <code>PPOExecutionAgent</code>，输出防博弈执行缺口（IS）及 95% 配对 Bootstrap 置信区间。</li>
      </ul>
    </td>
  </tr>
</table>

---

## 系统架构

```mermaid
flowchart LR
    subgraph TrackA["轨道 1：A 股多频 Alpha 与周频指数增强组合"]
        A1["BaoStock 日频 / 5 分钟行情\n+ PIT 中证 800 历史成分股"] --> A2["因果 Polars ETL\n(adj_factor、涨跌停、停牌)"]
        A2 --> A3["17 个注册日频因子\n+ 5 分钟日内特征\n+ AlphaGen PPO 挖掘"]
        A3 --> A4["Purged Walk-Forward\nRidge / LightGBM / 2D-flat CUDA GRU\n+ 验证集 IC 加权集成"]
        A4 --> A5["纯验证集 kappa 网格寻优\n-> 周频 CVXPY 指数增强\n(power-1.5 锥优化、行业/市值中性)"]
        A5 --> A6["事件驱动回测 (T+1、双边 30bps)\n+ CNE-Like Barra 风格归因"]
    end

    subgraph TrackB["轨道 2：加密货币 L2 撮合与最优执行 (Simulated L2)"]
        B1["真实 Binance aggTrades\n+ bookDepth (仅训练集)"] --> B2["实证校准混合 L2 仿真器\n(simulated=true)"]
        B2 --> B3["Numba @njit 撮合引擎\n(3 种排队模型 + 双向延迟)"]
        B3 --> B4["最优执行算法\nTWAP / VWAP / A-C / PPO RL"]
        B4 --> B5["配对 IS 与 Bootstrap CI\n+ 延迟 / 排队敏感性扫描"]
    end

    A6 --> M["scripts/make_metrics.py\n-> reports/metrics.json"]
    B5 --> M
    M --> V["scripts/render_readme_visuals.py\n-> assets/*.svg"]
    M --> D["只读 Streamlit 研究看板\n& 简历指标自动渲染"]
```

---

## 快速复现

<details open>
<summary><b>1. 完整中证 800 端到端复现（推荐 · <code>--profile full</code>）</b></summary>

```powershell
# 1. 创建隔离的 Python 虚拟环境（Windows PowerShell 5.1）
.\scripts\setup_env.ps1

# 2. 下载真实 A 股（沪深 300 + 中证 500）与 Binance 永续合约 BTCUSDT 数据（支持断点续传）
.venv\Scripts\python scripts\download_ashare.py --profile full
.venv\Scripts\python scripts\download_crypto.py

# 3. 执行训练、因子挖掘、Purged WF 切分与 2023 验证集 kappa 网格寻优（严格 allow_test=False）
.venv\Scripts\python scripts\run_pipeline.py --profile full --seed 42
# 可选：复用已冻结的训练/验证因子池（内置守卫校验 test_ic 必须为 None）
# .venv\Scripts\python scripts\run_pipeline.py --profile full --seed 42 --reuse-factor-pool

# 4. 在加锁测试集上执行一次性冻结样本外评估
.venv\Scripts\python scripts\final_eval.py --profile full --seed 42

# 5. 运行独立进程隔离的 Polars vs Pandas 与 Numba vs Python 性能基准测试
.venv\Scripts\python benchmarks\bench_polars_vs_pandas.py
.venv\Scripts\python benchmarks\bench_numba_vs_python.py

# 6. 汇总并校验单一可信源指标 + 渲染简历模板 + 生成动态 README SVG 看板
.venv\Scripts\python scripts\make_metrics.py --check --render-resume resume_final.md
.venv\Scripts\python scripts\render_readme_visuals.py

# 7. 启动只读 Streamlit 量化研究交互看板
.venv\Scripts\streamlit run dashboard\app.py
```

</details>

<details>
<summary><b>2. 快速合成冒烟运行与全量验证套件（<code>--profile mvp --fast-smoke</code>）</b></summary>

```powershell
# 快速端到端合成冒烟测试（无需下载大体积历史数据；自动标记 provisional=true）
.venv\Scripts\python scripts\run_pipeline.py --profile mvp --fast-smoke --seed 42
.venv\Scripts\python scripts\final_eval.py --profile mvp --fast-smoke --seed 42

# 运行全量单元测试、未来数据扰动门禁、测试集防泄露 AST 审计与 Wave 1-4 验收测试
.venv\Scripts\python -m pytest -q
```

</details>

---

## 指标溯源清单

所有核心展示指标均由 `scripts/make_metrics.py` 统一汇总写入 [reports/metrics.json](reports/metrics.json)，以标准 `MetricProvenance` 结构记录完整血缘（`value`、`source_file`、`git_commit`、`config_hash`、`data_range`、`n_trials`、`provisional`、`simulated`），并由 `scripts/render_readme_visuals.py` 动态可视化。只读审计报告详见 [reports/audit.md](reports/audit.md)。

| 指标键名（`reports/metrics.json`） | 来源报告工件 | 所属轨道 | 仿真 L2（`simulated`） |
|---|---|---|---|
| `bench.polars_vs_pandas.speedup_median` | `reports/bench_polars_vs_pandas.json` | 数据工程 / QR | `false` |
| `bench.polars_vs_pandas.peak_rss_reduction_pct` | `reports/bench_polars_vs_pandas.json` | 数据工程 / QR | `false` |
| `factor_pool.oos_mean_rankic` | `reports/factor_pool_summary.json` | A 股 RL 因子挖掘 | `false` |
| `factor_pool.oos_icir` | `reports/factor_pool_summary.json` | A 股 RL 因子挖掘 | `false` |
| `backtest.cost_bps_two_side` | `reports/backtest_summary.json` | A 股事件驱动回测 | `false` |
| `backtest.oos_ann_excess` | `reports/backtest_summary.json` | A 股事件驱动回测 | `false` |
| `backtest.oos_ir` | `reports/backtest_summary.json` | A 股事件驱动回测 | `false` |
| `backtest.oos_max_dd` | `reports/backtest_summary.json` | A 股事件驱动回测 | `false` |
| `bench.numba_vs_python.speedup` | `reports/bench_numba_vs_python.json` | 加密货币 L2 撮合引擎 | `true` |
| `bench.numba_vs_python.ticks_per_sec_wan` | `reports/bench_numba_vs_python.json` | 加密货币 L2 撮合引擎 | `true` |
| `execution.is_reduction_bps_vs_twap` | `reports/execution_summary.json` | 加密货币 L2 最优执行 | `true` |
| `execution.is_reduction_bps_vs_vwap` | `reports/execution_summary.json` | 加密货币 L2 最优执行 | `true` |

---

## 防泄露治理、验证纪律与透明度声明

<details>
<summary><b>纯验证集治理机制与防泄露工程架构</b></summary>

- **测试集单次读取机械锁（Test-Period Single-Read Lock）**：所有数据加载器、切分器、因子池评估器与执行评测套件默认 `allow_test=False`，任何未经授权访问测试集的行为均抛出 `PermissionError`。`tests/test_no_test_leak.py` 通过静态 AST 扫描全仓库 `.py` 文件，从机械层面证明 `allow_test=True` **仅出现**在 `scripts/final_eval.py` 中。
- **自动化未来数据扰动门禁**：`alphalob/factors/` 中每个注册因子均声明 `lookback` 窗口并通过 `tests/lookahead/test_perturbation.py` 自动化测试，确保对截断日 `> t` 的任意行情剧烈扰动都不会改变 `<= t` 任一历史时刻的因子值（逐比特一致）。
- **纯验证集 `kappa` 冻结机制**：CVXPY 换手惩罚系数 `kappa` 严格仅在 2023 年验证集上寻优（记录于 `reports/val_kappa_search.json`，在 5 日周频调仓约束下最大化验证集净信息比率），选定后冻结写入 `artifacts/models_bundle.pkl`，再由 `scripts/final_eval.py` 一次性读取加锁测试集完成评估。
- **完整技术设计规范与审计记录**：数学建模细节、内存优化 2D `flat_x` GRU 滑窗索引、圆锥规划求解策略与排队模型机制详见 [docs/design.zh-CN.md](docs/design.zh-CN.md)（[English Version](docs/design.md)）；指标血缘与只读审计结果见 [reports/metrics.json](reports/metrics.json)、[reports/audit.md](reports/audit.md) 与开源协议 [LICENSE](LICENSE)。

</details>

<details open>
<summary><b>研究边界与诚实透明度声明</b></summary>

- **仿真 L2 限价订单簿声明（`simulated: true`）**：公开的 Binance Vision 历史归档仅提供 `aggTrades` 逐笔归集成交与粗粒度 `bookDepth` 深度快照，并非交易所原始逐笔委托（Order-by-Order ITCH）流。因此，所有 L2 撮合引擎性能基准与最优执行评测均显式标注 `simulated: true`（`"simulated, calibrated on Binance trades and bookDepth"`）。
- **MVP 冒烟与全量规模区分（`provisional` 标识）**：小样本 `--profile mvp` 本地冒烟/验证运行均自动携带 `provisional: true`，用于与完整中证 800 `--profile full` 全量运行（`provisional: false`）清晰区分。
- **自建 CNE-Like 风格归因声明**：Barra 风格超额收益归因基于自建 CNE-like 风格因子（`size`、`momentum`、`volatility`、`liquidity`、`value_bp`）构建，而非商业授权的 MSCI Barra 风险模型文件。
- **诚实内存与样本外（OOS）报告原则**：Polars 多线程向量化执行以更高的峰值 RSS 缓存占用换取更短的墙钟耗时，内存变化按真实符号如实披露而不掩饰时空权衡；对于表现偏弱或为负的样本外结果均原样报告，绝不在测试集上二次调参或挑选有利窗口。

</details>
