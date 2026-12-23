# AlphaLOB-Studio 技术设计文档

> 🌐 [English](design.md) | **简体中文** &nbsp;·&nbsp; [返回中文 README](../README.zh-CN.md)

本文档系统阐述 AlphaLOB-Studio 在数据因果性、模型验证、组合优化、L2 限价订单簿撮合与防作弊溯源方面的核心工程不变量、数学建模公式与安全门禁设计。

---

## 1. 严格因果性与零未来函数（Zero Look-Ahead）架构

1. **严格因果向后复权（`adj_factor`）**：
   - 传统前复权在未来发生分红送转时会回溯重算历史价格，从而破坏历史序列对未来数据扰动的不变性。
   - AlphaLOB-Studio 将每只证券首个可观测交易日的 `adj_factor` 归一化为 `1.0`，并随历史事件向后累乘（`adj_close_t = close_t * adj_factor_t`）。对任意 `> t` 日期行情的修改均不会影响 `<= t` 的任何复权价格，保证逐比特一致。
2. **时点历史成分股（Point-in-Time Constituents）**：
   - `build_universe` 严格通过向后 `join_asof(strategy="backward")`（满足 `query_date <= date`）将半年度沪深 300 / 中证 500 历史成分股快照展开至日频面板，彻底消除幸存者偏差。
3. **因子注册表与自动化未来数据扰动门禁**：
   - 所有通过 `@register_factor(name, lookback=...)` 注册的日频因子均会自动纳入 `tests/lookahead/test_perturbation.py` 门禁校验：对截断日 `t` 之后的价格与成交量施加剧烈扰动，断言 `<= t` 时刻的全部因子输出完全不变。
   - `cross_sectional_normalize` 严格在 `over("date")` 截面内部计算当日中位数、MAD 去极值（`k = 5.0`）与 z-score 标准化，绝不跨日泄漏分布统计量。
4. **次日 VWAP 标签与执行对齐**：
   - 第 `t` 日收盘后生成的交易信号统一按第 `t + 1` 日复权 VWAP（`adj_vwap_{t+1}`）建仓，并于第 `t + 1 + horizon` 日复权 VWAP（`adj_vwap_{t+1+horizon}`）平仓，与事件驱动回测引擎的实际撮合时点严格一致。

---

## 2. Purged Walk-Forward 滚动验证与多重检验控制

1. **Purge + Embargo 零重叠隔离（`alphalob/models/splits.py`）**：
   - 由于交易日索引 `i` 处的每条观测样本都携带跨越 `[i, i + horizon]` 区间的前瞻收益标签，对于起始于 `boundary_idx` 的任意切分边界，训练集仅保留满足以下严格不等式的早期样本：
     $$i + \text{horizon} + \text{embargo} < \text{boundary\_idx}$$
   - `verify_fold_zero_overlap` 在每一折上强制断言严格时间单调性、样本互斥性、零标签窗口重叠以及完整 Embargo 隔离期。
2. **纯训练集预处理与验证集集成**：
   - `RidgeAlphaModel`（`StandardScaler` + 中位数缺失填充）与 `GRUAlphaModel`（逐特征中位数与 z-score 标准化）均严格仅在 `train_dates` 行上拟合统计参数。
   - `ICWeightedEnsemble` 严格依据 `val` 验证集预测表现学习非负归一化集成权重（采用 `max(val_ic, 0)`，全非正时退化为等权）。
3. **AlphaGen 强化学习因子挖掘与多重检验校正（`alphalob/mining/`）**：
   - 语法受限逆波兰表达式（RPN）环境 `RPNExpressionEnv` 在每一步动态屏蔽非法动作，确保 100% 采样生成的公式语法合法。
   - `AlphaFactorPool` 对评估过的每一个候选因子单调累计 `n_trials`（永不清零），执行正交相关性去重（`max_abs_corr <= 0.70`），在训练集上拟合协同 Ridge 因子池权重，并计算两项多重检验统计量：
     - **Holm-Bonferroni** 逐步下降校正 p 值（基于总试验次数 `n_trials`）。
     - **Deflated Sharpe Ratio（DSR）**：遵循 Bailey & López de Prado（2014），结合偏度/峰度修正标准误及基于欧拉-马歇罗尼常数的零假设最大夏普期望进行折扣评估。

### 2.4 内存优化的因果 2D `flat_x` GRU 滑窗索引（`alphalob/models/gru.py`）
- 朴素的逐样本序列展开方式会在主机内存中构造形状为 $(N_{\text{samples}}, L, F)$ 的稠密 3D 张量。在完整的 1,553 只中证 800 成分股面板上（约 210 万有效股票日、$L = 20$、$F \approx 30$），稠密 3D 张量叠加中间副本会消耗数 GB 冗余内存，极易在单机工作站或 GPU 上触发 OOM。
- `GRUAlphaModel._build_causal_sequence_index` 用紧凑的 2D `float32` 数组 `flat_x`（形状 $(N_{\text{padded}}, F)$）与 1D `int64` 索引数组 `end_indices` 替代 3D 张量：
  1. 首先严格按 `date <= max(target_dates)` 截断面板并按 `(code, date)` 确定性排序。
  2. 利用 Polars 游程编码（`rle()`）定位每只股票的连续切片；对每只股票仅保留 `[first_sel - (seq_len - 1), last_sel]` 区间内的精确因果历史，并在其前端拼接 `seq_len - 1` 行显式零填充。
  3. 小批量训练与推理时，通过向量化索引 `flat_x[batch_end_idx[:, None] + offsets[None, :]]`（其中 `offsets = np.arange(-seq_len + 1, 1)`）按需即时提取滑窗序列。
- 由于相邻股票的数据块之间均以 `seq_len - 1` 个零行严格分隔，提取出的时序窗口**绝不会跨股票串扰**，在计算结果上与标准单股左填充因果序列保持逐比特一致，同时将峰值内存占用降低约 40 倍（约 `seq_len` 倍的序列去重收益叠加 $O(N)$ 逐列纯训练集标准化）。

---

## 3. CVXPY 指数增强凸优化组合构建

在每个调仓日 $t$，`EnhancedIndexOptimizer` 求解如下凸优化问题：

$$\max_{w \in \mathbb{R}^N} \quad \alpha_t^\top w - \gamma w^\top \Sigma_t w - \kappa \|w - w_{t-1}\|_1 - c \sum_{i=1}^N |w_i - w_{t-1,i}|^{1.5}$$

受限于以下约束条件：
- 满仓投资约束：$\mathbf{1}^\top w = 1$
- 权重上下界与 A 股可交易性锁定：$\text{lb}_t \le w \le \text{ub}_t$（停牌股锁定为 $w_{t-1}$；一字涨停股禁止买入即 $w \le w_{t-1}$；一字跌停股禁止卖出即 $w \ge w_{t-1}$）
- 行业主动暴露中性：$|A_t (w - w_b)| \le 0.02$
- 市值风格主动暴露中性：$|s_t^\top (w - w_b)| \le 0.10$
- 单边换手率上限：$\frac{1}{2} \|w - w_{t-1}\|_1 \le 0.30$

**圆锥规划求解策略**：
- 市场冲击成本项 $\sum |w_i - w_{t-1,i}|^{1.5}$ 严格建模为规范凸幂锥（`cp.power(t, 1.5)` 配合上境图约束 $|w - w_{t-1}| \le t$）。
- 求解器优先调用精确支持幂锥的圆锥求解器（`CLARABEL`、`SCS`）；仅当圆锥求解失败时，才回退至二次规划求解器（`OSQP`）搭配凸二次代理项；若在极端停牌 / 涨跌停锁定状态下出现不可行情形，则依次启用 L1 软松弛与有界单纯形投影以保证优雅降级求解。
- 风险协方差矩阵 $\Sigma_t$ 由 `estimate_multifactor_cov` 严格使用 $\le t$ 的历史收益因果估计，并通过 `_ensure_psd` 投影至对称半正定空间。

### 3.1 5 日周频调仓节奏与 2023 验证集 `kappa` 网格搜索
- 由于预测目标为未来 5 个交易日的超额收益（`label_horizon_days: 5`），日频调仓会频繁交易衰减噪声并承受高昂的 A 股双边交易成本拖累（`cost_bps_two_side: 30.0`）。
- `configs/portfolio.yaml` 将组合调仓节奏对齐至周频（`backtest.rebalance_freq_days: 5`），在非调仓日自然持有漂移权重，同时每日仍严格执行盯市净值核算、`T+1` 限制、分板块涨跌停锁定、停牌锁定以及单日成交额 5% 参与率上限。
- **Stage 4b 纯验证集 `kappa` 寻优（`scripts/run_pipeline.py`）**：
  - 严格在 `allow_test=False` 下，仅于 `tv_fold.val_dates`（2023 年验证集）遍历 `portfolio.kappa_grid`（`[0.003, 0.02, 0.05, 0.15, 0.30, 0.60, 1.00]`），依次运行 `optimize_portfolio_series` 与 `AShareBacktester`（`end_date=val_end_date`），将每个候选参数的净超额收益、IR、Sharpe、最大回撤、日均换手率与交易成本损耗完整写入 `reports/val_kappa_search.json`。
  - 依据 `max_val_net_ir` 准则选出最优换手惩罚系数 `selected_kappa`（平局时依次优先更高验证集净超额收益及更高 `kappa`），并与 `rebalance_freq_days` 一同冻结保存至 `artifacts/models_bundle.pkl`。
- **一次性冻结评估消费（`scripts/final_eval.py`）**：
  - `scripts/final_eval.py` 直接从 `artifacts/models_bundle.pkl` 加载冻结的 `selected_kappa` 与 `rebalance_freq_days`，不在测试集上进行任何再寻优或再拟合，确保锁定的 2024–2025 样本外测试集零超参数泄漏。

---

## 4. 校准混合 L2 限价订单簿仿真器与 `hftbacktest` 排队模型

1. **混合实证校准（`alphalob/data/calibrate.py`、`alphalob/sim/lob_sim.py`）**：
   - 严格仅在 Binance `train_dates` 上执行校准（`allow_test=False`）。
   - 从实证 `bookDepth` 累计深度带拟合指数盘口深度衰减系数 $\alpha$，并从 1 秒 `aggTrades` 分桶拟合有向成交量的短期价格冲击；据此反解 Cont-Stoikov-Talreja 稳态到达率与撤单率 $q_k = \lambda_k / \theta$。
   - 在仿真事件流中，真实 Binance `aggTrades` 原样重放为 `EVENT_TRADE_MARKET`，同时围绕实时成交锚点仿真生成限价挂单与撤单事件，且保证盘口零交叉伪影。
2. **扁平数组 Numba `@njit` 撮合引擎（`alphalob/engine/lob_engine.py`）**：
   - 采用按 `price_tick - base_tick` 索引的扁平 `np.float64` 深度数组（`bid_depth`、`ask_depth`）及预分配挂单槽位——`@njit` 内核中零 Python 字典开销。
   - `run_matching_numba` 与纯 Python 参考实现 `run_matching_python` 的逐笔比特一致性已在单元测试与 `benchmarks/bench_numba_vs_python.py` 中实现机械校验。
3. **队列位置推进模型（`alphalob/engine/queue_models.py`）**：
   - 当己方挂单所在价位的市场深度因撤单（`EVENT_LIMIT_CANCEL` / `EVENT_LEVEL_SET`）由 $Q_{\text{prev}}$ 下降至 $Q_{\text{new}}$ 时，前方排队量 `ahead_qty` $q_a$ 按选定的 `hftbacktest` 风格模型更新：
     - **风险厌恶模型（`risk_averse`）**：保守假设所有撤单均发生在己方订单之后（$q_a' = \min(q_a, Q_{\text{new}})$）。
     - **等比例模型（`proportional`）**：假设撤单按排队位置均匀比例发生（$q_a' = q_a \cdot \frac{Q_{\text{new}}}{Q_{\text{prev}}}$）。
     - **概率幂函数模型（`prob_power`，默认 $\alpha = 2.0$）**：引入凸概率权重 $f(x) = x^\alpha$，刻画队列尾部更高的撤单倾向。
4. **双向通信延迟建模（`alphalob/engine/latency.py`）**：
   - `InteractiveLOBEnv` 同时维护两个严格同步的盘口视图：交易所当前时刻 `current_ts_ns` 的真实盘口，以及经下行行情延迟后的策略可见盘口（`current_ts_ns - feed_latency_ns`）。策略发出的下单与撤单指令同样须经历上行 `order_latency_ns`（及可选固定种子抖动）后才到达交易所撮合引擎。
5. **防博弈执行缺口指标（`alphalob/execution/is_metrics.py`）**：
   - 正值 `is_bps` 表示执行成本（滑点），负值表示价格改善。
   - 执行周期结束时任何未成交余量均按 `max(raw_opp_bps, 0.0) + unfilled_penalty_bps` 计提机会成本与未成交罚金，从机制上杜绝策略在有利价格漂移时故意不成交以刷低 IS 的博弈行为。

---

## 5. 防作弊指标溯源与测试集机械加锁

1. **测试集单次读取锁（Test-Period Single-Read Lock）**：
   - `load_ashare_split`、`load_crypto_split`、`AlphaFactorPool.evaluate_on_split`、`fixed_date_split`、`run_ablation_study` 与 `evaluate_execution_suite` 默认均设置 `allow_test=False`，未显式传入 `allow_test=True` 时访问测试集将直接抛出 `PermissionError`。
   - `tests/test_no_test_leak.py` 对 `alphalob/`、`scripts/` 与 `benchmarks/` 下的全部 `.py` 文件执行静态 AST 审计，验证 `allow_test=True` **仅出现**在 `scripts/final_eval.py` 中，且锁定测试日期字面量永不出现在任何训练或基准测试代码路径中。
2. **单一可信源（`reports/metrics.json`）与视觉看板溯源**：
   - `scripts/make_metrics.py` 将所有分模块 JSON 报告统一汇总为 `MetricProvenance` 记录（定义于 `alphalob/schema.py`）。
   - `--check` 门禁校验指标键完整性、数值有限性、`source_file` 磁盘存在性、合法的 `git_commit` / `config_hash` / `data_range` / `n_trials`、所有仿真 L2 与执行指标的 `simulated: true` 标记，以及 `dashboard/` 与 `scripts/make_metrics.py` 中的零硬编码指标字面量。
   - `--render-resume` 严格依据 `reports/metrics.json` 渲染简历模板 A/B/C，自动附带 `PROVISIONAL` 提示、L2 仿真披露，并在样本外超额收益或 IR 为非正时自动切换为诚实的稳健性与衰减分析表述。
   - `scripts/render_readme_visuals.py`（纯标准库 CLI）严格从 `reports/` 实测工件（`metrics.json`、`backtest_summary.json`、`val_kappa_search.json`、`barra_summary.json`、`execution_summary.json`、`factor_pool_summary.json`、`ablation.csv`）动态渲染 README 动画 SVG 看板（`assets/hero_banner.svg`、`assets/why_and_architecture.svg`、`assets/results_showcase.svg`），零硬编码指标，内置 XML 合法性校验与自动化溯源/透明度页脚。
