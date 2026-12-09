# 岩茶炭焙走水特征契约与算法规范 (`SPEC`)

## 1. 数据契约与固件代际映射

### 1.1 规范特征字段 (`v3` Canonical Frame)
| 字段名 | 类型 | 单位 | 有效区间 / 约束 | 说明 |
|---|---|---|---|---|
| `basket_id` | `str` | — | 非空标识 | 竹制焙笼唯一编号 |
| `kiln_pit_id` | `str` | — | 非空标识 | 炭焙火窟编号 |
| `cultivar` | `str` | — | `rougui` / `shuixian` / `dahongpao` / `laocong` / `qidan` | 岩茶品种 |
| `roast_stage` | `str` | — | `wenhuo` / `zhonghuo` / `zuhuo` / `dunhuo` | 当前焙火阶段 |
| `roast_ts_utc` | `str` | ISO-8601 UTC | `YYYY-MM-DDTHH:MM:SSZ` | 传感采样时刻 |
| `charcoal_bed_temp_c` | `float` | °C | `[20.0, 450.0]` | 炭床温度 |
| `leaf_moisture_pct` | `float` | % | `[1.0, 65.0]` | 茶青含水率 |
| `flue_humidity_pct` | `float` | % | `[5.0, 99.0]` | 烟道排湿相对湿度 |
| `moisture_loss_rate_pct_per_hr` | `float` | %/h | `>= 0.0` | 走水速率 |
| `ash_blanket_cm` | `float` | cm | `[0.5, 25.0]` | 盖灰厚度 |
| `roast_duration_min` | `float` | min | `>= 0.0` | 累计焙火历时 |

### 1.2 历史固件兼容规则
- `v1` 契约：`bed_temp_c` -> `charcoal_bed_temp_c`，`moisture_ratio` (0..1) -> `leaf_moisture_pct` (`* 100.0`)，`ash_depth_mm` -> `ash_blanket_cm` (`/ 10.0`)，`roast_seconds` -> `roast_duration_min` (`/ 60.0`)。
- `v2` 契约：`kiln_temp_c` -> `charcoal_bed_temp_c`，`leaf_water_pct` -> `leaf_moisture_pct`，`ash_cover_cm` -> `ash_blanket_cm`，`elapsed_min` -> `roast_duration_min`。
- 衍生表达式：支持 `moisture_loss_rate_pct_per_hr` 由 `(initial_moisture_pct - leaf_moisture_pct) / max(roast_duration_min / 60.0, 0.25)` 计算，衍生图必须为严格无环图（DAG）。

## 2. 核心数学公式与数值容限

### 2.1 Welford 单趟在线标准化
对第 $n$ 个有效观测 $x_n$：
$$\delta = x_n - \mu_{n-1}, \quad \mu_n = \mu_{n-1} + \frac{\delta}{n}, \quad \delta_2 = x_n - \mu_n, \quad M_{2,n} = M_{2,n-1} + \delta \cdot \delta_2$$
$$\sigma_n = \sqrt{\frac{M_{2,n}}{\max(n, 1)} + \epsilon}, \quad z_n = \text{clip}\left(\frac{x_n - \mu_n}{\sigma_n}, -c, c\right)$$
其中 $\epsilon = 10^{-8}$ 置于根号内部，确保高偏移（如 $10^5$ 量级）与零方差流均不产生 `NaN` 或除零。

### 2.2 探头三级兜底策略
1. `LIVE_PROBE`：探头温度有效且处于 `[temp_min_c, temp_max_c]`，且与参考时刻延迟不超过 `probe_stale_sec`。
2. `KILN_ROLLING_MEDIAN`：同一 `kiln_pit_id` 在回望窗内至少存在 `rolling_min_samples` 条有效历史温度读数时取中位数。
3. `CULTIVAR_BASELINE`：依据 `(cultivar, roast_stage)` 查品种历史基线，未命中品种时回退全局默认基线并标记 `BASELINE_GLOBAL_FALLBACK`。

### 2.3 批不变评分与 Helmholtz 自由能 OOD 判定
对于批内第 $i$ 个非占位焙笼（`is_padding == False`），按单样本特征向量独立计算三类焙火状态原始 Logits $z_i \in \mathbb{R}^3$（`UNDER_ROAST`, `OPTIMAL_WATER_LOSS`, `SCORCH_RISK`）：
$$E(z_i) = -T \cdot \left(m + \log \sum_{k} \exp\left(\frac{z_{i,k} - m}{T}\right)\right) + \lambda \|x^{\text{norm}}_i\|_2^2, \quad m = \max_k z_{i,k}$$
当 $E(z_i) > \tau_{\text{ood}}$ 或 $\|x^{\text{norm}}_i\|_2^2 > \tau_{\text{norm}}$ 时，标记 `is_ood = True` 并拒绝推荐放行。`batch=1` 与任意混合占位批次针对同一有效焙笼的最大绝对误差容限 `< 1e-6`。

### 2.4 离线 PSI 漂移与空分桶规则
对每个特征分桶 $b$，设参照占比 $p_b$、当前占比 $q_b$：
- 若 $c^{\text{ref}}_b = 0$ 且 $c^{\text{cur}}_b = 0$，标记 `BOTH_EMPTY`，PSI 贡献为 `0.0`。
- 若单侧计数为 0，标记 `REF_EMPTY` 或 `CUR_EMPTY`，并以平滑下限 $\eta = 10^{-4}$ 计算稳定贡献：
$$\text{PSI}_b = (\tilde{q}_b - \tilde{p}_b) \ln\left(\frac{\tilde{q}_b}{\tilde{p}_b}\right)$$

## 3. 退化状态与原因码
- `FUTURE_TASTING_BLOCKED`：未来审评焦味标签被时间点守卫拦截
- `DAG_CYCLE_DETECTED`：契约衍生依赖存在环路
- `PROBE_OUTAGE_MEDIAN_FALLBACK`：探头断连降级至焙窟滚动中位数
- `PROBE_OUTAGE_BASELINE_FALLBACK`：探头断连降级至品种历史基线
- `OOD_ENERGY_REJECTED`：Helmholtz 自由能或特征范数超限拒识
- `VERSION_CONFLICT`：乐观锁 `expected_version` 不匹配拒绝写入
- `AUDIT_TAMPER_DETECTED`：哈希链校验失败并阻断导出
- `STORAGE_DEGRADED_MEMORY`：数据库路径不可写时降级内存 SQLite
- `PROBE_READING_WITHDRAWN`：探头读数撤回，依赖该读数证据的调火建议被置为 `VOID`
- `FRAME_STREAM_SEALED`：对已封口成帧流再次喂入分块被拒绝（HTTP 409）

## 4. 走水成帧流式接口语义

### 4.1 乱序拆批与空位重组
- 成帧流以 `stream_id` 标识、`request_id` 确权；分块可乱序到达，服务按 `basket_id` 去重并在封口时按与整批路径相同的规范次序（占位最后、`roast_ts_utc`、`basket_id`、原始下标）重组。
- 同一份采样无论拆批布局、是否夹入空位或重复上报，封口结果的逐笼特征向量、校准概率与 `recommended_action` 必须与整批 `assemble` 完全相等。
- 裸空位（仅 `is_padding=true`）在入流时补齐为中性完整记录，打包阶段以 `attention_mask=0` 屏蔽，不参与任何有效焙笼的统计或打分。

### 4.2 探头撤回与建议生命周期
- 每条有效焙笼建议记录 `probe_reading_id`：实时探头为 `live:<kiln_pit_id>:<raw_temp_c>`，滚动中位数为 `median:<kiln_pit_id>:<resolved_temp_c>`，品种基线为 `baseline:<cultivar>:<roast_stage>`。
- 撤回某证据只把匹配 `probe_reading_id` 的建议从 `ACTIVE` 置为 `VOID` 并记录 `void_reason`，其余建议保持 `ACTIVE`；`frame_id` 与审计记录保持不变，品控仍只认这一份成帧结果。

### 4.3 幂等封口
- 同一 `request_id` 的并发或重复封口仅首次执行成帧并写入一条审计链记录；后续调用直接返回同一不可变 `FrameSealResult`，`attempt` 记录封口尝试次数。
- 封口后流进入只读状态，任何新的喂入分块返回 `FRAME_STREAM_SEALED`。
