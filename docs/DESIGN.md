# 岩茶炭焙走水推荐特征版本兼容与炭温探头兜底引擎 设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐（线上特征版本兼容与兜底）
- 工程定位：面向武夷岩茶炭焙工序的纯 Python 3.11 标准库特征工程与推理打包引擎，通过 SQLite WAL 版本契约库、多代固件桥接、时间点防穿越隔离与三级探头兜底，为线上焙火推荐提供可追溯、批一致的特征帧输出。
- 目标场景：茶厂焙茶师与推荐特征工程师处理多代温湿传感固件并行上报、热电偶探头高温断连以及后置审评焦味标签回流时的特征装配与质量评测需求。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `roast_stream_guard` | 时间点特征对齐并隔离晚于截止时刻的审评焦味标签 | `POST /api/v1/roast/features/assemble` | `src/tea_roast_feats/roast_stream_guard/service.py` | `tests/test_roast_stream_guard.py` |
| `oolong_schema_bridge` | 跨 `v1/v2/v3` 固件契约字段与单位转换并执行衍生 DAG 环校验 | `POST /api/v1/roast/features/assemble` | `src/tea_roast_feats/oolong_schema_bridge/service.py` | `tests/test_oolong_schema_bridge.py` |
| `charcoal_welford_stat` | 炭床温度、叶含水率与烟道湿度的 Welford 单趟在线标准化 | `RoastFeaturePipeline.assemble_batch` | `src/tea_roast_feats/charcoal_welford_stat/service.py` | `tests/test_charcoal_welford_stat.py` |
| `probe_outage_mux` | 探头异常时的实时读数、焙窟滚动中位数、茶青基线三级兜底 | `POST /api/v1/roast/features/assemble` | `src/tea_roast_feats/probe_outage_mux/service.py` | `tests/test_probe_outage_mux.py` |
| `basket_batch_pack` | 动态焙笼批打包、严格批不变性评分与 Helmholtz 自由能 OOD 拒识 | `POST /api/v1/roast/features/assemble` | `src/tea_roast_feats/basket_batch_pack/service.py` | `tests/test_basket_batch_pack.py` |
| `roast_frame_stream` | 走水成帧流式乱序拆批重组、空位/重复容忍、探头撤回局部作废与请求幂等封口 | `POST /api/v1/roast/frames/{open,ingest,seal,withdraw}`、`GET /api/v1/roast/frames/status` | `src/tea_roast_feats/roast_frame_stream/service.py` | `tests/test_roast_frame_stream.py`、`tests/test_frame_stream_http.py` |
| `teahouse_feat_vault` | SQLite WAL `BEGIN IMMEDIATE` 乐观锁版本发布、回滚与哈希失效广播 | `POST /api/v1/roast/vault/publish` | `src/tea_roast_feats/teahouse_feat_vault/service.py` | `tests/test_teahouse_feat_vault.py` |
| `roast_feat_audit` | SHA-256 哈希链特征血缘台账、篡改检测与原子 JSON 快照导出 | `POST /api/v1/roast/audit/export` | `src/tea_roast_feats/roast_feat_audit/service.py` | `tests/test_roast_feat_audit.py` |
| `charcoal_drift_eval` | 离线 PSI 分布漂移、探头兜底缺失率与空分桶隔离评测 | `POST /api/v1/roast/eval/drift` | `src/tea_roast_feats/charcoal_drift_eval/service.py` | `tests/test_charcoal_drift_eval.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 未来审评焦味标签回流 | 后置审评结果渗入历史焙火特征，造成离线训练与线上预测偏差 | 严格比较 `tasting_ts_utc` 与帧观察截止时刻，剔除任何未生效审评标签 | `src/tea_roast_feats/roast_stream_guard/service.py` | `tests/test_roast_stream_guard.py::TestRoastStreamGuard::test_future_tasting_labels_blocked` |
| 衍生特征映射环路 | 固件换版公式互引用导致拓扑解析死循环 | 先构造衍生图执行三色 DFS 环检测并阻断解析，返回完整环路径 | `src/tea_roast_feats/oolong_schema_bridge/service.py` | `tests/test_oolong_schema_bridge.py::TestOolongSchemaBridge::test_dag_cycle_detection_returns_cycle_path` |
| 极端高偏移与常数传感流 | 大常数偏移造成平方差抵消出负方差或常数列除零崩溃 | 采用单趟 Welford 增量更新均值与 `M2`，并在 `sqrt(var + eps)` 内保护下限 | `src/tea_roast_feats/charcoal_welford_stat/service.py` | `tests/test_charcoal_welford_stat.py::TestCharcoalWelfordStat::test_high_offset_and_zero_variance_stability` |
| 混合填充批次推理 | Padding 占位项或跨样本均值污染有效焙笼得分 | 每条有效焙笼按单样本特征独立前向打分并屏蔽占位槽位 | `src/tea_roast_feats/basket_batch_pack/service.py` | `tests/test_basket_batch_pack.py::TestBasketBatchPack::test_batch_invariance_single_vs_padded_batch` |
| 异常工况分布外漂移 | 极端干烧或异常高湿样本以虚假高置信度放行 | 基于温度缩放与 Helmholtz 自由能叠加范数罚项进行 OOD 拒识 | `src/tea_roast_feats/basket_batch_pack/service.py` | `tests/test_basket_batch_pack.py::TestBasketBatchPack::test_helmholtz_ood_rejection` |
| 契约并发升版与缓存陈旧 | 过期请求覆盖现行契约，或下游继续复用旧参数缓存 | `BEGIN IMMEDIATE` 事务校验 `expected_version`，提交后广播 `config_hash` 失效 | `src/tea_roast_feats/teahouse_feat_vault/service.py` | `tests/test_teahouse_feat_vault.py::TestTeahouseFeatVault::test_optimistic_lock_and_hash_invalidation` |
| 离线漂移评测空分桶 | 参照窗或当前窗某分桶计数为零引起 `0/0` 或 `log(0)` 异常 | 显式标记空分桶状态并使用带下限平滑贡献，保持报告输出稳定 | `src/tea_roast_feats/charcoal_drift_eval/service.py` | `tests/test_charcoal_drift_eval.py::TestCharcoalDriftEval::test_empty_bucket_isolation_and_psi` |

## 4. 核心一致性与工程不变式
- **配置版本与缓存传播一致性**：`teahouse_feat_vault` 每次发布或回滚都会生成确定性 SHA-256 `config_hash`，并在事务提交后同步失效 `oolong_schema_bridge`、`probe_outage_mux` 与 `roast_feat_audit` 的本地缓存。
- **批不变性与时间因果性**：`batch=1` 与包含任意数量占位焙笼的混合批次输出误差严格控制在 `1e-6` 以内；修改任意未来时刻的审评焦味标签，不会改变历史时刻特征向量中的任何数值。
- **流式重组逐笼一致**：同一份采样无论乱序拆成多少分块、是否夹入空位或重复上报，`roast_frame_stream` 封口后的逐笼标准化向量、概率与调火建议都与整批 `assemble_batch` 完全一致（基准对拍逐字段相等，并由 lean guard/bridge 数千至两万次模糊对拍守护）。热路径以字典化精简阶段（lean guard/bridge/probe/Welford）避免 dataclass 包装与整份拷贝，融合 softmax/Helmholtz 打分内核把每笼 `exp` 调用减半且数值逐位不变，并将每字段 Welford 标准差开方从“每笼一次”提为“拟合后一次”。十万条乱序采样独立进程最佳计时下吞吐较整批路径提升约 21%、峰值内存下降约 29%。
- **探头撤回局部作废与局部可用性**：每条建议记录其依赖的 `probe_reading_id` 证据；撤回读数仅将依赖该证据的建议置 `VOID`，其余焙笼维持 `ACTIVE`，炉边可据此继续下一帧调火而无需整房停用。
- **封口幂等与品控唯一结果**：同一 `request_id` 的并发封口在逐流 `RLock` 下去重，仅首个请求执行成帧并追加一条 SHA-256 审计记录，所有重试返回同一 `frame_id` 的不可变成帧结果。
- **存储降级与审计可信**：当磁盘 SQLite 路径不可写时自动降级到 `:memory:` 并附带诊断标志保持服务可用；SHA-256 哈希链任意记录遭篡改时，`verify_chain` 检出异常并拒绝原子导出快照。

## 5. 当前范围与运行边界
- 全栈基于 Python 3.11 标准库实现，零第三方依赖，离线自足运行，原生支持 Apple Silicon (`arm64`) 与 `x86_64` 容器环境。
- 已知非目标范围：不包含硬件 PLC 串口驱动、Web 前端可视化界面及分布式消息队列接入。
