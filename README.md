> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 岩茶炭焙走水推荐特征版本兼容与炭温探头兜底引擎 (`tea_roast_feats`)

纯 Python 3.11 标准库实现的武夷岩茶炭焙走水在线推荐特征服务，提供防未来审评标签穿越、多代固件契约桥接、Welford 在线标准化、炭温探头三级兜底、批不变特征打包与 Helmholtz 分布外拒识、SQLite WAL 乐观锁配置版本库、SHA-256 哈希链审计日志以及离线漂移分桶评测。

## 目录结构

- `src/tea_roast_feats/roast_stream_guard/`：时间点特征对齐与未来焦味审评标签隔离
- `src/tea_roast_feats/oolong_schema_bridge/`：`v1/v2/v3` 多代契约自适应转换与 DAG 环校验
- `src/tea_roast_feats/charcoal_welford_stat/`：炭温、叶含水率与烟道湿度的 Welford 在线均值方差标准化
- `src/tea_roast_feats/probe_outage_mux/`：热电偶断连三级兜底（实时探头 -> 焙窟滚动中位数 -> 茶青品种历史基线）
- `src/tea_roast_feats/basket_batch_pack/`：动态焙笼批次打包、掩码隔离与 Helmholtz 自由能 OOD 拒识
- `src/tea_roast_feats/roast_frame_stream/`：走水成帧流式接口，乱序拆批/夹空位重组、探头撤回局部作废与请求幂等封口
- `src/tea_roast_feats/teahouse_feat_vault/`：SQLite WAL `BEGIN IMMEDIATE` 乐观锁版本发布、回滚与哈希失效广播
- `src/tea_roast_feats/roast_feat_audit/`：SHA-256 哈希链特征血缘日志、篡改校验与原子 JSON 导出
- `src/tea_roast_feats/charcoal_drift_eval/`：离线 PSI 漂移、探头兜底占比与空分桶隔离评测
- `src/tea_roast_feats/teahouse_wal_store.py`：SQLite WAL 事务与内存降级存储层
- `src/tea_roast_feats/pipeline.py`：跨子系统编排流水线
- `src/tea_roast_feats/cli.py`：结构化 CLI 工具
- `src/tea_roast_feats/server.py`：`ThreadingHTTPServer` JSON API 服务

## 快速运行

### 运行全套单元测试（零第三方依赖）

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 启动 HTTP JSON 服务

```bash
PYTHONPATH=src python3 -m tea_roast_feats.server --host 0.0.0.0 --port 8000
```

或通过 Docker Compose 在端口 `22119` 启动：

```bash
docker compose up --build -d
curl -s http://127.0.0.1:22119/healthz
```

### CLI 示例

```bash
# 组装炭焙特征帧
PYTHONPATH=src python3 -m tea_roast_feats.cli assemble --input sample_data/roast_basket_stream.json --cutoff-ts 2026-10-18T10:30:00Z

# 运行离线漂移与探头兜底评测
PYTHONPATH=src python3 -m tea_roast_feats.cli eval-drift --input sample_data/charcoal_eval_bench.json

# 走水成帧：把同一份采样按 1 笼一块乱序喂入，封口得到与整批一致的成帧结果
PYTHONPATH=src python3 -m tea_roast_feats.cli frame-stream --input sample_data/roast_basket_stream.json --chunk-size 1

# 校验审计链并原子导出快照
PYTHONPATH=src python3 -m tea_roast_feats.cli verify-audit
PYTHONPATH=src python3 -m tea_roast_feats.cli export-audit --output /tmp/roast_audit_snapshot.json
```

## API 路由清单

- `GET /healthz`：健康检查与当前契约版本、配置哈希及存储降级状态
- `GET /routes`：列出全部 JSON API 路由
- `GET /api/v1/roast/vault/active`：读取当前生效炭焙特征契约与阈值配置
- `POST /api/v1/roast/vault/publish`：基于 `expected_version` 乐观锁发布新契约并广播缓存失效
- `POST /api/v1/roast/vault/rollback`：回滚到指定历史版本并广播缓存失效
- `POST /api/v1/roast/features/assemble`：执行完整炭焙特征组装、探头兜底、批打包与审计落库
- `POST /api/v1/roast/frames/open`：按 `stream_id`/`request_id` 开启一条走水成帧流（乱序拆批重组）
- `POST /api/v1/roast/frames/ingest`：向流中喂入一个乱序分块（容忍空位与重复焙笼）
- `POST /api/v1/roast/frames/seal`：幂等封口，并发重试只产出一份品控认可的成帧结果与一条审计记录
- `POST /api/v1/roast/frames/withdraw`：撤回探头读数，仅作废依赖该读数的建议，其余焙笼保持可用
- `GET  /api/v1/roast/frames/status?stream_id=...`：查询流生命周期与 ACTIVE/VOID 建议可用性
- `POST /api/v1/roast/audit/verify`：核验 SHA-256 血缘审计链完整性
- `POST /api/v1/roast/audit/export`：校验链完整后原子导出 JSON 快照
- `POST /api/v1/roast/eval/drift`：计算离线 PSI 漂移、缺失兜底分布与空桶隔离报告

## 走水成帧流式接口（乱序重组 / 撤回作废 / 幂等封口）

同一份采样无论按何种顺序拆成多个分块、是否在分块中夹入空位，封口后逐笼的标准化向量、概率与调火建议都与整批 `assemble` 完全一致（基准对拍 `outputs_identical=true`）。

```bash
# 十万条采样对拍：吞吐 / 峰值内存对比（目标吞吐 +20%、峰值内存 -10%）
# 默认每个计时段在独立 worker 进程（fork、一任务一子进程）中运行，模拟生产单请求的干净堆；
# 计时关闭 GC 且不挂 tracemalloc，内存峰值单独成轮测量，达标按 best-of-N 判定
PYTHONPATH=src python3 scripts/bench_frame_stream.py --samples 100000 --runs 5 --in-memory-db
# 夹入空位的对拍
PYTHONPATH=src python3 scripts/bench_frame_stream.py --samples 30000 --padding 500 --runs 2 --in-memory-db
```

每条建议带 `probe_reading_id` 证据标识：撤回某条探头读数后，只有依赖该证据的建议被置为 `VOID`，其它焙笼仍为 `ACTIVE`，炉边可继续下一帧调火而无需整房停用。同一 `request_id` 的并发封口在逐流锁下去重，只计算一次、只写一条 SHA-256 审计记录。
