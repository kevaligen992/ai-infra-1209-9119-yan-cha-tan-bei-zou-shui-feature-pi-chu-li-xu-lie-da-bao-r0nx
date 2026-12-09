> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 岩茶炭焙走水推荐特征版本兼容与炭温探头兜底引擎 (`tea_roast_feats`)

纯 Python 3.11 标准库实现的武夷岩茶炭焙走水在线推荐特征服务，提供防未来审评标签穿越、多代固件契约桥接、Welford 在线标准化、炭温探头三级兜底、批不变特征打包与 Helmholtz 分布外拒识、SQLite WAL 乐观锁配置版本库、SHA-256 哈希链审计日志以及离线漂移分桶评测。

## 目录结构

- `src/tea_roast_feats/roast_stream_guard/`：时间点特征对齐与未来焦味审评标签隔离
- `src/tea_roast_feats/oolong_schema_bridge/`：`v1/v2/v3` 多代契约自适应转换与 DAG 环校验
- `src/tea_roast_feats/charcoal_welford_stat/`：炭温、叶含水率与烟道湿度的 Welford 在线均值方差标准化
- `src/tea_roast_feats/probe_outage_mux/`：热电偶断连三级兜底（实时探头 -> 焙窟滚动中位数 -> 茶青品种历史基线）
- `src/tea_roast_feats/basket_batch_pack/`：动态焙笼批次打包、掩码隔离与 Helmholtz 自由能 OOD 拒识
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
- `POST /api/v1/roast/audit/verify`：核验 SHA-256 血缘审计链完整性
- `POST /api/v1/roast/audit/export`：校验链完整后原子导出 JSON 快照
- `POST /api/v1/roast/eval/drift`：计算离线 PSI 漂移、缺失兜底分布与空桶隔离报告
