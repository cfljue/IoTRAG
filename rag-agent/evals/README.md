# IoTRAG CLI 自动评估

页面评估、Prompt 版本与 Trace 的完整设计见
[`docs/evaluation-and-tracing.md`](../../docs/evaluation-and-tracing.md)。本目录保留适合
CI 和离线回归的 Dataset、阈值与命令行入口。

离线契约门禁不调用外部模型：

```bash
python rag-agent/evals/run_eval.py
```

连接当前 Elasticsearch，计算 Hit Rate@5、MRR@5、Recall@5 和 nDCG@5：

```bash
python rag-agent/evals/run_eval.py --live-es \
  --thresholds rag-agent/evals/thresholds-live-es.json \
  --output rag-agent/evals/reports/live-es.json
```

`thresholds.json` 是 CI 门禁；任一核心指标低于阈值，命令返回退出码 2。报告记录 Dataset 版本与 SHA-256，任何提升百分比都应由同一 Dataset 的 baseline/candidate 报告计算。

Reranker A/B 使用同一 Dataset 分别生成报告，再运行 `compare_reports.py`。主依赖不强制安装 OpenEvals；需要外部 Judge 适配时安装 `requirements-eval.txt`。确定性的路由、工具、HITL、检索和安全指标不交给 LLM Judge。

## Golden Dataset

- `golden_dataset.json`：历史单轮契约，保留用于旧报告复现
- `golden_dataset_v2.json`：历史多轮基线
- `golden_dataset_v3.json`：当前治理版本，120 Case / 180 Turn
- `golden_quality_smoke.json`：CI 快速质量检查

v3 的合成 Case 明确标记 `pending_human_review`，不伪装为人工审核完成。重新生成与校验：

```bash
python pre-data/script/build_golden_dataset_v3.py
```

控制面把每次导入保存为不可变 Dataset Version，并记录规范化 JSON 的 SHA-256。根目录 `RAG-test.json` 是演示链路冒烟集，不计入 Golden Dataset。
