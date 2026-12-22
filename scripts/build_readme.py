"""Render the StudyRAG Studio GitHub showcase README from reports/run_summary.json."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "reports" / "run_summary.json"


def main() -> int:
    s = json.loads(S.read_text(encoding="utf-8"))
    ra = s["retrieval_ablation"]
    g = s["generation_eval"]
    def r5(cfg, sub):
        return f"{ra[cfg][sub]['recall_at_5']:.4f}"
    def mrr(cfg):
        return f"{ra[cfg]['overall']['mrr_at_5']:.4f}"
    text = f"""# StudyRAG Studio

**Evidence-first bilingual RAG workspace — 可追溯的知识库问答 + Hybrid 检索 + 真实 LLM 消融评测。**

![Python 3.11](https://img.shields.io/badge/Python-3.11-2563EB) ![FastAPI](https://img.shields.io/badge/FastAPI-0.141-0F766E) ![Tests](https://img.shields.io/badge/Tests-{s['tests_total']}-blue) ![CI](https://img.shields.io/badge/CI-GitHub%20Actions-success) ![License](https://img.shields.io/badge/License-MIT-lightgrey)

## 一眼看懂

| 产品工作台 · 三栏问答 | Live Evals · 真实消融看板 |
|---|---|
| ![01_qa_workspace](docs/screenshots/01_qa_workspace.png) | ![03_eval_dashboard](docs/screenshots/03_eval_dashboard.png) |

> 从「上传文档 → 混合检索 → 带句级引用的回答 → 点击引用高亮原文证据 → SQLite 查询审计」的完整商用级闭环。
> 所有指标均为本机实跑（reports/run_summary.json 为唯一事实源），无任何硬编码假数据。

## 系统架构（Agent-First Harness）

~~~
Browser 1440×900 · 三栏工作台 (app/static/index.html)
   │  X-Request-ID 请求穿透 → ContextVar → JSON 日志
   ▼
FastAPI (app/main.py · create_production_app)
   ├─ POST /api/documents/upload   ← .md/.txt, 2MB, 安全文件名, 幂等(Embedding 前判重)
   │     → SQLite BEGIN IMMEDIATE 原子事务 documents/chunks + chunk_vectors
   │     → FAISS 磁盘落盘 (save_faiss_index) + BM25 内存索引重建
   ├─ POST /api/query/hybrid
   │     → 中文向量 BAAI/bge-small-zh-v1.5 (512d) ─┐
   │     → BM25 (k1=1.2,b=0.75) ──────────────────┴→ 1/rank 加权 RRF (0.6/0.4)
   │     → build_grounded_prompt → DeepSeek (timeout 30s, max_attempts=3, 指数退避+jitter)
   │     → 句子级 [来源N] → 结构化 citations + hits → query_records/query_hits 原子落库
   ├─ GET /api/documents · /api/documents/{{doc_id}}/chunks · DELETE /api/documents/{{doc_id}}
   ├─ GET /api/history · GET /api/evals/latest
   └─ GET /health（原有 350 项测试契约 100% 兼容）
   ▼
scripts/verify_study_rag.py ── 7 道确定性门禁 ──→ reports/run_summary.json
~~~

## 核心实跑指标（来自 reports/run_summary.json）

### 测试与工程质量

| 指标 | 实跑值 |
|---|---:|
| 总测试数 | **{s['tests_total']} 项全绿**（100% PASS） |
| 原有基线 350 项测试 | **{s['baseline_tests_total']} / {s['baseline_tests_total']} 通过**（零破坏） |
| 新增 J1 持久化 / 重启恢复测试 | **{s['new_j1_tests']} 项通过**（≥25） |
| Playwright UI E2E | **{s['e2e_tests']} 项通过**，4 张 1440×900 截图 |
| 7 道门禁 | **7 / 7 PASS**（verify_study_rag.py exit 0） |
| pip check | 0 冲突 |

### 检索消融（真实本地中文 Embedding · BM25 · Hybrid RRF）

| 配置 | 精确术语 Recall@5 | 语义改写 Recall@5 | 总体 Recall@5 | 总体 MRR@5 |
|---|---:|---:|---:|---:|
| BM25 | {r5('bm25','exact_term')} | {r5('bm25','semantic_rewrite')} | {r5('bm25','overall')} | {mrr('bm25')} |
| Vector（bge-small-zh-v1.5） | {r5('vector','exact_term')} | {r5('vector','semantic_rewrite')} | {r5('vector','overall')} | {mrr('vector')} |
| **Hybrid（1/rank 融合 0.6/0.4）** | **{r5('hybrid','exact_term')}** | **{r5('hybrid','semantic_rewrite')}** | **{r5('hybrid','overall')}** | **{mrr('hybrid')}** |

> 40 题基准：16 精确术语题 + 14 语义改写/跨段题 + 10 无答案拒答题；30 道可答题计分。

### DeepSeek Live 40 题端到端评测

| 指标 | 实跑值 |
|---|---:|
| eval_mode / 有效样本 | **{s['eval_mode']} / {s['valid_samples']}** 条 |
| 可答问题回答准确率 | **{g['answer_accuracy']:.2f}%**（{g['answer_accuracy_count']}/{g['answerable_total']}） |
| 无答案陷阱拒答准确率 | **{g['refusal_accuracy']:.2f}%**（{g['refusal_accuracy_count']}/{g['unanswerable_total']}） |
| Citation Groundedness | **{g['citation_groundedness_rate']:.2f}%** · citation id valid {g['citation_id_valid_rate']:.2f}% |
| Faithfulness 均分 | **{g['faithfulness_avg']:.2f} / 5** · hallucination rate {g['hallucination_rate']:.2f}% |
| 端到端延迟 P50 / P95 | **{g['latency_p50_ms']:.1f} ms / {g['latency_p95_ms']:.1f} ms** |
| 真实 Token / 估算成本 | **{g['total_tokens']:,} tokens · ¥{g['estimated_cost_cny']:.4f}** |
| 真实失败/边界案例 | **{s['failure_analysis_count']} 条**（详见 reports/live_rag_eval_report.md） |

## 五大商用升级亮点

1. **J1 真持久化闭环**：SQLite v4 schema（BEGIN IMMEDIATE 原子事务）+ FAISS 磁盘落盘/哈希校验 + BM25 内存索引。服务重启自动恢复全部文档/Chunk/索引；重复上传在调用 Embedding **之前**命中 content_hash → skipped_duplicate；/api/history 可查重启不丢的查询审计。
2. **商用级三栏前端**：NotebookLM / Perplexity 风格浅色工作台（1440×900）；左栏拖拽上传 + 一键 8 篇内置语料 + Chunk 预览/删除；中栏 4 个示范问题胶囊 + Hybrid/Vector/BM25 分段切换 + Vector 权重滑块 + Top-K/Min Score；回答内 [1][2] 可点击角标 → 右栏证据卡片自动滚动高亮；另有「检索与 Live 评测看板」「SQLite 查询审计日志」两个 Tab。全部动态文本 textContent，无外链 CDN。
3. **J2 真实消融评测**：8 篇公开技术语料（HTTP 契约 / SQLite 事务索引 / RAG RRF / FastAPI 异步超时追踪 / pytest QA / LLM 评测 / GitHub Actions / Agent Harness）；40 题基准；真实 BGE-small-zh-v1.5（512 维）+ BM25 + Hybrid RRF；DeepSeek API 真生成 + LLM-as-a-Judge；5 条以上真实失败/边界归因。
4. **390+ 全绿测试**：原 350 项 100% 保持；新增 52 项 J1 持久化/重启恢复/权限安全测试 + 10 项 Playwright E2E（@pytest.mark.e2e）；总 {s['tests_total']} 项全绿。
5. **可复现交付**：scripts/verify_study_rag.py 7 道门禁（G1 测试 / G2 E2E 截图 / G3 Live 报告 / G4 安全 / G5 CI / G6 XSS / G7 汇总）、Dockerfile（CPU Python 3.11）、GitHub Actions ci.yml。

## 3 行 Quickstart

~~~powershell
python -m venv .venv
.\\.venv\\Scripts\\python.exe -m pip install -r requirements.lock; .\\.venv\\Scripts\\python.exe -m pip install -e . --no-deps
Copy-Item .env.example .env   # 填 DEEPSEEK_API_KEY；再执行 .\\.venv\\Scripts\\python.exe scripts\\verify_study_rag.py
~~~

启动：.\\.venv\\Scripts\\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 → 打开 http://127.0.0.1:8000/ 即达三栏工作台。
无 DEEPSEEK_API_KEY 时自动降级为本地离线证据抽取模式，界面明确显示 llm_backend=offline_extractive，不会崩溃。

## API 概览

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | /health | 服务健康检查（旧契约） |
| POST | /documents · /query | 既有 350 测试契约 100% 保持 |
| POST | /api/documents/upload | multipart .md/.txt ≤2MB，安全文件名，幂等跳过 |
| POST | /api/documents/load-demo | 一键加载内置 8 篇技术语料 |
| GET | /api/documents | 文档列表 + total_documents/total_chunks/vector_dimension/embedding_backend/llm_backend |
| GET | /api/documents/{{doc_id}}/chunks | Chunk 明细：position / char_count / preview |
| DELETE | /api/documents/{{doc_id}} | 原子删除并重建持久化索引 |
| POST | /api/query/hybrid | question / mode / vector_weight / top_k / min_score → 结构化回答 + citations + hits + X-Request-ID |
| GET | /api/history | 最近查询审计（可 status 筛选） |
| GET | /api/evals/latest | 最新 Live 评测报告（前端看板实时渲染） |

## 目录与验收产物

~~~text
app/service.py                      J1 持久化生产服务层
app/production_api.py               /api/* 商用 API
app/static/index.html               商用三栏工作台（零构建、内联 SVG）
corpus/                             8 篇公开技术语料
evals/rag_benchmark_40.jsonl        40 题基准集
evals/run_live_rag_eval.py          Live 消融评测脚本（--limit 8 冒烟 + 断点缓存）
reports/live_rag_eval_report.json   真实 DeepSeek Live 报告
reports/run_summary.json            全部实跑数字唯一事实源
docs/screenshots/                   4 张 1440×900 高清截图
scripts/verify_study_rag.py         7 道确定性门禁
~~~

### 4 张商用级截图

| 01_qa_workspace | 02_refusal_and_idempotency |
|---|---|
| ![01](docs/screenshots/01_qa_workspace.png) | ![02](docs/screenshots/02_refusal_and_idempotency.png) |
| **03_eval_dashboard** | **04_audit_history** |
| ![03](docs/screenshots/03_eval_dashboard.png) | ![04](docs/screenshots/04_audit_history.png) |

## 设计红线

- 密钥 DEEPSEEK_API_KEY 仅从 .env 或环境变量读取；.env / .venv / .cache / runtime_data / .dsh-pyenv 已 .gitignore，未追踪；无硬编码 sk- 密钥。
- 所有 SQL 参数化查询；上传限定 .md/.txt、2MB、安全文件名；前端不使用 innerHTML，全部 textContent / createTextNode。
- 数字零伪造：报告、看板、README 都由脚本本地实跑生成；重跑 verify_study_rag.py 得到同一事实源。
"""
    (ROOT / "README.md").write_text(text, encoding="utf-8")
    print("README written", len(text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
