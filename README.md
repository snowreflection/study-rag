# StudyRAG Studio

**可追溯的中文知识库问答工具 — SQLite 持久化 + FAISS/BM25 混合检索 + 40 题检索与生成评测**

[![CI](https://github.com/snowreflection/study-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/snowreflection/study-rag/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/Python-3.11-2563EB)
![Tests](https://img.shields.io/badge/Tests-412-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey)

> **开源与开发说明**：本仓库于 2026 年 12 月整理并公开，包含此前个人学习原型（2026.07 起）与本次持久化、前端界面、测试及评测扩展，公开提交历史不完整反映早期私有开发过程。开发过程中使用 Codex 与 DeepSeek 辅助编码，本人负责需求拆解、接口与测试设计、运行验收及问题排查。

## 界面预览

| 三栏问答与证据引用 | 检索对比与评测看板 |
|---|---|
| ![01_qa_workspace](docs/screenshots/01_qa_workspace.png) | ![03_eval_dashboard](docs/screenshots/03_eval_dashboard.png) |

## 系统结构

~~~text
浏览器三栏界面 (app/static/index.html)
   │  X-Request-ID 请求追踪 -> ContextVar -> JSON 日志
   ▼
FastAPI (app/main.py)
   ├─ POST /api/documents/upload   .md/.txt ≤2MB，安全文件名，Embedding 前按 content_hash 幂等去重
   │     -> SQLite BEGIN IMMEDIATE 原子事务写入 documents/chunks/chunk_vectors
   │     -> FAISS 索引落盘 + BM25 内存索引重建（重启后自动加载）
   ├─ POST /api/query/hybrid
   │     -> 本地中文向量 BAAI/bge-small-zh-v1.5 (512d) + BM25 (k1=1.2, b=0.75)
   │     -> 1/rank 加权融合 (0.6/0.4)
   │     -> DeepSeek 生成回答（超时 30s、最多 3 次指数退避重试；无密钥时降级为离线证据抽取）
   │     -> 句级引用 [来源N] + query_records/query_hits 落库审计
   ├─ GET /api/documents · /api/documents/{doc_id}/chunks · DELETE /api/documents/{doc_id}
   └─ GET /api/history · GET /api/evals/latest · GET /health
~~~

## 本机实跑结果（来自 `reports/run_summary.json`）

### 1. 自动化测试

| 项 | 结果 |
|---|---:|
| 总测试数 | **412**（全部通过） |
| 早期基础单测与接口契约测试 | 350 |
| 持久化、重启恢复、幂等与安全上传集成测试 | 52 |
| Playwright 前端端到端测试 | 10（含 4 张 1440×900 截图） |
| `pip check` 依赖一致性 | 0 冲突 |

### 2. 检索策略对比（8 篇技术文档 / 40 题基准中的 30 道可答题）

> 样本构成：8 篇内置技术文档，共 40 题（16 道精确术语题 + 14 道语义改写题 + 10 道无答案陷阱题）。以下 Recall@5 与 MRR@5 仅在 30 道可答题上计算，属小样本实验结果。

| 配置 | 精确术语 Recall@5 | 语义改写 Recall@5 | 总体 Recall@5 (30 题) | 总体 MRR@5 (30 题) |
|---|---:|---:|---:|---:|
| BM25 | 1.0000 | 0.8571 | 0.9333 | 0.8778 |
| Vector (`bge-small-zh-v1.5`) | 1.0000 | 1.0000 | 1.0000 | 0.8233 |
| Hybrid (`1/rank` 融合 0.6/0.4) | 1.0000 | 1.0000 | 1.0000 | 0.8556 |

- **观察与局限**：Hybrid 将语义改写题 Recall@5 从纯 BM25 的 `85.7%` 补齐至 `100%`（30/30），但总体 MRR@5（`0.8556`）略低于纯 BM25（`0.8778`），原因是部分精确术语题的向量候选排位略靠后拉低了首位命中率，说明小样本下提高召回与优化首位排序之间存在取舍。

### 3. DeepSeek 40 题端到端生成评测（含失败案例）

| 指标 | 小样本实验结果 | 口径说明 |
|---|---:|---|
| 可答题回答准确率 | **90.0%** (27/30) | 30 道可答题 |
| 无答案题拒答率 | **100.0%** (10/10) | 10 道无答案陷阱题 |
| 模型判定的忠实度 / 幻觉率 | **4.92/5** · **0.0%** | 40 题 LLM-as-a-Judge 判定，不代表通用零幻觉 |
| 引用依据覆盖率 / 编号有效率 | 100.0% / 96.7% | 句级 `[来源N]` 规则检查 |
| 延迟 P50 / P95 | 697.9 ms / 1519.2 ms | 本地单次请求端到端耗时 |
| Token / 估算费用 | 106,829 tokens · ¥0.24 | `deepseek-chat` 实测 |

- **代表性失败案例（见 `reports/live_rag_eval_report.md`）**：在 30 道可答题中有 3 道被错误拒答（`RQ-017`、`RQ-032`、`RQ-036`）。例如 `RQ-036` 检索阶段已准确命中包含 `concurrency group` 与 `cancel-in-progress: true` 的原文证据，但生成阶段受严格拒答提示词影响仍判定“未说明配置方式”而拒答，暴露了当前提示词过严导致的**过度拒答**问题。

## 本地运行

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[dev]" --extra-index-url https://download.pytorch.org/whl/cpu
Copy-Item .env.example .env   # 可选填 DEEPSEEK_API_KEY；不填则自动降级为离线证据抽取模式
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
~~~

运行离线测试与 UI 端到端测试：

~~~powershell
.\.venv\Scripts\python.exe -m pytest -q -m "not live and not e2e"
.\.venv\Scripts\python.exe -m pytest -q -m e2e
~~~

## 接口与目录说明

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查 |
| POST | `/api/documents/upload` | 上传 `.md`/`.txt`（≤2MB），安全文件名与内容哈希幂等去重 |
| POST | `/api/documents/load-demo` | 导入内置 8 篇技术文档 |
| GET / DELETE | `/api/documents`, `/api/documents/{doc_id}` | 文档列表、分块预览、原子删除并重建索引 |
| POST | `/api/query/hybrid` | 混合/向量/BM25 检索与带引用问答，返回 `X-Request-ID` |
| GET | `/api/history`, `/api/evals/latest` | SQLite 查询审计记录与评测报告 |

### 界面截图

| 01_qa_workspace | 02_refusal_and_idempotency |
|---|---|
| ![01](docs/screenshots/01_qa_workspace.png) | ![02](docs/screenshots/02_refusal_and_idempotency.png) |
| **03_eval_dashboard** | **04_audit_history** |
| ![03](docs/screenshots/03_eval_dashboard.png) | ![04](docs/screenshots/04_audit_history.png) |

## 安全与依赖说明

- API 密钥仅从 `.env` 或环境变量读取，`.env`、`.venv`、`.cache`、`runtime_data` 已列入 `.gitignore`。
- SQL 全部使用参数化查询；前端动态文本统一使用 `textContent` / `createTextNode`，避免 `innerHTML` 注入风险。
- 本项目使用 MIT License（见 `LICENSE`）。
