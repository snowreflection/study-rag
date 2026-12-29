# StudyRAG Studio

**可追溯的中文知识库问答工具 — SQLite 持久化 + FAISS/BM25 混合检索 + 40 题检索与生成评测**

[![CI](https://github.com/snowreflection/study-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/snowreflection/study-rag/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/Python-3.11-2563EB)
![Historical tests](https://img.shields.io/badge/2026--12--22_tests-412-blue)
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
   │     -> SQLite BEGIN IMMEDIATE：documents、chunks、向量及切分参数同一事务提交
   │     -> FAISS/BM25 作为可重建索引；提交事务时废弃旧 FAISS 元数据，重启时从 SQLite 恢复
   ├─ POST /api/query/hybrid
   │     -> 本地 BGE（512d，可配置；默认自动模式无模型缓存时使用哈希向量）+ BM25 (k1=1.2, b=0.75)
   │     -> 1/rank 加权融合 (0.6/0.4)
   │     -> DeepSeek 生成回答（默认单次请求超时参数 60s，可配置，在线问答不自动重试；无密钥时使用离线证据抽取）
   │     -> 句级引用 [来源N] + query_records/query_hits 落库审计
   ├─ GET /api/documents · /api/documents/{doc_id}/chunks · DELETE /api/documents/{doc_id}
   └─ GET /api/history · GET /api/evals/latest · GET /health
~~~

## 2026-12-22 历史实跑结果（来自 `reports/run_summary.json`）

以下是当时提交的测试与评测记录，并非每次代码改动后的重测。当前版本的离线测试请以 [GitHub Actions](https://github.com/snowreflection/study-rag/actions/workflows/ci.yml) 或本地命令的输出为准。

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

- **观察与局限**：Hybrid 将语义改写题 Recall@5 从纯 BM25 的 `85.7%` 补齐至 `100%`（语义改写 14/14；总体 30/30），但总体 MRR@5（`0.8556`）略低于纯 BM25（`0.8778`），原因是部分精确术语题的向量候选排位略靠后使首个相关结果的平均倒数排名略降，说明小样本下提高召回与优化首位排序之间存在取舍。

### 3. DeepSeek 40 题离线检索 + 在线生成评测（含失败案例）

评测脚本直接请求模型 API，检索候选在计时前准备，不经过网页或 FastAPI 服务。该批次的提示构造、重试策略也与在线接口不同。

| 指标 | 小样本实验结果 | 口径说明 |
|---|---:|---|
| 可答题回答准确率 | **90.0%** (27/30) | 30 道可答题 |
| 无答案题拒答率 | **100.0%** (10/10) | 10 道无答案陷阱题 |
| 模型判定的忠实度 / 幻觉率 | **4.92/5** · **0.0%** | 40 题 LLM-as-a-Judge 判定，不代表通用零幻觉 |
| 模型判定引用依据充分率 / 编号有效率 | 100.0% / 96.7% | 前者为 LLM-as-a-Judge，后者为 `[来源N]` 规则检查（可答题） |
| 生成阶段延迟 P50 / P95 | 697.9 ms / 1519.2 ms | 从准备生成提示到最后一次模型请求完成；不含预先编码、检索及裁判耗时 |
| Token / 估算费用 | 106,829 tokens · ¥0.24 | `deepseek-chat` 实测 |

- **代表性失败案例（见 `reports/live_rag_eval_report.md`）**：在 30 道可答题中有 3 道未正确作答（`RQ-017`、`RQ-032`、`RQ-036`），其中规则计为拒答 2 道、其余 1 道也存在过度拒答式回答。例如 `RQ-036` 检索阶段已准确命中包含 `concurrency group` 与 `cancel-in-progress: true` 的原文证据，但生成阶段受严格拒答提示词影响仍判定“未说明配置方式”而拒答，暴露了当前提示词过严导致的**过度拒答**问题。

## 本地运行

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[dev]" --extra-index-url https://download.pytorch.org/whl/cpu
Copy-Item .env.example .env   # 可选填 DEEPSEEK_API_KEY；不填则自动降级为离线证据抽取模式
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
~~~

启动后的默认离线演示使用哈希向量（无模型目录时）与证据抽取器（无 API Key 时），能验证完整工作流，但不可与上方 BGE + DeepSeek 评测等同。离线抽取只返回与问题有明确字面重合的原句；没有足够重合时拒答。它不是语义判定器：改写可能被拒答，重合也不保证句子答到了问题。每条回答的引用只对应它当时检索到的证据。要实际启用 BGE，请在 `.env` 中设置：

~~~dotenv
STUDYRAG_EMBEDDING_BACKEND=local
STUDYRAG_MODEL_CACHE=./.cache/huggingface
STUDYRAG_LLM_TIMEOUT=60
~~~

`local` 会加载 BAAI/bge-small-zh-v1.5（首次可能需要下载）；模型加载失败时明确报错。`auto` 在配置缓存目录时尝试 BGE，失败回退到哈希；`hash` 始终离线使用哈希。界面通过实际 embedding backend 字段区分模式。更换后端时旧向量会被重新生成，避免混合两种表示。

运行离线测试与 UI 端到端测试：

~~~powershell
.\.venv\Scripts\python.exe -m pytest -q -m "not live and not e2e"
.\.venv\Scripts\python.exe -m playwright install chromium
.\.venv\Scripts\python.exe -m pytest -q -m e2e
~~~

也可运行 `python scripts/verify_study_rag.py` 汇总本地离线验收；新结果保存在 `runtime_data/verification/`，不覆盖 README 或已发布的报告、截图。它核对历史在线评测文件，不重新调用模型 API。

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

## 设计边界

- SQLite 是文档及向量的持久事实源。FAISS 的磁盘文件是缓存，不能与 SQLite 做跨文件原子提交；进程中断或缓存刷新失败不会丢失已提交数据，下次启动重新构建。上传候选索引在提交前验证。
- 问答只在索引读取及审计写入时持锁，外部生成调用不持全局锁。若生成过程中引用文档被删除，返回 409 让客户端重新查询，不返回失去来源的旧答案。
- 当前面向单机、单进程使用；每次上传重建内存索引，不是大规模并行索引方案。暂不支持租户隔离、鉴权或跨进程索引一致性。建议只监听本机；旧版兼容接口也只适用于可信本地调用。

## 安全与依赖说明

- API 密钥仅从 `.env` 或环境变量读取，`.env`、`.venv`、`.cache`、`runtime_data` 已列入 `.gitignore`。
- 业务数据使用 SQL 参数绑定；前端动态文本统一使用 `textContent` / `createTextNode`，避免 `innerHTML` 注入风险。
- 本项目使用 MIT License（见 `LICENSE`）。
