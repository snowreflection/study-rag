# StudyRAG Studio — 商用级开源展示与验收规格书（给 DeepSeek Coding Agent 执行）

> **工作目录**：`D:\Projects\study-rag`（已完整导出原有 98 个纯净源文件、350 项全绿 pytest 测试与独立 `.github/workflows/ci.yml`）  
> **配套规则**：先完整阅读同目录 `AGENTS.md`，全程遵守 350 旧测试零破坏、零伪造指标、密钥安全与单命令验证门禁。

---

## 一、第一性原理升级目标（为什么这样改最容易拿 Offer）

技术面试官打开一个应届生的 GitHub 仓库通常只看 3 件事：
1. **前 30 秒（视觉与完整度）**：README 首屏是否有**商用级产品界面截图**、清晰架构图、实跑指标表与一键启动命令；
2. **第 1–2 分钟（真实可交互）**：启动服务打开浏览器，是否是一个**像 NotebookLM / Perplexity 一样优雅流畅、点 `[1][2]` 引用能直接高亮右侧原文证据、支持上传文档且重启不丢数据**的真产品，而不是裸 Swagger `/docs`；
3. **深挖阶段（硬核工程底座）**：背后是否有 **390+ 全绿自动化测试（单元测试 + 重启恢复集成测试 + Playwright UI 回归）**、**BM25 vs 向量 vs 混合检索真实消融数据**、**DeepSeek API 真实端到端评测 + 失败案例归因**、**SQLite 事务幂等 + 超时有限重试 + `X-Request-ID` 链路追踪**与绿灯 CI。

现有代码已经具备全部底层工程模块和 350 项测试，本次只需聚焦补齐 **5 大商用级拼图**：

---

## 二、五大升级模块详细要求

### 模块 1：J1 服务贯通（多文档持久化 + 幂等跳过 + 重启恢复 + 混合检索接入 API）
在不破坏原有 `create_app()` 及全部 350 项旧测试的前提下，新增生产级持久化服务层（如 `app/service.py` + `create_production_app(storage_dir=...)` 以及默认 `uvicorn app.main:app` 入口）：
1. **真实多文档持久化与重启恢复**：
   - 将已有的 `app/persistence/`（SQLite 4 版 Schema + `BEGIN IMMEDIATE` 原子事务 + FAISS 磁盘落盘/校验）与 `app/retrieval/hybrid.py`（FAISS + BM25 + `1/rank` 倒数排名融合）真正接入 FastAPI 生命周期！
   - 服务启动时自动从 `storage_dir` 重载 SQLite 中的全部文档、Chunk、FAISS 索引并重建内存 BM25 索引；支持多份文档增量导入，重启服务后无需重新导入即可查询全部历史文档。
   - **真正端到端幂等**：重复上传内容与切分参数完全相同的文档时，在调用昂贵的 Embedding 之前即识别命中，返回 `status="skipped_duplicate"` 且不新增重复文档/Chunk；同来源但正文变更时清晰处理（显式冲突 `409` 或按文档版本更新策略测试清楚，推荐严格保持已有幂等语义或支持 `overwrite=true` 参数并有测试覆盖）。
2. **商用级 REST API 扩展（挂载于 `/api/...`，与旧 `/documents`、`/query` 共存）**：
   - `POST /api/documents/upload`：支持 `multipart/form-data` 上传 `.md` / `.txt` 文件（限 2MB、校验扩展名与 UTF-8），自动切分、幂等检测、向量化、写入 SQLite + FAISS + BM25，返回 `document_id, source, title, chunk_count, status(indexed|skipped_duplicate), duration_ms`。
   - `POST /api/documents/load-demo`：一键导入内置开源技术语料库（`corpus/` 下 8–10 篇精编中英文工程文档），方便面试官或访客零门槛 1 秒体验！
   - `GET /api/documents`：列出已入库文档（`document_id, source, title, chunk_count, created_at`）及总索引统计（总文档数、总 Chunk 数、向量维度、当前 Embedding/LLM 后端模式）。
   - `GET /api/documents/{doc_id}/chunks`：查看某篇文档切分后的全部 Chunk 明细（位置、字数、预览文本）。
   - `DELETE /api/documents/{doc_id}`：删除指定文档并原子重建持久化索引，返回最新统计。
   - `POST /api/query/hybrid`：支持 `question`、`mode`（`hybrid | vector | bm25`）、`vector_weight`（`0.0~1.0`，默认 `0.6`）、`top_k`、`min_score`，通过已有 `answer_and_record_query` 或扩展落库入口将**每次查询、命中 Chunk 排名/分数、耗时、拒答状态及脱敏错误类型**持久化写入 SQLite，同时返回结构化回答、句子级引用映射、检索模式、命中明细、`duration_ms` 与响应头 `X-Request-ID`。
   - `GET /api/history`：读取 SQLite 持久化的最近查询审计记录（问题、检索模式、命中数、耗时、是否拒答、错误类型、时间），重启后依然可查。
   - `GET /api/evals/latest`：读取 `reports/live_rag_eval_report.json` 返回给前端评测看板渲染。
3. **LLM / Embedding 自动适配（`.env` 驱动）**：
   - 支持直接读取 `.env` 中的 `DEEPSEEK_API_KEY`、`DEEPSEEK_BASE_URL=https://api.deepseek.com`、`DEEPSEEK_MODEL=deepseek-chat`（兼容原有 `OPENAI_API_KEY` 配置）；当未配 Key 时优雅降级为内置离线证据抽取回答模式并在界面明确提示，绝不崩溃。
   - Embedding 优先复用本机已缓存的 `BAAI/bge-small-zh-v1.5`（如检测到本地 HuggingFace 缓存则零下载加载），同时保留确定性轻量向量降级开关以保证离线 CI 秒级通过。

### 模块 2：内置公开技术语料 + J2 真实消融评测（DeepSeek API Live）
1. **开源安全演示语料库（`corpus/`，8–10 篇高质量技术 Markdown 文档）**：
   - 主题覆盖软件测试、后端与 AI 工程高频面试域（如：`01_http_and_rest_contracts.md`、`02_sqlite_transactions_and_indexing.md`、`03_rag_hybrid_retrieval_and_rrf.md`、`04_fastapi_async_timeouts_and_tracing.md`、`05_pytest_and_qa_test_design.md`、`06_llm_evaluation_and_hallucination.md`、`07_github_actions_ci_and_packaging.md`、`08_bilingual_agent_harness_engineering.md`，中英结合，结构清晰，包含精确术语、参数数值、约束例外与跨段关联）。
2. **40 题黄金评测基准（`evals/rag_benchmark_40.jsonl`）**：
   - 严格划分 3 类问题：
     - **精确术语 / 直接事实型**（约 16 题，适合验证 BM25 对精确标识符/错误码/参数名的优势）
     - **语义改写 / 跨段推理型**（约 14 题，适合验证向量检索与混合检索的召回优势）
     - **知识库外无答案拒答陷阱**（10 题，`should_refuse: true`，验证证据不足时严格拒答、零编造！）
3. **实跑脚本 `evals/run_live_rag_eval.py`**：
   - **检索消融（3 组真实对比）**：在完全相同的 `corpus/` 与 40 题基准上，使用**真实本地中文 Embedding (`BAAI/bge-small-zh-v1.5`)** + **BM25** + **Hybrid (`1/rank` 融合)**，分别实算：
     - `Recall@3`、`Recall@5`、`MRR@5`（区分精确术语子集 vs 语义改写子集，真实展示 Hybrid 如何兼顾两类查询！）
   - **端到端生成与引用评测（真实调用 DeepSeek API）**：
     - 对 40 题真实跑完 Hybrid RAG + DeepSeek 生成，统计：**可答问题回答准确率、无答案陷阱拒答准确率、句子级引用命中与忠实度（Citation Groundedness，基于 LLM-as-a-Judge + 确定性引用 ID 核验）、P50/P95 端到端延迟、真实 Token 消耗与估算费用**；
     - 保留并导出 **至少 5 个真实失败/边界案例分析**（区分检索漏召、切分截断、拒答过严/过松或引用偏差），输出 `reports/live_rag_eval_report.json` 与 `reports/live_rag_eval_report.md`！
   - 支持 `--limit 8` 快速冒烟验证及断点缓存，确保先验证格式再跑满 40 题不浪费额度。

### 模块 3：商用级前端工作台（`app/static/`，零前端构建依赖，打开 `/` 即达！）
审美对标 **NotebookLM / Perplexity / Vercel Dashboard**，要求一眼看去像成熟商用 SaaS 产品（绝不是简陋表单或默认 Bootstrap）：
- **视觉体系**：克制高级浅色主题（深石板蓝 `#0F172A` / 靛蓝 `#2563EB` / 翡翠绿 `#0F766E` / 柔和浅灰背景 `#F8FAFC` / 精致 1px 边框与微阴影），全套矢量内联 SVG 图标，无外链 CDN 依赖（断网也能 100% 完整渲染）。
- **三栏交互工作台布局（1440×900 视口黄金比例）**：
  - **顶部导航栏**：品牌 Logo `StudyRAG Studio` + 3 个视图切换 Tab（`01 知识库问答` / `02 检索与 Live 评测看板` / `03 SQLite 查询审计日志`）+ 右侧服务状态胶囊（实时显示文档数、Chunk 数、Embedding/LLM 模式、在线绿灯）。
  - **视图 01「知识库问答」（三栏联动）**：
    - **左栏（知识库文档管理，280px）**：拖拽/点击上传 `.md/.txt` 区域 + 一键「加载内置 8 篇技术语料」按钮 + 已入库文档卡片列表（显示文件名、Chunk 数、预览 Chunk 抽屉、删除按钮）+ 幂等重复上传提示 Toast。
    - **中栏（引用问答主对话区）**：内置 4 个一键示范问题胶囊（含 1 个无答案拒答陷阱题）+ 检索策略控制条（`Hybrid / Vector / BM25` 分段切换、`Vector 权重滑块 0.0–1.0`、`Top-K`、`Min Score`）+ 对话流气泡（回答中嵌入**可点击高亮引用角标 `[1]` `[2]`**；触发拒答时展示清晰的琥珀色「证据不足 · 安全拒答」提示条；底部附单行可观测指标 `X-Request-ID · 检索模式 · 耗时 ms · 命中数`）。
    - **右栏（可追溯证据面板，340px）**：展示本次检索 Top-K 原文片段卡片，含来源文件名、Chunk 位置、融合/BM25/向量得分可视化进度条；**点击中栏回答里的 `[1]` 时，右栏对应 Chunk 卡片自动滚动高亮闪烁！**
  - **视图 02「检索与 Live 评测看板」**：
    - 顶部 KPI 卡片（总测试数 `390+`、Hybrid Recall@5、MRR@5、拒答准确率、DeepSeek 忠实度、估算总成本）；
    - 原生内联 SVG 分组柱状图：**BM25 vs Vector vs Hybrid** 在精确术语题、语义改写题及总集上的 `Recall@5` 与 `MRR@5` 真实对比；
    - 延迟与 Token 统计 + **真实失败/边界案例诊断表**（从 `reports/live_rag_eval_report.json` 实时渲染）。
  - **视图 03「SQLite 查询审计日志」**：
    - 实时读取 `/api/history` 展示持久化查询历史（时间、问题、检索模式、命中数、耗时、拒答/成功状态、脱敏错误类型），支持一键刷新与按状态筛选，直观证明 SQLite 落库与重启不丢数据。

### 模块 4：自动化测试扩充与 Playwright UI 回归（总计 ≥ 390 项全绿！）
1. **保持原有 350 项测试 100% 通过**（绝不删改或弱化旧断言）；
2. **新增 J1 持久化与生产 API 集成测试（`tests/test_production_j1.py`，≥ 25 项）**：
   - 多文档上传 → SQLite + FAISS 持久化落盘；
   - **真正重启恢复测试**：销毁第一个 FastAPI app 实例并用相同 `storage_dir` 重建新 app，验证历史文档列表、Chunk 与查询排名完全一致；
   - 重复上传幂等跳过（验证 Embedding 调用次数为 0 且数据库不增副本）；
   - 文档删除后重建索引，验证已删文档不再被召回；
   - Hybrid / Vector / BM25 三模式查询与权重边界校验；
   - 查询成功/拒答/失败记录持久化到 `/api/history` 且错误脱敏不泄露密钥；
   - 安全测试：拒绝非 `.md/.txt` 扩展名、超大文件、路径穿越文件名（如 `../../etc/passwd.txt`）。
3. **新增 Playwright 端到端 UI 回归与高清截图（`tests/test_ui_e2e.py`，标记 `@pytest.mark.e2e`，≥ 8 项）**：
   - 拉起真实 Uvicorn 服务，用无头 Chrome/Edge 完成：加载演示语料 → 发起有证据提问并点击 `[1]` 验证右侧 Chunk 高亮 → 发起无答案问题验证安全拒答展示 → 重复上传验证幂等提示 → 切到「评测看板」与「查询审计日志」验证渲染无 JS 报错；
   - 自动保存 **4 张 1440×900 高清商用级截图**至 `docs/screenshots/`：
     - `01_qa_workspace.png`（三栏问答界面：左侧文档库 + 中间带引用角标回答 + 右侧高亮证据卡片）
     - `02_refusal_and_idempotency.png`（安全拒答与检索控制/幂等提示状态）
     - `03_eval_dashboard.png`（BM25 vs Vector vs Hybrid 真实消融柱状图 + DeepSeek Live 评测看板）
     - `04_audit_history.png`（SQLite 查询审计与持久化历史表）

### 模块 5：单命令验证门禁 + Docker + GitHub 展示级 README
1. **`scripts/verify_study_rag.py`**（7 道门禁，全部 PASS 才退出码 0，并输出 `reports/run_summary.json`）：
   - `G1`：既有 350+ 离线单元/集成测试 + 新增 J1 持久化/重启恢复测试全绿（`pip check` 无冲突）；
   - `G2`：Playwright UI E2E 全绿 + 4 张 1440×900 非空 PNG 截图就绪；
   - `G3`：真实本地 Embedding + BM25 + Hybrid + DeepSeek Live 40 题评测报告就绪（`eval_mode == "live"`，`valid_samples >= 40`）；
   - `G4`：安全扫描（无硬编码 `sk-` 密钥、`.env` 与 `.dsh-pyenv` 被 `.gitignore` 忽略且未被追踪）；
   - `G5`：GitHub Actions `.github/workflows/ci.yml` 语法有效且与本地测试命令一致；
   - `G6`：前端 XSS 静态自检（`app/static/` 中不将未转义动态变量直接拼入 `innerHTML`）；
   - `G7`：汇总全部实跑数字写入 `reports/run_summary.json`。
2. **`Dockerfile`**：精简可构建的 CPU 版 Python 3.11 镜像配置（声明清楚，不要求本机必须启动 Docker daemon）。
3. **重构开源门面 `README.md`**：
   - 顶部简洁徽章（Python 3.11 / FastAPI / 390+ Tests / GitHub Actions CI / MIT）；
   - 立刻展示 `docs/screenshots/01_qa_workspace.png` 与 `03_eval_dashboard.png` 产品截图；
   - 清晰 ASCII/Mermaid 系统架构图（含请求 ID 穿透、原子事务落库、超时重试与混合检索路径）；
   - **全部来自 `reports/run_summary.json` 的真实指标对比表**（BM25 vs Vector vs Hybrid Recall@5/MRR + DeepSeek Live 拒答与忠实度 + 390+ 测试数）；
   - 3 行 Quickstart 命令与 API 概览。

---

## 三、分阶段执行路径

1. **阶段 1**：初始化 `.venv`（优先 CPU PyTorch + `requirements.lock` + 新增前端/E2E 必要 dev 依赖并保持 `pip check` 零冲突），确认原有 **350 项测试先全绿**，补齐 `.gitignore` 与 `.env.example`。
2. **阶段 2（J1 服务贯通）**：实现多文档 SQLite+FAISS+BM25 持久化、启动恢复、幂等跳过、安全上传与 `/api/*` 路由，编写并跑通 `tests/test_production_j1.py`。
3. **阶段 3（内置技术语料 + J2 真实评测）**：编写 `corpus/`（8–10 篇）与 `evals/rag_benchmark_40.jsonl`（40 题），读取 `.env` 中的 `DEEPSEEK_API_KEY`，先 `--limit 8` 冒烟，再跑满 40 题实测消融与失败案例归因，生成 `reports/live_rag_eval_report.json` 与 `.md`。
4. **阶段 4（商用级三栏前端 + Playwright 截图）**：构建 `app/static/` 精美前端，跑通 `tests/test_ui_e2e.py` 并生成 4 张 1440×900 高清截图。
5. **阶段 5（门禁、Docker 与开源 README）**：完成 `scripts/verify_study_rag.py` 全部 7 道门禁 `PASS`，更新 `README.md`，在 `D:\Projects\study-rag` 完成 `git init` 与分阶段提交（不要把 `PROMPT_FOR_DEEPSEEK.txt` 提交进公开仓库，不要执行 `git push`）。
