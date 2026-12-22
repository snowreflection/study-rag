# AGENTS.md — StudyRAG Studio（商用级公开展示版）工程与验收规则

本仓库是从个人 350 项全绿单测工程 `StudyRAG` 独立抽离的公开开源版本，目标是以**第一性原理（让技术面试官 30 秒看懂架构、2 分钟现场跑通演示并信服工程深度）**完成商用级闭环升级。

## 1. 不可打破的硬性底线

1. **既有 350 项测试 100% 向下兼容**：不得破坏原有 `tests/` 中任何一项测试；原有 `create_app(...)`、`POST /documents`、`POST /query`、`GET /health` 签名与契约必须保持兼容，新生产能力通过增量接口、可选参数或 `create_production_app(...)` 扩展。
2. **严禁伪造任何评测指标**：`reports/live_rag_eval_report.json`、`reports/run_summary.json`、`README.md` 与前端评测看板中的 `Recall@K`、`MRR`、拒答准确率、引用忠实度、延迟与 Token 成本必须全部来自本地真实代码运行，禁止手写硬编码假数据。
3. **严禁泄露密钥或私有路径**：`DEEPSEEK_API_KEY`（及可选 `OPENAI_API_KEY`）只从本地 `.env` 或环境变量读取；`.env`、`.venv/`、`.cache/`、`runtime_data/`、`*.db`、`.dsh-pyenv/` 必须全部在 `.gitignore` 中且不得被 Git 追踪；仓库中不得残留任何私人学习资料或绝对个人路径硬编码。
4. **独立虚拟环境**：使用本项目独立 `.venv`（`python -m venv .venv`），禁止全局 `pip install`。若安装 `torch`，必须使用 CPU 源（`--index-url https://download.pytorch.org/whl/cpu`）避免大体积 CUDA 依赖；可优先复用本机缓存的 `BAAI/bge-small-zh-v1.5`（若 `D:\all of files\CodexWork\study-rag-runtime\.cache\huggingface` 存在可通过环境变量只读复用，绝不修改原目录）。
5. **Web 与数据库安全底线**：
   - 所有 SQL 必须使用参数化查询；
   - 文件上传接口必须限定扩展名（`.md` / `.txt`）、单文件大小上限（如 2MB）与安全文件名，绝不把任意服务器路径读取直接暴露给公网上传入口；
   - 前端所有动态内容（文档名、Chunk 文本、回答正文、错误提示、审计日志）必须经 `textContent` 或严格 HTML 转义后渲染，严禁将未转义文本拼入 `innerHTML`。
6. **Windows 兼容**：所有文件读写显式 `encoding="utf-8"`，路径统一使用 `pathlib.Path`，不在 Python 中依赖 POSIX 专属 shell 命令。

## 2. 确定性验证闭环（Verification Loop）

每次完成关键阶段后必须运行单命令确定性门禁：

```powershell
.\.venv\Scripts\python.exe scripts\verify_study_rag.py
```

若任一门禁失败，读取结构化失败日志定位根因并修复，直到全部门禁返回 `PASS`（退出码 `0`）。

## 3. Git 规范

- 在 `D:\Projects\study-rag` 初始化独立 Git 仓库（`git init`），按清晰阶段提交。
- 最终提交前确认 `PROMPT_FOR_DEEPSEEK.txt` 不需要保留在最终公开提交中（或写入 `.gitignore`），保证推送到 GitHub 时仓库干净专业。
- 未经用户明确指令，不自动执行 `git push`。
