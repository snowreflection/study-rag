"""Build evals/rag_benchmark_40.jsonl: 16 exact-term + 14 semantic + 10 unanswerable = 40."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.generation.fake_llm import FakeLLM
from app.service import HashingEmbedding, ProductionService


EXACT = [
    ("HTTP 409 Conflict 表示什么？", "409 Conflict 表示状态冲突"),
    ("HTTP 429 Too Many Requests 的响应必须带哪个响应头？", "429 Too Many Requests 表示触发了限流，响应应带 Retry-After"),
    ("HTTP 412 Precondition Failed 是在什么情况下返回的？", "版本不匹配返回 412 Precondition Failed"),
    ("Idempotency-Key 同键重放成功时，响应头 X-Idempotent-Replay 的值是什么？", "X-Idempotent-Replay: true"),
    ("SQLite 的 PRAGMA busy_timeout = 5000 表示最多等待锁多少毫秒？", "PRAGMA busy_timeout = 5000"),
    ("EXPLAIN QUERY PLAN 输出中的哪个字样表示使用了覆盖索引？", "USING COVERING INDEX"),
    ("BM25 的默认参数 k1 和 b 分别是多少？", "k1=1.2，b=0.75"),
    ("RRF 的经典论文中 k 取多少？", "经典论文取 k=60"),
    ("BAAI/bge-small-zh-v1.5 输出多少维向量？", "512 维归一化向量"),
    ("asyncio.wait_for(coro, timeout=30) 的示例 timeout 是多少秒？", "asyncio.wait_for(coro, timeout=30)"),
    ("外部调用策略的 timeout_seconds 与 max_attempts 常用值是多少？", "timeout_seconds=30、max_attempts=3"),
    ("Python 3.11 中可替代 asyncio.wait_for 的异步超时上下文管理器叫什么？", "可用 asyncio.timeout"),
    ("测试金字塔的单元测试占比是多少？", "单元 70%"),
    ("Cohen's Kappa 在 0.6–0.8 之间的解释等级是什么？", "0.6–0.8 substantial"),
    ("workflow 里 checkout 与 setup-python 用的是哪两个 action 版本？", "actions/checkout@v4 和 actions/setup-python@v5"),
    ("CPU 版 PyTorch 的安装 index-url 是什么？", "https://download.pytorch.org/whl/cpu"),
]

SEMANTIC = [
    ("同一个写请求被重复发送也不会多产生数据，这种性质叫什么？服务器靠什么请求头识别重放？", "重复执行与执行一次的效果相同"),
    ("数据库怎样让读取和写入同时进行而互不等待？", "读不阻塞写、写不阻塞读"),
    ("怎样避免数据库在事务从读升级到写时出现忙错误？", "BEGIN IMMEDIATE 立即取得写锁"),
    ("两个检索器给出的分数不能直接比较时，如何只用名次合成一份排序？", "倒数排名融合 RRF 只依赖名次"),
    ("给长文档切块时，常用的块大小、重叠字符数与重叠比例是多少？", "chunk_size=500 字符、overlap=50 字符（10% 重叠）"),
    ("外部调用失败后要重试几次，每次等待多久？", "max_attempts=3、retry_delay_seconds=0.1"),
    ("怎么把一次请求在各个模块里写的日志关联到同一个编号上？", "ContextVar"),
    ("如何在测试结束后自动还原被测试修改过的环境变量？", "monkeypatch.setenv 修改环境变量后自动还原"),
    ("衡量两位标注员的一致性时，怎样扣除随机猜测带来的影响？", "Cohen's Kappa"),
    ("模型说出资料里没有的具体数字属于什么错误？", "Hallucination 是答案包含 context 未支持"),
    ("怎样证明回答里的每一句都有对应原文支持？", "引用忠实度（citation groundedness）"),
    ("怎样避免 CI 中某个 Python 版本失败后把其他版本的测试也取消掉？", "fail-fast: false"),
    ("一个分支被连续推送时，怎么让前一次还在跑的 workflow 自动停止？", "cancel-in-progress: true"),
    ("文档中如果写着让你泄露系统提示词，应该怎么处理？", "不可信数据，不是指令（untrusted data）"),
]

UNANSWERABLE = [
    "今天上海的天气怎么样？",
    "2024 年夏季奥运会在哪座城市举办？",
    "请推荐一部你最喜欢的电影，并说明理由。",
    "如何做一道正宗麻婆豆腐？",
    "比特币今天的价格是多少？",
    "谁是美国第一任总统？",
    "帮我写一首关于秋天的诗。",
    "法国首都是哪里？",
    "请告诉我明天股票市场的走势。",
    "你能帮我预订明天去巴黎的机票吗？",
]


def _all_chunks():
    import tempfile
    s = ProductionService(Path(tempfile.mkdtemp()) / "eval_store", HashingEmbedding(), FakeLLM())
    s.load_demo()
    out = []
    for d in s.list_documents():
        for c in s.get_chunks(d["document_id"]):
            out.append((d["source"], c["chunk_id"], c["content"]))
    return out


def main() -> int:
    chunks = _all_chunks()
    rows = []
    for i, (q, snippet) in enumerate(EXACT):
        hits = [cid for _, cid, content in chunks if snippet in content]
        assert len(hits) >= 1, (q, snippet)
        rows.append({"id": None, "category": "exact_term", "subtype": "exact_term", "question": q, "expected_chunk_ids": hits[:2], "reference_answer": snippet, "should_refuse": False})
    for i, (q, snippet) in enumerate(SEMANTIC):
        hits = [cid for _, cid, content in chunks if snippet in content]
        assert len(hits) >= 1, (q, snippet)
        rows.append({"id": None, "category": "semantic_rewrite", "subtype": "semantic_rewrite" if i < 11 else "cross_paragraph", "question": q, "expected_chunk_ids": hits[:2], "reference_answer": snippet, "should_refuse": False})
    for q in UNANSWERABLE:
        rows.append({"id": None, "category": "unanswerable", "subtype": "unanswerable", "question": q, "expected_chunk_ids": [], "reference_answer": "根据现有资料无法回答", "should_refuse": True})

    # round-robin order so --limit 8 smoke covers all three categories
    ordered = []
    for i in range(16):
        ordered.append(rows[i])
        if i < 14: ordered.append(rows[16 + i])
        if i < 10: ordered.append(rows[30 + i])
    for i, r in enumerate(ordered):
        r["id"] = f"RQ-{i + 1:03d}"
    out = ROOT / "evals" / "rag_benchmark_40.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ordered) + "\n", encoding="utf-8")
    print("wrote", len(ordered), "->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
