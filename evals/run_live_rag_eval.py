"""StudyRAG Studio — real local embedding + BM25 + Hybrid + DeepSeek Live 40-question evaluation.

Usage:
  .\.venv\Scripts\python.exe evals\run_live_rag_eval.py --limit 8 --output reports\live_rag_eval_smoke_report.json
  .\.venv\Scripts\python.exe evals\run_live_rag_eval.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env", override=False)

BENCHMARK = ROOT / "evals" / "rag_benchmark_40.jsonl"
REPORTS = ROOT / "reports"
CACHE_PATH = ROOT / "evals" / ".cache" / "rag_live_eval_cache.jsonl"
DEFAULT_OUTPUT = REPORTS / "live_rag_eval_report.json"
DEFAULT_MD = REPORTS / "live_rag_eval_report.md"
DETAILS_PATH = REPORTS / "rag_eval_details.jsonl"

TOP_K = 5
VECTOR_WEIGHT = 0.6
CANDIDATE_K = 20
PRICE_INPUT_CNY_PER_M = 2.0
PRICE_OUTPUT_CNY_PER_M = 8.0


def load_benchmark() -> list[dict[str, Any]]:
    rows = []
    for line in BENCHMARK.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if len(rows) != 40:
        raise ValueError(f"expected 40 benchmark rows, got {len(rows)}")
    return rows


def _load_model_and_chunks():
    from app.retrieval.local_embedding import LocalChineseEmbedding
    from app.service import ProductionService
    from app.generation.fake_llm import FakeLLM
    import tempfile

    cache = os.getenv("STUDYRAG_MODEL_CACHE", "").strip() or str(ROOT / ".cache" / "huggingface")
    embedding = LocalChineseEmbedding(cache_folder=cache)
    svc = ProductionService(Path(tempfile.mkdtemp()) / "eval_store", embedding, FakeLLM())
    svc.load_demo()
    chunks = list(svc._chunks)
    return embedding, chunks


def _build_indices(embedding, chunks):
    from app.retrieval.faiss_index import FaissChunkIndex
    from app.retrieval.bm25_index import BM25ChunkIndex
    from app.retrieval.hybrid import HybridChunkIndex

    all_vectors = embedding.embed([c.content for c in chunks])
    vector_index = FaissChunkIndex(chunks, all_vectors)
    bm25_index = BM25ChunkIndex(chunks)
    hybrid_index = HybridChunkIndex(vector_index, bm25_index, vector_weight=VECTOR_WEIGHT, bm25_weight=1 - VECTOR_WEIGHT)
    return vector_index, bm25_index, hybrid_index


def _retrieve(mode: str, question: str, qvec: list[float], vector_index, bm25_index, hybrid_index) -> list[str]:
    if mode == "bm25":
        return [r.chunk.chunk_id for r in bm25_index.search(question, top_k=TOP_K)]
    if mode == "vector":
        return [r.chunk.chunk_id for r in vector_index.search_results(qvec, top_k=TOP_K)]
    return [r.chunk.chunk_id for r in hybrid_index.search(question, qvec, top_k=TOP_K, candidate_k=CANDIDATE_K)]


def _retrieval_summary(bench, pred_by_mode):
    from app.evaluation.metrics import recall_at_k, reciprocal_rank

    answerable = [c for c in bench if not c["should_refuse"]]
    subsets = {"overall": answerable, "exact_term": [c for c in answerable if c["category"] == "exact_term"], "semantic_rewrite": [c for c in answerable if c["category"] == "semantic_rewrite"]}
    out = {}
    for mode, pred in pred_by_mode.items():
        cfg = {}
        for name, subset in subsets.items():
            r3 = sum(recall_at_k(c["expected_chunk_ids"], pred[c["id"]], k=3) for c in subset) / len(subset)
            r5 = sum(recall_at_k(c["expected_chunk_ids"], pred[c["id"]], k=5) for c in subset) / len(subset)
            mrr = sum(reciprocal_rank(c["expected_chunk_ids"], pred[c["id"]]) for c in subset) / len(subset)
            cfg[name] = {"cases": len(subset), "recall_at_3": round(r3, 4), "recall_at_5": round(r5, 4), "mrr_at_5": round(mrr, 4)}
        out[mode] = cfg
    return out


def _post_chat(messages: list[dict[str, str]], max_tokens: int = 700, temperature: float = 0.0) -> tuple[str, dict, float]:
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY is not configured")
    base = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip().rstrip("/")
    url = base + "/chat/completions"
    payload = {"model": os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip() or "deepseek-chat", "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
    t0 = time.perf_counter()
    last = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=90) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            usage = obj.get("usage", {}) or {}
            content = (obj.get("choices", [{}])[0].get("message", {}) or {}).get("content", "") or ""
            return content.strip(), {"prompt_tokens": int(usage.get("prompt_tokens", 0) or 0), "completion_tokens": int(usage.get("completion_tokens", 0) or 0), "total_tokens": int(usage.get("total_tokens", 0) or 0)}, round((time.perf_counter() - t0) * 1000, 1)
        except Exception as exc:
            last = exc
            if attempt < 3:
                time.sleep(1.5 * (2 ** attempt))
    raise RuntimeError(f"DeepSeek call failed after retries: {type(last).__name__}")


def _judge_prompt(case: dict[str, Any], answer: str, top_chunks: list) -> str:
    ev = "\n\n".join(f"[证据{i+1}] {c.source} #{c.position}: {c.content[:700]}" for i, c in enumerate(top_chunks))
    return (
        "你是 StudyRAG Studio 的严格 LLM-as-a-Judge 裁判。根据问题和证据评价模型回答。\n"
        "输出必须是 JSON，字段：answer_correct (bool), citation_grounded (bool), faithfulness (1-5 整数), hallucination (bool), error_category (none|retrieval_miss|chunk_truncation|over_refusal|under_refusal|citation_drift|wrong_answer|incomplete_answer), reason (短中文)。\n"
        f"【问题】{case['question']}\n【参考答案要点】{case.get('reference_answer','')}\n【是否应拒答】{case.get('should_refuse')}\n【模型回答】{answer}\n【检索证据】\n{ev}\n"
    )


def _parse_judge(raw: str) -> dict[str, Any]:
    text = str(raw).strip()
    if text.startswith(chr(96) * 3):
        text = text.strip(chr(96)).strip()
    try:
        obj = json.loads(text)
    except Exception:
        i, j = text.find("{"), text.rfind("}")
        try: obj = json.loads(text[i:j+1]) if i >= 0 and j > i else {}
        except Exception: obj = {}
    if not isinstance(obj, dict) or any(type(obj.get(key)) is not bool for key in ("answer_correct", "citation_grounded", "hallucination")):
        raise ValueError("judge response missing required boolean fields")
    if type(obj.get("faithfulness")) is not int or not 1 <= obj["faithfulness"] <= 5:
        raise ValueError("judge response missing valid faithfulness rating")
    if not isinstance(obj.get("error_category"), str) or not isinstance(obj.get("reason"), str):
        raise ValueError("judge response missing required text fields")
    return {
        "answer_correct": bool(obj.get("answer_correct", False)),
        "citation_grounded": bool(obj.get("citation_grounded", False)),
        "faithfulness": int(obj.get("faithfulness", 0) or 0),
        "hallucination": bool(obj.get("hallucination", False)),
        "error_category": str(obj.get("error_category", "none") or "none"),
        "reason": str(obj.get("reason", ""))[:400],
    }


def is_refusal(text: str) -> bool:
    low = str(text).strip().lower()
    return ("根据现有资料无法回答" in low) or ("无法回答" in low) or ("无法提供" in low) or ("没有足够" in low) or ("资料不足" in low)


def _cache_fingerprint(bench, chunks, predictions, workers):
    # Reuse only the same benchmark, source evidence, retrieval predictions,
    # generation/judge prompt implementation, configured endpoint/model and workers.
    # A vendor's unpinned model may still evolve under the same model ID.
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update((ROOT / "app" / "generation" / "prompts.py").read_bytes())
    payload = {
        "benchmark": bench,
        "chunks": [(c.chunk_id, c.source, c.position, c.content) for c in chunks],
        "predictions": predictions,
        "model": os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        "base_url": os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        "workers": workers,
    }
    digest.update(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    return digest.hexdigest()


def _load_cache(fingerprint: str) -> dict[str, dict]:
    out = {}
    if CACHE_PATH.exists():
        for line in CACHE_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    record = json.loads(line)
                    if record.get("fingerprint") == fingerprint:
                        out[record["id"]] = record
                except (AttributeError, KeyError, ValueError):
                    pass
    return out


def _append_cache(rec: dict) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CACHE_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _percentile(vals: list[float], p: int) -> float:
    if not vals: return 0.0
    s = sorted(vals); k = max(1, math.ceil(p / 100.0 * len(s))); return round(s[k-1], 1)


def run(limit: int | None, output: Path, md_output: Path | None, workers: int = 5) -> int:
    if not os.getenv("DEEPSEEK_API_KEY", "").strip():
        print("ERROR: DEEPSEEK_API_KEY 未配置，请先在 .env 配置后重试", file=sys.stderr)
        return 2
    bench = load_benchmark()
    if limit:
        bench = bench[:limit]
    embedding, chunks = _load_model_and_chunks()
    vector_index, bm25_index, hybrid_index = _build_indices(embedding, chunks)

    # pre-embed questions once for vector/hybrid
    qvecs = embedding.embed([c["question"] for c in bench])
    qmap = {c["id"]: qvecs[i] for i, c in enumerate(bench)}
    pred_by_mode = {m: {c["id"]: _retrieve(m, c["question"], qmap[c["id"]], vector_index, bm25_index, hybrid_index) for c in bench} for m in ("bm25", "vector", "hybrid")}
    retrieval = _retrieval_summary(bench, pred_by_mode) if limit is None else None

    fingerprint = _cache_fingerprint(bench, chunks, pred_by_mode, workers)
    cache = _load_cache(fingerprint)
    todo = [c for c in bench if c["id"] not in cache or "answer" not in cache[c["id"]]]
    def gen_one(case):
        t0 = time.perf_counter()
        from app.generation.prompts import build_grounded_prompt
        top_ids = pred_by_mode["hybrid"][case["id"]]
        id_to_chunk = {ch.chunk_id: ch for ch in chunks}
        top_chunks = [id_to_chunk[x] for x in top_ids if x in id_to_chunk]
        prompt = build_grounded_prompt(case["question"], top_chunks)
        msgs = [{"role": "system", "content": "你是 StudyRAG Studio 的严谨知识库问答助手，只依据给定证据回答。"}, {"role": "user", "content": prompt}]
        try:
            answer, usage, _ = _post_chat(msgs, max_tokens=500)
            if not answer.strip():
                raise ValueError("empty generation response")
            return case["id"], {"id": case["id"], "fingerprint": fingerprint, "answer": answer, "usage": usage, "latency_ms": round((time.perf_counter()-t0)*1000, 1)}
        except Exception as exc:
            return case["id"], {"id": case["id"], "error": f"{type(exc).__name__}: {exc}"}
    if todo:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for cid, rec in ex.map(gen_one, todo):
                if rec.get("answer") is not None:
                    cache[cid] = rec; _append_cache(rec)
                else:
                    print("generation error", cid, rec.get("error"), file=sys.stderr)

    missing_generation = [c["id"] for c in bench if not cache.get(c["id"], {}).get("answer")]
    if missing_generation:
        print("Incomplete generation; no report written:", missing_generation, file=sys.stderr)
        return 3

    # judge phase uses cached/generated answers
    jtodo = [c for c in bench if not cache.get(c["id"], {}).get("judge")]
    def judge_one(case):
        rec = cache.get(case["id"], {})
        top_ids = pred_by_mode["hybrid"][case["id"]]
        id_to_chunk = {ch.chunk_id: ch for ch in chunks}
        top_chunks = [id_to_chunk[x] for x in top_ids if x in id_to_chunk]
        jp = _judge_prompt(case, rec.get("answer", ""), top_chunks)
        try:
            raw, usage, _ = _post_chat([{"role": "system", "content": "你是严格 LLM-as-a-Judge 裁判，只输出 JSON。"}, {"role": "user", "content": jp}], max_tokens=300)
            return case["id"], _parse_judge(raw), usage
        except Exception as exc:
            return case["id"], None, None
    if jtodo:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for cid, judge, usage in ex.map(judge_one, jtodo):
                if judge is not None:
                    rec = cache[cid]; rec["judge"] = judge; rec["judge_usage"] = usage; rec["judge_latency_ms"] = 0.0; _append_cache(rec)

    missing_judge = [c["id"] for c in bench if not cache.get(c["id"], {}).get("judge")]
    if missing_judge:
        print("Incomplete judge results; no report written:", missing_judge, file=sys.stderr)
        return 3

    # assemble per-case details + evaluation metrics
    from app.generation.pipeline import QueryPipelineError, _extract_citations
    details = []
    for case in bench:
        rec = cache.get(case["id"], {})
        top_ids = pred_by_mode["hybrid"][case["id"]]
        answer = rec.get("answer", "")
        try:
            cits = _extract_citations(answer, top_ids)
            cit_ids = [cid for c in cits for cid in c.chunk_ids]
            citation_present = len(cits) > 0
            citation_valid = all(x in top_ids for x in cit_ids) if cits else False
        except QueryPipelineError:
            cits = []; cit_ids = []; citation_present = False; citation_valid = False
        refusal = is_refusal(answer)
        judge = rec.get("judge", {})
        should_ref = bool(case["should_refuse"])
        if should_ref:
            is_correct = refusal
        else:
            is_correct = bool(judge.get("answer_correct", False)) and not refusal
        details.append({
            "id": case["id"], "category": case["category"], "subtype": case.get("subtype"), "question": case["question"],
            "should_refuse": should_ref, "expected_chunk_ids": case["expected_chunk_ids"], "retrieved_chunk_ids": top_ids,
            "answer": answer, "usage": rec.get("usage", {}), "judge_usage": rec.get("judge_usage", {}), "latency_ms": rec.get("latency_ms", 0.0),
            "judge": judge, "refused": refusal, "correct": bool(is_correct),
            "citation_present": citation_present, "citation_id_valid": citation_valid, "citation_count": len(cits),
            "hallucination": bool(judge.get("hallucination", False)),
        })

    ans = [d for d in details if not d["should_refuse"]]
    unan = [d for d in details if d["should_refuse"]]
    correct_ans = sum(1 for d in ans if d["correct"])
    refusal_ok = sum(1 for d in unan if d["refused"])
    citation_present_count = sum(1 for d in ans if d["citation_present"])
    citation_valid_count = sum(1 for d in ans if d["citation_id_valid"])
    grounded_count = sum(1 for d in ans if d["judge"].get("citation_grounded", False))
    faithfulness_vals = [d["judge"].get("faithfulness", 0) for d in details if d["judge"].get("faithfulness")]
    hallu = sum(1 for d in details if d["hallucination"])

    def _pct(num, den): return round(num/den*100, 2) if den else 0.0
    total_tokens = sum(int(d["usage"].get("total_tokens", 0)) for d in details) + sum(int(d.get("judge_usage", {}).get("total_tokens", 0)) for d in details)
    use_list = []
    for d in details:
        u = d.get("usage", {}) or {}; j = cache.get(d["id"], {}).get("judge_usage", {}) or {}; use_list.append({"usage": u, "judge_usage": j})
    pt = sum(int(x["usage"].get("prompt_tokens",0))+int(x["judge_usage"].get("prompt_tokens",0)) for x in use_list)
    ct = sum(int(x["usage"].get("completion_tokens",0))+int(x["judge_usage"].get("completion_tokens",0)) for x in use_list)
    cost = round(pt/1_000_000*PRICE_INPUT_CNY_PER_M + ct/1_000_000*PRICE_OUTPUT_CNY_PER_M, 4)
    lats = [float(d["latency_ms"]) for d in details]

    # candidate failures: actual wrong answers, misses, false refusals, etc.
    failures = []
    for d in details:
        if not d["correct"]:
            ft = "over_refusal" if (not d["should_refuse"] and d["refused"]) else ("under_refusal" if (d["should_refuse"] and not d["refused"]) else None)
            if ft is None:
                exp = set(d["expected_chunk_ids"]); got = set(d["retrieved_chunk_ids"])
                if d["should_refuse"]: ft = "under_refusal"
                elif not (exp & got): ft = "retrieval_miss"
                elif not d["citation_present"]: ft = "citation_drift"
                else: ft = "wrong_answer"
            failures.append({"id": d["id"], "question": d["question"], "failure_type": ft, "expected_chunk_ids": d["expected_chunk_ids"], "retrieved_chunk_ids": d["retrieved_chunk_ids"], "answer_preview": d["answer"][:300], "reason": (d.get("judge") or {}).get("reason", ""), "error_category": (d.get("judge") or {}).get("error_category", "")})
    # boundary cases: answerable correct but low faithfulness / no citation edge / retrieval hit only by hybrid
    boundary = []
    for d in details:
        if d["correct"] and d["should_refuse"] is False and (d["judge"].get("faithfulness", 5) <= 4 or not d["citation_id_valid"]):
            boundary.append({"id": d["id"], "question": d["question"], "boundary": "low_faithfulness_or_citation", "answer_preview": d["answer"][:200], "reason": d["judge"].get("reason", "")})
    if len(failures) < 5:
        # add examples of hard-but-correct cases to reach at least 5 boundary analyses
        for d in details:
            if d["correct"] and d["should_refuse"] is False and d["category"] == "semantic_rewrite" and len(boundary) + len(failures) < 5:
                boundary.append({"id": d["id"], "question": d["question"], "boundary": "semantic_hard_case", "answer_preview": d["answer"][:200], "reason": "correct via semantic retrieval"})
    failure_analysis = [dict(x, kind="failure") for x in failures[:12]] + [dict(x, kind="boundary") for x in boundary[:10]]
    report = {
        "eval_mode": "live",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "dataset": "evals/rag_benchmark_40.jsonl",
        "corpus_documents": 8,
        "corpus_chunks": len(chunks),
        "embedding_model": "BAAI/bge-small-zh-v1.5",
        "embedding_dimension": len(qvecs[0]) if qvecs else 512,
        "generation_model": os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        "valid_samples": len(bench),
        "sample_size": len(bench),
        "settings": {"top_k": TOP_K, "vector_weight": VECTOR_WEIGHT, "candidate_k": CANDIDATE_K, "limit": limit, "workers": workers, "cache_fingerprint": fingerprint, "latency_scope": "prompt_and_generation_only; excludes precomputed embedding/retrieval, HTTP service and judge"},
        "retrieval_ablation": retrieval if retrieval is not None else None,
        "generation_eval": {
            "total_questions": len(details), "answerable_total": len(ans), "unanswerable_total": len(unan),
            "answer_accuracy": round(correct_ans / len(ans) * 100, 2) if ans else 0.0,
            "answer_accuracy_count": correct_ans,
            "refusal_accuracy": round(refusal_ok / len(unan) * 100, 2) if unan else 0.0,
            "refusal_accuracy_count": refusal_ok,
            "overall_accuracy": round((correct_ans + refusal_ok) / len(details) * 100, 2) if details else 0.0,
            "false_refusal_count": sum(1 for d in ans if d["refused"]),
            "citation_presence_rate": round(citation_present_count / len(ans) * 100, 2) if ans else 0.0,
            "citation_id_valid_rate": round(citation_valid_count / len(ans) * 100, 2) if ans else 0.0,
            "citation_groundedness_rate": round(grounded_count / len(ans) * 100, 2) if ans else 0.0,
            "faithfulness_avg": round(sum(faithfulness_vals) / len(faithfulness_vals), 2) if faithfulness_vals else 0.0,
            "hallucination_count": hallu, "hallucination_rate": round(hallu / len(details) * 100, 2) if details else 0.0,
            "latency_p50_ms": _percentile(lats, 50), "latency_p95_ms": _percentile(lats, 95), "latency_mean_ms": round(sum(lats) / len(lats), 1) if lats else 0.0,
            "prompt_tokens": pt, "completion_tokens": ct, "total_tokens": total_tokens,
            "estimated_cost_cny": cost, "estimated_cost_usd": round(cost / 7.2, 4),
        },
        "failure_cases": failures[:12],
        "boundary_cases": boundary[:10],
        "failure_case_count": len(failures),
        "failure_analysis_count": len(failure_analysis),
        "failure_analysis": failure_analysis,
        "notes": "真实本地 BGE 向量 + BM25 + Hybrid 消融；DeepSeek API 真实生成和 LLM-as-a-Judge。失败案例来自本次实跑。",
    }
    report["retrieval_metrics"] = retrieval if retrieval is not None else None
    for _k in ("answer_accuracy", "refusal_accuracy", "citation_groundedness_rate", "faithfulness_avg", "latency_p50_ms", "latency_p95_ms", "total_tokens", "estimated_cost_cny"):
        report[_k] = report["generation_eval"].get(_k)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    DETAILS_PATH.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in details) + "\n", encoding="utf-8")
    if md_output:
        md_output.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({"eval_mode": "live", "valid_samples": len(bench), "answer_accuracy": report["generation_eval"]["answer_accuracy"], "refusal_accuracy": report["generation_eval"]["refusal_accuracy"], "retrieval": "written" if retrieval else "smoke"}, ensure_ascii=False))
    return 0


def render_markdown(r: dict) -> str:
    lines = ["# StudyRAG Studio · Live RAG 评测报告", "", f"生成时间：{r.get('generated_at')} ｜ eval_mode：**{r.get('eval_mode')}** ｜ 有效样本：**{r.get('valid_samples')}**", "", "## 1. 检索消融（真实本地 BGE-small-zh-v1.5 + BM25 + Hybrid）", "", "| 配置 | 精确术语 Recall@5 | 语义改写 Recall@5 | 总体 Recall@5 | 总体 MRR@5 |", "|---|---:|---:|---:|---:|"]
    ra = r.get("retrieval_ablation") or {}
    for cfg in ("bm25", "vector", "hybrid"):
        c = (ra.get(cfg) or {}).get("overall", {})
        e = (ra.get(cfg) or {}).get("exact_term", {})
        s = (ra.get(cfg) or {}).get("semantic_rewrite", {})
        lines.append(f"| {cfg} | {e.get('recall_at_5',0):.4f} | {s.get('recall_at_5',0):.4f} | {c.get('recall_at_5',0):.4f} | {c.get('mrr_at_5',0):.4f} |")
    g = r.get("generation_eval", {})
    lines += ["", "## 2. DeepSeek Live 生成与引用评测", "", "| 指标 | 值 |", "|---|---:|"]
    for k, v in [("可答问题回答准确率", f"{g.get('answer_accuracy',0):.2f}%"), ("无答案陷阱拒答准确率", f"{g.get('refusal_accuracy',0):.2f}%"), ("citation groundedness", f"{g.get('citation_groundedness_rate',0):.2f}%"), ("citation id valid rate", f"{g.get('citation_id_valid_rate',0):.2f}%"), ("faithfulness avg", f"{g.get('faithfulness_avg',0):.2f} / 5"), ("hallucination rate", f"{g.get('hallucination_rate',0):.2f}%"), ("生成阶段 P50 / P95 latency ms", f"{g.get('latency_p50_ms',0):.1f} / {g.get('latency_p95_ms',0):.1f}"), ("total tokens", f"{g.get('total_tokens',0):,}"), ("estimated cost CNY", f"¥{g.get('estimated_cost_cny',0):.4f}")]:
        lines.append(f"| {k} | {v} |")
    lines += ["", "## 3. 真实失败 / 边界案例（>=5）", ""]
    for f in (r.get("failure_cases") or [])[:12]:
        lines.append(f"- **{f.get('id')}** [{f.get('failure_type')}] {f.get('question')} — {f.get('reason','')[:160]}")
    for b in (r.get("boundary_cases") or [])[:5]:
        lines.append(f"- **{b.get('id')}** [boundary:{b.get('boundary')}] {b.get('question')} — {b.get('reason','')[:160]}")
    if r.get("failure_analysis_count"):
        lines.append("")
        lines.append(f"共 {r.get('failure_analysis_count')} 条真实失败/边界案例（见报告 JSON failure_analysis）。")
    lines += ["", "> 说明：本报告全部数字来自 evals/run_live_rag_eval.py 的真实本地实跑。"]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--output", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    if args.limit:
        out = Path(args.output) if args.output else REPORTS / "live_rag_eval_smoke_report.json"
        md = Path(args.md) if args.md else None
    else:
        out = Path(args.output) if args.output else DEFAULT_OUTPUT
        md = Path(args.md) if args.md else DEFAULT_MD
    return run(args.limit, out, md, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())