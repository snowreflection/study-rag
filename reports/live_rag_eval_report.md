# StudyRAG Studio · Live RAG 评测报告

生成时间：2026-12-22T20:22:26 ｜ eval_mode：**live** ｜ 有效样本：**40**

## 1. 检索消融（真实本地 BGE-small-zh-v1.5 + BM25 + Hybrid）

| 配置 | 精确术语 Recall@5 | 语义改写 Recall@5 | 总体 Recall@5 | 总体 MRR@5 |
|---|---:|---:|---:|---:|
| bm25 | 1.0000 | 0.8571 | 0.9333 | 0.8778 |
| vector | 1.0000 | 1.0000 | 1.0000 | 0.8233 |
| hybrid | 1.0000 | 1.0000 | 1.0000 | 0.8556 |

## 2. DeepSeek Live 端到端生成与引用评测

| 指标 | 值 |
|---|---:|
| 可答问题回答准确率 | 90.00% |
| 无答案陷阱拒答准确率 | 100.00% |
| citation groundedness | 100.00% |
| citation id valid rate | 96.67% |
| faithfulness avg | 4.92 / 5 |
| hallucination rate | 0.00% |
| P50 / P95 latency ms | 697.9 / 1519.2 |
| total tokens | 106,829 |
| estimated cost CNY | ¥0.2383 |

## 3. 真实失败 / 边界案例（>=5）

- **RQ-017** [wrong_answer] 外部调用失败后要重试几次，每次等待多久？ — 证据2明确给出 max_attempts=3、retry_delay_seconds=0.1，回答虽引用正确却以语义歧义为由拒绝给出确定值，属过度拒答。
- **RQ-032** [over_refusal] 怎样证明回答里的每一句都有对应原文支持？ — 证据已给出引用忠实度定义及句子级 citation accuracy 等核验方式，模型却称无法回答并拒答，属过度拒答；引用本身与证据一致。
- **RQ-036** [over_refusal] 一个分支被连续推送时，怎么让前一次还在跑的 workflow 自动停止？ — 证据3已明确给出 concurrency group 与 cancel-in-progress: true 可自动取消旧的同分支运行，足以回答；模型却以“未说明如何配置”为由拒答，属过度拒答。
- **RQ-023** [boundary:low_faithfulness_or_citation] 如何在测试结束后自动还原被测试修改过的环境变量？ — 回答准确指出 monkeypatch.setenv 修改环境变量后自动还原，并引用证据1、2，与参考答案一致。
- **RQ-002** [boundary:semantic_hard_case] 同一个写请求被重复发送也不会多产生数据，这种性质叫什么？服务器靠什么请求头识别重放？ — correct via semantic retrieval

共 5 条真实失败/边界案例（见报告 JSON failure_analysis）。

> 说明：本报告全部数字来自 evals/run_live_rag_eval.py 的真实本地实跑。
