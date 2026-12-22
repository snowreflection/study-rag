# LLM 评测与幻觉判定（LLM Evaluation）

## 分类指标
Accuracy = 正确数 / 总数。Precision = TP/(TP+FP)；Recall = TP/(TP+FN)；F1 = 2PR/(P+R)；Macro-F1 是各类 F1 的算术平均。评分者一致性用 Cohen's Kappa：κ=(po−pe)/(1−pe)，po 是实际一致率，pe=Σ p_i·q_i 是随机一致率。Landis-Koch 习惯：κ<0.2 轻微，0.2–0.4 fair，0.4–0.6 moderate，0.6–0.8 substantial，>0.8 almost perfect。

## LLM-as-a-Judge
用大模型按 Rubric 打分（accuracy、completeness、groundedness、fluency、instruction-following 各 1–5 分）。Judge 需要固定系统提示、温度 0、匿名化顺序、位置交换以消除 position bias；要有可复现的 JSON schema；用少量人工标注做校准。判决与规则不一致时复判。要报告 judge 的 error_category，如 hallucination、omission、format_error、bilingual_drift、false_refusal、policy_violation。

## 幻觉与引用忠实度
Hallucination 是答案包含 context 未支持的事实陈述或数字；引用忠实度（citation groundedness）要求每一句带引用的话都能从对应 chunk 找到支持。句子级 citation accuracy = 有正确证据的引用句 / 全部引用句。确定性引用 ID 核验：answer 的 citation chunk_id 必须存在于检索结果。拒答准确率：should_refuse 为真的 10 题中正确拒答的比例；误拒率=应当回答却被拒绝的比例。PASS@k 的无偏估计：若 n 题中 c 题通过，1−C(n−c,k)/C(n,k)。

## 评测集设计
Golden set 要覆盖精确术语、语义改写、无答案拒答；固定版本避免泄漏；报告 Recall@5、MRR@5、P50/P95、token 成本。失败分析至少 5 条，区分 retrieval miss、chunk truncation、over-refusal、under-refusal、citation drift。无答案题不设 expected chunk，should_refuse=true。
