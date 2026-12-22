# RAG 混合检索与倒数排名融合（Hybrid Retrieval & RRF）

## BM25
BM25 是词项匹配打分函数：score(q,d)=Σ IDF(t)·(tf·(k1+1))/(tf+k1·(1−b+b·|d|/avgdl))。常用默认参数 k1=1.2，b=0.75。k1 控制词频饱和，b 控制文档长度归一化。BM25 对精确术语、错误码、参数名特别敏感，但对同义改写无能为力。

## 向量检索
向量检索用余弦相似度 cosine similarity = dot(a,b)/(||a||·||b||)；归一化向量后等价于内积。中文可用 BAAI/bge-small-zh-v1.5，输出 512 维归一化向量。它擅长语义改写与跨段推理，但对罕见标识符可能漏召。FAISS IndexFlatIP 用内积做精确检索；数据量大可换 IVF。

## 混合与 RRF
倒数排名融合 RRF 只依赖名次，不依赖各检索器分数量纲：score(d)=Σ_r w_r/(k+rank_r(d))，经典论文取 k=60。工程实现也常简化为 1/rank 加权融合（w_vector=0.6, w_bm25=0.4）。每条候选的融合分由两路名次贡献相加；候选集合要用两路 top candidate_k 的并集，常用 candidate_k=top_k×4。融合后按分数降序、chunk_id 升序稳定排序。RRF 不要求 BM25 与向量分数可比，因此比简单加权原始分数更稳。

## 指标
Recall@K = 前 K 个结果命中相关 Chunk 数 / 相关 Chunk 总数；MRR@5 = 第一个相关结果名次的倒数（1/rank）在答案可答题上的平均值，没命中记 0。检索消融要让 BM25 看精确术语子集、向量看语义改写子集，再报告总体；Hybrid 应兼顾两类查询。分块常用 chunk_size=500 字符、overlap=50 字符（10% 重叠）。Reranker 只能重排已有候选集，不能改变候选集合。
