# W16 结项实操 · 三项只读核对

在 VS Code 从 `2026-10-basics` 打开下面的文件。逐行记录文件（JSONL）的一行是一道题，每行可能很长。用 `Ctrl+G` 跳到指定行，先核对 `id`。本页只列核对任务和提交格式，直接读已保存的文件即可。

从 GitHub 克隆后，按[复算说明](w16_rag_v1.md#复算默认配置的-100-题)解压重排序列。原始回答、逐题评分和 `w16-049` 的向量查询结果可在仓库直接打开。

## 1. 同一片段怎样从向量排名走到重排名次

用 `w16-049`。先读题目和标准证据，再在原 20 条里找到能回答远端删除步骤的一条片段。写下它的 `chunk_id`、原 `rank`、`score`。用同一个 `chunk_id` 去重排文件核对 `original_rank`、`original_vector_score`、`rerank_score` 和新 `rank`。说明它有没有进入实际前五，并用原文指出它支持题目的哪一个要求。

- [题集](../outputs/w16_eval/w16_eval_100.jsonl) 第 49 行，读 `question`、`gold_evidence`。
- [向量查询结果](../outputs/w16_eval/baseline_bge_m3_512/hits_top20/hits_w16-049.jsonl) 第 1 行，读 `hits` 中的 `rank`、`score`、`chunk_id`、`text`。
- `outputs/w16_eval/reranker_bge_v2_m3/full/reranked_candidates.jsonl` 第 49 行，解压后按同一 `chunk_id` 对齐。[重排序列压缩包](../outputs/w16_eval/reranker_bge_v2_m3/full/reranked_candidates.zip)
- [w16_rerank.py](../src/w16_rerank.py#L43) 第 43 行，读分数与同分先后规则。

回传一行 `片段编号｜原排名与分数｜重排分数与排名｜是否入前五｜支持的要点`。

## 2. 手算一道题的前五证据召回

用 `w16-062`。先从题集抄出不同的 `evidence_id`。只看该题实际送入模型的五份原文，逐项判断是单块覆盖、跨块合读后覆盖还是缺失。如果同一项在多个片段里重复，只计一次。用「覆盖项数 / 标准项数」写出分数，并给出你实际核对的片段编号。把原文语义上相近但未覆盖冻结标注的材料另写一行。

- [题集](../outputs/w16_eval/w16_eval_100.jsonl) 第 62 行，读 `gold_evidence` 的 `evidence_id`、`doc_id`、`section`、`source_url`、`text`。
- [实际输入](../outputs/w16_eval/qa_reranked_bge_v2_m3/answers_raw.jsonl) 第 62 行，读 `retrieved` 的排名与正文。
- [w16_check_eval.py](../src/w16_check_eval.py#L108) 第 108、122、132 行，读精确定位、单块与跨块的条件。
- [w16_eval_recall.py](../src/w16_eval_recall.py#L70) 第 70 行，读证据去重与分母。

回传 `证据编号｜覆盖或缺失｜片段编号与原文`，末尾写你手算的召回率。

## 3. 从实际回答核对引用和故障位置

用 `w16-041`。先写出模型原回答中一句可以验证的断言，抄下它指向的片段编号。先查编号有没有出现在 `messages` 里的用户提示，再查该片段的正文能不能支持这句断言。最后圈出你有证据定位的环节，从候选池、重排、提示词、生成和引用中选择，允许多选。每选一处请写出能定位的原文。提交自己的判断后，再对照保存的评分记录。

- [题集](../outputs/w16_eval/w16_eval_100.jsonl) 第 41 行，读问题和参考要点。
- [原回答与实际提示词](../outputs/w16_eval/qa_reranked_bge_v2_m3/answers_raw.jsonl) 第 41 行，读 `answer`、`messages`、`retrieved`。
- `outputs/w16_eval/reranker_bge_v2_m3/full/reranked_candidates.jsonl` 第 41 行，解压后可读 `rank` 和 `original_rank`，在需要回溯时查候选。
- [w16_eval_answers.py](../src/w16_eval_answers.py#L29) 第 29、37、48、57 行，读实际提示词一致性和引用编号校验。引用正文是否支持的判断来自语义评阅。
- [结果复核入口](../outputs/w16_eval/qa_reranked_bge_v2_m3/scores_by_question.jsonl) 第 41 行，完成自己的判断后再打开。

回传 `模型原话｜引用编号是否存在｜支持或反驳的正文｜故障环节与理由`。
