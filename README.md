# 实习学习项目

## 项目一 · 中文医疗百科问答微调与评测

在 Qwen2.5-0.5B-Instruct 上用中文医疗百科问答做监督微调。第 11 周（W11）建立留出集和自动、人工评测流程。第 12 周（W12）固定数据和训练预算，比较低秩适配（LoRA）的秩 8 与秩 16，并补做断点续训和单题对话模板检查。

- [W12 项目说明与结果](2026-10-basics/README.md#project-one) · [复现命令和输入准备](2026-10-basics/README.md#w12-reproduce)
- [参数对照表](2026-10-basics/outputs/w12_rank_report/ablation.csv) · [验证损失图](2026-10-basics/outputs/w12_rank_report/validation_loss.png) · [一页实验报告](2026-10-basics/outputs/w12_rank_report/结论.pdf)
- [秩 8 模型卡](2026-10-basics/outputs/w12_lora_r8/final/README.md) · [秩 16 模型卡](2026-10-basics/outputs/w12_lora_r16/final/README.md)

第 13 周（W13）用 2 对人工核对的问答做了 2 步直接偏好优化（DPO）。一条训练题的同题偏好差上升，三道验证题的回答覆盖则各领先一题、持平一题。[W13 摘要与复现入口](2026-10-basics/README.md#w13-dpo) · [实验报告](2026-10-basics/notes/w13_dpo_report.md)

## W15 · 技术文档检索与问答

用 30 篇 Git 和 Python 官方文档搭建本地检索问答，对比 256、512、1024 三种词元块长，并用五道固定题核对证据是否足够。全量检查了 2,733 个片段的来源和向量编号。在固定的 512 档中，`w15-04` 的首条命中已包含答案，提示词也带上了原文，模型仍误报资料不足。 [W15 实验说明与复现命令](2026-10-basics/w15-retrieval-demo/README.md) · [全量验收](2026-10-basics/outputs/w15_acceptance/audit.json)

## W16 · 检索增强生成项目 v1

在 30 篇 Git 和 Python 官方文档、冻结的 100 道题上比较向量检索、重排、输入片段数和块长。默认用 BGE-M3 检索 **512 词元**片段，取 **20** 条候选重排，再送 **5** 条给本地 Qwen。默认配置覆盖 75/100 项标准证据，可回答题答全 5/67，不可回答题正确拒答 19/33。1024 档找回更多标准证据，但答全题更少。结论限于这份题集、模型和评分口径。[结项报告、三次消融与 20 个失败案例](2026-10-basics/notes/w16_rag_v1.md) · [从归档复算 100 题](2026-10-basics/notes/w16_rag_v1.md#复算默认配置的-100-题) · [只读实操](2026-10-basics/notes/w16_acceptance.md)
