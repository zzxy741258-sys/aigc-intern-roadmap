# 实习学习项目

## 项目一 · 中文医疗百科问答微调与评测

在 Qwen2.5-0.5B-Instruct 上用中文医疗百科问答做监督微调。第 11 周（W11）建立留出集和自动、人工评测流程。第 12 周（W12）固定数据和训练预算，比较低秩适配（LoRA）的秩 8 与秩 16，并补做断点续训和单题对话模板检查。

- [W12 项目说明与结果](2026-10-basics/README.md#project-one) · [复现命令和输入准备](2026-10-basics/README.md#w12-reproduce)
- [参数对照表](2026-10-basics/outputs/w12_rank_report/ablation.csv) · [验证损失图](2026-10-basics/outputs/w12_rank_report/validation_loss.png) · [一页实验报告](2026-10-basics/outputs/w12_rank_report/结论.pdf)
- [秩 8 模型卡](2026-10-basics/outputs/w12_lora_r8/final/README.md) · [秩 16 模型卡](2026-10-basics/outputs/w12_lora_r16/final/README.md)

第 13 周（W13）用 2 对人工核对的问答做了 2 步直接偏好优化（DPO）。一条训练题的同题偏好差上升，三道验证题的回答覆盖则各领先一题、持平一题。[W13 摘要与复现入口](2026-10-basics/README.md#w13-dpo) · [实验报告](2026-10-basics/notes/w13_dpo_report.md)
