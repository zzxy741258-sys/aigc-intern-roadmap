# 实习学习项目

## 项目一 · 中文医疗百科问答微调与评测

在 Qwen2.5-0.5B-Instruct 上做监督微调，用中文医疗百科问答训练模型。W11 建立留出集和自动、人工评测流程；W12 固定数据和训练预算，比较低秩适配（LoRA）的两个秩值，并用实际生成的回答检查验证损失之外的差异。

- [项目说明、W12 结果与复现命令](2026-10-basics/README.md#project-one)
- [参数对照表](2026-10-basics/outputs/w12_rank_report/ablation.csv) · [验证损失图](2026-10-basics/outputs/w12_rank_report/validation_loss.png) · [一页实验报告](2026-10-basics/outputs/w12_rank_report/结论.pdf)
- [秩 8 模型卡](2026-10-basics/outputs/w12_lora_r8/final/README.md) · [秩 16 模型卡](2026-10-basics/outputs/w12_lora_r16/final/README.md)
