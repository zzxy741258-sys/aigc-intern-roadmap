---
base_model: models/qwen2.5-0.5b-instruct
library_name: peft
pipeline_tag: text-generation
tags:
- base_model:adapter:models/qwen2.5-0.5b-instruct
- lora
- transformers
---

# 模型卡 · 中文医疗百科问答低秩适配（秩 16）

这是 W12 秩对照的第二组。基座为 Qwen2.5-0.5B-Instruct，使用普通低秩适配（LoRA），秩 16、alpha 32、缩放系数 2，可训练参数 2,162,688 个。两组共享数据、目标投影、优化设置和标注流程；[配对模型卡](../../w12_lora_r8/final/README.md) 记录了数据来源与划分、完整训练条件、评测方法和适用范围。

从原始基座新建适配器，种子 42，在 800 条训练记录上更新 200 步。200 题原始验证集的终点损失为 2.788923；同集前三道不同题的匿名覆盖分为 1、0、1。第 3 题由导师协助评分，命中“病因尚未完全明了”，漏答具体形成机制。本模型仅供领域问答教学和对照实验，单次运行与三题评分不足以验证泛化效果或临床可靠性。[配置](adapter_config.json) · [两组实测结果](../../w12_rank_report/ablation.csv) · [项目复现说明](../../../README.md#project-one)
