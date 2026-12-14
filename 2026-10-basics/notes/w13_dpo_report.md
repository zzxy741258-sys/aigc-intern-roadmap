# W13 · 直接偏好优化试跑

这次用 **2 对人工核对的回答、2 次参数更新**，检查数据能否进入损失、训练参数是否真的变化，以及训练题上的偏好变化能否在三道验证题的生成回答中看到。

## 样本来源

每条记录的 `prompt` 是题目，`chosen` 是人工选中的回答，`rejected` 是与它对比的回答。两条都来自 W9 训练题，W9 验证集和 W11 第二版留出集用于评测。三条跳过判断另存，其中包括第 2 对偏好数据所用题目原来的 A/B 比较。[两条偏好记录](../outputs/w13_preference.jsonl) · [跳过日志](../outputs/w13_preference_skips.jsonl)

| 偏好对 | 题目来源 | 正例与反例来源 | 选择理由 |
|---|---|---|---|
| 1 | W9 训练集第 291 行，单纯性肾囊肿影像学检查 | W10 多形态训练文本第 102 行为正例、第 124 行为反例 | 两份都提到 B 超，正例还提到计算机断层扫描、静脉尿路造影和磁共振成像。 |
| 2 | W9 训练集第 473 行，体质性低血压症状 | 正例为还原网页转义后的参考答案，反例为 W12 秩 8、第 200 步适配器生成的 B | 正例直接列出多项症状。B 把本题参考中的收缩压数值从 `90mmHg` 改为 `140mmHg`，还增加了参考里未给出的舒张压标准。 |

第 2 对的题目是“体质性低血压的症状是什么？”。实际批次解码后，正例仍有 `收缩压<12kPa(90mmHg)`，反例仍有 `收缩压低于140mmHg`。正例、反例分别有 90、69 个计入损失的回答词元。这里核对的是数据和模型输出与参考文本的差异。[训练集原文](../outputs/w9_sft_train.jsonl#L473) · [模型输出 B](../outputs/w13_review/item_04_answers.json) · [B 的检查点映射](../outputs/w13_review/item_04_mapping.json) · [实际批次审计](../outputs/w13_dpo_smoke/audit.json)

## 实际训练配置与代码

起点是 Qwen2.5-0.5B-Instruct 基座和 W12 第 200 步的秩 8 低秩适配器（LoRA）。Hugging Face 的语言模型后训练库 TRL 复制一份初始适配器为 `ref`，与训练适配器 `default` 共享冻结的基座。`ref` 在关闭梯度时前向计算，优化器只包含 `default` 的参数。试跑前后，参考适配器的 192 个张量逐个相同。[训练入口](../src/w13_dpo_smoke.py#L37) · [参考与权重审计](../outputs/w13_dpo_smoke/audit.json)

| 项目 | 实际设置 |
|---|---|
| 本地环境 | Python 3.11.16，PyTorch 2.14.0+cu126，Transformers 5.21.0，TRL 1.20.0，参数高效微调库 PEFT 0.21.2，Accelerate 1.15.0，Datasets 5.1.0 |
| 训练步数 | 2 步，每步 1 个偏好对，梯度累积 1，随机种子 42 |
| 优化器 | AdamW，恒定学习率 0.00005，16 位脑浮点格式 bfloat16 |
| 输入 | Qwen 聊天模板，题目和回答合计最多 192 个词元，超出时保留开头。回答位置掩码挑出参与评分的词元 |
| 偏好权重 | `beta`（β）为 0.1，缩放训练模型相对参考的对数概率差 |

直接偏好优化（DPO）计算同一回答在训练模型与固定参考模型下的词元对数概率总和之差，乘以 β 得到该回答的相对奖励。正例奖励减反例奖励是偏好差 `margin`。因此日志的 `rewards/margins` **已经乘过 β**。

- 本地训练入口第 17、37 行读数据和构造消息，第 46–57 行加载模型和创建训练器，第 72–90 行核对实际送入模型的标签，第 94 行启动训练，第 121 行保存训练状态。[训练源码](../src/w13_dpo_smoke.py)
- 本机 TRL 1.20.0 的 `trl/trainer/dpo_trainer.py` 第 767–772 行复制参考适配器，第 1427–1435 行标出回答并计算训练模型得分，第 1458–1482 行切换到参考并计算相对分，第 1724–1740 行乘 β 并记录偏好差，第 1842 行起汇总日志。行号以实际安装文件为准。
- 本机 Transformers 5.21.0 的 `transformers/trainer.py` 第 1889 行先算本批训练指标，第 1915 行执行优化器更新，第 1927 行增加步数，第 2246 行把指标写入日志。日志的步号表示该次更新已经完成，记录的损失和偏好差来自该次更新前的前向计算。

## 两种结果

**训练链路。** 第 1、2 步的损失分别为 0.693147、0.700468，均为有限值。两步日志中的偏好差分别为 0 和 −0.014588。第 2 行来自第 2 条偏好样本、已经完成第 1 次更新的参数。第 0 层查询投影的适配器矩阵 B 有 7,168 个元素变化，最大绝对变化约为 0.0001000614。[原始训练日志](../outputs/w13_dpo_smoke/trainer_state.json) · [前向与参数核对](../outputs/w13_dpo_smoke/audit.json)

**同题复测。** 始终用 W12 秩 8 第 200 步的适配器作参考。更新前用同一份 W12 权重做待测模型，更新后换为 W13 试跑保存的最终适配器。评估模式下复用同一批数据、回答位置掩码、192 词元限制与 β。复算结果与此前终端输出一致，已另存。它说明训练过的第 2 对在两步后向人工偏好的方向移动。[复测入口](../src/w13_dpo_rescore.py) · [复测记录与输入指纹](../outputs/w13_acceptance/same_pair_scores.json)

| 待测参数 | 正例相对奖励 | 反例相对奖励 | 偏好差 |
|---|---:|---:|---:|
| 更新前 | 0 | 0 | 0 |
| 更新两步后 | +0.161827 | −0.137377 | +0.299204 |

**验证题生成。** 从 W9 原始验证集按顺序排除已审阅题目与训练题，锁定第 4、5、6 行。两组只输入题目，共用 Qwen 聊天模板与分词器，左填充，输入最多 384 词元，每题生成最多 256 词元，每批 3 题，贪心解码。A/B 匿名后由人工核对、导师协助评分，先记录参考要点覆盖和新增问题，再查看模型映射。参考不足以判断的新增说法记为“待核实”。[选题记录](../outputs/w13_validation_blind/selection.json) · [原始生成与设置](../outputs/w13_validation_blind/answers.json) · [人工标注](../outputs/w13_validation_blind/human_labels.jsonl) · [逐题映射](../outputs/w13_validation_blind/reveal.json) · [生成函数](../src/w11_gen.py#L31)

| W9 验证集行号 | 题目 | 匿名 A / B | 参考要点覆盖结论 |
|---|---|---|---|
| 4 | 重复性劳损的治疗 | 更新后 / 训练前 | 训练前略多，提到超声波和部分康复训练。 |
| 5 | 番杏的形态 | 更新后 / 训练前 | 持平，两边都未讲清茎、叶、花和果实的主要形态。 |
| 6 | 小儿心内膜弹力纤维增生症的预防和治疗 | 训练前 / 更新后 | 更新后略多，提到洋地黄类药物。两边的超声心动图都用于诊断，参考要点是治疗期间复查。 |

三题为训练前领先 1、更新后领先 1、持平 1。训练题偏好差变大，这三道验证题的生成覆盖未呈现一致改善。覆盖度也只衡量与参考对应的要点，新增说法另行记录。

## 本地复现

从仓库根目录进入 `2026-10-basics`，激活本机 `aigc` 环境。基座和起点适配器权重需在本地准备，路径见上文和[W12 复现](../README.md#w12-reproduce)。要核对本次精确数值，请用匹配复测记录指纹的原始起点和最终适配器。下面第一条在原试跑已实际完成，第二条在本次验收实跑并写入独立结果文件。重跑可另选新的目录或文件名。

```powershell
cd 2026-10-basics
$env:PYTHONPATH = 'D:/Agent learning/.w13-dpo-deps'
$env:HF_HUB_OFFLINE = '1'
D:/anaconda3/envs/aigc/python.exe -B src/w13_dpo_smoke.py --out outputs/w13_dpo_smoke
D:/anaconda3/envs/aigc/python.exe -B src/w13_dpo_rescore.py --out outputs/w13_acceptance/same_pair_scores.json
```

原环境缺少 TRL，已执行的安装命令如下。它把依赖放在工作区的独立目录。

```powershell
D:/anaconda3/envs/aigc/python.exe -m pip install --disable-pip-version-check --no-deps --target 'D:/Agent learning/.w13-dpo-deps' "trl==1.20.0" --retries 1 --timeout 12
```

验证题生成已在本地实际完成。本次验收读取原始生成、评分和映射，并逐题核对来源、模型权重指纹与结论。以下命令已实跑，只读取归档的小文件即可核对步数、复测偏好差和逐题揭晓。偏好文件的 Git 换行策略固定为换行符 LF，以便跨检出环境核对输入指纹。

```powershell
@'
import json
from pathlib import Path
d = Path("outputs")
def read(name):
    return json.loads((d / name).read_text(encoding="utf-8"))
scores = read("w13_acceptance/same_pair_scores.json")
state = read("w13_dpo_smoke/trainer_state.json")
print(state["global_step"], scores["before"]["margin"], scores["after"]["margin"])
labels = [json.loads(s) for s in (d / "w13_validation_blind/human_labels.jsonl").read_text(encoding="utf-8").splitlines()]
reveal = read("w13_validation_blind/reveal.json")
for label, mapping in zip(labels, reveal, strict=True):
    assert label["line"] == mapping["line"]
    print(label["line"], {k: v["checkpoint"] for k, v in mapping["models"].items()}, label["coverage_verdict"])
'@ | D:/anaconda3/envs/aigc/python.exe -B -
```

## 扩展项与学习记录

- **扩展项**为 500 对正式训练、更大规模的偏好准确率、拒答和幻觉评估，以及系统的失败分类。
- 对齐流程从同题候选、人工选择或跳过开始，训练后再用独立数据检查生成回答。梯度裁剪用于限制梯度范数，早停和 L2 正则化（二范数平方惩罚）属于控制过拟合的手段。本次没有安排这些手段的独立对照。
