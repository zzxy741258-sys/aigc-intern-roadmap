# HF LLM Course 第 1—2 章 导读与验收（W7 · L1/L2）

> 日历 W7 表 8 原文：「HF LLM Course 第 1—2 章（huggingface.co/learn/llm-course）」
> 这是 W7 唯一的**纯阅读任务**。W6 的教训是读文档类任务必漏，所以这份导读配了**硬验收**：5 道题答完才算完成。

---

## 0. 访问地址（关键：直连不通）

| 地址 | 状态 |
|---|---|
| `https://huggingface.co/learn/llm-course/chapter1/1` | ❌ 直连失败（代理 502） |
| **`https://hugging-face.cn/learn/llm-course/chapter1/1`** | ✅ **中文镜像，实测可达，内容同步** |

**用后者。** 章节编号两边一致，把 `huggingface.co` 换成 `hugging-face.cn` 即可。

---

## 1. 第 1 章「Transformer models」真实目录

> **左栏认中文标题，别看编号**（2026.11.02 修正：之前只给编号，用户对着左栏找不到）。
> 镜像站左栏「1. TRANSFORMER 模型」展开后就是下面这 11 项，顺序一致。

| 左栏显示的中文标题 | URL | 英文原名 | 读不读 |
|---|---|---|---|
| 引言 | 1/1 | Introduction | 扫 |
| 自然语言处理与大语言模型 | 1/2 | NLP and LLMs | 扫（概念综述） |
| Transformers 能做什么？ | 1/3 | Transformers, what can they do? | 快速看（pipeline 演示） |
| **Transformers 如何工作？** | **1/4** | **How do Transformers work?** | **必读** |
| **🤗 Transformers 如何解决任务** | **1/5** | **How 🤗 Transformers solve tasks** | **必读** |
| **Transformer 架构** | **1/6** | **Transformer Architectures** | **必读（最重要）** |
| 快速测试 | 1/7 | Quick quiz | **做** |
| **使用 LLM 进行推理** | **1/8** | **Inference with LLMs** | **必读** |
| 偏差与局限性 | 1/9 | Bias and limitations | 扫 |
| 总结 | 1/10 | Summary | 扫 |
| 认证考试 | 1/11 | Certification exam | 跳过 |

## 2. 第 2 章「使用 🤗 TRANSFORMERS」真实目录

| 左栏显示的中文标题 | URL | 英文原名 | 读不读 |
|---|---|---|---|
| 引言 | 2/1 | Introduction | 扫 |
| **Pipeline 背后原理** | **2/2** | **Behind the pipeline** | **必读**（tokenizer → model → post-processing 三段流水线） |
| **模型** | **2/3** | **Models** | **必读**（`AutoModel` 家族、保存/加载） |
| **Tokenizers** | **2/4** | **Tokenizers** | **必读**（词级 / 字符级 / 子词级三种切法对比） |
| **处理多个序列** | **2/5** | **Handling multiple sequences** | **必读**（padding、attention mask、batch） |
| 整合所有部分 | 2/6 | Putting it all together | 扫 |
| 基础用法已完成！ | 2/7 | Basic usage completed! | 跳 |
| 优化推理部署 | 2/8 | Optimized Inference Deployment | **跳过**（W19 再读） |
| 章节末测验 | 2/9 | End-of-chapter quiz | **做** |

**时间预算**：Ch1 约 35 min（含 quiz），Ch2 约 40 min。**合计 75 min，一次做完。**

---

## 3. 阅读卡：5 站 × 15 分钟（2026.11.02 核对后更新）

**原来的读法是「先读 8 节、再答 5 题」，问题是要回头找答案。改成「一站一题」：读完一站立刻答那一题，读完就答完。**

| 站 | 左栏点这几节（从上往下） | 只带走这一个答案 | 时间 |
|---|---|---|---|
| **1** | **Transformers 如何工作？** → **🤗 Transformers 如何解决任务** | 一个 Transformer 块里有哪些部件？残差和 LayerNorm 各解决什么？ | 15 min |
| **2** | **Transformer 架构**（最重要） | **Q1**：三种架构的 attention 各能看到哪些位置？为什么 encoder-only 不能直接做生成？ | 20 min |
| **3** | **使用 LLM 进行推理** | **Q5**：prefill 与 decode 的瓶颈分别在哪？为什么一个 compute-bound 一个 memory-bound？ | 10 min |
| **4** | 第 2 章：**Pipeline 背后原理** → **模型** | **Q4**：`AutoModel` 三个变体的区别；同一 checkpoint 为什么能换 head？ | 15 min |
| **5** | 第 2 章：**Tokenizers** → **处理多个序列** | **Q2** 三种切词方式 + **Q3** padding 与 attention mask | 15 min |

**合计 75 min。从第 1 站的「Transformers 如何工作？」开始，它就紧挨着「Transformers 能做什么？」下面第 4 项。**

### 三处可以省时间的地方（我核对过现在的页面）

1. **1/6 后半的「注意力机制演进」（LSH 注意力、局部注意力、轴向位置编码）可以扫过去，不用记。** 那是 Reformer / Longformer 那一代的东西，面试不考，而且你 W6 已经知道"标准注意力 O(n²)"这个核心事实。这一段能省 5 分钟。
2. **2/8「优化推理部署」直接跳过** —— 那是 W19 的内容，现在读会浪费。
3. **1/7 和 2/9 的 quiz 建议做**，它们比你想象的难，而且能立刻暴露"读懂 vs 记住"的差距。

### 读的时候注意一件事

课程是**英文语料时代的教材**，所以它讲 GPT 时举的例子是 GPT-2，讲架构时把 encoder-decoder 当主流。**现在 90% 的新模型是 decoder-only** —— 这个偏差你自己要修正，别把课程当现状。

---

## 4. 五道必答题（答完写在本文件末尾，才算完成 L1）

> 要求按三段式：结论 → 机制 → 后果。**不许抄页面原文。**

1. **三种架构的本质区别**：encoder-only（如 BERT）、decoder-only（如 GPT）、encoder-decoder（如 T5）——**各自的 attention 能看到哪些位置？** 为什么 encoder-only 不能直接拿来做文本生成？

2. **第 2 章 2/4 讲了三种切词方式**（词级 / 字符级 / 子词级）。**子词级具体是哪个算法？** 它和你在第 1 段手算的 BPE 是同一件事吗？

3. **`padding` 和 `attention mask` 各解决什么问题？** 如果不给 attention mask，pad 出来的 token 会怎样影响结果？

4. **`AutoModel` / `AutoModelForSequenceClassification` / `AutoModelForCausalLM` 的区别是什么？** 同一个 checkpoint 能加载成不同 head 吗？为什么能？

5. **预填充（prefill）和解码（decode）两个阶段的瓶颈分别在哪？** 为什么说一个计算密集（compute-bound）、一个内存密集（memory-bound）？这个区别对 W19 选 vLLM、W20 做量化对照有什么直接影响？

   > **2026.11.04 修正**：原题写成「推理和微调的分界线在哪」，**与本节内容不符**——1/8 通篇讲生成推理的机制（prefill/decode、采样策略、TTFT/TPOT、KV cache），完全没有提微调（微调在第 3 章）。用户读完答不出，是题目错了不是他没读懂。

---

## 5. 这 5 题与后面周次的对应

| 题 | 会用到它的地方 |
|---|---|
| 1 | W7 第 4 段（自己搭 causal LM，必须解释为什么用 masked self-attention） |
| 2 | W7 第 1—2 段（BPE 与库实现对照） |
| 3 | W8（DistilBERT 中文分类，`padding` 是必踩的坑） |
| 4 | W8 第 2 段（`Trainer` + `AutoModelForSequenceClassification`） |
| 5 | W9—W10（SFT 微调 vs 推理的边界） |

---

## 6. 答案区（自己写，不许复制页面）

**Q1**



**Q2**



**Q3**



**Q4**



**Q5**
