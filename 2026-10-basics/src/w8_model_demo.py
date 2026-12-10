# -*- coding: utf-8 -*-
"""第 2 章「模型」的最小实验：同一个 checkpoint，AutoModel 给你的到底是什么。

只回答三个问题：
  1) 一句话被切成几个 token？
  2) AutoModel 输出的形状是什么意思？
  3) pooler_output 和 last_hidden_state 差在哪？
"""
import torch
from transformers import AutoTokenizer, AutoModel

DIR = "models/bert-base-chinese"
TEXT = "我爱学习"

# ---- 核心逻辑：加载 → 切词 → 前向 → 看形状（这 6 行就是全部）----
tok = AutoTokenizer.from_pretrained(DIR)
model = AutoModel.from_pretrained(DIR)

ids = tok(TEXT, return_tensors="pt")
out = model(**ids)

# ---- 下面只是把结果打印出来 ----
if __name__ == "__main__":
    print("文本:", TEXT)
    print("input_ids   :", ids["input_ids"].tolist())
    print("token 序列  :", tok.convert_ids_to_tokens(ids["input_ids"][0]))
    print("token 数    :", ids["input_ids"].shape[1])
    print()
    print("返回类型    :", type(out).__name__)
    print("可用字段    :", list(out.keys()))
    print("last_hidden_state:", tuple(out.last_hidden_state.shape))
    print("pooler_output    :", tuple(out.pooler_output.shape))
    print()
    print("attention_mask:", ids["attention_mask"].tolist())
