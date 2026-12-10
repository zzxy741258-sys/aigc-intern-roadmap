# -*- coding: utf-8 -*-
"""实验：不屏蔽 pad 会让短句的结果变多少？

三个对照：
  alone   ：短句单独跑（没有 pad）
  ok      ：短句 + 长句拼 batch，mask 正确（pad 位为 0）
  bad     ：短句 + 长句拼 batch，mask 全 1（pad 位没被屏蔽）
"""
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

DIR = "models/bert-base-chinese"
A, B = "我爱学习", "我爱学习人工智能"

tok = AutoTokenizer.from_pretrained(DIR)
model = AutoModel.from_pretrained(DIR).eval()

# ---- 核心三行：三种跑法，各拿 pooler_output 的第一行 ----
alone = model(**tok(A, return_tensors="pt")).pooler_output[0:1]

enc = tok([A, B], return_tensors="pt", padding=True)
ok = model(**enc).pooler_output[0:1]

enc_bad = dict(enc)
enc_bad["attention_mask"] = torch.ones_like(enc["attention_mask"])
bad = model(**enc_bad).pooler_output[0:1]

if __name__ == "__main__":
    print("batch 的 token:")
    for row, mrow in zip(enc["input_ids"], enc["attention_mask"]):
        print("  ", [ (t, m) for t, m in zip(tok.convert_ids_to_tokens(row), mrow.tolist()) ])
    print()
    def cmp(name, x):
        cos = F.cosine_similarity(x, alone).item()
        gap = (x - alone).abs().max().item()
        print(f"{name:<22} cos={cos:.6f}   最大绝对差={gap:.6f}")
    print(f"{'alone（基准）':<20} 形状 {tuple(alone.shape)}")
    cmp("ok：mask 正确", ok)
    cmp("bad：mask 全 1", bad)
