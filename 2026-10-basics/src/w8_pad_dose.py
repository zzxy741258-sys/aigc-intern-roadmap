# -*- coding: utf-8 -*-
"""pad 越多，短句被污染得越厉害还是越轻？

同一个短句「我爱学习」（6 token），分别和一个 10 token 的句子、一个 200 token 的句子
拼 batch，都在 mask 全 1 的情况下跑，比较 pooler_output 相对「单独跑」的偏差。
"""
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

DIR = "models/bert-base-chinese"
A = "我爱学习"
PALS = [("pad 4 个（拼 10 token 的句子）", "我爱学习人工智能"),
        ("pad 194 个（拼 200 token 的句子）", "我" * 198)]

tok = AutoTokenizer.from_pretrained(DIR)
model = AutoModel.from_pretrained(DIR).eval()
base = model(**tok(A, return_tensors="pt")).pooler_output[0:1]

if __name__ == "__main__":
    for label, partner in PALS:
        enc = tok([A, partner], return_tensors="pt", padding=True)
        n = enc["input_ids"].shape[1]
        pad = int((enc["attention_mask"][0] == 0).sum())
        enc_bad = dict(enc)
        enc_bad["attention_mask"] = torch.ones_like(enc["attention_mask"])
        bad = model(**enc_bad).pooler_output[0:1]
        cos = F.cosine_similarity(bad, base).item()
        gap = (bad - base).abs().max().item()
        print(f"{label:<34} 总长={n:<4} pad 占比={pad/n:5.1%}  cos={cos:.6f}  最大绝对差={gap:.4f}")
