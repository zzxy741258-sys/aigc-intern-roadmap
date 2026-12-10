# -*- coding: utf-8 -*-
"""W8 第一步：把语料变成模型能吃的东西。

只做四件事，一件都不多做：
  1) 看一眼数据长什么样
  2) 看标签是否平衡（它决定你的 F1 基线是多少）
  3) 一条句子怎么变成 token id
  4) 整批切词 —— 这就是 Dataset.map
"""
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from collections import Counter
from datasets import load_dataset
from transformers import AutoTokenizer

DIR = "models/bert-base-chinese"
MAXLEN = 192                      # 超过 64 个 token 的部分截掉

ds = load_dataset("lansinuote/ChnSentiCorp")
tok = AutoTokenizer.from_pretrained(DIR)

if __name__ == "__main__":
    tr, va = ds["train"], ds["validation"]
    print("切分:", {k: len(v) for k, v in ds.items()})

    # 1) 数据长什么样
    print("\n前 3 条：")
    for i in range(3):
        print(f"  label={tr[i]['label']}  {tr[i]['text'][:45]}")

    # 2) 标签分布：正负是否平衡？不平衡的话 F1 会骗人
    cnt = Counter(tr["label"])
    print("\n训练集标签分布:", dict(cnt))

    # 3) 一条句子 → token id
    one = tok(tr[0]["text"], truncation=True, max_length=MAXLEN)
    print("\n单条切词: 长度 =", len(one["input_ids"]), "token")
    print("  前 12 个 id:", one["input_ids"][:12])

    # 4) 整批切词：Dataset.map 就是"给每一行跑一遍函数，把结果加成新列"
    def to_ids(batch):
        return tok(batch["text"], truncation=True, max_length=MAXLEN)

    tr_ids = tr.map(to_ids, batched=True, remove_columns=["text"])
    print("\nmap 之后：")
    print(" ", tr_ids)
    print("  第一条长度:", len(tr_ids[0]["input_ids"]))

    lens = [len(x) for x in tr_ids["input_ids"]]
    print(f"  长度统计: 最短 {min(lens)} / 中位 {sorted(lens)[len(lens)//2]} / 最长 {max(lens)}")
    print(f"  被截断的比例: {sum(1 for x in lens if x == MAXLEN)/len(lens):.1%}")
