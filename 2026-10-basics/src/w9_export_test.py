# -*- coding: utf-8 -*-
"""W9 收尾：在官方 test 集（1000 条）上评测
"""
import os, json
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from datasets import load_dataset

def flat(x):
    if isinstance(x, list):
        return flat(x[0]) if x else ""
    return x or ""

ds = load_dataset("FreedomIntelligence/huatuo_encyclopedia_qa", split="test")
print(f"官方 test 集: {len(ds)} 条")
print(f"字段: {ds.column_names}")
r = ds[0]
print(f"questions 类型 {type(r['questions']).__name__} | len {len(r['questions'])}")
print(f"answers   类型 {type(r['answers']).__name__} | len {len(r['answers'])}")
print()

out = []
lens = []
for r in ds:
    q, a = flat(r["questions"]), flat(r["answers"])
    if not q or not a:
        continue
    out.append({"conversations": [
        {"role": "user", "content": q},
        {"role": "assistant", "content": a},
    ]})
    lens.append(len(q) + len(a))

lens.sort()
n = len(lens)
print(f"可用 {n} 条")
print(f"问答合计字数: p50={lens[n//2]}  p90={lens[int(n*0.9)]}  max={lens[-1]}")
print(f"超过 500 字（训练集上限）的比例: {sum(1 for x in lens if x>500)/n:.1%}")

path = "outputs/w9_test_official.jsonl"
with open(path, "w", encoding="utf-8") as f:
    for o in out:
        f.write(json.dumps(o, ensure_ascii=False) + "\n")
print(f"\n已写出 {path}（{n} 条）")
