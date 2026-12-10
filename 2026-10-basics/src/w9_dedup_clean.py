# -*- coding: utf-8 -*-
"""W9 收尾：按 MinHash 结果清理跨集合泄漏

规则：
  对每一对「跨集合且 Jaccard ≥ 0.6」的样本，删掉 val/heldout 里的那一条，保留 train 里的。
  理由：train 不动就不用重训；被污染的是评测样本，删评测样本更省事。

为什么阈值取 0.6 而不是 0.8：
  0.8 只能抓到几乎完全相同的。0.6 能抓到「同一份说明书改了几个标点」这种。
  代价是可能误删少量同主题不同病的样本——但医疗答案跨病重合度低，误删风险小。
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from w9_minhash import shingles, minhash, jaccard, BANDS, ROWS

THRESH = 0.6
PATHS = {
    "train": "outputs/w9_sft_train.jsonl",
    "val": "outputs/w9_sft_val.jsonl",
    "heldout": "outputs/w9_heldout.jsonl",
}


def main():
    texts, tag, rows = [], [], []
    for k, p in PATHS.items():
        for line in open(p, encoding="utf-8"):
            d = json.loads(line)
            rows.append(d)
            texts.append(d["conversations"][1]["content"])
            tag.append(k)

    sigs = np.stack([minhash(shingles(t)) for t in texts])

    # LSH 分桶
    cand = set()
    for bi in range(BANDS):
        block = sigs[:, bi * ROWS:(bi + 1) * ROWS]
        buckets = {}
        for i, key in enumerate(map(tuple, block)):
            buckets.setdefault(key, []).append(i)
        for idxs in buckets.values():
            for x in range(len(idxs)):
                for y in range(x + 1, len(idxs)):
                    cand.add((idxs[x], idxs[y]))

    # 只保留跨集且过阈值的
    drop = {"train": set(), "val": set(), "heldout": set()}
    leaks = []
    for i, j in cand:
        if tag[i] == tag[j]:
            continue
        s = jaccard(shingles(texts[i]), shingles(texts[j]))
        if s < THRESH:
            continue
        leaks.append((i, j, s))
        # 删 val/heldout 那一条；如果两边都不是 train，删 heldout 那条
        if "train" in (tag[i], tag[j]):
            victim = j if tag[j] != "train" else i
        else:
            victim = j if tag[j] == "heldout" else i
        drop[tag[victim]].add(victim)

    print(f"跨集泄漏（Jaccard ≥ {THRESH}）: {len(leaks)} 对")
    print(f"待删: train {len(drop['train'])} / val {len(drop['val'])} / heldout {len(drop['heldout'])}")

    for k, p in PATHS.items():
        keep = [r for idx, r in enumerate(rows) if tag[idx] == k and idx not in drop[k]]
        out = p.replace(".jsonl", "_clean.jsonl")
        with open(out, "w", encoding="utf-8") as f:
            for r in keep:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  {k:8} {len(keep):4} 条 → {out}")

    # 清理后再验一遍
    print("\n=== 复验 ===")
    t2, g2 = [], []
    for k, p in PATHS.items():
        for line in open(p.replace(".jsonl", "_clean.jsonl"), encoding="utf-8"):
            t2.append(json.loads(line)["conversations"][1]["content"])
            g2.append(k)
    s2 = np.stack([minhash(shingles(t)) for t in t2])
    cand2 = set()
    for bi in range(BANDS):
        block = s2[:, bi * ROWS:(bi + 1) * ROWS]
        buckets = {}
        for i, key in enumerate(map(tuple, block)):
            buckets.setdefault(key, []).append(i)
        for idxs in buckets.values():
            for x in range(len(idxs)):
                for y in range(x + 1, len(idxs)):
                    cand2.add((idxs[x], idxs[y]))
    left = sum(1 for i, j in cand2
               if g2[i] != g2[j] and jaccard(shingles(t2[i]), shingles(t2[j])) >= THRESH)
    print(f"清理后剩余跨集泄漏: {left} 对")


if __name__ == "__main__":
    main()
