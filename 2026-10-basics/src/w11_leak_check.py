"""w11_leak_check.py —— 补查 W9 漏掉的那个面：test_official 与各集合的重复。

W9 的 dedup 只比了 train / val / heldout 三者互查，**官方 test 1000 条从未参与**。
而 W10 的 F1 就是在这 1000 条的前 200 条上算的，所以必须先查清。

做法和 W9 一致：MinHash 签名 + LSH 分桶筛候选，再算精确 Jaccard。
只关心「test 与其它集合」的跨组对，同组内部不查。
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from w9_minhash import BANDS, ROWS, jaccard, minhash, shingles

THRESH = 0.6   # 跨集泄漏阈值，与 W9 一致

PATHS = {
    "train": "outputs/w9_sft_train.jsonl",
    "val": "outputs/w9_sft_val_clean.jsonl",
    "heldout": "outputs/w9_heldout_clean.jsonl",
    "test": "outputs/w9_test_official.jsonl",
}


def main():
    texts, tag = [], []
    for k, p in PATHS.items():
        n0 = len(texts)
        for line in open(p, encoding="utf-8"):
            d = json.loads(line)
            texts.append(d["conversations"][1]["content"])
            tag.append(k)
        print(f"载入 {k:8s} {len(texts) - n0:5d} 条")

    print("\n计算 MinHash 签名 ...")
    sigs = np.stack([minhash(shingles(t)) for t in texts])

    # LSH 分桶找候选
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
    print(f"候选对 {len(cand)}")

    # 只留 test 与其它集合的跨组对
    leaks = []
    for i, j in cand:
        if tag[i] == tag[j] or "test" not in (tag[i], tag[j]):
            continue
        s = jaccard(shingles(texts[i]), shingles(texts[j]))
        if s >= THRESH:
            other = tag[j] if tag[i] == "test" else tag[i]
            leaks.append((s, other, i if tag[i] == "test" else j))

    leaks.sort(reverse=True)
    print(f"\n=== test 与其它集合 Jaccard >= {THRESH}: {len(leaks)} 对 ===")
    from collections import Counter
    cnt = Counter(o for _, o, _ in leaks)
    for k, v in cnt.most_common():
        print(f"  test vs {k:8s} : {v} 对")

    if leaks:
        print("\n前 5 对（J / 对方集合 / test 行号）:")
        for s, other, idx in leaks[:5]:
            print(f"  J={s:.3f}  vs {other:8s}  test#{idx}")
        print("\n提示：这些 test 样本若落在 W10 评测用的前 200 条里，F1 会被抬高。")

    # 关键结论：前 200 条里有多少条被污染
    dirty_top200 = {idx for _, _, idx in leaks if idx < 200}
    print(f"\n前 200 条中被污染的: {len(dirty_top200)} 条  ->  F1 是否可信: "
          f"{'需重算' if dirty_top200 else '可信'}")


if __name__ == "__main__":
    main()
