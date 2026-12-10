"""阈值校准：看清 0.4—1.0 各档有多少对，以及 0.5—0.6 那档到底该不该删。

复用 w9_minhash 的三个函数（shingles / minhash / jaccard）与分桶参数，
不重新实现，保证和正式去重跑的是同一套逻辑。

用法（在仓库根目录跑）：
    D:/anaconda3/envs/aigc/python.exe -X utf8 src/w9_threshold.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))

from w9_minhash import (BANDS, NGRAM, ROWS, jaccard, minhash,  # noqa: E402
                        shingles)

N_SAMPLE = 5000


def pick(r):
    """把 questions / answers 的嵌套列表拍平成字符串。"""
    q, a = r["questions"], r["answers"]
    while isinstance(q, list) and q:
        q = q[0]
    while isinstance(a, list) and a:
        a = a[0]
    return q, a


def main():
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from datasets import load_dataset

    print("载入数据、按候选池条件筛…", flush=True)
    tr = load_dataset("FreedomIntelligence/huatuo_encyclopedia_qa", split="train")

    texts = []
    for r in tr:
        q, a = pick(r)
        if not isinstance(q, str) or not isinstance(a, str):
            continue
        if 100 <= len(a) <= 500 and 8 <= len(q) <= 60:
            texts.append(a)
        if len(texts) >= N_SAMPLE:
            break
    print(f"抽样 {len(texts)} 条答案（shingle={NGRAM} 字，签名={BANDS*ROWS} 维）\n", flush=True)

    # 1) 签名：每条答案 → 64 个最小值
    sigs = np.stack([minhash(shingles(t)) for t in texts])

    # 2) 分桶：16 段各 4 个，任一段完全相同即进候选
    cand = set()
    for b in range(BANDS):
        seg = sigs[:, b * ROWS:(b + 1) * ROWS]
        buckets = {}
        for i, row in enumerate(seg):
            key = row.tobytes()
            if key in buckets:
                for j in buckets[key]:
                    cand.add((j, i))
            else:
                buckets[key] = [i]
    print(f"候选对 {len(cand)} 对（这只是'可能像'，还没精确比）\n", flush=True)

    # 3) 精确 Jaccard，按档统计
    sh_c = [shingles(t) for t in texts]
    rows = []
    for i, j in cand:
        s = jaccard(sh_c[i], sh_c[j])
        if s >= 0.40:
            rows.append((s, i, j))

    print(f"相似度 ≥ 0.40 的对数：{len(rows)}\n")
    print(f"{'区间':<13}{'对数':>7}")
    print("-" * 21)
    for lo in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        n = sum(1 for s, _, _ in rows if lo <= s < lo + 0.1)
        print(f"{lo:.1f}—{lo+0.1:.1f}{n:>11}")
    n1 = sum(1 for s, _, _ in rows if s >= 0.9999)
    print(f"{'= 1.000':<13}{n1:>11}")

    # 4) 0.5—0.6 档原文，供人工判"该不该删"
    band = sorted([r for r in rows if 0.50 <= r[0] < 0.60], reverse=True)[:3]
    print(f"\n=== 0.5—0.6 档样本（取前 3 对）===")
    for s, i, j in band:
        print(f"\nJ={s:.3f}")
        print(f"  A: {texts[i][:100]}")
        print(f"  B: {texts[j][:100]}")


if __name__ == "__main__":
    main()
