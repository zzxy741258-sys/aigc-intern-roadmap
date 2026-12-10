# -*- coding: utf-8 -*-
"""W9 收尾：MinHash 去重（找近似重复样本）

它解决什么问题：
  候选池 5.5 万条，要找出「只改了几个字」的重复样本。
  两两精确比较是 O(n²)，跑不完。MinHash 用「签名 + 分桶」把它压到可接受。

核心思想（三步）：
  1. 切 shingle：答案按连续 5 个字切成集合
  2. 算签名：64 个哈希函数各取最小值 → 64 维指纹
  3. 分桶：64 维切成 16 段 × 4 维，任一段相同即同桶；只比桶内

三类划分：
  必须懂：MINHASH 那三行（向量化乘法置换 + 取最小）与 LSH 分桶
  会用就行：xxhash、numpy 的向量化写法
  完全不用管：打印格式
"""
import json
import re
import sys
import numpy as np
import xxhash

K = 64           # 签名维度
BANDS, ROWS = 16, 4      # 16 × 4 = 64
NGRAM = 5
PRIME = 4294967291       # 小于 2^32 的大素数

# 64 个「乘法置换」的系数，模拟 64 个不同的哈希函数
SEEDS = np.array([(i * 2654435761 + 1) % PRIME for i in range(K)], dtype=np.uint64)


def shingles(text, n=NGRAM):
    """字符级 n-gram 集合。去掉标点，避免「改个标点就判为不同」"""
    t = re.sub(r"[^\u4e00-\u9fa5]", "", text)
    if len(t) < n:
        return {t} if t else set()
    return {t[i:i + n] for i in range(len(t) - n + 1)}


def minhash(sh, k=K):
    """[懂] 核心三行：把每个 shingle 哈希 → 乘 64 个系数取模 → 每列取最小值
    得到 k 维签名，两签名的相同比例 ≈ Jaccard 相似度"""
    if not sh:
        return np.zeros(k, dtype=np.uint64)
    hs = np.fromiter((xxhash.xxh64(s.encode("utf-8")).intdigest() for s in sh),
                     dtype=np.uint64, count=len(sh))
    vals = (hs[:, None] * SEEDS[None, :]) % np.uint64(PRIME)   # (n_shingle, k)
    return vals.min(axis=0)


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def find_dups(texts, sigs, thresh=0.8):
    """[懂] LSH 分桶：64 维切 16 段，任一段完全相同即进同一桶"""
    cand = set()
    for bi in range(BANDS):
        block = sigs[:, bi * ROWS:(bi + 1) * ROWS]
        buckets = {}
        for i, key in enumerate(map(tuple, block)):
            buckets.setdefault(key, []).append(i)
        for idxs in buckets.values():
            if len(idxs) > 1:
                for x in range(len(idxs)):
                    for y in range(x + 1, len(idxs)):
                        cand.add((idxs[x], idxs[y]))

    dup = []
    for i, j in cand:
        s = jaccard(shingles(texts[i]), shingles(texts[j]))
        if s >= thresh:
            dup.append((i, j, s))
    dup.sort(key=lambda x: -x[2])
    return dup, len(cand)


def main():
    paths = ["outputs/w9_sft_train.jsonl", "outputs/w9_sft_val.jsonl", "outputs/w9_heldout.jsonl"]
    texts, tag = [], []
    for p in paths:
        for line in open(p, encoding="utf-8"):
            texts.append(json.loads(line)["conversations"][1]["content"])
            tag.append(p.split("_")[-1].replace(".jsonl", ""))

    print(f"SFT 三段合计 {len(texts)} 条，开始算签名…")
    sigs = np.stack([minhash(shingles(t)) for t in texts])
    print(f"签名矩阵 {sigs.shape}，占用 {sigs.nbytes/1e6:.1f} MB")

    dup, n_cand = find_dups(texts, sigs, thresh=0.8)
    print(f"LSH 候选对 {n_cand} 个，精确确认（Jaccard≥0.8）{len(dup)} 对")

    if dup:
        print("\n最相似的 5 对：")
        for i, j, s in dup[:5]:
            print(f"  相似度 {s:.3f} | {tag[i]} #{i} vs {tag[j]} #{j}")
            print(f"    A: {texts[i][:60]}")
            print(f"    B: {texts[j][:60]}")
    else:
        print("\n没有 Jaccard≥0.8 的重复对。")

    # 顺便看分布：把候选对按相似度分档
    if n_cand:
        buckets = {}
        all_dup, _ = find_dups(texts, sigs, 0.0)
        for i, j, s in all_dup[:3000]:
            lo = int(s * 10) / 10
            buckets[lo] = buckets.get(lo, 0) + 1
        print("\n候选对的 Jaccard 分布（抽样 3000 对）：")
        for lo in sorted(buckets):
            print(f"  {lo:.1f}—{lo+0.1:.1f}: {buckets[lo]}")

        # 关键：跨集合泄漏检查
        cross = [(i, j, s) for i, j, s in all_dup if tag[i] != tag[j]]
        same = [(i, j, s) for i, j, s in all_dup if tag[i] == tag[j]]
        print(f"\n=== 泄漏检查 ===")
        print(f"  同集合内重复: {len(same)} 对")
        print(f"  **跨集合重复: {len(cross)} 对** ← train/val/heldout 之间不该有")
        for i, j, s in cross[:5]:
            print(f"    {s:.3f} | {tag[i]}#{i} vs {tag[j]}#{j}")


if __name__ == "__main__":
    main()
