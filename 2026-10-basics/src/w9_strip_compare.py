"""剥掉模板前缀后，相似度分布会变成什么样？

对同一批 5000 条样本做两次统计：
  A. 原始答案（含模板前缀）
  B. 剥掉「注意：……向医生询问。」这段免责声明之后的正文

对比两次的相似度分布，验证「模板把低段抬高了」这个判断。

用法（仓库根目录）：
    D:/anaconda3/envs/aigc/python.exe -X utf8 src/w9_strip_compare.py
"""
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))

from w9_minhash import BANDS, ROWS, jaccard, minhash, shingles  # noqa: E402

N_SAMPLE = 5000
TPL_HEAD = re.compile(r"^\s*注意[：:].{0,200}?向医生询问[。.！!]?", re.S)


def strip_tpl(t):
    """剥掉开头的免责模板；没模板就原样返回。"""
    m = TPL_HEAD.match(t)
    return t[m.end():].strip() if m else t


def pick(r):
    q, a = r["questions"], r["answers"]
    while isinstance(q, list) and q:
        q = q[0]
    while isinstance(a, list) and a:
        a = a[0]
    return q, a


def dist(texts, tag):
    """算签名 → 分桶 → 精确 Jaccard → 打印分档。"""
    sigs = np.stack([minhash(shingles(t)) for t in texts])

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

    sh_c = [shingles(t) for t in texts]
    vals = [jaccard(sh_c[i], sh_c[j]) for i, j in cand]

    print(f"\n=== {tag} ===")
    print(f"候选对 {len(cand)} 对")
    print(f"{'区间':<13}{'对数':>7}")
    print("-" * 21)
    for lo in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        n = sum(1 for s in vals if lo <= s < lo + 0.1)
        print(f"{lo:.1f}—{lo+0.1:.1f}{n:>11}")
    return vals, cand, sh_c


def main():
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from datasets import load_dataset

    tr = load_dataset("FreedomIntelligence/huatuo_encyclopedia_qa", split="train")
    raw = []
    for r in tr:
        q, a = pick(r)
        if not isinstance(q, str) or not isinstance(a, str):
            continue
        if 100 <= len(a) <= 500 and 8 <= len(q) <= 60:
            raw.append(a)
        if len(raw) >= N_SAMPLE:
            break

    n_tpl = sum(1 for t in raw if TPL_HEAD.match(t))
    print(f"样本 {len(raw)} 条，其中 {n_tpl} 条带模板前缀（{n_tpl/len(raw):.1%}）")

    stripped = [strip_tpl(t) for t in raw]
    lens_before = sum(len(t) for t in raw) / len(raw)
    lens_after = sum(len(t) for t in stripped) / len(stripped)
    print(f"平均长度 {lens_before:.0f} → {lens_after:.0f} 字")

    dist(raw, "A. 原始（含模板）")
    dist(stripped, "B. 剥掉模板后")


if __name__ == "__main__":
    main()
