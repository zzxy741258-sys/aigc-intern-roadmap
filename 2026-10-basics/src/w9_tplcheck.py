# -*- coding: utf-8 -*-
"""统计“通用套话”占多少 —— 用来判断能不能筛干净

思路（这就是 MinHash 去重的简化版）：
  1. 把每条答案切成 3-gram（连续 3 个汉字）
  2. 统计每个 3-gram 出现在多少条答案里（文档频率 DF）
  3. DF 超过 10% 的 3-gram，就是“模板片段”
  4. 一条答案里模板片段占它自己 3-gram 的比例 = 模板覆盖率
  5. 覆盖率高的就是套话
"""
import os, re, json, random
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from datasets import load_dataset
from collections import Counter

random.seed(7)

# ---------- 1. 重建候选池（沿用 w9_filter 的条件） ----------
def flat(x):
    if isinstance(x, list):
        return flat(x[0]) if x else ""
    return x or ""

ds = load_dataset("FreedomIntelligence/huatuo_encyclopedia_qa", split="train")
qs, As = [], []
for r in ds:
    q, a = flat(r["questions"]), flat(r["answers"])
    if len(a) < 100 or len(a) > 500 or not (8 <= len(q) <= 60):
        continue
    qs.append(q); As.append(a)

print(f"候选池（答案 100—500 字 + 问题 8—60 字）: {len(As)} 条")

# ---------- 2. 按问题类型分桶 ----------
BUCKET = [
    ("护理/保健", ("护理", "保健", "注意事项")),
    ("预防", ("预防", "防治")),
    ("治疗", ("治疗", "疗法", "用药")),
    ("诊断/检查", ("诊断", "检查", "鉴别")),
    ("病因/原因", ("病因", "原因", "发病", "机制")),
    ("症状/表现", ("症状", "表现", "临床")),
]
def bucket_of(q):
    for name, kws in BUCKET:
        if any(k in q for k in kws):
            return name
    return "其他"

bk = Counter(bucket_of(q) for q in qs)
print("\n=== 问题类型分布（候选池）===")
for name, _ in BUCKET + [("其他", ())]:
    n = bk.get(name, 0)
    print(f"  {name:12} {n:6}  {n/len(qs):6.1%}")

# ---------- 3. 算 3-gram 文档频率（抽样，控制时间） ----------
def shingles(s, n=3):
    s = re.sub(r"[^\u4e00-\u9fa5]", "", s)
    return set(s[i:i+n] for i in range(len(s) - n + 1))

N = min(6000, len(As))
idx = random.sample(range(len(As)), N)
sub = [(qs[i], As[i]) for i in idx]

df = Counter()
docs = []
for q, a in sub:
    sg = shingles(a)
    docs.append((q, a, sg))
    df.update(sg)

THRESH = 0.10 * N          # 出现在 10% 以上答案里的 3-gram
tmpl = {g for g, c in df.items() if c >= THRESH}
print(f"\n抽样 {N} 条，高频模板 3-gram {len(tmpl)} 个（DF ≥ {THRESH:.0f}）")
print("最典型的 15 个模板片段：")
for g, c in df.most_common(15):
    if g in tmpl:
        print(f"  {g!r}  出现在 {c} 条中 ({c/N:.1%})")

# ---------- 4. 每条答案的模板覆盖率 ----------
def cover(sg):
    if not sg:
        return 0.0
    return len(sg & tmpl) / len(sg)

covs = [(q, a, cover(sg)) for q, a, sg in docs]

print("\n=== 模板覆盖率分布（全部抽样）===")
for lo, hi in [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]:
    n = sum(1 for _, _, c in covs if lo <= c < hi)
    print(f"  {lo:.1f}—{hi:.1f}  {n:5}  {n/len(covs):6.1%}")

# ---------- 5. 分类看：哪些类型最套话 ----------
print("\n=== 各类型的模板覆盖率中位数 ===")
by_bk = {}
for q, a, c in covs:
    by_bk.setdefault(bucket_of(q), []).append(c)
for name, _ in BUCKET + [("其他", ())]:
    v = sorted(by_bk.get(name, []))
    if not v:
        continue
    p50 = v[len(v)//2]
    hi_rate = sum(1 for x in v if x > 0.5) / len(v)
    print(f"  {name:12} n={len(v):5}  中位 {p50:.2f}  >0.5 占比 {hi_rate:6.1%}")

# ---------- 6. 关键问题：砍掉后还剩多少 ----------
for th in (0.4, 0.5, 0.6, 0.7):
    kept = sum(1 for _, _, c in covs if c < th)
    print(f"\n阈值 {th:.1f}（覆盖率 < {th:.1f} 才留）: 抽样里留 {kept}/{N} = {kept/N:.1%}"
          f"  → 全池约 {int(kept/N*len(qs))} 条")

# ---------- 7. 三个真实例子 ----------
print("\n=== 覆盖率最低 / 最高 各 3 条 ===")
s = sorted(covs, key=lambda x: x[2])
for tag, part in (("最干净", s[:3]), ("最套话", s[-3:])):
    print(f"\n[{tag}]")
    for q, a, c in part:
        print(f"  覆盖率 {c:.2f} | {q}")
        print(f"    {a[:70]}...")
