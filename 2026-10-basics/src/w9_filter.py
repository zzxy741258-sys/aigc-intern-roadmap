# -*- coding: utf-8 -*-
"""W9 第二步：筛选漏斗统计。只统计，不导出。

目的：看清每个筛选条件各砍掉多少条，最终剩多少，以及剩下的这批主题分布如何。
拿到数字后再定配额抽样，避免"条件拍脑袋定，结果筛不出东西"。

决策（2026.11.08 学员定）：偏短答案方向，让 0.5B 学得会。
"""
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import re
from collections import Counter
from datasets import load_dataset


def flat(v):
    if isinstance(v, str):
        return [v]
    out = []
    if isinstance(v, (list, tuple)):
        for x in v:
            out.extend(flat(x))
    return out


def first_str(v):
    xs = flat(v)
    return xs[0] if xs else ""


# 无信息答案的特征词（整条答案就是这些，或极短且含这些）
USELESS = ("参见", "同上", "见上", "不详", "略", "无。", "待查")

# 模板化开头：这些是网站生成的免责声明，不是回答内容
TPL_HEADS = (
    "注意：同种药品可由于不同的包装规格",
    "注意：不同企业生产的同种药品可由于包装规格",
    "注意:同种药品可由于不同的包装规格",
)

# 主题分类（按问句关键词，顺序敏感：先匹配更具体的）
TOPIC_RULES = [
    ("用药", ("用法用量", "怎么吃", "吃多少", "剂量", "服用", "一次几", "副作用", "不良反应")),
    ("症状", ("症状", "表现", "什么感觉", "征兆")),
    ("病因", ("原因", "为什么", "病因", "怎么引起", "是什么病", "什么病")),
    ("治疗", ("治疗", "怎么办", "如何治", "怎么治", "吃什么药", "能治", "根治", "偏方")),
    ("检查", ("检查", "化验", "诊断", "ct", "b超", "核磁", "指标")),
    ("预防", ("预防", "注意什么", "护理", "保健", "饮食", "运动", "忌口")),
]


def topic_of(q):
    ql = q.lower()
    for name, kws in TOPIC_RULES:
        if any(k in ql for k in kws):
            return name
    return "其他"


if __name__ == "__main__":
    tr = load_dataset("FreedomIntelligence/huatuo_encyclopedia_qa", split="train")
    n = len(tr)

    qs = [first_str(x) for x in tr["questions"]]
    As = [first_str(x) for x in tr["answers"]]

    stages = []
    keep = list(range(n))

    def apply(name, cur, pred):
        before = len(cur)
        new = [i for i in cur if pred(i)]
        stages.append((name, before, len(new), before - len(new)))
        return new

    # 逐级过滤
    keep = apply("答案≥100字（去掉极短）", keep, lambda i: len(As[i]) >= 100)
    keep = apply("答案≤500字（短答案方向）", keep, lambda i: len(As[i]) <= 500)
    keep = apply("问题8—60字", keep, lambda i: 8 <= len(qs[i]) <= 60)
    keep = apply("非模板开头", keep, lambda i: not As[i].startswith(TPL_HEADS))
    keep = apply("非无信息答案", keep, lambda i: not any(As[i].strip().startswith(u) for u in USELESS))

    # 按问题去重（保留第一次出现）
    seen, dedup = set(), []
    for i in keep:
        if qs[i] not in seen:
            seen.add(qs[i])
            dedup.append(i)
    stages.append(("问题去重", len(keep), len(dedup), len(keep) - len(dedup)))
    keep = dedup

    print(f"原始 {n} 条\n")
    print(f"{'阶段':<24}{'进入':>9}{'剩余':>9}{'砍掉':>9}{'通过率':>9}")
    for name, b, a, d in stages:
        print(f"{name:<24}{b:>9}{a:>9}{d:>9}{(a/b if b else 0):>8.1%}")
    print(f"\n最终候选池：{len(keep)} 条")

    # 主题分布
    tc = Counter(topic_of(qs[i]) for i in keep)
    print("\n候选池主题分布：")
    for t, c in tc.most_common():
        print(f"  {t:<6}{c:>7}  {c/len(keep):>6.1%}")

    # 长度分布
    al = sorted(len(As[i]) for i in keep)
    print(f"\n候选池答案字数：min {al[0]}  中位 {al[len(al)//2]}  p90 {al[int(len(al)*.9)]}  max {al[-1]}")

    # 抽样看 5 条
    import random
    random.seed(7)
    print("\n候选池随机 5 条：")
    for i in random.sample(keep, 5):
        print(f"\n  问（{len(qs[i])}字）: {qs[i]}")
        print(f"  答（{len(As[i])}字）: {As[i][:150]}...")

    # 存候选池索引，下一步直接用
    import json
    json.dump([{"idx": int(i), "q": qs[i], "a": As[i], "topic": topic_of(qs[i])} for i in keep],
              open("outputs/w9_pool.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"\n候选池已存 outputs/w9_pool.json")
