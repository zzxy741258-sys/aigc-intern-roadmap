# -*- coding: utf-8 -*-
"""W9 第三步：从候选池按主题配额抽样，导出三段数据。

配比规则（2026.11.08 定）：
  六个明确主题各 140 条 = 840，其余主题 160 条 = 1000（SFT 总量）
  再按 8:2 切成 train 800 / val 200
  held-out 另 100 条：六个主题各 15 + 其他 10

为什么均衡而不是按自然分布：
  候选池自然分布下「检查」18.6%、「预防」只有 2.9%，
  1000 条里预防只能分到 29 条，学不出东西。
  均衡让每个主题都有足够样本——这就是「数据配比」的实质。

另外剔掉中药资源类（资源分布/栽培/种植/炮制），
这类问题不是临床问答，与项目定位不符。
"""
import json
import random
from collections import Counter, defaultdict

POOL = "outputs/w9_pool.json"
SEED = 2026

MAIN_TOPICS = ["用药", "症状", "病因", "治疗", "检查", "预防"]
PER_TOPIC_SFT = 140        # 每主题进 SFT 的条数
OTHER_SFT = 160            # 「其他」进 SFT 的条数
PER_TOPIC_HO = 15          # 每主题进 held-out 的条数
OTHER_HO = 10

# 非临床类，剔除
EXCLUDE_Q = ("资源分布", "栽培", "种植", "炮制", "采集", "采收", "鉴别", "性状")


def main():
    pool = json.load(open(POOL, encoding="utf-8"))
    print(f"候选池 {len(pool)} 条")

    before = len(pool)
    pool = [x for x in pool if not any(k in x["q"] for k in EXCLUDE_Q)]
    print(f"剔除非临床类（中药资源/栽培等）后 {len(pool)} 条，砍掉 {before - len(pool)}")

    by_topic = defaultdict(list)
    for x in pool:
        by_topic[x["topic"]].append(x)

    print("\n各主题可用量：")
    for t in MAIN_TOPICS + ["其他"]:
        print(f"  {t:<6}{len(by_topic[t]):>7}")

    rng = random.Random(SEED)

    def take(topic, k):
        items = by_topic[topic][:]
        rng.shuffle(items)
        return items[:k]

    sft, heldout = [], []
    for t in MAIN_TOPICS:
        items = take(t, PER_TOPIC_SFT + PER_TOPIC_HO)
        sft.extend(items[:PER_TOPIC_SFT])
        heldout.extend(items[PER_TOPIC_SFT:PER_TOPIC_SFT + PER_TOPIC_HO])
    items = take("其他", OTHER_SFT + OTHER_HO)
    sft.extend(items[:OTHER_SFT])
    heldout.extend(items[OTHER_SFT:OTHER_SFT + OTHER_HO])

    rng.shuffle(sft)
    rng.shuffle(heldout)

    # 8:2
    split = int(len(sft) * 0.8)
    train, val = sft[:split], sft[split:]

    def conv(x):
        return {"conversations": [
            {"role": "user", "content": x["q"]},
            {"role": "assistant", "content": x["a"]},
        ]}

    for name, data in [("w9_sft_train", train), ("w9_sft_val", val), ("w9_heldout", heldout)]:
        path = f"outputs/{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for x in data:
                f.write(json.dumps(conv(x), ensure_ascii=False) + "\n")
        print(f"\n{path}  {len(data)} 条")

    print("\n=== 三段数据的主题分布 ===")
    for name, data in [("train", train), ("val", val), ("heldout", heldout)]:
        c = Counter(x["topic"] for x in data)
        dist = "  ".join(f"{t}:{c.get(t,0)}" for t in MAIN_TOPICS + ["其他"])
        print(f"{name:<8}{len(data):>5} 条 | {dist}")

    print("\n=== train 段答案字数 ===")
    al = sorted(len(x["a"]) for x in train)
    print(f"min {al[0]}  中位 {al[len(al)//2]}  p90 {al[int(len(al)*.9)]}  max {al[-1]}")

    # 交叉检查：三段有无重复问题
    qs = [set(x["q"] for x in train), set(x["q"] for x in val), set(x["q"] for x in heldout)]
    print(f"\n重复检查：train∩val {len(qs[0] & qs[1])} 条｜train∩heldout {len(qs[0] & qs[2])} 条｜val∩heldout {len(qs[1] & qs[2])} 条")


if __name__ == "__main__":
    main()
