"""站5-C：position bias 检测与缓解（日历 W11 明确要求）

要验的问题：LLM 裁判是否偏爱「排在前面」的那个答案？
若偏爱，则同一对答案交换 A/B 顺序后会给出相反结论，这类判断必须丢弃。

做法：抽 10 条样本，取 base 与 full 的答案配成一对，正反各判一次
  正序  A=base  B=full
  反序  A=full  B=base
  结论 = 两次都指向同一模型才算有效；指向矛盾的记为「受位置影响」

输出：
  正序/反序各自选 A 的比例  → 若都显著偏向 A（>65%），说明存在位置偏好
  一致率                    → 可用于下游的比例
"""
import hashlib
import json
import os
import random
import statistics as st
import sys
from pathlib import Path

from openai import OpenAI

BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"
MODEL = "glm-5.3-flash"
ROOT = Path(__file__).resolve().parents[1]
REPEAT = 3
N = 10

SYS = """你是严格的医学答案评审。比较两个候选答案对【问题】的回答质量。
判据依次为：有没有实质性错误 > 覆盖参考要点的多少 > 表述是否清楚。
两个都错就选错得少的那个，不要因为都错而弃权。

只输出 JSON：{"winner":"A" 或 "B","reason":"20字内"}"""


def key_of(q):
    return hashlib.sha256(q.strip().encode("utf-8")).hexdigest()[:12]


def load(tag):
    out = {}
    for l in open(ROOT / "outputs" / "preds" / f"{tag}.jsonl", encoding="utf-8"):
        if l.strip():
            o = json.loads(l)
            out[key_of(o["q"])] = o
    return out


def ask(cli, q, ref, a, b):
    user = (f"【问题】{q}\n【参考答案】{ref}\n"
            f"【候选 A】{a[:600]}\n【候选 B】{b[:600]}")
    r = cli.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": SYS}, {"role": "user", "content": user}],
        temperature=0, max_tokens=256,
        response_format={"type": "json_object"},
        reasoning_effort="low",
    )
    o = json.loads(r.choices[0].message.content or "")
    w = str(o.get("winner", "")).strip().upper()[:1]
    return (w if w in ("A", "B") else "?"), o.get("reason", "")


def main():
    key = os.environ.get("ZHIPU_API_KEY", "").strip()
    if not key:
        print("!!! 没设 ZHIPU_API_KEY")
        sys.exit(1)
    cli = OpenAI(api_key=key, base_url=BASE_URL)

    base, full = load("base"), load("full")
    common = [k for k in base if k in full]
    random.seed(42)
    picked = random.sample(common, min(N, len(common)))
    print(f"抽 {len(picked)} 条，正反各判一次，共 {len(picked)*2} 次调用\n")

    print(f"{'#':<3}{'正序(base=A)':>14}{'反序(full=A)':>14}{'有效结论':>10}  理由")
    print("-" * 74)
    valid, invalid, tie = 0, 0, 0
    first_pos = 0   # 正序选 A 的次数（A=base）
    rev_pos = 0     # 反序选 A 的次数（A=full）
    for i, k in enumerate(picked, 1):
        q, ref = base[k]["q"], base[k]["ref"]
        try:
            w1, r1 = ask(cli, q, ref, base[k]["pred"], full[k]["pred"])   # A=base
            w2, r2 = ask(cli, q, ref, full[k]["pred"], base[k]["pred"])   # A=full
        except Exception as e:
            print(f"{i:<3}   失败 {type(e).__name__}: {str(e)[:36]}")
            continue

        if w1 == "A":
            first_pos += 1
            m1 = "base"
        elif w1 == "B":
            m1 = "full"
        else:
            m1 = "?"
        if w2 == "A":
            rev_pos += 1
            m2 = "full"
        elif w2 == "B":
            m2 = "base"
        else:
            m2 = "?"

        if m1 == "?" or m2 == "?":
            verdict = "无效"
            tie += 1
        elif m1 == m2:
            verdict = m1
            valid += 1
        else:
            verdict = "矛盾"
            invalid += 1
        print(f"{i:<3}{m1:>14}{m2:>14}{verdict:>10}  {r1[:18]}")

    n = len(picked)
    print("\n" + "=" * 74)
    print(f"正序时选 A（=base）的概率: {first_pos}/{n} = {first_pos/n:.0%}")
    print(f"反序时选 A（=full）的概率: {rev_pos}/{n} = {rev_pos/n:.0%}")
    print(f"→ 若无位置偏好，两个比例应都接近 50%；都偏高说明 judge 偏爱第一个")
    print()
    print(f"有效结论 {valid} 条   受位置影响（矛盾）{invalid} 条   无效 {tie} 条")
    print(f"可用于下游的比例: {valid/n:.0%}")
    print(f"\n缓解办法：只采信两次一致的结论；矛盾样本记为平局或转人工")


if __name__ == "__main__":
    main()
