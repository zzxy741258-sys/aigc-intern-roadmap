"""给四组补算「错误率」和「调整分」——不调任何 API，只读现成文件

为什么不用重跑判分：
  has_error 字段在 w11_judge.py 判分时就写进 jsonl 了，
  只是之前的汇总脚本没读它。所以这一步是 1 秒的纯计算。

三个数：
  hit_rate  命中率 = 平均(命中要点数 / 要点数)     —— 说对几条
  err_rate  错误率 = 有实质错误的样本占比           —— 说错几处
  adj_score 调整分 = hit_rate - LAMBDA * err_rate  —— 说错要扣分

LAMBDA=0.2 的含义：一次编造 ≈ 抵消 0.2 条要点（6 条要点时一条占 0.167）。
它是主观参数，所以脚本会同时打印 LAMBDA=0.1 / 0.3 下的结果，让你看结论稳不稳。
"""
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAGS = ["base", "lora", "full", "qlora"]
REPEAT = 3
LAMBDA = 0.2


def load(tag):
    """返回 {key: {"hit": 平均命中率, "err": 0/1}}"""
    per = {}
    p = ROOT / "outputs" / f"w11_judge_{tag}.jsonl"
    for l in open(p, encoding="utf-8"):
        if not l.strip():
            continue
        o = json.loads(l)
        if "error" in o:
            continue
        per.setdefault(o["key"], []).append(o)
    out = {}
    for k, rows in per.items():
        if len(rows) != REPEAT:
            continue
        hit = st.mean(r["score"] for r in rows)
        # has_error 三次可能不一致，取多数
        errs = [1 if r.get("has_error") in (1, True, "1") else 0 for r in rows]
        out[k] = {"hit": hit, "err": 1 if sum(errs) >= 2 else 0}
    return out


def main():
    data = {t: load(t) for t in TAGS}
    common = set(data[TAGS[0]])
    for t in TAGS[1:]:
        common &= set(data[t])
    print(f"四组共同样本 {len(common)} 条（每条判 {REPEAT} 次）\n")

    print(f"{'组':<7}{'命中率':>9}{'错误率':>9}{'调整分':>9}{'  (λ=0.1)':>11}{'  (λ=0.3)':>11}")
    print("-" * 58)
    res = {}
    for t in TAGS:
        hit = st.mean(data[t][k]["hit"] for k in common)
        err = st.mean(data[t][k]["err"] for k in common)
        res[t] = (hit, err)
        print(f"{t:<7}{hit:>9.4f}{err:>9.1%}{hit - LAMBDA*err:>9.4f}"
              f"{hit - 0.1*err:>11.4f}{hit - 0.3*err:>11.4f}")

    print("\n--- 排名（越高越好）---")
    for name, f in [("命中率", lambda v: v[0]),
                    (f"调整分 λ={LAMBDA}", lambda v: v[0] - LAMBDA * v[1])]:
        order = sorted(TAGS, key=lambda t: f(res[t]), reverse=True)
        print(f"  按{name}: {' > '.join(order)}")

    print("\n--- 配对差值（调整分，λ=0.2）---")
    for i in range(len(TAGS)):
        for j in range(i + 1, len(TAGS)):
            a, b = TAGS[i], TAGS[j]
            d = [(data[b][k]["hit"] - LAMBDA*data[b][k]["err"])
                 - (data[a][k]["hit"] - LAMBDA*data[a][k]["err"]) for k in common]
            m = st.mean(d)
            se = st.stdev(d) / len(d) ** 0.5 if len(d) > 1 else 0
            t = m / se if se else 0
            print(f"  {b:>5} - {a:<5} {m:+.4f}  (SE {se:.4f}, t={t:+.2f})  "
                  f"{'显著' if abs(t) >= 2 else '不显著'}")


if __name__ == "__main__":
    main()
