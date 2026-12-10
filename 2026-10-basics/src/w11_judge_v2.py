"""站5 量表对比：要点计数 vs 绝对打分

上一轮结论：correctness 1-5 全部挤在 1-2，7 条无区分，同条重复一致率仅 60%。
根因：绝对评分的量表在这个任务上没有分辨力（答案全是「部分对+大量错」）。

这一轮换成要点计数：
  judge 先从参考抽出 3-6 条要点 → 逐条判待评答案有没有说到 → 分数 = 命中数/要点数
计数任务比绝对评分稳定，且分母客观。

同时修一个漏洞：空答案必须得 0，不能因为「没幻觉」拿分。
"""
import json
import os
import statistics as st
import sys
import time
from pathlib import Path

from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w11_diag_order import lcs_len

BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"
MODEL = "glm-5.3-flash"
ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "outputs" / "preds" / "base.jsonl"

SYS = """你是医学答案评分器。只输出一个 JSON 对象，不要解释、不要 markdown。

严格按三步做：
1) 从【参考答案】抽出 3-6 条互相独立的要点，每条不超过 15 字，按重要程度排序
2) 逐条判断【待评答案】是否表达了该要点，输出 true 或 false
3) 判断待评答案是否含有【参考答案】之外的实质错误（无关内容、错误结论、编造成分）

【待评答案】为空时：points 照常抽，hit 全为 false，has_error 为 0。

输出格式（严格）：
{"points":["要点1","要点2"],"hit":[true,false],"has_error":0,"reason":"20字内"}
"""


def rouge_f(pred, ref):
    a = [c for c in pred if not c.isspace()]
    b = [c for c in ref if not c.isspace()]
    if not a or not b:
        return 0.0
    L = lcs_len(a, b)
    p, r = L / len(a), L / len(b)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def ask(cli, row):
    t0 = time.time()
    r = cli.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": SYS},
                  {"role": "user", "content":
                   f"【问题】{row['q']}\n【参考答案】{row['ref']}\n【待评答案】{row['pred']}"}],
        temperature=0, max_tokens=1024,
        response_format={"type": "json_object"},
        reasoning_effort="low",
    )
    el = time.time() - t0
    o = json.loads(r.choices[0].message.content or "")
    pts = o.get("points") or []
    hit = o.get("hit") or []
    n = len(pts)
    h = sum(1 for x in hit if x)
    score = h / n if n else 0.0
    return el, n, h, score, o.get("has_error"), o.get("reason", "")


def main():
    key = os.environ.get("ZHIPU_API_KEY", "").strip()
    if not key:
        print("!!! 没设 ZHIPU_API_KEY")
        sys.exit(1)
    cli = OpenAI(api_key=key, base_url=BASE_URL)

    rows = [json.loads(l) for l in open(PRED, encoding="utf-8") if l.strip()]
    for r in rows:
        r["_rf"] = rouge_f(r["pred"], r["ref"])
    order = sorted(range(len(rows)), key=lambda i: rows[i]["_rf"], reverse=True)
    picks = [("最好", order[0]), ("最好", order[1]), ("最好", order[2]),
             ("中等", order[len(order) // 2]),
             ("最差", order[-3]), ("最差", order[-2]), ("最差", order[-1])]

    print("=== 要点计数：分数 = 命中数/要点数 ===\n")
    print(f"{'组':<5}{'R-L':>7}{'要点':>5}{'命中':>5}{'得分':>7}{'错误':>5}{'秒':>6}  理由")
    print("-" * 76)
    scores = []
    for tag, i in picks:
        r = rows[i]
        try:
            el, n, h, s, err, why = ask(cli, r)
        except Exception as e:
            print(f"{tag:<5}{r['_rf']:>7.3f}   失败: {type(e).__name__}: {str(e)[:40]}")
            continue
        scores.append(s)
        print(f"{tag:<5}{r['_rf']:>7.3f}{n:>5}{h:>5}{s:>7.2f}{err if err is not None else '-':>5}"
              f"{el:>6.1f}  {why[:22]}")

    if scores:
        print(f"\n得分: {['%.2f' % x for x in scores]}")
        print(f"极差 {max(scores)-min(scores):.2f}   标准差 {st.pstdev(scores):.2f}")
        if max(scores) - min(scores) < 0.15:
            print("→ 仍然没有区分度")
        else:
            print("→ 区分度可用（最高与最低拉开 ≥0.15）")

    # ---- 稳定性 ----
    print("\n=== 稳定性：同一条连判 5 次 ===\n")
    target = rows[order[0]]
    got = []
    for k in range(5):
        try:
            el, n, h, s, err, why = ask(cli, target)
        except Exception as e:
            print(f"  第{k+1}次 失败 {type(e).__name__}")
            continue
        got.append(s)
        print(f"  第{k+1}次 {el:5.2f}s  {h}/{n} = {s:.2f}  {why[:26]}")
    if got:
        print(f"\n5 次得分: {['%.2f' % x for x in got]}  极差 {max(got)-min(got):.2f}")
        print(f"→ {'稳定（极差 ≤0.1）' if max(got)-min(got) <= 0.1 else '仍需多次取中位数'}")


if __name__ == "__main__":
    main()
