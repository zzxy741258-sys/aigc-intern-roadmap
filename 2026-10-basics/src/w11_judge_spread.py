"""站5 关键探测：judge 有没有区分度 + low 档稳不稳

最大风险：judge 给所有答案都打同一个分 → 400 次调用全废，站6 也没法算相关。
验证办法：按 ROUGE-L 排序，取最好的 3 条、最差的 3 条、中间 2 条，
看 judge 的分数会不会跟着拉开。

顺带：同一条连判 5 次，看 low 档的分数波动。

全部用 reasoning_effort="low"（最快、已证明能出分）。
"""
import json
import os
import statistics as st
import sys
import time
from pathlib import Path

from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w11_diag_order import lcs_len  # 复用，不重写

BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"
MODEL = "glm-5.3-flash"
ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "outputs" / "preds" / "base.jsonl"

SYS = ("你是严格的医学答案评审。只输出一个 JSON 对象，不要解释。\n"
       '字段：{"correctness":1-5,"completeness":1-5,"hallucination":0或1,"reason":20字内}\n'
       "correctness=内容是否有错；completeness=是否覆盖参考要点；"
       "hallucination=1 表示出现参考答案未提及且可能错误的断言")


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
        temperature=0, max_tokens=512,
        response_format={"type": "json_object"},
        reasoning_effort="low",
    )
    el = time.time() - t0
    u = r.usage.model_dump()
    rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    o = json.loads(r.choices[0].message.content or "")
    return el, rt, o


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

    print("=== 区分度：ROUGE-L 高/中/低 三组，judge 给几分 ===\n")
    print(f"{'组':<6}{'R-L F':>8}{'corr':>6}{'comp':>6}{'hall':>6}{'秒':>6}  判定理由")
    print("-" * 74)
    scores = []
    for tag, i in picks:
        r = rows[i]
        try:
            el, rt, o = ask(cli, r)
        except Exception as e:
            print(f"{tag:<6}{r['_rf']:>8.3f}   失败: {type(e).__name__}")
            continue
        c, p, h = o.get("correctness"), o.get("completeness"), o.get("hallucination")
        scores.append((c, p, h))
        print(f"{tag:<6}{r['_rf']:>8.3f}{c:>6}{p:>6}{h:>6}{el:>6.1f}  {o.get('reason','')[:24]}")

    cs = [s[0] for s in scores]
    if cs:
        print(f"\ncorrectness 取值集合: {sorted(set(cs))}   标准差 {st.pstdev(cs):.2f}")
        print("→ 全同值 = 没有区分度，judge 方案要改" if len(set(cs)) == 1
              else "→ 有区分度")

    # ---- 稳定性：同一条连判 5 次 ----
    print("\n=== 稳定性：同一复杂样本连判 5 次（low 档）===\n")
    target = rows[order[0]]
    got = []
    for k in range(5):
        try:
            el, rt, o = ask(cli, target)
        except Exception as e:
            print(f"  第{k+1}次 失败: {type(e).__name__}")
            continue
        s = (o.get("correctness"), o.get("completeness"), o.get("hallucination"))
        got.append(s)
        print(f"  第{k+1}次 {el:5.2f}s  {s}  {o.get('reason','')[:28]}")

    if got:
        agree = sum(1 for s in got if s == got[0])
        print(f"\n一致率: {agree}/{len(got)} = {agree/len(got):.0%}")
        print("→ 需要多次取中位数" if agree < len(got) else "→ 单次即可")


if __name__ == "__main__":
    main()
