"""站5 v3：先固化评分要点，再判分（rubric-first）

上一轮暴露两个问题：
  1) 假数据：某条 hit 全填 true，得分 1.00 但理由写「漏大部分成分」
  2) 分母在 4/5 之间跳：要点是每次现场抽的，抽取本身是随机源

改法：
  阶段A 抽要点 —— 每条参考答案只抽一次，之后固定不变（分母钉死）
  阶段B 判分   —— 只判「这 N 条要点答到了吗」，输出 N 个 0/1
  校验        —— len(hit) != len(points) 视为解析失败，重试一次

本轮只在 7 条样本上验证「固化后是否稳定」，通过才铺到 100 条。
"""
import json
import os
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

EXTRACT_SYS = """你是评分细则制定者。从【参考答案】中抽出 4-6 条互相独立、不重叠的要点，
每条不超过 15 字，按重要程度排序，覆盖参考的主要信息。

只输出 JSON：{"points":["要点1","要点2"]}"""

SCORE_SYS = """你是医学答案评分器。给定固定的【评分要点】列表，逐条判断【待评答案】是否表达了该要点。
严格按要点顺序输出同样数量的 0 或 1，不要多、不要少、不要合并。

另外判断待评答案是否含有【参考答案】之外的实质错误（无关内容、错误结论、编造成分）。
待评答案为空时，所有位都是 0。

只输出 JSON：{"hit":[0,1,0],"has_error":0,"reason":"20字内"}"""


def rouge_f(pred, ref):
    a = [c for c in pred if not c.isspace()]
    b = [c for c in ref if not c.isspace()]
    if not a or not b:
        return 0.0
    L = lcs_len(a, b)
    p, r = L / len(a), L / len(b)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def call(cli, system, user, max_tok=800):
    r = cli.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0, max_tokens=max_tok,
        response_format={"type": "json_object"},
        reasoning_effort="low",
    )
    return json.loads(r.choices[0].message.content or "")


def extract_points(cli, row, retry=1):
    for _ in range(retry + 1):
        try:
            o = call(cli, EXTRACT_SYS, f"【参考答案】{row['ref']}")
            pts = [p for p in (o.get("points") or []) if isinstance(p, str) and p.strip()]
            if 3 <= len(pts) <= 8:
                return pts
        except Exception:
            pass
    return []


def score_with_points(cli, row, points, retry=1):
    """返回 (hit_list, has_error, reason)；长度校验不通过则重试"""
    plist = "\n".join(f"{i+1}. {p}" for i, p in enumerate(points))
    user = (f"【问题】{row['q']}\n【参考答案】{row['ref']}\n"
            f"【评分要点】（共 {len(points)} 条）\n{plist}\n【待评答案】{row['pred']}")
    last = None
    for _ in range(retry + 1):
        try:
            o = call(cli, SCORE_SYS, user)
            hit = o.get("hit") or []
            hit = [1 if x in (1, True, "1", "true") else 0 for x in hit]
            if len(hit) == len(points):
                return hit, o.get("has_error"), o.get("reason", "")
            last = f"长度不符 {len(hit)} vs {len(points)}"
        except Exception as e:
            last = type(e).__name__
    return None, None, last or "失败"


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

    # ---------- 阶段A：抽要点（每条一次，固定） ----------
    print("=== 阶段A：固化评分要点（每条抽一次）===\n")
    fixed = {}
    for tag, i in picks:
        pts = extract_points(cli, rows[i])
        fixed[i] = pts
        print(f"{tag} R-L={rows[i]['_rf']:.3f}  要点 {len(pts)} 条: {' / '.join(pts)}")

    # ---------- 阶段B：用固定要点判分 ----------
    print("\n=== 阶段B：固定要点判分（每样一次，看区分度）===\n")
    print(f"{'组':<5}{'R-L':>7}{'要点':>5}{'命中':>5}{'得分':>7}{'错误':>5}  理由")
    print("-" * 72)
    scored = []
    for tag, i in picks:
        pts = fixed[i]
        if not pts:
            print(f"{tag:<5}{rows[i]['_rf']:>7.3f}   抽要点失败")
            continue
        t0 = time.time()
        hit, err, why = score_with_points(cli, rows[i], pts)
        if hit is None:
            print(f"{tag:<5}{rows[i]['_rf']:>7.3f}{len(pts):>5}   判分失败: {why}")
            continue
        s = sum(hit) / len(pts)
        scored.append((tag, rows[i]["_rf"], s))
        print(f"{tag:<5}{rows[i]['_rf']:>7.3f}{len(pts):>5}{sum(hit):>5}{s:>7.2f}"
              f"{err if err is not None else '-':>5}  {why[:20]}  ({time.time()-t0:.1f}s)")

    if scored:
        ss = [x[2] for x in scored]
        print(f"\n得分: {['%.2f' % x for x in ss]}   极差 {max(ss)-min(ss):.2f}")

    # ---------- 阶段C：稳定性（固定要点，同条 5 次） ----------
    print("\n=== 阶段C：稳定性（固定要点，同一条 5 次）===\n")
    ti = order[0]
    pts = fixed[ti]
    if not pts:
        print("抽要点失败，跳过")
        return
    print(f"固定要点 {len(pts)} 条（分母不再变）")
    print(f"样本: {rows[ti]['q'][:34]}\n")
    got = []
    for k in range(5):
        hit, err, why = score_with_points(cli, rows[ti], pts)
        if hit is None:
            print(f"  第{k+1}次 失败: {why}")
            continue
        s = sum(hit) / len(pts)
        got.append(s)
        print(f"  第{k+1}次 {sum(hit)}/{len(pts)} = {s:.2f}  hit={hit}  {why[:22]}")
    if got:
        print(f"\n5 次: {['%.2f' % x for x in got]}   极差 {max(got)-min(got):.2f}")
        if max(got) - min(got) <= 0.10:
            print("→ 稳定：可以铺到 100 条，单次判分即可")
        elif max(got) - min(got) <= 0.20:
            print("→ 轻微抖动：每条跑 3 次取中位数")
        else:
            print("→ 仍不稳：走 pairwise 方案")


if __name__ == "__main__":
    main()
