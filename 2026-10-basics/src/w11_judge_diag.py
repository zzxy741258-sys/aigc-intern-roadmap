"""站5 质检：命中率分布 + 找「judge 与人直觉矛盾」的样本

核心问题：四组中位命中率都是 0，是模型真不会，还是 judge 判太严？

两条判据：
  1) 分布：=0 的占比、>0.3 的占比。若 >0.3 的极少，说明整体真的答不上
  2) 矛盾样本：ROUGE-L 高（字面重合多）但 judge 判 0 的样本，
     人工看它的原文就知道 judge 对不对
"""
import hashlib
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w11_diag_order import lcs_len

ROOT = Path(__file__).resolve().parents[1]
TAGS = ["base", "lora", "full", "qlora"]
REPEAT = 3


def key_of(q):
    return hashlib.sha256(q.strip().encode("utf-8")).hexdigest()[:12]


def rouge_f(pred, ref):
    a = [c for c in pred if not c.isspace()]
    b = [c for c in ref if not c.isspace()]
    if not a or not b:
        return 0.0
    L = lcs_len(a, b)
    p, r = L / len(a), L / len(b)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def load_scores(tag):
    per = {}
    p = ROOT / "outputs" / f"w11_judge_{tag}.jsonl"
    for l in open(p, encoding="utf-8"):
        if not l.strip():
            continue
        o = json.loads(l)
        if "error" in o:
            continue
        per.setdefault(o["key"], []).append(o["score"])
    return {k: st.mean(v) for k, v in per.items() if len(v) == REPEAT}


def main():
    preds = {t: {key_of(x["q"]): x for x in
                 (json.loads(l) for l in open(ROOT / "outputs/preds" / f"{t}.jsonl", encoding="utf-8") if l.strip())}
             for t in TAGS}
    pts = {}
    for l in open(ROOT / "outputs" / "w11_points.jsonl", encoding="utf-8"):
        if l.strip():
            o = json.loads(l)
            pts[o["key"]] = o["points"]

    print("=== 一、命中率分布 ===\n")
    print(f"{'组':<7}{'均值':>8}{'中位':>8}{'=0占比':>9}{'>0.3占比':>10}{'最大值':>8}")
    print("-" * 52)
    all_s = {}
    for t in TAGS:
        s = load_scores(t)
        all_s[t] = s
        v = list(s.values())
        print(f"{t:<7}{st.mean(v):>8.4f}{st.median(v):>8.3f}"
              f"{sum(1 for x in v if x == 0)/len(v):>9.0%}"
              f"{sum(1 for x in v if x > 0.3)/len(v):>10.0%}{max(v):>8.2f}")

    print("\n=== 二、矛盾样本：ROUGE-L 高但 judge 判 0（base 组）===\n")
    s = all_s["base"]
    rows = []
    for k, v in s.items():
        pr = preds["base"].get(k)
        if not pr:
            continue
        rows.append((rouge_f(pr["pred"], pr["ref"]), v, k))
    rows.sort(reverse=True)
    shown = 0
    for rf, sc, k in rows:
        if sc > 0.05:
            continue
        pr = preds["base"][k]
        print(f"--- R-L={rf:.3f}  judge={sc:.2f}  key={k} ---")
        print(f"问: {pr['q'][:50]}")
        print(f"要点: {' / '.join(pts.get(k, [])[:4])}")
        print(f"参考: {pr['ref'][:80]}")
        print(f"生成: {pr['pred'][:100]}")
        print()
        shown += 1
        if shown >= 3:
            break

    print("=== 三、四组配对差值（配对 t）===\n")
    for i in range(len(TAGS)):
        for j in range(i + 1, len(TAGS)):
            a, b = TAGS[i], TAGS[j]
            common = set(all_s[a]) & set(all_s[b])
            d = [all_s[b][k] - all_s[a][k] for k in common]
            m = st.mean(d)
            se = st.stdev(d) / len(d) ** 0.5 if len(d) > 1 else 0
            t = m / se if se else 0
            print(f"  {b:>5} - {a:<5} {m:+.4f}  (SE {se:.4f}, t={t:+.2f})  "
                  f"{'显著' if abs(t) >= 2 else '不显著'}")


if __name__ == "__main__":
    main()
