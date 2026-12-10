"""诊断：ROUGE-L 为什么这么低 —— 顺序约束吃掉了多少字面重合

对照三个量（同一批预测、同一批参考）：
  hit    = 字符多重集交集大小      （完全不看顺序，W10 用的口径）
  lcs    = 最长公共子序列长度      （要求顺序单调递增，ROUGE-L 用的）
  loss   = 1 - lcs / hit           （顺序约束吃掉的比例）

若 loss 很大，说明"字都认识，但排的顺序不一样"，ROUGE-L 的低分不是模型没答对，
而是这个指标不认"换个顺序说同一件事"。
"""
import json
import statistics as st
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "outputs" / "preds"
TAGS = ["base", "lora", "full", "qlora"]


def lcs_len(a, b):
    """最长公共子序列长度，两行滚动，内存 O(n)。"""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for ch in a:
        cur = [0] * (len(b) + 1)
        for j in range(1, len(b) + 1):
            if ch == b[j - 1]:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = cur[j - 1] if cur[j - 1] > prev[j] else prev[j]
        prev = cur
    return prev[-1]


def stats(pred, ref):
    """返回 (hit, lcs, 字符F1, rouge_l_F)"""
    a = [c for c in pred if not c.isspace()]
    b = [c for c in ref if not c.isspace()]
    if not a or not b:
        return 0, 0, 0.0, 0.0
    hit = sum((Counter(a) & Counter(b)).values())
    L = lcs_len(a, b)
    fp = hit / len(a)
    fr = hit / len(b)
    char_f1 = 0.0 if fp + fr == 0 else 2 * fp * fr / (fp + fr)
    rp = L / len(a)
    rr = L / len(b)
    rl_f = 0.0 if rp + rr == 0 else 2 * rp * rr / (rp + rr)
    return hit, L, char_f1, rl_f


def load(tag):
    p = PRED / f"{tag}.jsonl"
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def main():
    print(f"{'模型':<8}{'hit':>8}{'lcs':>8}{'字符F1':>9}{'R-L F':>8}{'顺序损失':>10}")
    print("-" * 51)
    per_tag = {}
    for tag in TAGS:
        rows = load(tag)
        hs, ls, cf, rf = [], [], [], []
        for r in rows:
            h, L, c, f = stats(r["pred"], r["ref"])
            hs.append(h); ls.append(L); cf.append(c); rf.append(f)
        per_tag[tag] = rf
        loss = 1 - (sum(ls) / sum(hs)) if sum(hs) else 0
        print(f"{tag:<8}{st.mean(hs):>8.1f}{st.mean(ls):>8.1f}"
              f"{st.mean(cf):>9.3f}{st.mean(rf):>8.3f}{loss:>9.1%}")

    print()
    print("--- ROUGE-L F 配对差值（评这个指标能不能区分模型）---")
    for x in range(len(TAGS)):
        for y in range(x + 1, len(TAGS)):
            a, b = TAGS[x], TAGS[y]
            d = [p - q for p, q in zip(per_tag[b], per_tag[a])]
            m = st.mean(d)
            se = st.stdev(d) / len(d) ** 0.5 if len(d) > 1 else 0
            t = m / se if se else 0
            flag = "显著" if abs(t) >= 2 else "不显著"
            print(f"  {b:>5} - {a:<5} {m:+.4f}  (SE {se:.4f}, t={t:+.2f})  {flag}")


if __name__ == "__main__":
    main()
