"""站6：人工标注 20 条，与 judge 分数算一致率

为什么分层抽样：
  四组里约 65% 的样本 judge=0。随机抽 20 条会有 13 条是 0，
  人工也会全判 0 → 没有方差 → 相关系数无意义。
  所以按 judge 分分层：10 条 0 分 + 10 条最高分。

你只需要输入一个数字：
  0 = 一条要点都没答到
  1 = 答到了一部分
  2 = 基本答到了

支持断点续跑：已标的 key 会跳过。输入 s 跳过当前条，q 退出。

产物：
  outputs/w11_human_label.jsonl   {key, human, judge}
  结束时打印 Spearman 相关与三档一致率
"""
import hashlib
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = "full"          # 用 full 组，它的分布跨度最大（0.00—0.94）
REPEAT = 3
OUT = ROOT / "outputs" / "w11_human_label.jsonl"


def parse_n():
    """--n 12 表示总共标 12 条（6 条 0 分 + 6 条高分）"""
    n = 20
    for i, a in enumerate(sys.argv):
        if a == "--n" and i + 1 < len(sys.argv):
            n = int(sys.argv[i + 1])
        elif a.startswith("--n="):
            n = int(a.split("=")[1])
    return max(4, n)


def key_of(q):
    return hashlib.sha256(q.strip().encode("utf-8")).hexdigest()[:12]


def spearman(x, y):
    """手写秩相关，避开 scipy 依赖；ties 用平均秩"""
    def ranks(v):
        idx = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(idx):
            j = i
            while j + 1 < len(idx) and v[idx[j + 1]] == v[idx[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[idx[k]] = avg
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx) ** 0.5
    dy = sum((b - my) ** 2 for b in ry) ** 0.5
    return num / (dx * dy) if dx and dy else 0.0


def wrap(s, n, indent="   "):
    s = s.replace("\n", " ").strip()
    out, line = [], ""
    for ch in s:
        line += ch
        if len(line) >= n:
            out.append(line)
            line = ""
    if line:
        out.append(line)
    return ("\n" + indent).join(out)


def main():
    # ---- 读 judge 分（3 次平均） ----
    per = {}
    for l in open(ROOT / "outputs" / f"w11_judge_{TAG}.jsonl", encoding="utf-8"):
        if not l.strip():
            continue
        o = json.loads(l)
        if "error" in o:
            continue
        per.setdefault(o["key"], []).append(o["score"])
    scores = {k: st.mean(v) for k, v in per.items() if len(v) == REPEAT}

    preds = {}
    for l in open(ROOT / "outputs" / "preds" / f"{TAG}.jsonl", encoding="utf-8"):
        if not l.strip():
            continue
        o = json.loads(l)
        preds[key_of(o["q"])] = o

    pts = {}
    for l in open(ROOT / "outputs" / "w11_points.jsonl", encoding="utf-8"):
        if l.strip():
            o = json.loads(l)
            pts[o["key"]] = o["points"]

    # ---- 分层抽样 ----
    total = parse_n()
    n_zero = total // 2
    n_high = total - n_zero
    zeros = sorted([k for k, v in scores.items() if v == 0])
    highs = sorted([k for k, v in scores.items() if v > 0], key=lambda k: scores[k], reverse=True)
    import random
    random.seed(42)
    picked = random.sample(zeros, min(n_zero, len(zeros))) + highs[:n_high]
    random.shuffle(picked)

    done = {}
    if OUT.exists():
        for l in open(OUT, encoding="utf-8"):
            if l.strip():
                o = json.loads(l)
                done[o["key"]] = o["human"]
        print(f"已标 {len(done)} 条，跳过\n")

    print(f"共 {len(picked)} 条（judge=0 里抽 {n_zero}，高分取前 {n_high}）")
    print("输入 0/1/2 打分，s 跳过，q 退出\n" + "=" * 68)

    for n, k in enumerate(picked, 1):
        if k in done:
            continue
        p = preds.get(k)
        if not p:
            continue
        print(f"\n[{n}/{len(picked)}]  judge 分 = {scores[k]:.2f}    key={k}")
        print(f"  问题: {wrap(p['q'], 60)}")
        print(f"  要点:")
        for i, pt in enumerate(pts.get(k, []), 1):
            print(f"    {i}. {pt}")
        print(f"  参考: {wrap(p['ref'][:260], 60)}")
        print(f"  答案: {wrap(p['pred'][:260], 60)}")
        while True:
            s = input("  你的判断 [0/1/2/s/q]: ").strip()
            if s in ("0", "1", "2"):
                done[k] = int(s)
                with open(OUT, "a", encoding="utf-8") as fo:
                    fo.write(json.dumps({"key": k, "human": int(s), "judge": scores[k]},
                                        ensure_ascii=False) + "\n")
                break
            if s == "s":
                break
            if s == "q":
                print("\n已退出，进度已保存。")
                return
            print("  只接受 0 / 1 / 2 / s / q")

    # ---- 汇总 ----
    rows = []
    for l in open(OUT, encoding="utf-8"):
        if l.strip():
            rows.append(json.loads(l))
    if len(rows) < 5:
        print(f"\n只标了 {len(rows)} 条，样本太少，不算相关")
        return

    h = [r["human"] for r in rows]
    j = [r["judge"] for r in rows]
    rho = spearman(h, j)
    print("\n" + "=" * 68)
    print(f"标注 {len(rows)} 条")
    print(f"人工分分布: {dict((x, h.count(x)) for x in sorted(set(h)))}")
    print(f"Spearman 秩相关 (judge vs 人工): {rho:+.3f}")

    # 三档一致率：judge 分也压成 0/1/2
    def bucket(v):
        return 0 if v == 0 else (1 if v < 0.5 else 2)
    same = sum(1 for a, b in zip(h, j) if a == bucket(b))
    print(f"三档完全一致: {same}/{len(rows)} = {same/len(rows):.0%}")
    adj = sum(1 for a, b in zip(h, j) if abs(a - bucket(b)) <= 1)
    print(f"相差不超过一档: {adj}/{len(rows)} = {adj/len(rows):.0%}")
    print("\n判读：rho ≥ 0.5 说明 judge 可替代人工做相对排序；"
          "rho < 0.3 说明 judge 的绝对分不可信，只能用于粗筛")


if __name__ == "__main__":
    main()
