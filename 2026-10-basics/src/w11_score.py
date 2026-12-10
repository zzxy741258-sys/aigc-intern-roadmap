"""w11_score.py —— 阶段二：从 preds/*.jsonl 算指标，出汇总表。

只做一件事：读预测 -> 算 EM / ROUGE-L / BLEU -> 打印 markdown 表。
不加载任何模型，秒级完成。改指标重跑只要 1 秒。

用法：
    python src/w11_score.py
    python src/w11_score.py --tags base lora full qlora
"""
import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREDS = ROOT / "outputs" / "preds"


def norm(s):
    """EM 用的标准化：小写 + 去标点空白。中文没有冠词，到此为止。"""
    s = s.lower()
    return re.sub(r"[^\w\u4e00-\u9fff]", "", s)


def em(pred, ref):
    return 1.0 if norm(pred) == norm(ref) else 0.0


def lcs_len(a, b):
    """最长公共子序列长度，经典二维 DP。"""
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        ai = a[i - 1]
        row, prev = dp[i], dp[i - 1]
        for j in range(1, n + 1):
            row[j] = prev[j - 1] + 1 if ai == b[j - 1] else max(prev[j], row[j - 1])
    return dp[m][n]


def rouge_l(pred, ref, beta=1.2):
    """ROUGE-L：基于 LCS 的 P/R/F。beta=1.2 表示更看重召回。"""
    p = [c for c in pred if not c.isspace()]
    r = [c for c in ref if not c.isspace()]
    if not p or not r:
        return 0.0, 0.0, 0.0
    l = lcs_len(p, r)
    prec, rec = l / len(p), l / len(r)
    if prec + rec == 0:
        return 0.0, 0.0, 0.0
    b2 = beta ** 2
    f = (1 + b2) * prec * rec / (rec + b2 * prec)
    return prec, rec, f


def ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def bleu(pred, ref, max_n=4):
    """BLEU-4，加一平滑（否则任一档为 0 就整体归零）。"""
    p = [c for c in pred if not c.isspace()]
    r = [c for c in ref if not c.isspace()]
    if not p or not r:
        return 0.0
    logs = []
    for n in range(1, max_n + 1):
        pc, rc = ngrams(p, n), ngrams(r, n)
        total = sum(pc.values())
        if total == 0:
            logs.append(math.log(1e-9))
            continue
        hit = sum(min(v, rc[g]) for g, v in pc.items())
        logs.append(math.log((hit + 1) / (total + 1)))   # 加一平滑
    bp = min(1.0, math.exp(1 - len(r) / len(p)))
    return bp * math.exp(sum(logs) / max_n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["base", "lora", "full", "qlora"])
    ap.add_argument("--pred-dir", type=Path, default=PREDS, help="预测 JSONL 所在目录")
    ap.add_argument("--output", type=Path, default=ROOT / "outputs" / "w11_scores.md",
                    help="结果表路径")
    a = ap.parse_args()

    header = ("| 模型 | n | EM | ROUGE-L P | ROUGE-L R | ROUGE-L F | BLEU-4 | 生成长 |\n"
              "|---|---|---|---|---|---|---|---|")
    rows_md = []

    for tag in a.tags:
        f = a.pred_dir / f"{tag}.jsonl"
        if not f.exists():
            print(f"跳过 {tag}（无预测文件）")
            continue
        data = [json.loads(line) for line in open(f, encoding="utf-8") if line.strip()]
        n = len(data)
        em_s = rl_p = rl_r = rl_f = bl = 0.0
        gen_len = 0
        for d in data:
            em_s += em(d["pred"], d["ref"])
            p, r, f1 = rouge_l(d["pred"], d["ref"])
            rl_p += p
            rl_r += r
            rl_f += f1
            bl += bleu(d["pred"], d["ref"])
            gen_len += len(d["pred"])
        rows_md.append(
            f"| {tag} | {n} | {em_s / n:.4f} | {rl_p / n:.3f} | {rl_r / n:.3f} | "
            f"{rl_f / n:.3f} | {bl / n:.4f} | {gen_len / n:.0f} |"
        )

    print(header)
    for r in rows_md:
        print(r)

    out = a.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(header + "\n" + "\n".join(rows_md) + "\n", encoding="utf-8")
    print(f"\n已写入 {out}")


if __name__ == "__main__":
    main()
