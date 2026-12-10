# -*- coding: utf-8 -*-
"""W9 第一步：看清华佗百科问答这 36 万条长什么样。

字段真实结构（2026.11.08 实测）：
  questions: List(List(string))   -> [[str]]  两层
  answers:   List(string)         -> [str]    一层
两处层数不同，必须先拍平再统计。
"""
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import random
from collections import Counter
from datasets import load_dataset
from transformers import AutoTokenizer

MAXLEN = 512
TOK_DIR = "models/qwen2.5-0.5b-instruct"


def flat(v):
    """把任意层嵌套的 list 拍平成字符串列表。"""
    if isinstance(v, str):
        return [v]
    out = []
    if isinstance(v, (list, tuple)):
        for x in v:
            out.extend(flat(x))
    return out


def first_str(v, default=""):
    xs = flat(v)
    return xs[0] if xs else default


def get_tokenizer():
    try:
        return AutoTokenizer.from_pretrained(TOK_DIR), "本地"
    except Exception:
        try:
            from huggingface_hub import snapshot_download
            snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", local_dir=TOK_DIR,
                              allow_patterns=["tokenizer*", "vocab.json", "merges.txt"])
            return AutoTokenizer.from_pretrained(TOK_DIR), "新下载"
        except Exception as e:
            print("tokenizer 拉取失败，仅做字符统计：", type(e).__name__, str(e)[:80])
            return None, "不可用"


if __name__ == "__main__":
    ds = load_dataset("FreedomIntelligence/huatuo_encyclopedia_qa")
    print("切分:", {k: len(v) for k, v in ds.items()})
    print("字段类型:", ds["train"].features)

    tr = ds["train"]
    n = len(tr)
    random.seed(42)

    # ---- 拍平 ----
    qs = [first_str(x) for x in tr["questions"]]
    As = [first_str(x) for x in tr["answers"]]
    multi_q = sum(1 for x in tr["questions"] if len(flat(x)) > 1)
    print(f"\n拍平后：问题 {len(qs)} 条，答案 {len(As)} 条")
    print(f"questions 里含多个字符串的行：{multi_q} 条（{multi_q/n:.2%}）—— 这些行只取了第一个")

    print("\n=== 随机 5 条 ===")
    for i in random.sample(range(n), 5):
        print(f"\n[{i}] 问题（{len(qs[i])} 字）: {qs[i]}")
        a = As[i]
        print(f"    答案（{len(a)} 字）: {a[:260]}{'...' if len(a) > 260 else ''}")

    # ---- 字符长度 ----
    ql = sorted(len(x) for x in qs)
    al = sorted(len(x) for x in As)

    def pct(arr, p):
        return arr[min(len(arr) - 1, int(len(arr) * p))]

    print("\n=== 字符数分布 ===")
    print(f"问题  min {ql[0]}  中位 {pct(ql,.5)}  p90 {pct(ql,.9)}  p99 {pct(ql,.99)}  max {ql[-1]}")
    print(f"答案  min {al[0]}  中位 {pct(al,.5)}  p90 {pct(al,.9)}  p99 {pct(al,.99)}  max {al[-1]}")

    # ---- 垃圾条 ----
    empty = sum(1 for x in As if not x.strip())
    tiny = sum(1 for x in As if 0 < len(x.strip()) <= 10)
    dup_q = n - len(set(qs))
    print(f"\n空答案 {empty} 条（{empty/n:.2%}）｜极短（≤10 字）{tiny} 条（{tiny/n:.2%}）")
    print(f"问题去重后 {len(set(qs))} 条，重复 {dup_q} 条（{dup_q/n:.2%}）")

    # 答案开头是否大量重复（模板句）
    heads = Counter(x[:20] for x in As if len(x) >= 20)
    top = heads.most_common(3)
    print("\n答案开头 20 字最高频的 3 种：")
    for h, c in top:
        print(f"  {c:>7} 条（{c/n:.1%}）  {h}...")

    # ---- token 长度 ----
    tok, src = get_tokenizer()
    print(f"\ntokenizer: {src}")
    if tok is not None:
        sub = random.sample(range(n), min(2000, n))
        tot = [len(tok(qs[i] + As[i], add_special_tokens=False)["input_ids"]) for i in sub]
        tot.sort()
        over = sum(1 for x in tot if x > MAXLEN) / len(tot)
        print(f"抽样 {len(tot)} 条，问答合计 token：中位 {pct(tot,.5)}  p90 {pct(tot,.9)}  p99 {pct(tot,.99)}  max {tot[-1]}")
        print(f"超过 {MAXLEN} token 的比例: {over:.1%}  ← 这部分会被截断")
