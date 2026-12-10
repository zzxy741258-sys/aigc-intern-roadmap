"""w11_build_eval_set.py —— 建 100 条评测集，并打一个指纹。

为什么需要指纹：
  这套集子 W11 建、W16 复用、W18 再复用、2027 论文实验还用。
  **中间任何人（包括我）动了它，指标就不可比。**
  所以落盘时同时存 sha256 + 条数 + 来源，之后每次评测前先校验指纹。

来源：
  98 条  = outputs/w9_heldout_clean.jsonl（W9 已做过三集合去重，阈值 0.6）
  2  条  = outputs/w9_sft_val_clean.jsonl 固定 seed 抽（同源同分布，避免 test 的长度偏差）
  合成 100 条，满足日历「至少 100 条 held-out」。
"""
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HELD = ROOT / "outputs" / "w9_heldout_clean.jsonl"
VAL = ROOT / "outputs" / "w9_sft_val_clean.jsonl"
OUT = ROOT / "outputs" / "w11_eval_100.jsonl"
META = ROOT / "outputs" / "w11_eval_100.meta.json"

SEED = 42
NEED = 2


def load(p):
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


def main():
    held = load(HELD)
    val = load(VAL)

    rng = random.Random(SEED)
    extra = rng.sample(val, NEED)

    rows = held + extra

    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    raw = OUT.read_bytes()
    meta = {
        "n": len(rows),
        "sources": {
            "w9_heldout_clean": len(held),
            "w9_sft_val_clean_sampled": NEED,
        },
        "seed": SEED,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "depends_on": "W9 三集合去重结论（train/val/heldout 两两比，Jaccard>=0.6 已清）",
        "leak_check": "test_official 前 200 条零污染（w11_leak_check.py 2026.11.21）",
    }
    META.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"写出 {OUT}  ({len(rows)} 条)")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
