"""w11_gen.py —— 阶段一：把「模型 × 测试集」的预测落盘。

只做一件事：读测试集 -> 生成 -> 写 preds/{tag}.jsonl + meta。
不算任何指标（那是 w11_score.py 的事）。

用法：
    python src/w11_gen.py --tag base
    python src/w11_gen.py --tag lora  --lora outputs/w10_lora/final
    python src/w11_gen.py --tag full  --model outputs/w10_full/final
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "outputs" / "w11_eval_100.jsonl"
BASE = str(ROOT / "models" / "qwen2.5-0.5b-instruct")


def sha256_of(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@torch.no_grad()
def generate_all(model, tok, prompts, bs=8, max_new=256):
    outs = []
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i + bs]
        enc = tok(chunk, return_tensors="pt", padding=True,
                  truncation=True, max_length=384).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new,
                             do_sample=False,          # 贪心，保证可复现
                             pad_token_id=tok.pad_token_id)
        start = enc["input_ids"].shape[1]
        for j in range(len(chunk)):
            outs.append(tok.decode(gen[j][start:], skip_special_tokens=True))
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="预测文件的名字，如 base/lora/full/qlora")
    ap.add_argument("--model", default=BASE)
    ap.add_argument("--lora", default=None, help="给了就套 adapter")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=256)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(BASE)
    tok.padding_side = "left"           # 生成必须左填充
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16,
                                                 device_map={"": 0})
    if a.lora:
        model = PeftModel.from_pretrained(model, a.lora)
    model.eval()

    rows = [json.loads(line) for line in open(EVAL, encoding="utf-8") if line.strip()]
    prompts = [r["conversations"][0]["content"] for r in rows]
    refs = [r["conversations"][1]["content"] for r in rows]

    t0 = time.time()
    preds = generate_all(model, tok, prompts, bs=a.bs, max_new=a.max_new)
    cost = time.time() - t0

    out_dir = ROOT / "outputs" / "preds"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{a.tag}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for i, (q, p, r) in enumerate(zip(prompts, preds, refs)):
            f.write(json.dumps({"id": i, "q": q, "pred": p, "ref": r},
                               ensure_ascii=False) + "\n")

    meta = {
        "tag": a.tag,
        "n": len(preds),
        "model": str(a.model),
        "lora": a.lora,
        "max_new": a.max_new,
        "batch_size": a.bs,
        "do_sample": False,
        "eval_set": str(EVAL),
        "eval_set_sha256": sha256_of(EVAL),   # 把预测和测试集版本绑死
        "gen_seconds": round(cost, 1),
        "pred_sha256": sha256_of(out),
    }
    (out_dir / f"{a.tag}.meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"写出 {out}  ({len(preds)} 条, {cost:.0f}s)")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
