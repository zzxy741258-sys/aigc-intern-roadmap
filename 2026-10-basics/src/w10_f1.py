"""w10_f1.py —— 生成任务的字级 F1 评测。

三组对比：原始模型 / LoRA 微调 / 全参微调。同一批题目、同一个解码参数。

用法：
    python src/w10_f1.py --model <底模路径> [--lora <adapter 路径>] [--n 200]
"""
import argparse
import json
import sys
from collections import Counter

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def char_f1(pred, ref):
    """按单字切，去空白，算 P/R/F1。多重集交集，重复字不会被算成无限次命中。"""
    p = [c for c in pred if not c.isspace()]
    r = [c for c in ref if not c.isspace()]
    if not p or not r:
        return 0.0, 0.0, 0.0
    hit = sum((Counter(p) & Counter(r)).values())
    prec = hit / len(p)
    rec = hit / len(r)
    f1 = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    return prec, rec, f1


@torch.no_grad()
def generate_all(model, tok, prompts, bs=8, max_new=160):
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
    ap.add_argument("--model", default="models/qwen2.5-0.5b-instruct")
    ap.add_argument("--lora", default=None, help="给了就套 adapter，不给就是纯底模/全参")
    ap.add_argument("--test", default="outputs/w9_test_official.jsonl")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=160,
                    help="生成长度上限。答案中位 636 字，小于它 recall 会被硬性截断")
    ap.add_argument("--dump", default=None, help="把逐条预测存成 jsonl，便于人工看错例")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"          # 生成必须左填充，否则续写会从 pad 后面开始
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16,
                                                 device_map={"": 0})
    if a.lora:
        model = PeftModel.from_pretrained(model, a.lora)
    model.eval()

    rows = []
    with open(a.test, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    rows = rows[:a.n]
    prompts = [r["conversations"][0]["content"] for r in rows]
    refs = [r["conversations"][1]["content"] for r in rows]

    preds = generate_all(model, tok, prompts, bs=a.bs, max_new=a.max_new)

    P = R = F = 0.0
    for p, ref in zip(preds, refs):
        a1, a2, a3 = char_f1(p, ref)
        P += a1
        R += a2
        F += a3
    n = len(preds)
    print(f"n={n}")
    print(f"precision {P/n:.4f}")
    print(f"recall    {R/n:.4f}")
    print(f"F1        {F/n:.4f}")

    if a.dump:
        with open(a.dump, "w", encoding="utf-8") as f:
            for q, p, r in zip(prompts, preds, refs):
                f.write(json.dumps({"q": q, "pred": p, "ref": r}, ensure_ascii=False) + "\n")
        print("dumped:", a.dump)


if __name__ == "__main__":
    main()
