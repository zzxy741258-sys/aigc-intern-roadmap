# -*- coding: utf-8 -*-
"""W9 第九步：在 heldout 上生成 30 条，供人工找失败案例。

为什么用 heldout：它既没参与训练，也没参与调参（val 参与了挑 best），
是唯一干净的检验集。用 train/val 找失败，等于自己给自己出题。

输出：outputs/w9_failures.txt（问题 / 参考答案 / 模型回答 三段对照）
"""
import json
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import random
import sys
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = "models/qwen2.5-0.5b-instruct"
ADAPTER = "outputs/w9_full/best"
N = 30
MAX_NEW = 220


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    base = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16,
                                                device_map={"": 0})
    model = PeftModel.from_pretrained(base, ADAPTER)
    model.eval()

    rows = [json.loads(l) for l in open("outputs/w9_heldout.jsonl", encoding="utf-8")]
    random.seed(11)
    picks = random.sample(rows, N)

    eos_id = tok.convert_tokens_to_ids("<|im_end|>")
    out = [f"heldout 抽样 {N} 条（seed=11，adapter={ADAPTER}）\n"]

    for i, r in enumerate(picks, 1):
        msgs = r["conversations"]
        q = msgs[0]["content"]
        gold = msgs[1]["content"]

        text = tok.apply_chat_template([{"role": "user", "content": q}],
                                       tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        with torch.no_grad():
            gen = model.generate(ids, max_new_tokens=MAX_NEW, do_sample=False,
                                 pad_token_id=tok.pad_token_id, eos_token_id=eos_id)
        ans = tok.decode(gen[0][ids.shape[1]:], skip_special_tokens=True).strip()

        out.append(f"\n{'='*60}\n[{i}] 问题：{q}\n")
        out.append(f"参考答案（{len(gold)}字）：{gold}\n")
        out.append(f"模型回答（{len(ans)}字）：{ans}\n")
        print(f"[{i}/{N}] 生成完成，长度 {len(ans)}")

    with open("outputs/w9_failures.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print(f"\n已写出 outputs/w9_failures.txt")


if __name__ == "__main__":
    main()
