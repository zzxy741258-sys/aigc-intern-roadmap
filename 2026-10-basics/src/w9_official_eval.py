# -*- coding: utf-8 -*-
"""W9 收尾：官方 test 集评测（base vs LoRA）
"""
import os, sys, json, torch
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
sys.path.insert(0, "src")

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from torch.utils.data import DataLoader
from w9_dataset import SFTDataset
from w9_collator import SFTCollator

MODEL = "models/qwen2.5-0.5b-instruct"
LORA = "outputs/w9_full/best"
TEST = "outputs/w9_test_official.jsonl"
MAXLEN = 384

tok = AutoTokenizer.from_pretrained(MODEL)
ds = SFTDataset(TEST, tok, max_length=MAXLEN)
coll = SFTCollator(tok.pad_token_id)
dl = DataLoader(ds, batch_size=8, collate_fn=coll, shuffle=False)

# 统计截断情况
valid = [(ds[i]["labels"] != -100).sum().item() for i in range(len(ds))]
print(f"test 条数 {len(ds)}")
print(f"有效 label 数: min {min(valid)} | 中位 {sorted(valid)[len(valid)//2]} | max {max(valid)}")
print(f"labels 全为 -100（回复被截光）: {sum(1 for v in valid if v == 0)} 条")
print()

def eval_loss(model, tag):
    tot, ntok = 0.0, 0
    model.eval()
    with torch.no_grad():
        for b in dl:
            ids = b["input_ids"].to(model.device)
            lab = b["labels"].to(model.device)
            out = model(input_ids=ids, labels=lab)
            k = (lab != -100).sum().item()
            if k == 0:
                continue
            tot += out.loss.item() * k
            ntok += k
    loss = tot / ntok
    print(f"{tag:10} loss = {loss:.4f}   perplexity = {torch.exp(torch.tensor(loss)).item():.2f}")
    return loss

base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0})
lb = eval_loss(base, "原始模型")

m = PeftModel.from_pretrained(base, LORA)
lm = eval_loss(m, "LoRA 微调")

print()
print(f"降幅: {lb - lm:+.4f}  ({(lb-lm)/lb:+.2%})")
