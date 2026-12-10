# -*- coding: utf-8 -*-
"""W9 第八步：单变量对照实验（LoRA 容量）。

三组，每次只改一个变量：
  base : r=8,  只调注意力 4 个投影       （基线）
  r16  : r=16, 只调注意力 4 个投影       （只改秩）
  mlp  : r=8,  注意力 + MLP 三个投影     （只改作用范围）

统一条件：max_length=384, lr=1e-4, epoch=1, batch=4, accum=2
为什么 epoch=1：3 epoch 时第 50 步就到顶，后 250 步零改善（已实测），
所以只跑 1 个 epoch（100 步），在最后统一算 val_loss。
"""
import argparse
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import sys
import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from w9_dataset import SFTDataset
from w9_collator import SFTCollator

MODEL_DIR = "models/qwen2.5-0.5b-instruct"
MAXLEN = 384
ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]


def val_loss(model, dl):
    tot, ntok = 0.0, 0
    model.eval()
    with torch.no_grad():
        for b in dl:
            ids = b["input_ids"].to(model.device)
            lab = b["labels"].to(model.device)
            loss = model(input_ids=ids, labels=lab).loss
            k = (lab != -100).sum().item()
            tot += loss.item() * k
            ntok += k
    return tot / ntok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--mlp", type=int, default=0)
    ap.add_argument("--data", default="outputs/w9_sft_train.jsonl")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    coll = SFTCollator(tok.pad_token_id)
    tr = SFTDataset(a.data, tok, max_length=MAXLEN)
    va = SFTDataset("outputs/w9_sft_val.jsonl", tok, max_length=MAXLEN)
    va_dl = DataLoader(va, batch_size=8, collate_fn=coll)

    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16,
                                                 device_map={"": 0})
    tm = ATTN + (MLP if a.mlp else [])
    cfg = LoraConfig(r=a.r, lora_alpha=2 * a.r, target_modules=tm,
                     lora_dropout=0.05, task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())

    print(f"\n===== {a.name} | r={a.r} | modules={'attn+mlp' if a.mlp else 'attn'} =====")
    print(f"可训练 {n_train:,} / 总 {n_all:,} = {n_train/n_all:.4f}")

    args = TrainingArguments(
        output_dir=f"outputs/ab_{a.name}", report_to="none",
        num_train_epochs=1, per_device_train_batch_size=4,
        gradient_accumulation_steps=2, learning_rate=1e-4,
        eval_strategy="steps", eval_steps=50,
        save_strategy="no", logging_steps=50, bf16=True,
        dataloader_num_workers=0, seed=42,
    )
    trainer = Trainer(model=model, args=args, train_dataset=tr,
                      eval_dataset=va, data_collator=coll)
    trainer.train()

    final = val_loss(model, va_dl)
    # 保存 adapter，否则只能看 val_loss，做不了生成对比（W9 三组就是漏了这一步）
    model.save_pretrained(f"outputs/ab_{a.name}/best")
    tok.save_pretrained(f"outputs/ab_{a.name}/best")
    print(f">>> 已保存 outputs/ab_{a.name}/best")
    print(f">>> RESULT {a.name} r={a.r} mlp={a.mlp} train_params={n_train} val_loss={final:.4f}")
    print(f">>> 显存峰值 {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
