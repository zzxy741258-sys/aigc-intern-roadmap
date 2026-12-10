"""w10_fullft.py —— Qwen2.5-0.5B 全参微调（租卡跑）。

本地 6GB 装不下，只能在 24GB 卡上跑。和 W9 的 LoRA 用同一份数据、同一套 collator，
唯一的变量是「全参 vs 只调 0.22%」。

用法：
    python src/w10_fullft.py --model /root/autodl-tmp/models/qwen2.5-0.5b-instruct \
                             --out /root/autodl-tmp/outputs/w10_full
"""
import argparse
import sys

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments)

sys.path.insert(0, "src")
from w9_collator import SFTCollator   # noqa: E402
from w9_dataset import SFTDataset     # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/qwen2.5-0.5b-instruct")
    ap.add_argument("--train", default="outputs/w9_sft_train.jsonl")
    ap.add_argument("--val", default="outputs/w9_sft_val.jsonl")
    ap.add_argument("--out", default="outputs/w10_full")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2, help="梯度累积，有效 batch = bs*accum")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-5, help="全参微调用 1e-5，LoRA 才用 2e-4")
    ap.add_argument("--maxlen", type=int, default=384)
    ap.add_argument("--optim", default="adamw_torch",
                    help="adamw_torch 需要 ~6GB 状态；adamw_bnb_8bit 只要 ~1GB")
    ap.add_argument("--no-ckpt", action="store_true", help="关掉梯度检查点（更快但更费显存）")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16)
    if not a.no_ckpt:
        # 梯度检查点：激活不存，反传时重算，激活显存约降到 1/4，代价是慢 20—30%
        model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    tr = SFTDataset(a.train, tok, max_length=a.maxlen)
    va = SFTDataset(a.val, tok, max_length=a.maxlen)
    coll = SFTCollator(tok.pad_token_id)

    args = TrainingArguments(
        output_dir=a.out,
        per_device_train_batch_size=a.bs,
        per_device_eval_batch_size=a.bs,
        gradient_accumulation_steps=a.accum,
        num_train_epochs=a.epochs,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        bf16=True,
        optim=a.optim,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        report_to="none",
        gradient_checkpointing=not a.no_ckpt,
    )

    trainer = Trainer(model=model, args=args, train_dataset=tr, eval_dataset=va,
                      data_collator=coll)
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    print(f"PEAK {torch.cuda.max_memory_allocated() / 1024**3:.3f} GB")
    trainer.save_model(a.out + "/final")
    tok.save_pretrained(a.out + "/final")
    print("saved:", a.out + "/final")


if __name__ == "__main__":
    main()
