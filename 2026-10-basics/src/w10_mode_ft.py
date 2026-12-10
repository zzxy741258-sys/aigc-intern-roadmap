"""w10_mode_ft.py —— 三组对照：full / lora / qlora，同一份代码同一套参数。

「三组对照一次只改一个变量」——这个文件就是那个保证：
数据、maxlen、batch、epoch、collator 全部共用，唯一的分叉是 --mode。

用法：
    python src/w10_mode_ft.py --mode qlora --out outputs/w10_qlora
    python src/w10_mode_ft.py --mode lora  --out outputs/w10_lora
    python src/w10_mode_ft.py --mode full  --out outputs/w10_full
"""
import argparse
import sys

import torch
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig, Trainer, TrainingArguments, set_seed)

sys.path.insert(0, "src")
from w9_collator import SFTCollator   # noqa: E402
from w9_dataset import SFTDataset     # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="full", choices=["full", "lora", "qlora"])
    ap.add_argument("--model", default="models/qwen2.5-0.5b-instruct")
    ap.add_argument("--train", default="outputs/w9_sft_train.jsonl")
    ap.add_argument("--val", default="outputs/w9_sft_val.jsonl")
    ap.add_argument("--out", default=None)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2, help="有效 batch = bs*accum")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=-1, help=">0 时覆盖 epochs，用于快速探测")
    ap.add_argument("--resume-from-checkpoint", help="从完整训练检查点继续")
    ap.add_argument("--logging-steps", type=int, default=10)
    ap.add_argument("--maxlen", type=int, default=192)
    ap.add_argument("--lr", type=float, default=None, help="不给就按 mode 取默认")
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--optim", default="auto")
    ap.add_argument("--no-save", action="store_true",
                    help="探针用：不存 checkpoint。全参一次能写 1.6GB optimizer，很容易把盘写满")
    a = ap.parse_args()

    out = a.out or f"outputs/w10_{a.mode}"

    # ---------- 1. 底模：唯一的量化分叉 ----------
    if a.mode == "qlora":
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(
            a.model, quantization_config=bnb, device_map={"": 0})
    else:
        model = AutoModelForCausalLM.from_pretrained(
            a.model, dtype=torch.bfloat16, device_map={"": 0})
    model.gradient_checkpointing_enable()

    # ---------- 2. 可训练部分：第二处唯一分叉 ----------
    if a.mode in ("lora", "qlora"):
        set_seed(a.seed)
        print(f"Creating adapter: r={a.r} alpha={a.alpha} seed={a.seed}")
        model = get_peft_model(model, LoraConfig(
            r=a.r, lora_alpha=a.alpha, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM"))
        model.enable_input_require_grads()   # 量化/冻结底模要这一行，否则反传断链
        model.print_trainable_parameters()   # PeftModel 才有这个方法
    else:
        # 全参模式：model 是普通 Qwen2ForCausalLM，没有 print_trainable_parameters
        n = sum(p.numel() for p in model.parameters() if p.requires_grad)
        tot = sum(p.numel() for p in model.parameters())
        print(f"trainable params: {n:,} || all params: {tot:,} || trainable%: {100 * n / tot:.4f}")

    # ---------- 3. 训练（三组完全相同的这部分） ----------
    lr = a.lr if a.lr is not None else (1e-5 if a.mode == "full" else 2e-4)
    # 全参状态大，用 8bit 优化器才塞得进 6GB；LoRA 参数量小，普通 AdamW 够
    optim = a.optim if a.optim != "auto" else (
        "adamw_bnb_8bit" if a.mode == "full" else "adamw_torch")

    tok = AutoTokenizer.from_pretrained(a.model)
    tr = SFTDataset(a.train, tok, max_length=a.maxlen)
    va = SFTDataset(a.val, tok, max_length=a.maxlen)

    args = TrainingArguments(
        output_dir=out,
        seed=a.seed,
        per_device_train_batch_size=a.bs,
        per_device_eval_batch_size=a.bs,
        gradient_accumulation_steps=a.accum,
        num_train_epochs=a.epochs,
        max_steps=a.max_steps,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        bf16=True,
        optim=optim,
        logging_steps=a.logging_steps,
        eval_strategy="epoch",
        save_strategy="no" if a.no_save else "epoch",
        save_total_limit=2,
        report_to="none",
        gradient_checkpointing=True,
    )

    trainer = Trainer(model=model, args=args, train_dataset=tr,
                      eval_dataset=va, data_collator=SFTCollator(tok.pad_token_id))
    torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=a.resume_from_checkpoint)
    peak = torch.cuda.max_memory_allocated() / 1024**3
    print(f"MODE {a.mode}  lr {lr}  optim {optim}")
    print(f"PEAK {peak:.3f} GB   TRAIN_TIME {trainer.state.log_history[-1].get('train_runtime', 0):.0f}s")

    if a.no_save:
        print("saved: (skipped, --no-save)")
    else:
        trainer.save_model(out + "/final")
        tok.save_pretrained(out + "/final")
        print("saved:", out + "/final")


if __name__ == "__main__":
    main()
