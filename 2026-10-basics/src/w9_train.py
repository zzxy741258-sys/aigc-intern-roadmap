# -*- coding: utf-8 -*-
"""W9 第七步：全量 LoRA 微调（800 训练 / 200 验证）。

与 smoke test 的四处不同：
  1. max_length 512 → 384        （smoke 峰值 6.56GB 超了物理显存）
  2. 加验证集，每 50 步记一次 eval_loss，按它挑 best
  3. batch 4 + 梯度累积 2 = 等效 8
  4. 训完存 adapter，并生成 3 条对比

判据：验证集 loss 是否持续下降。先降后升＝过拟合；不动＝欠拟合。
"""
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import sys
import torch
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from w9_dataset import SFTDataset
from w9_collator import SFTCollator

MODEL_DIR = "models/qwen2.5-0.5b-instruct"
OUT = "outputs/w9_full"
MAXLEN = 384


def ask(model, tok, question, max_new_tokens=120):
    msgs = [{"role": "user", "content": question}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id,
                             eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    coll = SFTCollator(tok.pad_token_id)

    tr = SFTDataset("outputs/w9_sft_train.jsonl", tok, max_length=MAXLEN)
    va = SFTDataset("outputs/w9_sft_val.jsonl", tok, max_length=MAXLEN)

    # 统计有多少条样本的回复被截断吃光（labels 全 -100，等于白跑）
    def dead_count(ds):
        n = 0
        for i in range(len(ds)):
            if (ds[i]["labels"] != -100).sum().item() == 0:
                n += 1
        return n

    print(f"train {len(tr)} 条，其中无有效标签 {dead_count(tr)} 条")
    print(f"val   {len(va)} 条，其中无有效标签 {dead_count(va)} 条")

    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16,
                                                 device_map={"": 0})
    cfg = LoraConfig(r=8, lora_alpha=16,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                     lora_dropout=0.05, task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=OUT, report_to="none",
        num_train_epochs=3,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=2,
        learning_rate=1e-4,
        eval_strategy="steps", eval_steps=50,
        save_strategy="steps", save_steps=50,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False,
        logging_steps=25, bf16=True,
        dataloader_num_workers=0, seed=42,
    )

    trainer = Trainer(model=model, args=args, train_dataset=tr, eval_dataset=va,
                      data_collator=coll)
    trainer.train()
    trainer.save_model(f"{OUT}/best")
    tok.save_pretrained(f"{OUT}/best")

    print("\n=== 训练后生成 ===")
    for q in ["高血压患者平时要注意什么？",
              "感冒了吃什么药好得快？",
              "糖尿病能根治吗？"]:
        print(f"\n问：{q}")
        print(f"答：{ask(model, tok, q)}")

    print("\n显存峰值: %.2f GB" % (torch.cuda.max_memory_allocated() / 1e9))
