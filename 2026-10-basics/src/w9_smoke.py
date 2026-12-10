# -*- coding: utf-8 -*-
"""W9 第六步：50 条 smoke test。

文件存在的意义：
  全量 800 条训练要几十分钟，如果数据管线、masking、LoRA 配置有错，
  等到跑完才发现就白等。先用 50 条跑 3 轮，看 loss 降不降、生成有没有变。

判据（三条都满足才算过）：
  1. loss 从初始值明显下降（初始应接近 ln(151643)≈11.9 的远下方，实际约 1.5-2.5）
  2. 生成不再复读问题、不再吐模板碎片
  3. 不 OOM

三类划分：
  必须懂：LoRA 的三行配置、loss 为什么能自动忽略 -100
  会用就行：Trainer 的调用、generate 的参数
  完全不用管：打印格式
"""
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import sys
import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Subset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from w9_dataset import SFTDataset
from w9_collator import SFTCollator

MODEL_DIR = "models/qwen2.5-0.5b-instruct"
MAXLEN = 512
N_SAMPLES = 50


def ask(model, tok, question, max_new_tokens=80):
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
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16,
                                                 device_map={"": 0})

    ds = SFTDataset("outputs/w9_sft_train.jsonl", tok, max_length=MAXLEN)
    sub = Subset(ds, list(range(N_SAMPLES)))

    # 训练前的基线回答
    q_test = "高血压患者平时要注意什么？"
    print("=== 训练前 ===")
    print(ask(model, tok, q_test))
    print()

    # [懂] LoRA 三行：r / alpha / target_modules
    cfg = LoraConfig(
        r=8,                                  # 秩：越小参数越少，表达能力越弱
        lora_alpha=16,                        # 缩放：实际增量 = alpha/r × BA，常见取 2r
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],   # 只改注意力投影
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir="outputs/w9_smoke", report_to="none",
        num_train_epochs=3, per_device_train_batch_size=4,
        learning_rate=1e-4, logging_steps=5, save_strategy="no",
        bf16=True, dataloader_num_workers=0, seed=42,
    )
    trainer = Trainer(model=model, args=args, train_dataset=sub,
                      data_collator=SFTCollator(tok.pad_token_id))
    trainer.train()

    print("\n=== 训练后 ===")
    print(ask(model, tok, q_test))

    print("\n显存峰值: %.2f GB" % (torch.cuda.max_memory_allocated() / 1e9))
