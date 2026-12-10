"""w10_qlora_lora.py —— 4bit 底模 + LoRA 补丁，跑一次前向。

回答两件事：
  1. 4bit 底模上挂 LoRA，到底可训练多少参数、显存涨多少
  2. 挂完还能不能正常算（前向不炸、loss 是合理值）
"""
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[1]
MODEL = str(ROOT / "models" / "qwen2.5-0.5b-instruct")


def vram(tag):
    print(f"{tag:16s} {torch.cuda.memory_allocated() / 1024**3:7.3f} GB")


# ---------- 1. 4bit 底模（和上一站一模一样） ----------
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map={"": 0})
tok = AutoTokenizer.from_pretrained(MODEL)
vram("after-4bit")

# ---------- 2. 挂 LoRA 补丁 ----------
cfg = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, cfg)
model.print_trainable_parameters()
vram("after-lora")

# ---------- 3. 前向一次 ----------
ids = tok("中医能治感冒吗？", return_tensors="pt").to("cuda")
out = model(**ids, labels=ids["input_ids"])
print("input_ids :", ids["input_ids"].tolist())
print("logits    :", tuple(out.logits.shape))
print("loss      :", round(out.loss.item(), 4))
vram("after-forward")
