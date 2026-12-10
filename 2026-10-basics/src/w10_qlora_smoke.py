"""w10_qlora_smoke.py —— 6GB 卡能不能装下 0.5B？

只回答一个问题：权重压成 4bit 之后，显存占多少、哪些层真的被压了。
不训练、不前向，纯加载。
"""
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

# W9 已经把权重下到项目本地，这里直接读本地，不联网
ROOT = Path(__file__).resolve().parents[1]
MODEL = str(ROOT / "models" / "qwen2.5-0.5b-instruct")


def vram(tag):
    """当前已分配的显存（GB）。这是 torch 自己的记账，不是 nvidia-smi。"""
    print(f"{tag:14s} {torch.cuda.memory_allocated() / 1024**3:7.3f} GB")


vram("before-load")

# 4bit 的三个开关，一个一个看
bnb = BitsAndBytesConfig(
    load_in_4bit=True,                      # 权重按 4bit 存进显存
    bnb_4bit_quant_type="nf4",              # 用什么刻度尺量权重（nf4 = 按正态分位切）
    bnb_4bit_compute_dtype=torch.bfloat16,  # 真正做矩阵乘时临时升回 bf16
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    quantization_config=bnb,   # 告诉 from_pretrained：别用 fp16 加载
    device_map={"": 0},        # 全部放到 0 号卡
)

vram("after-load")

# 抽查两类参数：一个 Linear 权重、一个 embedding
q = model.model.layers[0].self_attn.q_proj.weight
e = model.model.embed_tokens.weight
print(f"q_proj.weight : {str(q.dtype):16s} numel={q.numel():>10d}   (原始 896*896 = 802816)")
print(f"embed_tokens  : {str(e.dtype):16s} numel={e.numel():>10d}   (原始 151936*896 = 136134656)")

packed = sum(p.numel() for p in model.parameters() if p.dtype == torch.uint8)
others = sum(p.numel() for p in model.parameters() if p.dtype != torch.uint8)
print(f"已打包(4bit) : {packed / 1e6:8.2f} M   ← 每 2 个权重挤进 1 个字节")
print(f"未量化(bf16) : {others / 1e6:8.2f} M   ← 每个权重 2 字节")
