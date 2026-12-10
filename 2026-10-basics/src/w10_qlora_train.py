"""w10_qlora_train.py —— QLoRA 真训 20 步，测显存峰值。

用法：
    python src/w10_qlora_train.py --bs 4 --maxlen 384

回答一个问题：这张 6GB 卡，QLoRA 能撑多大的 batch × 序列长度。
"""
import argparse
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from w9_collator import SFTCollator        # noqa: E402
from w9_dataset import SFTDataset          # noqa: E402

MODEL = str(ROOT / "models" / "qwen2.5-0.5b-instruct")


def peak_gb():
    return torch.cuda.max_memory_allocated() / 1024**3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--maxlen", type=int, default=384)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--lr", type=float, default=2e-4)
    a = ap.parse_args()

    torch.cuda.reset_peak_memory_stats()

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map={"": 0})
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
    model.enable_input_require_grads()   # 4bit 底模要这一行，否则反传断链
    model.train()

    ds = SFTDataset(str(ROOT / "outputs" / "w9_sft_train.jsonl"), tok, max_length=a.maxlen)
    dl = DataLoader(ds, batch_size=a.bs, shuffle=True, collate_fn=SFTCollator(tok.pad_token_id))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)

    print(f"cfg: bs={a.bs} maxlen={a.maxlen} steps={a.steps} lr={a.lr}")
    it = iter(dl)
    for step in range(a.steps):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(dl)
            batch = next(it)
        batch = {k: v.cuda() for k, v in batch.items()}
        out = model(**batch)
        out.loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 5 == 0 or step == a.steps - 1:
            print(f"step {step:3d}  loss {out.loss.item():.4f}  peak {peak_gb():.3f} GB")

    print(f"PEAK {peak_gb():.3f} GB")


if __name__ == "__main__":
    main()
