# -*- coding: utf-8 -*-
"""验证：微调是不是把模型推向了"通用套话"

做法：同一批问题，配两种答案
  A. 真参考答案（test 集原文）
  B. 通用套话（同一段固定文本，对所有问题都用它）
分别用 base 和 LoRA 算 loss，看哪一个降得更多。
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
MAXLEN = 384
N = 50  # 取前 50 条，控制时间

# heldout 生成里实际出现过的套话，原样搬过来
TEMPLATE = ("1、饮食宜清淡，忌食辛辣刺激性食物。2、保持局部清洁干燥，避免感染。"
            "3、定期复查，必要时可做进一步检查。4、注意休息，避免疲劳和情绪激动。"
            "5、加强营养，增强体质，提高机体免疫力。6、如有不适及时就诊。")

src = [json.loads(l) for l in open("outputs/w9_test_official.jsonl", encoding="utf-8")]
src = src[:N]

def dump(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

real = src
tpl = [{"conversations": [r["conversations"][0],
                          {"role": "assistant", "content": TEMPLATE}]} for r in src]

dump(real, "outputs/_tmp_real.jsonl")
dump(tpl, "outputs/_tmp_tpl.jsonl")

tok = AutoTokenizer.from_pretrained(MODEL)
coll = SFTCollator(tok.pad_token_id)

def loss_of(path, model):
    ds = SFTDataset(path, tok, max_length=MAXLEN)
    dl = DataLoader(ds, batch_size=8, collate_fn=coll, shuffle=False)
    tot, n = 0.0, 0
    model.eval()
    with torch.no_grad():
        for b in dl:
            ids = b["input_ids"].to(model.device)
            lab = b["labels"].to(model.device)
            k = (lab != -100).sum().item()
            if k == 0:
                continue
            tot += model(input_ids=ids, labels=lab).loss.item() * k
            n += k
    return tot / n

base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0})

# 注意：必须先把 base 的两组 loss 算完，再套 PeftModel。
# PeftModel.from_pretrained 会「原地修改」base（把线性层换成 LoRA 层），
# 之后再拿 base 算，算的其实已经是带 LoRA 的模型。
print(f"{'':16}{'真参考答案':>14}{'通用套话':>14}")
r_b = loss_of("outputs/_tmp_real.jsonl", base)
t_b = loss_of("outputs/_tmp_tpl.jsonl", base)
print(f"{'原始模型':16}{r_b:>14.4f}{t_b:>14.4f}")

m = PeftModel.from_pretrained(base, LORA)
r_m = loss_of("outputs/_tmp_real.jsonl", m)
t_m = loss_of("outputs/_tmp_tpl.jsonl", m)
print(f"{'LoRA 微调':16}{r_m:>14.4f}{t_m:>14.4f}")
print(f"{'降幅':16}{r_b - r_m:>+14.4f}{t_b - t_m:>+14.4f}")

print()
print(f"原始模型：套话比真答案 {'难' if t_b > r_b else '易'} {abs(t_b - r_b):.4f}")
print(f"LoRA 后：套话比真答案 {'难' if t_m > r_m else '易'} {abs(t_m - r_m):.4f}")

os.remove("outputs/_tmp_real.jsonl")
os.remove("outputs/_tmp_tpl.jsonl")
