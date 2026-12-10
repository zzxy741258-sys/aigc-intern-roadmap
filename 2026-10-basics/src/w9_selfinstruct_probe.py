# -*- coding: utf-8 -*-
"""W9 收尾：self-instruct 在 0.5B 上的可行性验证

只验证一件事：这个模型有没有能力生成「可用的同义问法」。
不看它答得好不好（那是项目质量，另说），只看它改写的问句是否
  a) 保持原意  b) 像真实患者提问  c) 没有编造

结论会决定 self-instruct 这条路在你的算力下走不走得通。
"""
import json
import os
import re
import sys

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
sys.path.insert(0, "src")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "models/qwen2.5-0.5b-instruct"
N = 10
MAX_NEW = 60

PROMPT = ("请把下面的医疗问题换一种问法，意思完全不变，像普通患者的口吻。"
          "只输出改写后的问句，不要解释、不要编号。\n\n原问题：{q}")

def main():
    rows = [json.loads(l) for l in open("outputs/w9_heldout_clean.jsonl", encoding="utf-8")][:N]
    tok = AutoTokenizer.from_pretrained(MODEL)
    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0})
    m.eval()

    out = []
    for r in rows:
        q = r["conversations"][0]["content"]
        msgs = [{"role": "user", "content": PROMPT.format(q=q)}]
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(s, return_tensors="pt", add_special_tokens=False).to(m.device)
        with torch.no_grad():
            o = m.generate(**ids, max_new_tokens=MAX_NEW, do_sample=True,
                           temperature=0.8, top_p=0.9,
                           repetition_penalty=1.1, pad_token_id=tok.pad_token_id)
        txt = tok.decode(o[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        txt = re.sub(r"^[\d\.、\-\s]+", "", txt).split("\n")[0].strip()
        out.append({"orig": q, "gen": txt})

    print(f"{'原问题':38} | 生成的问法")
    print("-" * 100)
    ok = 0
    for d in out:
        keep = 0.5 < len(d["gen"]) / max(len(d["orig"]), 1) < 2.5
        same_topic = len(set(d["orig"]) & set(d["gen"])) / max(len(set(d["orig"])), 1)
        flag = "✓" if (keep and same_topic > 0.4) else "✗"
        ok += flag == "✓"
        print(f"{flag} {d['orig'][:34]:36} | {d['gen'][:50]}")
        print(f"   字数比 {len(d['gen'])/max(len(d['orig']),1):.2f}  字符重合 {same_topic:.0%}")

    print(f"\n粗筛通过 {ok}/{N}")
    with open("outputs/w9_selfinstruct_probe.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

if __name__ == "__main__":
    main()
