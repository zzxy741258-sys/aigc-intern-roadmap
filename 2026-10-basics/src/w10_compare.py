# -*- coding: utf-8 -*-
"""W10：单形态 vs 多形态，在 heldout 上的生成对比

为什么不用 loss 判优劣：
  W9 已经证明 loss 奖励「好猜」而不是「答对」——
  同一批问题配通用套话，LoRA 对套话的 loss 降幅是真答案的 4 倍。
  所以这里改用四个更接近「答得好不好」的指标。

四个指标：
  1. 字符 F1     —— 回答覆盖了参考答案多少内容（内容相关性）
  2. 长度中位    —— 是否学会「按需决定长短」
  3. 套话率      —— 回答里出现通用套话的比例（越低越好）
  4. 复读率      —— 回答开头重复问题的比例（越低越好）
"""
import os, sys, json, re, statistics
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
sys.path.insert(0, "src")

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

MODEL = "models/qwen2.5-0.5b-instruct"
A9 = "outputs/ab_single/best"     # 单形态，800 条，1 epoch
A10 = "outputs/ab_multi/best"    # 多形态，756 条
N = 100
MAX_NEW = 150
BATCH = 4

# W9 生成里实际出现过的通用套话
TPL = ["饮食宜清淡", "忌辛辣", "定期复查", "加强营养", "注意休息",
       "保持清洁", "增强体质", "提高免疫力", "避免感染", "及时就诊",
       "注意个人卫生", "保持良好"]

def char_f1(pred, ref):
    """字符级 unigram F1（中文按单字切）"""
    p, r = set(pred), set(ref)
    if not p or not r:
        return 0.0
    inter = len(p & r)
    if inter == 0:
        return 0.0
    prec, rec = inter / len(p), inter / len(r)
    return 2 * prec * rec / (prec + rec)

def tpl_hit(t):
    return any(k in t for k in TPL)

def repeat_q(q, a):
    """回答开头是否在重复问题：取问题的前 6 个字，看是否出现在回答前 20 字里"""
    head = re.sub(r"[？?。，,\s]", "", q)[:6]
    return head and head in a[:20]

def gen_batch(model, tok, qs):
    """批量生成。必须左填充：右填充时 generate 会在 pad 之后就停，
    左填充能让所有样本的「最后一个真实 token」对齐在同一位置。"""
    texts = [tok.apply_chat_template([{"role": "user", "content": q}],
                                     tokenize=False, add_generation_prompt=True) for q in qs]
    tok.padding_side = "left"
    enc = tok(texts, return_tensors="pt", padding=True,
              add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False,
                             repetition_penalty=1.1, pad_token_id=tok.pad_token_id)
    res = []
    for i in range(len(qs)):
        n_in = enc["input_ids"][i].shape[0]      # 左填充下，输入占每行前 n_in 个位置
        res.append(tok.decode(out[i][n_in:], skip_special_tokens=True).strip())
    return res

def main():
    rows = [json.loads(l) for l in open("outputs/w9_heldout.jsonl", encoding="utf-8")][:N]
    tok = AutoTokenizer.from_pretrained(MODEL)
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0})

    m = PeftModel.from_pretrained(base, A9)                  # 默认 adapter
    m.load_adapter(A10, adapter_name="multi")
    m.eval()

    res = {}
    for tag, name in (("W9 单形态", "default"), ("W10 多形态", "multi")):
        m.set_adapter(name)
        f1s, lens, tpl_n, rep_n, samples = [], [], 0, 0, []
        for i in range(0, len(rows), BATCH):
            chunk = rows[i:i + BATCH]
            qs = [c["conversations"][0]["content"] for c in chunk]
            ans = gen_batch(m, tok, qs)
            for r, q, a in zip(chunk, qs, ans):
                ref = r["conversations"][1]["content"]
                f1s.append(char_f1(a, ref))
                lens.append(len(a))
                tpl_n += tpl_hit(a)
                rep_n += bool(repeat_q(q, a))
                if len(samples) < 3:
                    samples.append((q, a, ref))
            print(f"  {name} {min(i+BATCH, len(rows))}/{len(rows)}", flush=True)
        res[tag] = dict(f1=statistics.mean(f1s), ln=statistics.median(lens),
                        tpl=tpl_n / len(rows), rep=rep_n / len(rows), samples=samples)

    print(f"\n{'指标':<14}{'W9 单形态':>14}{'W10 多形态':>14}")
    print("-" * 44)
    print(f"{'字符 F1':<14}{res['W9 单形态']['f1']:>14.4f}{res['W10 多形态']['f1']:>14.4f}")
    print(f"{'长度中位':<14}{res['W9 单形态']['ln']:>14.0f}{res['W10 多形态']['ln']:>14.0f}")
    print(f"{'套话率':<14}{res['W9 单形态']['tpl']:>13.1%}({round(res['W9 单形态']['tpl']*len(rows))}条){res['W10 多形态']['tpl']:>8.1%}({round(res['W10 多形态']['tpl']*len(rows))}条)")
    print(f"{'复读率':<14}{res['W9 单形态']['rep']:>13.1%}({round(res['W9 单形态']['rep']*len(rows))}条){res['W10 多形态']['rep']:>8.1%}({round(res['W10 多形态']['rep']*len(rows))}条)")
    print(f"\n参考答案长度中位: {statistics.median([len(r['conversations'][1]['content']) for r in rows]):.0f}")

    print("\n=== 前 3 条并排（问题 / W9 / W10）===")
    for i, (q, a9, a10) in enumerate(zip(
            [s[0] for s in res["W9 单形态"]["samples"]],
            [s[1] for s in res["W9 单形态"]["samples"]],
            [s[1] for s in res["W10 多形态"]["samples"]]), 1):
        print(f"\n[{i}] {q[:50]}")
        print(f"  W9 : {a9[:110].replace(chr(10),' ')}")
        print(f"  W10: {a10[:110].replace(chr(10),' ')}")

if __name__ == "__main__":
    main()
