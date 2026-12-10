# -*- coding: utf-8 -*-
"""W9 第四步：把 JSONL 变成模型能吃的张量（含 prompt masking）。

文件存在的意义：
  前一步得到的是「一串 JSON」，模型一个字都看不懂。这个文件负责三件事——
  套 chat template 变成一串 token、找出哪一段是"该学"的回复、把其余部分标成 -100。

三类划分：
  必须懂（3 处，见下面的 [懂] 标记）：__getitem__ 前 20 行
  会用就行：加载 jsonl、apply_chat_template 的调用方式、torch.tensor 转换
  完全不用管：__main__ 里的打印格式
"""
import json

import torch
from torch.utils.data import Dataset


class SFTDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=512):
        self.tok = tokenizer
        self.max_length = max_length
        with open(jsonl_path, encoding="utf-8") as f:
            self.samples = [json.loads(line) for line in f if line.strip()]
        # 锚点：回复开始的那 3 个 token（Qwen2.5 实测 [151644, 77091, 198]）
        self.anchor = tokenizer("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
        self.pad_id = tokenizer.pad_token_id

    def __len__(self):
        return len(self.samples)

    # [懂] ① 整个方法就是「渲染 → 定位 → 截断 → 打标签」四步，顺序不能换
    def __getitem__(self, index):
        msgs = self.samples[index]["conversations"]

        # 步骤 1：套模板。tokenize=False 拿字符串，再单独切词——避开新版返回 Encoding 的坑
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        ids = self.tok(text, add_special_tokens=False)["input_ids"]

        # 步骤 2：定位回复起点（这一步是 masking 的全部秘密）
        start = self._find_reply_start(ids, index)

        # 步骤 3：只截断，不补齐——补齐交给 collator（动态 padding，见 w9_collator.py）
        ids = ids[: self.max_length]
        real_len = len(ids)

        # [懂] ② labels 先全填 -100（"不学"），再把回复那段覆盖成真实 id（"要学"）
        #        长度必须等于 real_len：多出来的 pad 位置会由 collator 补成 -100
        labels = [-100] * real_len
        if start < real_len:
            labels[start:] = ids[start:]
        # 注意：start >= real_len 时说明回复被截断吃光了，这条样本 labels 全 -100，会被 loss 忽略

        return {"input_ids": torch.tensor(ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long)}

    # [懂] ③ 从后往前找，不是从前往后——用户问题里可能也含 "assistant" 字样
    def _find_reply_start(self, ids, index):
        a = self.anchor
        for i in range(len(ids) - len(a), -1, -1):
            if ids[i:i + len(a)] == a:
                return i + len(a)
        raise ValueError(
            f"第 {index} 条找不到回复锚点，说明 chat template 与模型不匹配。"
            f"锚点 token={a}，序列前 20 个={ids[:20]}"
        )


if __name__ == "__main__":
    import os
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("models/qwen2.5-0.5b-instruct")
    ds = SFTDataset("outputs/w9_sft_train.jsonl", tok, max_length=512)
    print(f"数据集 {len(ds)} 条\n")

    for i in range(3):
        item = ds[i]
        ids, labels = item["input_ids"], item["labels"]
        kept = (labels != -100).sum().item()
        first_kept = (labels != -100).nonzero()[0].item()
        print(f"--- 第 {i} 条 ---")
        print(f"  变长序列 {len(ids)} token（不补齐），其中要学 {kept} 个，从第 {first_kept} 个开始")
        print(f"  prompt 部分（前 {first_kept} 个）解码: {tok.decode(ids[:first_kept])[-60:]!r}")
        print(f"  要学的部分解码: {tok.decode(ids[first_kept:first_kept + 40])!r}")
        print(f"  序列末尾 2 个 token: {tok.convert_ids_to_tokens(ids[-2:].tolist())}")
        print()
