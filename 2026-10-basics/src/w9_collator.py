# -*- coding: utf-8 -*-
"""W9 第五步：动态 padding（collator）。

文件存在的意义：
  Dataset 出来的是「长短不一的张量」，DataLoader 堆不成矩阵，模型喂不进去。
  collator 负责把同一个 batch 里的样本补齐到「批内最长」，并生成 attention_mask。

三类划分：
  必须懂（3 处，[懂] 标记）：__call__ 里的 maxlen、labels 补什么、mask 补什么
  会用就行：torch.cat / torch.stack 的写法
  完全不用管：__main__ 里算省了多少 token 的那几行
"""
import torch


class SFTCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        # [懂] ① maxlen 取「批内最长」，不是全数据集最长 —— 这一行就是「动态」的全部含义
        maxlen = max(len(x["input_ids"]) for x in batch)

        input_ids, labels, masks = [], [], []
        for x in batch:
            ids, lab = x["input_ids"], x["labels"]
            n = len(ids)
            pad = maxlen - n

            input_ids.append(torch.cat([ids, torch.full((pad,), self.pad_id, dtype=torch.long)]))
            # [懂] ② labels 的补齐位填 -100，不是 pad_id。填 pad_id 等于教模型「这里该输出结束符」
            labels.append(torch.cat([lab, torch.full((pad,), -100, dtype=torch.long)]))
            # [懂] ③ mask：真实 token 填 1，补齐位填 0。没有它，pad 会进 attention 参与打分
            masks.append(torch.cat([torch.ones(n, dtype=torch.long),
                                    torch.zeros(pad, dtype=torch.long)]))

        return {"input_ids": torch.stack(input_ids),
                "labels": torch.stack(labels),
                "attention_mask": torch.stack(masks)}


if __name__ == "__main__":
    import os
    import sys
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer
    from w9_dataset import SFTDataset

    tok = AutoTokenizer.from_pretrained("models/qwen2.5-0.5b-instruct")
    ds = SFTDataset("outputs/w9_sft_train.jsonl", tok, max_length=512)
    dl = DataLoader(ds, batch_size=16, shuffle=False, collate_fn=SFTCollator(tok.pad_token_id))

    print("=== 前 3 个 batch ===")
    total_dyn = total_fix = 0
    for bi, batch in enumerate(dl):
        ids, lab, mask = batch["input_ids"], batch["labels"], batch["attention_mask"]
        real = int(mask.sum())
        total_dyn += ids.numel()
        total_fix += ids.shape[0] * 512
        if bi < 3:
            print(f"batch {bi}: 形状 {tuple(ids.shape)}  真实 token {real}  "
                  f"要学的 token {int((lab != -100).sum())}  mask 全 1 的行数 {int((mask.sum(1) == ids.shape[1]).sum())}")
        if bi > 20:
            break

    print(f"\n21 个 batch 对比：")
    print(f"  动态 padding 总 token  {total_dyn}")
    print(f"  定长 512 总 token      {total_fix}")
    print(f"  省下 {1 - total_dyn/total_fix:.1%}")
