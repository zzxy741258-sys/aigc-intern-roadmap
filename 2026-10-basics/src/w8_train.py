# -*- coding: utf-8 -*-
"""W8 第二步：用 Trainer 微调 bert-base-chinese 做中文情感分类。

数据脚本与训练脚本分开（w8_data.py 负责切词，本文件只管训练）。
三个真正要你决定的参数：learning_rate / batch_size / epochs，其余用默认。
"""
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

DIR = "models/bert-base-chinese"
MAXLEN = 192
OUT = "outputs/w8_bert_senti"

tok = AutoTokenizer.from_pretrained(DIR)
ds = load_dataset("lansinuote/ChnSentiCorp")

def to_ids(b):
    return tok(b["text"], truncation=True, max_length=MAXLEN)

tr = ds["train"].map(to_ids, batched=True, remove_columns=["text"])
va = ds["validation"].map(to_ids, batched=True, remove_columns=["text"])

# 加载模型：backbone 带着训好的权重进来，classifier 头随机初始化（会看到 MISSING 警告）
model = AutoModelForSequenceClassification.from_pretrained(DIR, num_labels=2)

def metrics(pred):
    p = np.argmax(pred.predictions, axis=-1)
    y = pred.label_ids
    return {"acc": accuracy_score(y, p), "f1": f1_score(y, p)}

args = TrainingArguments(
    output_dir=OUT,
    learning_rate=2e-5,                 # 微调常用量级：预训练的 1/10 ~ 1/50
    per_device_train_batch_size=16,     # 6GB 显存的上限附近，OOM 就降到 8
    num_train_epochs=2,                 # 先 2 轮看趋势，不够再加
    per_device_eval_batch_size=32,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_steps=100,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    report_to="none",
)

# 关键：map 里只截断没补齐，每条长度不同。collator 负责"每个 batch 补到该 batch 最长"
collator = DataCollatorWithPadding(tok)

trainer = Trainer(model=model, args=args, train_dataset=tr,
                  eval_dataset=va, compute_metrics=metrics,
                  data_collator=collator)

if __name__ == "__main__":
    trainer.train()
    print("\n=== 验证集 ===")
    print(trainer.evaluate())
    trainer.save_model(OUT + "/best")
    tok.save_pretrained(OUT + "/best")
    print("已保存到", OUT + "/best")
