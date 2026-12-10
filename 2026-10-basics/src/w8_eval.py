# -*- coding: utf-8 -*-
"""W8 第三步：在 test 集上验收，并把错例捞出来。

注意：test 集 1200 条，训练全程没碰过它。用它报的分数才是"真实成绩"，
validation 是用来调参/挑 best 的，报它等于自己给自己打分。
"""
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
from datasets import load_dataset
from sklearn.metrics import classification_report, confusion_matrix
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

DIR = "outputs/w8_bert_senti/best"
MAXLEN = 192

tok = AutoTokenizer.from_pretrained(DIR)
model = AutoModelForSequenceClassification.from_pretrained(DIR)
ds = load_dataset("lansinuote/ChnSentiCorp")

raw = ds["test"]                                   # 原文留着看错例
te = raw.map(lambda b: tok(b["text"], truncation=True, max_length=MAXLEN),
             batched=True, remove_columns=["text"])

trainer = Trainer(
    model=model,
    args=TrainingArguments(output_dir="outputs/w8_tmp", report_to="none",
                           per_device_eval_batch_size=32),
    data_collator=DataCollatorWithPadding(tok),
)

if __name__ == "__main__":
    out = trainer.predict(te)
    pred, label = np.argmax(out.predictions, axis=-1), out.label_ids

    print("=== test 集 1200 条 ===")
    print(classification_report(label, pred, digits=3,
                                target_names=["负向(0)", "正向(1)"]))
    print("混淆矩阵 [[真负判负, 真负判正],[真正判负, 真正判正]]:")
    print(confusion_matrix(label, pred))

    wrong = np.where(pred != label)[0]
    print(f"\n错 {len(wrong)} 条，前 10 条：")
    for i in wrong[:10]:
        print(f"\n  [{i}] 真={label[i]} 预={pred[i]}")
        print("     ", raw[int(i)]["text"][:90].replace("\n", " "))
