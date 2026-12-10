# -*- coding: utf-8 -*-
"""把 test 集全部错例导出成文本文件，供人工分类用。"""
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
from datasets import load_dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

DIR = "outputs/w8_bert_senti/best"
MAXLEN = 192

tok = AutoTokenizer.from_pretrained(DIR)
model = AutoModelForSequenceClassification.from_pretrained(DIR)
ds = load_dataset("lansinuote/ChnSentiCorp")

raw = ds["test"]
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
    wrong = np.where(pred != label)[0]

    lines = [f"错例共 {len(wrong)} 条 / 1200"]
    for i in wrong:
        t = raw[int(i)]["text"].replace("\n", " ").strip()
        ntok = len(te[int(i)]["input_ids"])
        lines.append(f"\n--- [{i}] 真={label[i]} 预={pred[i]} 长度={ntok} ---")
        lines.append(t)
    open("outputs/w8_wrong.txt", "w", encoding="utf-8").write("\n".join(lines))
    print("已写出 outputs/w8_wrong.txt，共", len(wrong), "条")
