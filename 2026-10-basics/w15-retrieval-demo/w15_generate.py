"""Send retrieved W15 passages to a local Qwen model and save raw answers."""

import argparse
import json
from pathlib import Path


def read_cases(path, case_ids):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        case_id = row["id"]
        if case_id in rows:
            raise ValueError(f"检索记录包含重复题号。{case_id}")
        rows[case_id] = row

    missing = [case_id for case_id in case_ids if case_id not in rows]
    if missing:
        raise ValueError(f"检索文件缺少题号。{', '.join(missing)}")
    return [
        {
            "id": case_id,
            "question": rows[case_id]["question"],
            "retrieved": rows[case_id]["retrieved"],
            "messages": [{"role": "user", "content": rows[case_id]["generation_prompt"]}],
        }
        for case_id in case_ids
    ]


def generate(cases, model_dir, max_new_tokens):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype, local_files_only=True)
    model.to(device).eval()

    settings = {
        "model": str(model_dir.resolve()),
        "device": device,
        "dtype": str(dtype),
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
    }
    results = []
    for case in cases:
        inputs = tokenizer.apply_chat_template(
            case["messages"],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(device)
        input_length = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            )
        answer = tokenizer.decode(output_ids[0, input_length:], skip_special_tokens=True)
        results.append(
            {**case, "input_tokens": input_length, "answer": answer, "generation_settings": settings}
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrievals", type=Path, required=True)
    parser.add_argument("--model", type=Path, help="本地 Qwen 权重与分词器目录")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ids", nargs="+", default=["w15-01", "w15-05"])
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--dry-run", action="store_true", help="只落盘待提交给聊天模板的消息")
    args = parser.parse_args()

    if not args.dry_run and (args.model is None or not args.model.is_dir()):
        parser.error("运行生成时，请用 --model 指向已存在的本地模型目录。")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens 必须至少为 1。")

    cases = read_cases(args.retrievals, args.ids)
    rows = cases if args.dry_run else generate(cases, args.model, args.max_new_tokens)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(f"已写入 {len(rows)} 条记录。{args.out}")


if __name__ == "__main__":
    main()
