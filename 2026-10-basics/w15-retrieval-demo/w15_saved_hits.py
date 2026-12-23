"""Build generation inputs from saved retrieval results and the original W15 prompt."""

import argparse
import json
from pathlib import Path

from w15_retrieve import make_prompt


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--hits-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for case in read_jsonl(args.questions):
        case_id = case["id"]
        question = case["question"]
        saved, = read_jsonl(args.hits_dir / f"hits_{case_id}.jsonl")
        if saved["id"] != case_id or saved["question"] != question:
            raise ValueError(f"Saved retrieval does not match question {case_id}")
        hits = saved["hits"]
        if [hit["rank"] for hit in hits] != [1, 2, 3, 4, 5]:
            raise ValueError(f"Expected five ranked hits for {case_id}")
        rows.append({
            "id": case_id,
            "question": question,
            "retrieved": hits,
            "generation_prompt": make_prompt(question, hits),
        })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Prepared {len(rows)} prompts from {args.hits_dir} in {args.out}")


if __name__ == "__main__":
    main()
