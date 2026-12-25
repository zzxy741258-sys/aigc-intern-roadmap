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
    retrieval = parser.add_mutually_exclusive_group(required=True)
    retrieval.add_argument("--hits-dir", type=Path)
    retrieval.add_argument("--hits-file", type=Path, help="JSONL with one ranked hit list per question")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--top-k", type=int, help="take this prefix from a longer saved ranking")
    args = parser.parse_args()
    if args.top_k is not None and args.top_k < 1:
        parser.error("--top-k must be positive")

    questions = read_jsonl(args.questions)
    saved_by_id = {}
    if args.hits_file:
        saved_rows = read_jsonl(args.hits_file)
        saved_by_id = {row["id"]: row for row in saved_rows}
        if len(saved_by_id) != len(saved_rows) or saved_by_id.keys() != {case["id"] for case in questions}:
            raise ValueError("Saved ranking IDs must match the question IDs exactly")
    rows = []
    for case in questions:
        case_id = case["id"]
        question = case["question"]
        if args.hits_file:
            saved = saved_by_id[case_id]
        else:
            saved, = read_jsonl(args.hits_dir / f"hits_{case_id}.jsonl")
        if saved["id"] != case_id or saved["question"] != question:
            raise ValueError(f"Saved retrieval does not match question {case_id}")
        hits = saved["hits"][:args.top_k]
        expected = list(range(1, (args.top_k or 5) + 1))
        if [hit["rank"] for hit in hits] != expected:
            raise ValueError(f"Expected ranks {expected} for {case_id}")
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
    print(f"Prepared {len(rows)} prompts from {args.hits_file or args.hits_dir} in {args.out}")


if __name__ == "__main__":
    main()
