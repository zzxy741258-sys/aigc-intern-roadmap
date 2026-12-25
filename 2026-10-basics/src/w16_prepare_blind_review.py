"""Shuffle the reranked answers with one original QA answer per type/score bucket."""

import argparse
from collections import defaultdict
from pathlib import Path
import random

from w15_ingest import write_jsonl
from w16_eval_answers import CITATION_ID, digest_answer, read_by_id, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("outputs/w16_eval/w16_eval_100.jsonl"))
    parser.add_argument("--original-qa", type=Path, default=Path("outputs/w16_eval/qa_baseline_bge_m3_512"))
    parser.add_argument("--new-qa", type=Path, default=Path("outputs/w16_eval/qa_reranked_bge_v2_m3"))
    args = parser.parse_args()
    questions = read_by_id(args.dataset)
    new = read_by_id(args.new_qa / "answers_raw.jsonl")
    old = read_by_id(args.original_qa / "scores_by_question.jsonl")
    require(len(questions) == 100 and questions.keys() == new.keys() == old.keys(), "Evaluation IDs differ")
    rng = random.Random(16)
    buckets = defaultdict(list)
    for case_id, row in old.items():
        buckets[row["type"], row["score"]].append(case_id)
    anonymous = [(case_id, "reranked", row["answer"]) for case_id, row in new.items()]
    for bucket in sorted(buckets):
        case_id = rng.choice(buckets[bucket])
        anonymous.append((case_id, "original", old[case_id]["answer"]))
    rng.shuffle(anonymous)

    panel, key = [], []
    for i, (case_id, variant, answer) in enumerate(anonymous, 1):
        blind_id = f"blind-{i:03d}"
        case = questions[case_id]
        panel.append({
            "id": blind_id, "question": case["question"], "answerable": case["answerable"],
            "reference_answer": case["reference_answer"], "answer_for_review": CITATION_ID.sub("〔片段编号〕", answer),
        })
        key.append({"id": blind_id, "case_id": case_id, "variant": variant, "answer_sha256": digest_answer(answer)})
    panel_path = args.new_qa / "blind_review_panel.jsonl"
    key_path = args.new_qa / "blind_review_key.jsonl"
    require(not panel_path.exists() and not key_path.exists(), "The blind panel is already frozen")
    write_jsonl(panel_path, panel)
    write_jsonl(key_path, key)
    print(f"Saved {len(panel)} shuffled review items, including {len(buckets)} original controls")


if __name__ == "__main__":
    main()
