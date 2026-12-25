"""Join W16 answer reviews and retrieval by question ID, then score answers and citations."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import sys

from w15_ingest import read_jsonl, write_jsonl
from w16_check_eval import FORMAL_COUNTS, digest, require, unique_by_doc_id
from w16_eval_recall import CANDIDATE_COUNT, TOP_K, aggregate, score_question

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "w15-retrieval-demo"))
from w15_retrieve import make_prompt


CITATION_ID = re.compile(r"(?<![\w-])[A-Za-z][A-Za-z0-9-]*(?:::[A-Za-z0-9_-]+|#[A-Za-z0-9_-]+)")


def read_by_id(path):
    rows = read_jsonl(path)
    by_id = {row["id"]: row for row in rows}
    require(len(rows) == len(by_id), f"Duplicate question ID in {path}")
    return by_id


def check_prompt(case, prompt, raw, stored, config, k=TOP_K):
    case_id = case["id"]
    hits = stored["hits"][:k]
    question = case["question"]
    require(stored["id"] == case_id and stored["question"] == question
            and prompt["question"] == raw["question"] == question, f"{case_id}: question mismatch")
    require([hit["rank"] for hit in hits] == list(range(1, k + 1))
            and prompt["retrieved"] == raw["retrieved"] == hits, f"{case_id}: retrieval changed")
    expected_prompt = make_prompt(question, hits)
    require(set(prompt) == {"id", "question", "retrieved", "generation_prompt"}
            and prompt["generation_prompt"] == expected_prompt
            and raw["messages"] == [{"role": "user", "content": expected_prompt}],
            f"{case_id}: prompt differs from question and unmodified top {k}")
    require(all(config[key] == raw["generation_settings"][key]
                for key in ("max_new_tokens", "do_sample", "device", "dtype"))
            and Path(raw["generation_settings"]["model"]).resolve() == Path(config["model_path"]).resolve(),
            f"{case_id}: generation settings disagree with the freeze")


def score_citations(answer, retrieved, manual_checks):
    available = {hit["chunk_id"] for hit in retrieved}
    reviewed = {check["reference"] for check in manual_checks}
    require(len(reviewed) == len(manual_checks), "A reference must only be counted once per answer")
    require(set(CITATION_ID.findall(answer)).issubset(reviewed), "ID-like reference missing from citation review")
    result = []
    for check in manual_checks:
        reference = check["reference"]
        require(reference and reference in answer, f"Reference not present in the raw answer: {reference}")
        exists = reference in available
        require(type(check["supports"]) is bool and (exists or not check["supports"]),
                f"Invalid support label for reference {reference}")
        require(check["claim"].strip() and check["reason"].strip(), f"Missing review for {reference}")
        result.append({**check, "exists_in_prompt": exists})
    return result


def score_row(case, raw, review, recall, k=TOP_K):
    require(review["answer_sha256"] == digest_answer(raw["answer"]), f"{case['id']}: review uses a different answer")
    score = review["score"]
    require(type(score) is int and score in (0, 1, 2) and review["reason"].strip(), f"{case['id']}: invalid rubric score")
    require(type(review["pure_refusal"]) is bool, f"{case['id']}: invalid refusal label")
    citations = score_citations(raw["answer"], raw["retrieved"], review["citations"])
    return {
        "id": case["id"], "type": case["type"], "answerable": case["answerable"],
        "question": case["question"], "reference_answer": case["reference_answer"], "answer": raw["answer"],
        "score": score, "reason": review["reason"], "strict_correct": score == 2,
        "pure_refusal": review["pure_refusal"], "correct_refusal": score == 2 if not case["answerable"] else None,
        "citations": citations, "no_citation": not citations,
        f"evidence_recall_at_{k}": recall[f"recall_at_{k}"] if recall else None,
    }


def digest_answer(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def accuracy(rows):
    levels = Counter(row["score"] for row in rows)
    return {"questions": len(rows), "score_counts": {str(score): levels[score] for score in (0, 1, 2)},
            "strict_correct": levels[2], "strict_accuracy": levels[2] / len(rows) if rows else None}


def citation_summary(rows):
    references = [check for row in rows for check in row["citations"]]
    existing = sum(check["exists_in_prompt"] for check in references)
    supported = sum(check["supports"] for check in references)
    no_citation = sum(row["no_citation"] for row in rows)
    return {
        "answers_with_citation": len(rows) - no_citation, "answers_without_citation": no_citation,
        "pure_refusals_without_citation": sum(row["no_citation"] and row["pure_refusal"] for row in rows),
        "other_answers_without_citation": sum(row["no_citation"] and not row["pure_refusal"] for row in rows),
        "cited_references": len(references), "existing_references": existing,
        "nonexistent_references": len(references) - existing,
        "supporting_references": supported, "existing_but_unsupported_references": existing - supported,
        "exists_rate": existing / len(references) if references else None,
        "support_rate_among_existing": supported / existing if existing else None,
        "support_rate_among_all_references": supported / len(references) if references else None,
        "answers_with_all_citations_supporting": sum(bool(row["citations"])
                                                    and all(ref["supports"] for ref in row["citations"])
                                                    for row in rows),
    }


def score_saved_prefixes(questions, rankings, k, baseline_report):
    index_dir = Path(baseline_report["index_dir"])
    meta = json.loads((index_dir / "index_meta.json").read_text(encoding="utf-8"))
    cleaned = Path(meta["cleaned_path"])
    require(digest(index_dir / "index.faiss") == baseline_report["index_sha256"]
            and digest(index_dir / "nodes.jsonl") == baseline_report["nodes_sha256"]
            and digest(cleaned) == meta["cleaned_sha256"], "Index, nodes or evidence source differs from freeze")
    manuals = unique_by_doc_id(cleaned)
    scored, matches = {}, []
    for case_id, question in questions.items():
        if question["answerable"]:
            row, evidence = score_question(question, rankings[case_id]["hits"], manuals, k)
            scored[case_id] = row
            matches.extend(evidence)
    require(len(matches) == baseline_report["overall"]["gold_evidence"], "Unexpected gold evidence count")
    return scored, matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("outputs/w16_eval/w16_eval_100.jsonl"))
    parser.add_argument("--baseline", type=Path, default=Path("outputs/w16_eval/baseline_bge_m3_512"))
    parser.add_argument("--qa-dir", type=Path, default=Path("outputs/w16_eval/qa_baseline_bge_m3_512"))
    parser.add_argument("--reranked-dir", type=Path, help="use an existing reranked candidate file")
    parser.add_argument("--reference-qa-dir", type=Path, default=Path("outputs/w16_eval/qa_baseline_bge_m3_512"))
    parser.add_argument("--recall20-dir", type=Path, help="directory with Recall@20 for the current candidate pool")
    parser.add_argument("--frozen-qa-report", type=Path, help="verify archived QA bytes before replaying from a relocated checkout")
    parser.add_argument("--top-k", type=int, choices=range(1, CANDIDATE_COUNT + 1), default=TOP_K)
    args = parser.parse_args()
    k = args.top_k
    if k != TOP_K and args.reranked_dir is None:
        parser.error("--reranked-dir is required when changing --top-k")

    directory = args.qa_dir
    rubric_path = directory / "scoring_rubric.json"
    config_path = directory / "generation_config.json"
    raw_path = directory / "answers_raw.jsonl"
    review_path = directory / "manual_review.jsonl"
    rubric = json.loads(rubric_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    require(config.get("top_k", TOP_K) == k, "Top K disagrees with the frozen generation config")
    dataset_hash = digest(args.dataset)
    baseline_report_path = args.baseline / "recall_at_5.json"
    recall20_dir = args.recall20_dir or ((args.reference_qa_dir if args.reranked_dir else directory) / "recall20")
    recall_reports = [json.loads(path.read_text(encoding="utf-8")) for path in (
        baseline_report_path, recall20_dir / "recall_at_20.json"
    )]
    require(config["dataset_sha256"] == dataset_hash
            and all(report["data_sha256"] == dataset_hash for report in recall_reports),
            "Dataset hash differs from the frozen config or retrieval reports")
    hits_dir = args.baseline / "hits_top20"
    require(all(Path(report["retrieval_dir"]).resolve() == hits_dir.resolve() for report in recall_reports)
            and all(recall_reports[0][field] == recall_reports[1][field]
                    for field in ("index_sha256", "nodes_sha256", "chunk_size"))
            and [report["scored_top_k"] for report in recall_reports] == [TOP_K, CANDIDATE_COUNT],
            "The freeze, Recall@5 and Recall@20 must use the same saved retrievals")
    require(digest(Path(config["generator"])) == config["generator_sha256"]
            and digest(Path(config["prompt_template"].split(":")[0])) == config["prompt_template_source_sha256"],
            "W15 generator or prompt template differs from the freeze")
    require(rubric["answer_accuracy"]["strict_score"] == 2, "Unexpected strict answer score")

    questions = read_by_id(args.dataset)
    saved_rankings = None
    recall_summary = recall_reports[0]["overall"]
    score_dir = args.baseline
    if args.reranked_dir:
        score_dir = args.reranked_dir
        ranking_file = score_dir / "reranked_candidates.jsonl"
        rerank_report = json.loads((score_dir / "rerank_report.json").read_text(encoding="utf-8"))
        require(Path(config["saved_candidates"]).resolve() == ranking_file.resolve()
                and config["reranked_candidates_sha256"] == digest(ranking_file)
                and rerank_report["dataset_sha256"] == dataset_hash
                and Path(rerank_report["original_candidates"]).resolve() == hits_dir.resolve()
                and rerank_report["baseline_report_sha256"] == digest(baseline_report_path)
                and all(rerank_report[field] == recall_reports[0][field]
                        for field in ("index_sha256", "nodes_sha256"))
                and rerank_report["scored_top_k"] == TOP_K
                and rerank_report["candidate_count_per_question"] == CANDIDATE_COUNT,
                "Reranked inputs disagree with the freeze")
        prior_config = json.loads((args.reference_qa_dir / "generation_config.json").read_text(encoding="utf-8"))
        retrieval_fields = {"saved_candidates", "retrieval", "reranked_candidates_sha256", "top_k"}
        require({k: v for k, v in config.items() if k not in retrieval_fields}
                == {k: v for k, v in prior_config.items() if k not in retrieval_fields}
                and rubric_path.read_bytes() == (args.reference_qa_dir / "scoring_rubric.json").read_bytes(),
                "Prompt/model settings or rubric differ from the original QA baseline")
        saved_rankings = read_by_id(ranking_file)
        require(saved_rankings.keys() == questions.keys(), "Reranked IDs differ from the frozen questions")
        for case_id, ranking in saved_rankings.items():
            hits = ranking["hits"]
            require([h["rank"] for h in hits] == list(range(1, CANDIDATE_COUNT + 1))
                    and len({h["chunk_id"] for h in hits}) == CANDIDATE_COUNT,
                    f"{case_id}: expected the full ranked candidate pool")
        recall_summary = rerank_report["metrics"]["overall"]["reranked"]
    else:
        require(Path(config["saved_candidates"]).resolve() == hits_dir.resolve(), "Frozen candidate directory differs")
    prompts = read_by_id(directory / f"prompts_top{k}.jsonl")
    raw = read_by_id(raw_path)
    reviews = read_by_id(review_path)
    prompt_config = config
    if args.frozen_qa_report:
        archived = json.loads(args.frozen_qa_report.read_text(encoding="utf-8"))
        require(archived["dataset_sha256"] == dataset_hash
                and all(archived[field] == digest(path) for field, path in (
                    ("answers_sha256", raw_path), ("manual_review_sha256", review_path),
                    ("generation_config_sha256", config_path), ("rubric_sha256", rubric_path),
                )), "Archived QA files do not match their frozen report")
        paths = {row["generation_settings"]["model"] for row in raw.values()}
        require(len(paths) == 1, "Archived answers must use one recorded model path")
        recorded, = paths
        windows_path = PureWindowsPath(recorded)
        model = windows_path if windows_path.is_absolute() else PurePosixPath(recorded)
        suffix = type(model)(config["model_path"])
        require(model.is_absolute() and not suffix.anchor and bool(suffix.parts)
                and type(model)(*model.parts[-len(suffix.parts):]) == suffix, "Archived model path disagrees with the frozen config")
        prompt_config = {**config, "model_path": recorded}
    if k == TOP_K:
        recall = read_by_id(score_dir / "recall_by_question.jsonl")
    else:
        recall, evidence_matches = score_saved_prefixes(questions, saved_rankings, k, recall_reports[0])
        recall_summary = aggregate(list(recall.values()), k)
    require(questions.keys() == prompts.keys() == raw.keys() == reviews.keys(),
            "Questions, prompts, raw answers and reviews must have the same unique IDs")
    require(Counter(case["type"] for case in questions.values()) == Counter(FORMAL_COUNTS)
            and recall.keys() == {case["id"] for case in questions.values() if case["answerable"]},
            "Unexpected question counts or retrieval scores")
    rows = []
    for case_id, case in questions.items():
        if saved_rankings is None:
            stored, = read_jsonl(hits_dir / f"hits_{case_id}.jsonl")
        else:
            stored = saved_rankings[case_id]
        check_prompt(case, prompts[case_id], raw[case_id], stored, prompt_config, k)
        rows.append(score_row(case, raw[case_id], reviews[case_id], recall.get(case_id), k))

    answerable = [row for row in rows if row["answerable"]]
    unanswerable = [row for row in rows if not row["answerable"]]
    complete_evidence = [row for row in answerable if row[f"evidence_recall_at_{k}"] == 1]
    incomplete_evidence = [row for row in answerable if row[f"evidence_recall_at_{k}"] < 1]
    refusal = accuracy(unanswerable)
    report = {
        "dataset_sha256": dataset_hash, "rubric_sha256": digest(rubric_path),
        "generation_config_sha256": digest(config_path), "answers_sha256": digest(raw_path),
        "manual_review_sha256": digest(review_path),
        "review_method": ("assistant semantic review in masked shuffled panel; citations reviewed after unmasking"
                          if args.reranked_dir else "assistant manual semantic review using frozen rubric"),
        "overall_all_questions": accuracy(rows), "answerable": accuracy(answerable),
        "by_type": {kind: accuracy([row for row in rows if row["type"] == kind]) for kind in FORMAL_COUNTS},
        "unanswerable": {"questions": len(unanswerable), "correct_refusals": refusal["strict_correct"],
                         "correct_refusal_rate": refusal["strict_accuracy"]},
        "citations": citation_summary(rows),
        "retrieval": {
            "recall_at_20": recall_reports[1]["overall"],
            f"recall_at_{k}": recall_summary,
            f"answerable_with_all_gold_in_top_{k}": accuracy(complete_evidence),
            f"answerable_with_missing_gold_in_top_{k}": accuracy(incomplete_evidence),
        },
    }
    if k != TOP_K:
        write_jsonl(directory / "recall_by_question.jsonl", recall.values())
        write_jsonl(directory / "evidence_matches.jsonl", evidence_matches)
    write_jsonl(directory / "scores_by_question.jsonl", rows)
    (directory / "answer_eval_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
