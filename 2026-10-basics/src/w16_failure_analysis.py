"""Audit W16 saved runs and write a separate RAG v1 closeout."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import fmean

from w15_ingest import read_jsonl, write_jsonl
from w16_check_eval import digest, require, unique_by_doc_id
from w16_eval_answers import check_prompt, digest_answer, read_by_id
from w16_eval_recall import aggregate, read_retrieval, score_question


ROOT = Path("outputs/w16_eval")
BASELINE = ROOT / "baseline_bge_m3_512"
RERANK = ROOT / "reranker_bge_v2_m3/full"
DEFAULT_QA = ROOT / "qa_reranked_bge_v2_m3"
CHUNK_RUNS = ROOT / "chunk_size_top5"
FOCUS = ("w16-057", "w16-055", "w16-019", "w16-071", "w16-034")
RUNS = {
    "vector_512_top5": (ROOT / "qa_baseline_bge_m3_512", BASELINE, 5),
    "reranked_512_top5": (DEFAULT_QA, RERANK, 5),
    "reranked_512_top1": (ROOT / "qa_reranked_bge_v2_m3_top1", RERANK, 1),
    **{f"reranked_{size}_top5": (CHUNK_RUNS / f"tokens_{size}/qa", CHUNK_RUNS / f"tokens_{size}/rerank", 5)
       for size in (256, 1024)},
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def audit_qa(questions, ranks, raw, generation, tokenizer, limit):
    prompts = read_by_id(DEFAULT_QA / "prompts_top5.jsonl")
    require(questions.keys() == ranks.keys() == raw.keys() == prompts.keys(), "QA IDs differ")
    issues = {}
    for case_id, case in questions.items():
        try:
            answer = raw[case_id]
            check_prompt(case, prompts[case_id], answer, ranks[case_id], generation)
            encoded = tokenizer.apply_chat_template(answer["messages"], tokenize=True,
                                                     add_generation_prompt=True, return_dict=True)
            require(len(encoded["input_ids"]) == answer["input_tokens"]
                    and answer["input_tokens"] + generation["max_new_tokens"] <= limit,
                    "Chat-template token count or context limit disagrees")
        except ValueError as error:
            issues[case_id] = str(error)
    return issues


def check_alternatives(review, top_hits, missing_ids, covered_ids):
    by_chunk = {hit["chunk_id"]: hit for hit in top_hits}
    supported = set()
    for excerpt in review["excerpts"]:
        hit = by_chunk[excerpt["chunk_id"]]
        require(" ".join(excerpt["text"].split()) in " ".join(hit["text"].split()),
                f"{review['id']}: review excerpt is not in the actual prompt")
        require(excerpt["evidence_id"] in missing_ids, f"{review['id']}: review concerns an already covered span")
        if excerpt["support"] == "equivalent":
            supported.add(excerpt["evidence_id"])
    if review["status"] == "full":
        require(supported == missing_ids and bool(covered_ids | supported), "Incomplete semantic review")
    return sorted(supported)


def failure_rows(questions, originals, ranks, scores, manual_reviews, issues, manuals, rank_scores, pool_scores):
    rows = []
    for case_id, case in questions.items():
        gold = {e["evidence_id"] for e in case["gold_evidence"]}
        score = scores[case_id]
        initial, final = None, None
        missing_pool, dropped, alternatives = [], [], []
        semantic = manual_reviews.get(case_id)
        if case["answerable"]:
            initial, _ = score_question(case, originals[case_id], manuals, 20)
            final, _ = score_question(case, ranks[case_id]["hits"], manuals, 5)
            pool = set(initial["covered_evidence_ids"])
            covered = set(final["covered_evidence_ids"])
            require(covered <= pool, f"{case_id}: a top-five span was absent from its candidate pool")
            require(initial["covered_evidence_ids"] == pool_scores[case_id]["covered_evidence_ids"]
                    and final["covered_evidence_ids"] == rank_scores[case_id]["covered_evidence_ids"]
                    and final["recall_at_5"] == score["evidence_recall_at_5"], f"{case_id}: recall no longer reproduces")
            missing_pool, dropped = sorted(gold - pool), sorted(pool - covered)
            require(bool(semantic) == bool(gold - covered), f"{case_id}: incomplete review of standard evidence misses")
            if semantic:
                alternatives = check_alternatives(semantic, ranks[case_id]["hits"][:5], gold - covered, covered)
        invalid = [c for c in score["citations"] if not c["exists_in_prompt"]]
        unsupported = [c for c in score["citations"] if c["exists_in_prompt"] and not c["supports"]]
        failed = score["score"] != 2
        flags = {
            "candidate_pool_missing_gold": bool(missing_pool),
            "rerank_top5_lost_gold": bool(dropped),
            "prompt_transfer_error": case_id in issues,
            "gold_complete_but_generation_failed": bool(final and final["recall_at_5"] == 1 and failed and case_id not in issues),
            "answerable_pure_refusal": case["answerable"] and score["pure_refusal"],
            "unanswerable_not_correctly_refused": not case["answerable"] and failed,
            "invalid_citation_id": bool(invalid),
            "valid_citation_unsupported": bool(unsupported),
            "unannotated_equivalent_evidence": bool(alternatives),
        }
        rows.append({
            "id": case_id, "type": case["type"], "answerable": case["answerable"], "question": case["question"],
            "gold_count": len(gold), "initial_top20": initial, "reranked_top5": final,
            "missing_from_pool_evidence_ids": missing_pool, "lost_after_rerank_evidence_ids": dropped,
            "prompt_error": issues.get(case_id), "score": score["score"], "reason": score["reason"],
            "pure_refusal": score["pure_refusal"], "strict_correct": not failed,
            "citations": score["citations"], "no_citation": score["no_citation"],
            "invalid_citation_count": len(invalid), "valid_unsupported_citation_count": len(unsupported),
            "semantic_review": semantic, "alternatively_supported_evidence_ids": alternatives,
            "flags": [name for name, applies in flags.items() if applies],
        })
    return rows


def case_trace(case, variants, manuals):
    trace = {}
    for name, (raw, scores, ranked, k) in variants.items():
        case_id = case["id"]
        hit_list = ranked[case_id]["hits"]
        _, actual_evidence = score_question(case, hit_list, manuals, k)
        _, pool_evidence = score_question(case, hit_list, manuals, 20)
        trace[name] = {
            "actual_input_and_answer": raw[case_id], "frozen_score": scores[case_id],
            "ranks": [{key: value for key, value in hit.items()
                       if key in {"rank", "original_rank", "chunk_id", "doc_id", "section",
                                  "source_url", "original_vector_score", "score", "rerank_score"}}
                      for hit in hit_list],
            "evidence_at_generation_k": actual_evidence, "evidence_in_top20": pool_evidence,
        }
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--evidence-review", type=Path, default=Path("notes/w16_evidence_review.jsonl"))
    args = parser.parse_args()
    require(not args.out.exists(), f"Output directory already exists: {args.out}")

    from transformers import AutoConfig, AutoTokenizer

    dataset = ROOT / "w16_eval_100.jsonl"
    quality = read_json(ROOT / "quality_check_100.json")
    generation = read_json(DEFAULT_QA / "generation_config.json")
    original_report = read_json(BASELINE / "recall_at_5.json")
    rank_report = read_json(RERANK / "rerank_report.json")
    index = Path(original_report["index_dir"])
    index_meta = read_json(index / "index_meta.json")
    cleaned = Path(index_meta["cleaned_path"])
    rank_file = RERANK / "reranked_candidates.jsonl"
    require(digest(dataset) == quality["data_sha256"] == generation["dataset_sha256"] == rank_report["dataset_sha256"],
            "Dataset is outside the frozen evaluation")
    require(digest(cleaned) == index_meta["cleaned_sha256"] == quality["cleaned_sha256"]
            and index_meta["documents"] == 30 and index_meta["chunk_size"] == 512
            and index_meta["chunk_overlap"] == 64 and index_meta["embedding"] == "bge-m3", "Corpus or index settings differ")
    for name, filename in (("index_sha256", "index.faiss"), ("nodes_sha256", "nodes.jsonl")):
        require(digest(index / filename) == original_report[name] == rank_report[name], f"Index file differs: {filename}")
    require(digest(BASELINE / "recall_at_5.json") == rank_report["baseline_report_sha256"]
            and Path(rank_report["original_candidates"]).resolve() == (BASELINE / "hits_top20").resolve()
            and digest(rank_file) == generation["reranked_candidates_sha256"]
            and Path(generation["saved_candidates"]).resolve() == rank_file.resolve()
            and digest(Path(generation["generator"])) == generation["generator_sha256"]
            and digest(Path(generation["prompt_template"].split(":")[0])) == generation["prompt_template_source_sha256"],
            "Saved ranking or generation code differs")

    models = {}
    for tag, path, expected in (("embedding", index_meta["model_path"], None),
                                ("reranker", rank_report["model_path"], rank_report["revision"]),
                                ("generator", generation["model_path"], generation["model_revision"])):
        path = Path(path)
        revision = (path / ".cache/huggingface/download/config.json.metadata").read_text(encoding="utf-8").splitlines()[0]
        require(expected is None or revision == expected, f"{tag} revision differs")
        require(any(path.glob("*.safetensors")) or (path / "pytorch_model.bin").is_file(), f"{tag} weights are missing")
        models[tag] = {"path": path.as_posix(), "local_revision": revision}
    model = generation["model_path"]
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    limit = min(tokenizer.model_max_length, AutoConfig.from_pretrained(model, local_files_only=True).max_position_embeddings)

    questions = read_by_id(dataset)
    ranks = read_by_id(rank_file)
    nodes = read_jsonl(index / "nodes.jsonl")
    manuals = unique_by_doc_id(cleaned)
    require(len(questions) == 100 and len(manuals) == 30 and len(nodes) == index_meta["vectors"]
            and questions.keys() == ranks.keys(), "Frozen input counts differ")
    originals = {}
    for case_id, case in questions.items():
        original = read_retrieval(case, BASELINE / "hits_top20", nodes, index_meta["index_process_id"])
        ranked = ranks[case_id]["hits"]
        require([h["rank"] for h in ranked] == list(range(1, 21))
                and sorted(h["original_rank"] for h in ranked) == list(range(1, 21)),
                f"{case_id}: candidate ranks are incomplete")
        for hit in ranked:
            source = original[hit["original_rank"] - 1]
            require(hit["original_vector_score"] == source["score"]
                    and all(hit[key] == value for key, value in source.items() if key not in {"rank", "score"}),
                    f"{case_id}: reranker candidate does not match its original")
        require(ranked == sorted(ranked, key=lambda h: (-h["rerank_score"], h["original_rank"])),
                f"{case_id}: unexpected reranker order")
        originals[case_id] = original

    default_raw = read_by_id(DEFAULT_QA / "answers_raw.jsonl")
    default_scores = read_by_id(DEFAULT_QA / "scores_by_question.jsonl")
    issues = audit_qa(questions, ranks, default_raw, generation, tokenizer, limit)
    review = read_by_id(args.evidence_review)
    pool_path = ROOT / "qa_baseline_bge_m3_512/recall20/recall_by_question.jsonl"
    failures = failure_rows(questions, originals, ranks, default_scores, review, issues, manuals,
                            read_by_id(RERANK / "recall_by_question.jsonl"), read_by_id(pool_path))
    answerable = [r for r in failures if r["answerable"]]
    recall20 = aggregate([r["initial_top20"] for r in answerable], 20)
    recall5 = aggregate([r["reranked_top5"] for r in answerable], 5)
    require(recall5 == rank_report["metrics"]["overall"]["reranked"]
            and recall20 == read_json(pool_path.with_name("recall_at_20.json"))["overall"], "Aggregate recall differs")
    rubric_hash = digest(DEFAULT_QA / "scoring_rubric.json")
    experiment = {}
    focus_variants = {}
    for name, (qa, retrieved, k) in RUNS.items():
        rows = read_by_id(qa / "answers_raw.jsonl")
        scores = read_by_id(qa / "scores_by_question.jsonl")
        labels = read_by_id(qa / "manual_review.jsonl")
        report = read_json(qa / "answer_eval_report.json")
        require(questions.keys() == rows.keys() == scores.keys() == labels.keys()
                and all(rows[q]["answer"] == scores[q]["answer"] and scores[q]["score"] == labels[q]["score"]
                        and digest_answer(rows[q]["answer"]) == labels[q]["answer_sha256"] for q in questions)
                and report["dataset_sha256"] == generation["dataset_sha256"]
                and report["rubric_sha256"] == rubric_hash == digest(qa / "scoring_rubric.json")
                and report["answers_sha256"] == digest(qa / "answers_raw.jsonl")
                and report["manual_review_sha256"] == digest(qa / "manual_review.jsonl"),
                f"{name}: QA input or review records differ")
        counts = [row["input_tokens"] for row in rows.values()]
        experiment[name] = {"qa_path": qa.as_posix(), "retrieval_path": retrieved.as_posix(), "top_k": k,
                            "inputs": {"min": min(counts), "mean": fmean(counts), "max": max(counts)}, "report": report}
        ranking = ({q: {"hits": originals[q]} for q in FOCUS} if retrieved == BASELINE
                   else ranks if retrieved == RERANK else read_by_id(retrieved / "reranked_candidates.jsonl"))
        focus_variants[name] = (rows, scores, ranking, k)

    cases = [{"id": case_id, "frozen_question": questions[case_id],
              "default_diagnosis": next(row for row in failures if row["id"] == case_id),
              "variants": case_trace(questions[case_id],
                                     {name: data for name, data in focus_variants.items()
                                      if name in {"vector_512_top5", "reranked_512_top5"}
                                      or case_id == "w16-071" or (case_id == "w16-034" and name == "reranked_512_top1")},
                                     manuals)}
             for case_id in FOCUS]
    summary = {
        "questions": len(failures), "answerable": len(answerable), "unanswerable": len(failures) - len(answerable),
        "strict_failures": sum(not row["strict_correct"] for row in failures),
        "strict_failures_answerable": sum(not row["strict_correct"] for row in answerable),
        "questions_by_flag": Counter(flag for row in failures for flag in row["flags"]),
        "audited_prompt_records": len(default_raw), "prompt_transfer_errors": len(issues),
        "candidate_pool_missing_evidence_items": sum(len(row["missing_from_pool_evidence_ids"]) for row in answerable),
        "rerank_top5_lost_evidence_items": sum(len(row["lost_after_rerank_evidence_ids"]) for row in answerable),
        "questions_with_both_retrieval_gaps": sum(bool(row["missing_from_pool_evidence_ids"]
                                                      and row["lost_after_rerank_evidence_ids"]) for row in answerable),
        "alternatively_supported_evidence_items": sum(len(row["alternatively_supported_evidence_ids"]) for row in answerable),
        "semantic_review_status": Counter(row["status"] for row in review.values()),
        "invalid_citation_references": sum(row["invalid_citation_count"] for row in failures),
        "valid_unsupported_citation_references": sum(row["valid_unsupported_citation_count"] for row in failures),
        "answerable_refusals_with_complete_gold": sum(row["pure_refusal"] and row["reranked_top5"]["recall_at_5"] == 1
                                                     for row in answerable),
        "no_citation": sum(row["no_citation"] for row in failures),
        "verified_ranked_candidate_pairs": sum(len(hits) for hits in originals.values()),
        "prompt_context_limit": limit, "models": models, "initial_recall_at_20": recall20, "reranked_recall_at_5": recall5,
    }
    args.out.mkdir(parents=True)
    write_json(args.out / "experiment_summary.json", experiment)
    write_json(args.out / "failure_summary.json", summary)
    write_jsonl(args.out / "failure_by_question.jsonl", failures)
    write_json(args.out / "case_traces.json", cases)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
