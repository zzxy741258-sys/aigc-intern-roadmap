"""Rerank the frozen W16 top-20 candidates with a local BGE cross-encoder."""

import argparse
import json
import math
from pathlib import Path
import time

from w15_ingest import read_jsonl, write_jsonl
from w16_check_eval import digest, require, unique_by_doc_id
from w16_eval_recall import CANDIDATE_COUNT, TOP_K, aggregate, read_retrieval, score_question


MODEL_ID = "BAAI/bge-reranker-v2-m3"


def rerank_question(question, hits, tokenizer, model, device, batch_size, max_length):
    import torch

    candidates = []
    with torch.inference_mode():
        for start in range(0, len(hits), batch_size):
            batch = hits[start:start + batch_size]
            pairs = [(question, hit["text"]) for hit in batch]
            inputs = tokenizer(
                [query for query, _ in pairs], [passage for _, passage in pairs],
                add_special_tokens=True, padding=True, truncation=False, return_tensors="pt",
            )
            lengths = inputs.attention_mask.sum(dim=1).tolist()
            if inputs.input_ids.shape[1] > max_length:
                raise ValueError(f"Untruncated question/passage pair exceeds {max_length} tokens: {lengths}")
            logits = model(**inputs.to(device), return_dict=True).logits
            require(tuple(logits.shape) == (len(batch), 1), "Expected one relevance logit per pair")
            scores = logits[:, 0].float().cpu().tolist()
            require(all(map(math.isfinite, scores)), "Non-finite reranker score")
            for hit, score, length in zip(batch, scores, lengths, strict=True):
                candidates.append({
                    **{key: value for key, value in hit.items() if key not in {"rank", "score"}},
                    "original_rank": hit["rank"], "original_vector_score": hit["score"],
                    "rerank_score": score, "pair_input_tokens": length, "truncated": False,
                })

    candidates.sort(key=lambda hit: (-hit["rerank_score"], hit["original_rank"]))
    for rank, hit in enumerate(candidates, start=1):
        hit["rank"] = rank
    return candidates


def deltas(old, new):
    fields = ("macro_recall_at_5", "micro_recall_at_5", "complete_questions")
    return {field: new[field] - old[field] for field in fields}


def compare_groups(before, after):
    groups = {}
    for kind in ("overall", "single_fact", "cross_paragraph"):
        old = before if kind == "overall" else [row for row in before if row["type"] == kind]
        new = after if kind == "overall" else [row for row in after if row["type"] == kind]
        if not old:
            continue
        original = aggregate(old, TOP_K)
        reranked = aggregate(new, TOP_K)
        groups[kind] = {"original": original, "reranked": reranked, "delta": deltas(original, reranked)}
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("outputs/w16_eval/w16_eval_100.jsonl"))
    parser.add_argument("--baseline", type=Path, default=Path("outputs/w16_eval/baseline_bge_m3_512"))
    parser.add_argument("--model", type=Path, default=Path("models/bge-reranker-v2-m3"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--id", help="rerank only this question for a smoke check")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1024,
                        help="maximum joint input length; fail instead of truncating")
    args = parser.parse_args()
    require(args.batch_size > 0 and args.max_length > 0, "Batch size and max length must be positive")
    require(not args.out.exists(), f"Output directory already exists: {args.out}")

    source_report = args.baseline / "recall_at_5.json"
    baseline = json.loads(source_report.read_text(encoding="utf-8"))
    dataset_hash = digest(args.dataset)
    require(dataset_hash == baseline["data_sha256"] and baseline["retrievals"] == 100
            and baseline["candidate_count_per_question"] == CANDIDATE_COUNT and baseline["scored_top_k"] == TOP_K,
            "Frozen dataset or candidate pool differs from the baseline")
    hits_dir = args.baseline / "hits_top20"
    require(Path(baseline["retrieval_dir"]).resolve() == hits_dir.resolve(), "Candidate directory differs from baseline")
    corpus_index = Path(baseline["index_dir"])
    meta = json.loads((corpus_index / "index_meta.json").read_text(encoding="utf-8"))
    cleaned_path = Path(meta["cleaned_path"])
    nodes_path = corpus_index / "nodes.jsonl"
    require(meta["embedding"] == baseline["embedding"] == "bge-m3"
            and meta["chunk_size"] == baseline["chunk_size"]
            and digest(corpus_index / "index.faiss") == baseline["index_sha256"]
            and digest(nodes_path) == baseline["nodes_sha256"]
            and digest(cleaned_path) == meta["cleaned_sha256"], "Frozen index or corpus disagrees")
    nodes = read_jsonl(nodes_path)
    require([node["vector_id"] for node in nodes] == list(range(meta["vectors"])), "Index node order disagrees")
    manuals = unique_by_doc_id(cleaned_path)
    frozen = read_jsonl(args.dataset)
    selected = [row for row in frozen if args.id is None or row["id"] == args.id]
    require(len({row["id"] for row in frozen}) == len(frozen) == 100
            and len(selected) == (1 if args.id else 100), "Unexpected question IDs")
    original_scores = {row["id"]: row for row in read_jsonl(args.baseline / "recall_by_question.jsonl")}
    require(original_scores.keys() == {row["id"] for row in frozen if row["answerable"]},
            "The baseline score IDs do not match the frozen answerable questions")

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from importlib.metadata import version

    revision_path = args.model / ".cache" / "huggingface" / "download" / "config.json.metadata"
    revision = revision_path.read_text(encoding="utf-8").splitlines()[0]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, dtype=dtype, local_files_only=True, weights_only=True
    ).to(device).eval()
    position_limit = model.config.max_position_embeddings - model.config.pad_token_id - 1
    require(model.config.model_type == "xlm-roberta" and model.config.num_labels == 1
            and args.max_length <= min(position_limit, tokenizer.model_max_length),
            "Unexpected reranker configuration or input limit")
    started = time.perf_counter()
    all_candidates, before, after, evidence_rows, unanswerable = [], [], [], [], []
    for position, case in enumerate(selected, 1):
        case_id = case["id"]
        hits = read_retrieval(case, hits_dir, nodes, meta["index_process_id"])
        ranked = rerank_question(case["question"], hits, tokenizer, model, device, args.batch_size, args.max_length)
        all_candidates.append({"id": case_id, "question": case["question"], "hits": ranked})
        if case["answerable"]:
            old = original_scores[case_id]
            scored, item_evidence = score_question(case, ranked, manuals, TOP_K)
            gained = set(scored["covered_evidence_ids"]) - set(old["covered_evidence_ids"])
            lost = set(old["covered_evidence_ids"]) - set(scored["covered_evidence_ids"])
            before.append(old)
            after.append({
                **scored, "original_recall_at_5": old["recall_at_5"],
                "recall_change": scored["recall_at_5"] - old["recall_at_5"],
                "gained_evidence_ids": sorted(gained), "lost_evidence_ids": sorted(lost),
            })
            evidence_rows.extend(item_evidence)
        else:
            require(not case["gold_evidence"], f"{case_id}: unanswerable case contains gold evidence")
            unanswerable.append({
                "id": case_id, "question": case["question"], "recall_at_5": None,
                "original_top_5": [hit["chunk_id"] for hit in hits[:TOP_K]],
                "reranked_top_5": [hit["chunk_id"] for hit in ranked[:TOP_K]],
            })
        if position % 10 == 0 or position == len(selected):
            print(f"Reranked {position}/{len(selected)} questions", flush=True)
    seconds = time.perf_counter() - started

    candidates = [hit for row in all_candidates for hit in row["hits"]]
    movements = {
        "improved": [row["id"] for row in after if row["recall_change"] > 0],
        "degraded": [row["id"] for row in after if row["recall_change"] < 0],
        "unchanged": [row["id"] for row in after if row["recall_change"] == 0],
    }
    report = {
        "dataset_sha256": dataset_hash, "baseline_report_sha256": digest(source_report),
        "chunk_size": meta["chunk_size"],
        "index_sha256": baseline["index_sha256"], "nodes_sha256": baseline["nodes_sha256"],
        "original_candidates": hits_dir.as_posix(), "candidate_count_per_question": CANDIDATE_COUNT,
        "scored_top_k": TOP_K, "model": MODEL_ID, "model_path": args.model.as_posix(), "revision": revision,
        "torch": str(torch.__version__), "transformers": version("transformers"),
        "device": device.type, "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "inference_dtype": str(model.dtype), "batch_size": args.batch_size,
        "pair_max_length": args.max_length, "native_tokenizer_limit": tokenizer.model_max_length,
        "native_position_limit": position_limit,
        "observed_longest_pair": max(hit["pair_input_tokens"] for hit in candidates),
        "truncated_pairs": sum(hit["truncated"] for hit in candidates),
        "scored_pairs": len(candidates), "questions": len(selected), "seconds_rerank_and_evaluate": seconds,
        "ranking": "raw relevance logit descending, original FAISS rank ascending for ties",
        "metrics": compare_groups(before, after),
        "movement_counts": {key: len(ids) for key, ids in movements.items()}, "movement_case_ids": movements,
        "unanswerable": {"questions": len(unanswerable), "recall_at_5": None},
    }
    args.out.mkdir(parents=True)
    write_jsonl(args.out / "reranked_candidates.jsonl", all_candidates)
    write_jsonl(args.out / "recall_by_question.jsonl", after)
    write_jsonl(args.out / "evidence_matches.jsonl", evidence_rows)
    write_jsonl(args.out / "unanswerable.jsonl", unanswerable)
    (args.out / "rerank_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
