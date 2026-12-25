"""Evaluate evidence Recall@5 from saved, unmodified W16 top-20 retrievals."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import fmean

from w15_ingest import read_jsonl, write_jsonl
from w16_check_eval import FORMAL_COUNTS, chunk_coverage, digest, index_chunks, locate, require, unique_by_doc_id


TOP_K = 5
CANDIDATE_COUNT = 20


def read_retrieval(question, hits_dir, indexed_nodes, index_process_id):
    case_id = question["id"]
    retrieved, = read_jsonl(hits_dir / f"hits_{case_id}.jsonl")
    require(retrieved["id"] == case_id and retrieved["question"] == question["question"],
            f"{case_id}: retrieval and frozen question differ")
    require(retrieved["index_process_id"] == index_process_id, f"{case_id}: retrieval used a different index")
    hits = retrieved["hits"]
    require([hit["rank"] for hit in hits] == list(range(1, CANDIDATE_COUNT + 1)),
            f"{case_id}: expected exactly {CANDIDATE_COUNT} hits in original rank order")
    require(len({hit["chunk_id"] for hit in hits}) == CANDIDATE_COUNT, f"{case_id}: duplicate retrieval chunk")
    require(all(math.isfinite(hit["score"]) for hit in hits)
            and all(a["score"] >= b["score"] for a, b in zip(hits, hits[1:])),
            f"{case_id}: invalid FAISS scores or rank order")
    for hit in hits:
        vector_id = hit["vector_id"]
        require(type(vector_id) is int and 0 <= vector_id < len(indexed_nodes), f"{case_id}: invalid vector ID")
        node = indexed_nodes[vector_id]
        require(all(hit.get(key) == value for key, value in node.items()),
                f"{case_id}: hit does not match indexed node {vector_id}")
    return hits


def score_question(question, hits, manuals, k):
    top_hits = hits[:k]
    groups = index_chunks(top_hits)
    rank_by_chunk_id = {hit["chunk_id"]: hit["rank"] for hit in top_hits}
    gold_by_id = {ev["evidence_id"]: ev for ev in question["gold_evidence"]}
    require(bool(gold_by_id) and len(gold_by_id) == len(question["gold_evidence"]),
            f"{question['id']}: missing or duplicate evidence ID")

    results = []
    for evidence_id, evidence in gold_by_id.items():
        locate(evidence, manuals)
        coverage = chunk_coverage(evidence, manuals, groups)
        key = (evidence["doc_id"], evidence["section"], evidence["source_url"])
        row = {
            "id": question["id"], "evidence_id": evidence_id,
            "doc_id": evidence["doc_id"], "section": evidence["section"], "source_url": evidence["source_url"],
            "gold_text": evidence["text"], "status": coverage["status"],
            "covered": coverage["status"] in {"intact", "split"},
            "supporting_chunks": [
                {"chunk_id": cid, "rank": rank_by_chunk_id[cid]} for cid in coverage["chunk_ids"]
            ],
            "same_section_candidates": [
                {"chunk_id": hit["chunk_id"], "rank": hit["rank"]} for hit in groups.get(key, [])
            ],
        }
        if "first_gap" in coverage:
            row["first_gap_offset"] = coverage["first_gap"]
            row["text_starting_at_gap"] = " ".join(evidence["text"].split())[coverage["first_gap"]:]
        results.append(row)

    covered_ids = {row["evidence_id"] for row in results if row["covered"]}
    return {
        "id": question["id"], "question": question["question"], "type": question["type"],
        "gold_count": len(gold_by_id), "covered_count": len(covered_ids), "covered_evidence_ids": sorted(covered_ids),
        f"recall_at_{k}": len(covered_ids) / len(gold_by_id),
        f"top_{k}_chunk_ids": [hit["chunk_id"] for hit in top_hits],
    }, results


def aggregate(question_rows, k):
    covered = sum(row["covered_count"] for row in question_rows)
    gold = sum(row["gold_count"] for row in question_rows)
    complete = sum(row["covered_count"] == row["gold_count"] for row in question_rows)
    zero = sum(row["covered_count"] == 0 for row in question_rows)
    return {
        "questions": len(question_rows), "covered_evidence": covered, "gold_evidence": gold,
        f"macro_recall_at_{k}": fmean(row[f"recall_at_{k}"] for row in question_rows),
        f"micro_recall_at_{k}": covered / gold,
        "complete_questions": complete, "partial_questions": len(question_rows) - complete - zero,
        "zero_recall_questions": zero,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("outputs/w16_eval/w16_eval_100.jsonl"))
    parser.add_argument("--quality-check", type=Path, default=Path("outputs/w16_eval/quality_check_100.json"))
    parser.add_argument("--index-dir", type=Path, default=Path("outputs/w15_chunk_comparison/tokens_512"))
    parser.add_argument("--chunk-size", type=int, choices=(256, 512, 1024), default=512)
    parser.add_argument("--hits-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--k", type=int, choices=(TOP_K, CANDIDATE_COUNT), default=TOP_K)
    args = parser.parse_args()

    expected = json.loads(args.quality_check.read_text(encoding="utf-8"))
    dataset_hash = digest(args.dataset)
    require(dataset_hash == expected["data_sha256"], "Dataset differs from the frozen W16 quality report")
    questions = read_jsonl(args.dataset)
    require(len({row["id"] for row in questions}) == len(questions) == 100
            and Counter(row["type"] for row in questions) == Counter(FORMAL_COUNTS), "Unexpected W16 dataset split")
    require({p.name for p in args.hits_dir.glob("hits_*.jsonl")} == {f"hits_{q['id']}.jsonl" for q in questions},
            "Saved retrieval files do not match the 100 frozen questions")

    index_meta = json.loads((args.index_dir / "index_meta.json").read_text(encoding="utf-8"))
    require(index_meta["embedding"] == "bge-m3" and index_meta["chunk_size"] == args.chunk_size,
            "Expected a W15 BGE-M3 index with the specified chunk size")
    cleaned_path = Path(index_meta["cleaned_path"])
    require(digest(cleaned_path) == index_meta["cleaned_sha256"] == expected["cleaned_sha256"],
            "Evidence source and index corpus differ")
    manuals = unique_by_doc_id(cleaned_path)
    nodes_path = args.index_dir / "nodes.jsonl"
    nodes = read_jsonl(nodes_path)
    require(len(nodes) == index_meta["vectors"]
            and [node["vector_id"] for node in nodes] == list(range(len(nodes))), "Invalid index node mapping")

    question_rows, evidence_rows, unanswerable = [], [], []
    for question in questions:
        hits = read_retrieval(question, args.hits_dir, nodes, index_meta["index_process_id"])
        if question["answerable"]:
            scored, item_evidence = score_question(question, hits, manuals, args.k)
            question_rows.append(scored)
            evidence_rows.extend(item_evidence)
        else:
            require(not question["gold_evidence"], f"{question['id']}: unanswerable case has gold evidence")
            unanswerable.append({
                "id": question["id"], "question": question["question"],
                "answerable": False, f"recall_at_{args.k}": None, "missing_information": question["missing_information"],
                f"top_{args.k}_chunk_ids": [hit["chunk_id"] for hit in hits[:args.k]],
            })
    require(len(question_rows) == 67 and len(unanswerable) == 33 and len(evidence_rows) == expected["gold_spans"],
            "Unexpected answerable question or gold evidence counts")
    require(len({row["evidence_id"] for row in evidence_rows}) == len(evidence_rows),
            "A gold evidence ID was reused by different questions")
    coverage_counts = Counter(row["status"] for row in evidence_rows)

    report = {
        "dataset": args.dataset.as_posix(), "data_sha256": dataset_hash,
        "index_dir": args.index_dir.as_posix(), "index_sha256": digest(args.index_dir / "index.faiss"),
        "nodes_sha256": digest(nodes_path), "embedding": index_meta["embedding"], "chunk_size": index_meta["chunk_size"],
        "retrieval_dir": args.hits_dir.as_posix(), "candidate_count_per_question": CANDIDATE_COUNT,
        "retrievals": len(questions), "scored_top_k": args.k,
        "overall": aggregate(question_rows, args.k),
        "by_type": {
            kind: aggregate([row for row in question_rows if row["type"] == kind], args.k)
            for kind in ("single_fact", "cross_paragraph")
        },
        "evidence_by_coverage": {status: coverage_counts[status] for status in ("intact", "split", "missing")},
        "unanswerable": {"questions": len(unanswerable), f"recall_at_{args.k}": None},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "recall_by_question.jsonl", question_rows)
    write_jsonl(args.out / "evidence_matches.jsonl", evidence_rows)
    write_jsonl(args.out / "unanswerable.jsonl", unanswerable)
    (args.out / f"recall_at_{args.k}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
