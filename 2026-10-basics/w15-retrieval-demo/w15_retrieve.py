"""Build, persist, and query a small lexical index in separate commands."""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TERM_PATTERN = re.compile(r"--[a-z][a-z0-9-]*|[a-z][a-z0-9_.-]*|[\u4e00-\u9fff]+")


def count_terms(text):
    """Keep command names intact and split Chinese text into character pairs."""
    terms = Counter()
    for word in TERM_PATTERN.findall(text.lower()):
        if "\u4e00" <= word[0] <= "\u9fff":
            terms.update(word[i : i + 2] for i in range(len(word) - 1))
        else:
            terms[word] += 1
    return terms


def unit_vector(counts, idf):
    weights = {term: count * idf[term] for term, count in counts.items() if term in idf}
    length = math.sqrt(sum(weight**2 for weight in weights.values()))
    if length == 0:
        return {}
    return {term: weight / length for term, weight in weights.items()}


def build_index(documents):
    chunks = []
    for document in documents:
        for section in document["sections"]:
            chunks.append(
                {
                    "doc_id": document["doc_id"],
                    "chunk_id": f"{document['doc_id']}#{section['id']}",
                    "section": section["section"],
                    "source_url": section["source_url"],
                    "text": section["text"],
                }
            )

    ids = {chunk["chunk_id"] for chunk in chunks}
    if not chunks or len(ids) != len(chunks):
        raise ValueError("语料需要至少一个片段，且片段编号须唯一。")

    term_counts = [count_terms(chunk["text"]) for chunk in chunks]
    document_frequency = Counter()
    for counts in term_counts:
        document_frequency.update(counts.keys())
    idf = {
        term: 1 + math.log((len(chunks) + 1) / (frequency + 1))
        for term, frequency in document_frequency.items()
    }
    for chunk, counts in zip(chunks, term_counts, strict=True):
        chunk["vector"] = unit_vector(counts, idf)

    return {"idf": idf, "chunks": chunks}


def retrieve(index, question, top_k):
    question_vector = unit_vector(count_terms(question), index["idf"])
    ranked = []
    for chunk in index["chunks"]:
        matches = question_vector.keys() & chunk["vector"].keys()
        score = sum(question_vector[term] * chunk["vector"][term] for term in sorted(matches))
        if score > 0:
            ranked.append((score, chunk, sorted(matches)))
    ranked.sort(key=lambda record: (-record[0], record[1]["chunk_id"]))

    return [
        {
            **{key: value for key, value in chunk.items() if key != "vector"},
            "score": round(score, 6),
            "matched_terms": matches,
        }
        for score, chunk, matches in ranked[:top_k]
    ]


def make_prompt(question, hits):
    snippets = "\n\n".join(
        f"[{hit['chunk_id']}]\n{hit['section']}\n{hit['text']}" for hit in hits
    )
    return (
        "请仅依据以下资料回答问题。引用支持答案的片段编号。"
        "如果片段不足以支持答案，请回答“当前资料不足以回答”。\n\n"
        f"问题：{question}\n\n资料片段：\n{snippets or '（没有检索到片段）'}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "search"))
    parser.add_argument("--documents", type=Path, default=ROOT / "documents.json")
    parser.add_argument("--index", type=Path, default=ROOT / "index.json")
    parser.add_argument("--questions", type=Path, default=ROOT / "questions.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "retrievals.jsonl")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    if args.command == "build":
        documents = json.loads(args.documents.read_text(encoding="utf-8"))
        index = build_index(documents)
        args.index.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"文档 {len(documents)} 份，片段 {len(index['chunks'])} 个，已保存索引。")
        return

    if args.top_k < 1:
        parser.error("--top-k 必须至少为 1")
    index = json.loads(args.index.read_text(encoding="utf-8"))
    rows = []
    for line in args.questions.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        question = entry["question"]
        hits = retrieve(index, question, args.top_k)
        rows.append(
            {
                "id": entry["id"],
                "question": question,
                "retrieved": hits,
                "generation_prompt": make_prompt(question, hits),
            }
        )
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(f"已从索引重载 {len(index['chunks'])} 个片段，检索 {len(rows)} 道问题。")


if __name__ == "__main__":
    main()
