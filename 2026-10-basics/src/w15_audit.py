"""Audit provenance and FAISS row mappings across the three W15 index sizes."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote, urldefrag

from bs4 import BeautifulSoup
import faiss
import numpy as np

from w15_ingest import SOURCES, read_jsonl


def field(node, key):
    value = node.get(key)
    return value if isinstance(value, str) and value.strip() else ""


def load_corpus(corpus):
    source_rows = read_jsonl(corpus / "sources.jsonl")
    manual_rows = read_jsonl(corpus / "cleaned.jsonl")
    sources = {row["doc_id"]: row for row in source_rows}
    manuals = {row["doc_id"]: row for row in manual_rows}
    if sources.keys() != SOURCES.keys() or sources.keys() != manuals.keys():
        raise ValueError("Document IDs in the manifest, corpus, and ingestion configuration differ")
    if len(source_rows) != len(sources) or len(manual_rows) != len(manuals):
        raise ValueError("Duplicate document ID in the manifest or corpus")

    anchors = {}
    for doc_id, row in sources.items():
        raw = Path(row["raw_path"]).read_bytes()
        if (
            row["status"] not in {"cached", "downloaded"}
            or row["requested_url"] != SOURCES[doc_id]
            or row["source_url"] != manuals[doc_id]["source_url"]
            or row["bytes"] != len(raw)
            or row["sha256"] != hashlib.sha256(raw).hexdigest()
        ):
            raise ValueError(f"Source metadata or saved page disagrees for {doc_id}")
        soup = BeautifulSoup(raw, "lxml")
        anchors[doc_id] = {tag["id"] for tag in soup.find_all(id=True)}
        anchors[doc_id].update(tag["name"] for tag in soup.find_all("a", attrs={"name": True}))
    return sources, manuals, anchors


def audit_index(folder, size, sources, manuals, anchors, cleaned_hash):
    nodes = read_jsonl(folder / "nodes.jsonl")
    meta = json.loads((folder / "index_meta.json").read_text(encoding="utf-8"))
    index = faiss.read_index(str(folder / "index.faiss"))
    chunks = Counter(field(node, "chunk_id") for node in nodes)
    numbered = Counter()
    source_missing = source_invalid = id_anomalies = 0
    issues = []
    for vector_id, node in enumerate(nodes):
        doc_id, chunk_id, url, section, text = (
            field(node, key) for key in ("doc_id", "chunk_id", "source_url", "section", "text")
        )
        line_issues = []
        if not all((doc_id, chunk_id, url, section)):
            source_missing += 1
            line_issues.append("missing provenance field")

        try:
            page, anchor = urldefrag(url)
        except ValueError:
            page, anchor = "", ""
        source = sources.get(doc_id, {})
        match = re.fullmatch(rf"{re.escape(doc_id)}::(\d{{3,}})-(\d{{3,}})", chunk_id)
        section_number, chunk_number = map(int, match.groups()) if match else (0, 0)
        available_sections = manuals.get(doc_id, {}).get("sections", [])
        original = available_sections[section_number - 1] if 0 < section_number <= len(available_sections) else None
        if (
            not source or page != source["source_url"] or not original or not anchor
            or unquote(anchor) not in anchors.get(doc_id, set())
            or unquote(anchor) != original["anchor"] or section != original["section"]
            or not text
            or " ".join(text.split()) not in " ".join((original["heading"] + " " + original["text"]).split())
        ):
            source_invalid += 1
            line_issues.append("unresolved source or chapter")

        numbered[doc_id, section_number] += 1
        if (
            not match or not original or chunks[chunk_id] != 1
            or chunk_number != numbered[doc_id, section_number]
            or type(node.get("vector_id")) is not int or node["vector_id"] != vector_id
        ):
            id_anomalies += 1
            line_issues.append("chunk numbering or vector row mismatch")
        if line_issues:
            issues.append({"line": vector_id + 1, "chunk_id": chunk_id, "issues": line_issues})

    norm_error = None
    if index.ntotal:
        vectors = index.reconstruct_n(0, index.ntotal)
        norm_error = float(np.max(np.abs(np.linalg.norm(vectors, axis=1) - 1)))
    dimensions_ok = index.d == meta["dimensions"] == 1024
    counts_ok = index.ntotal == len(nodes) == meta["vectors"]
    documents = {field(node, "doc_id") for node in nodes}
    passed = (
        not issues and dimensions_ok and counts_ok and documents == sources.keys()
        and meta["embedding"] == "bge-m3" and meta["cleaned_sha256"] == cleaned_hash
        and meta["chunk_size"] == size and meta["chunk_overlap"] == 64
        and norm_error is not None and np.isfinite(norm_error) and norm_error < 1e-5
    )
    return {
        "chunk_size": size, "nodes": len(nodes), "vectors": index.ntotal, "dimensions": index.d,
        "documents": len(documents), "source_fields_missing": source_missing,
        "source_location_mismatches": source_invalid, "id_anomalies": id_anomalies,
        "max_abs_unit_norm_error": norm_error, "passed": bool(passed), "issues": issues,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sources, manuals, anchors = load_corpus(args.corpus)
    cleaned_hash = hashlib.sha256((args.corpus / "cleaned.jsonl").read_bytes()).hexdigest()
    report = {
        "sources": len(sources),
        "cleaned_sha256": cleaned_hash,
        "indexes": [
            audit_index(args.comparison / f"tokens_{size}", size, sources, manuals, anchors, cleaned_hash)
            for size in (256, 512, 1024)
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not all(row["passed"] for row in report["indexes"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
