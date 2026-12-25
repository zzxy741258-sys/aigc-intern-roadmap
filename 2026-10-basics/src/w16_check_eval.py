"""Check W16 evaluation records against the saved W15 document corpus."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from w15_ingest import clean_page, read_jsonl


TYPES = ("single_fact", "cross_paragraph", "unanswerable")
FORMAL_COUNTS = {"single_fact": 34, "cross_paragraph": 33, "unanswerable": 33}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def normalize_question(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unique_by_doc_id(path):
    rows = read_jsonl(path)
    by_id = {row["doc_id"]: row for row in rows}
    require(len(rows) == len(by_id), f"Duplicate doc_id in {path}")
    return by_id


def locate(evidence, manuals):
    doc_id, section, url, text = (evidence.get(key) for key in ("doc_id", "section", "source_url", "text"))
    require(all(map(nonempty, (doc_id, section, url, text))), "Evidence fields must be nonempty strings")
    require(doc_id in manuals, f"Unknown evidence document: {doc_id}")
    manual = manuals[doc_id]
    candidates = []
    for original in manual["sections"]:
        anchor = original["anchor"]
        official_url = manual["source_url"] + (f"#{anchor}" if anchor else "")
        if original["section"] == section and official_url == url and original["text"].count(text) == 1:
            candidates.append(original["text"])
    require(len(candidates) == 1, f"Evidence must match one exact span in {url}: {text[:80]}")
    body = candidates[0]
    offset = body.index(text)
    first = body.count("\n\n", 0, offset) + 1
    last = body.count("\n\n", 0, offset + len(text)) + 1
    return {"doc_id": doc_id, "source_url": url, "paragraphs": list(range(first, last + 1))}


def check_item(item, manuals, corpus_text):
    case_id = item["id"]
    kind = item["type"]
    require(kind in TYPES and type(item["answerable"]) is bool, f"{case_id}: invalid type or answerable")
    require(item["answerable"] == (kind != "unanswerable"), f"{case_id}: type and answerable disagree")
    require(nonempty(item["question"]) and nonempty(item["reference_answer"]), f"{case_id}: missing text")
    gold = item["gold_evidence"]
    require(isinstance(gold, list), f"{case_id}: gold_evidence must be a list")
    locations = [locate(evidence, manuals) for evidence in gold]
    check = {"id": case_id, "type": kind, "gold_locations": locations}
    if kind == "single_fact":
        require(len(locations) == 1 and len(locations[0]["paragraphs"]) == 1,
                f"{case_id}: single fact must come from one paragraph")
    elif kind == "cross_paragraph":
        require(len(locations) >= 2, f"{case_id}: need at least two required evidence items")
        occupied_paragraphs = set()
        for evidence, location in zip(gold, locations, strict=True):
            require(nonempty(evidence.get("supports")) and nonempty(evidence.get("missing_if_alone"))
                    and evidence.get("alone_sufficient") is False, f"{case_id}: missing isolation review")
            paragraphs = {(location["source_url"], n) for n in location["paragraphs"]}
            require(not occupied_paragraphs.intersection(paragraphs),
                    f"{case_id}: cross-paragraph evidence overlaps within a paragraph")
            occupied_paragraphs.update(paragraphs)
        require(len({evidence["supports"] for evidence in gold}) == len(gold),
                f"{case_id}: necessary answers must be distinct")
        check["isolated_evidence_items"] = len(gold)
    else:
        require(not gold, f"{case_id}: unanswerable questions must have empty gold_evidence")
        require(nonempty(item.get("corpus_scope")) and nonempty(item.get("missing_information")),
                f"{case_id}: missing corpus boundary or required information")
        probes = item.get("absence_probes", [])
        for probe in probes:
            require(nonempty(probe) and probe.casefold() not in corpus_text,
                    f"{case_id}: expected absent term found in corpus: {probe}")
        check["absent_literal_probes"] = probes
        check["related_locations"] = [locate(evidence, manuals) for evidence in item.get("related_evidence", [])]
    return check


def index_chunks(nodes):
    groups = {}
    for node in nodes:
        key = (node["doc_id"], node["section"], node["source_url"])
        groups.setdefault(key, []).append(node)
    return groups


def chunk_coverage(evidence, manuals, groups):
    key = (evidence["doc_id"], evidence["section"], evidence["source_url"])
    manual = manuals[key[0]]
    original, = [
        section for section in manual["sections"]
        if section["section"] == key[1] and manual["source_url"] + "#" + section["anchor"] == key[2]
        and evidence["text"] in section["text"]
    ]
    chapter = " ".join((original["heading"] + "\n\n" + original["text"]).split())
    span = " ".join(evidence["text"].split())
    begin = chapter.index(span)
    end = begin + len(span)
    nodes = groups.get(key, [])
    intact = [node["chunk_id"] for node in nodes if span in " ".join(node["text"].split())]
    if intact:
        return {"status": "intact", "chunk_ids": intact}
    ranges = []
    for node in nodes:
        text = " ".join(node["text"].split())
        for match in re.finditer(re.escape(text), chapter):
            ranges.append((match.start(), match.end(), node["chunk_id"]))

    # Walk the original source text, accepting overlap but never skipping omitted content.
    cursor, supporting_chunks = begin, []
    while cursor < end:
        if chapter[cursor].isspace():
            cursor += 1
            continue
        covering = [part for part in ranges if part[0] <= cursor < part[1]]
        if not covering:
            return {"status": "missing", "chunk_ids": supporting_chunks, "first_gap": cursor - begin}
        _, cursor, chunk_id = max(covering, key=lambda part: part[1])
        supporting_chunks.append(chunk_id)
    return {"status": "split", "chunk_ids": supporting_chunks}


def check_formal(rows, counts, pilot_path, regression_path, w15_path):
    require(counts == Counter(FORMAL_COUNTS), "Expected 34 single, 33 cross, and 33 unanswerable")
    require([item["id"] for item in rows] == [f"w16-{i:03d}" for i in range(1, 101)],
            "Formal evaluation IDs must run from w16-001 to w16-100")
    pilot = read_jsonl(pilot_path)
    require(len(pilot) == 12, "Expected 12 pilot items")
    for old, new in zip(pilot, rows[:12], strict=True):
        for key, value in old.items():
            if key == "gold_evidence":
                actual = [{k: v for k, v in evidence.items() if k != "evidence_id"} for evidence in new[key]]
            else:
                actual = new[key]
            require(actual == value, f"Pilot case {old['id']} changed field {key}")
    require(regression_path.read_bytes() == w15_path.read_bytes(),
            "The separately saved W15 regression set differs from the original")
    regression = read_jsonl(regression_path)
    require(len(regression) == 5, "Expected all five original W15 regression items")
    require(not {item["id"] for item in rows}.intersection(row["id"] for row in regression),
            "W15 regression ID appears in formal W16")
    for item in rows:
        case_id = item["id"]
        if not item["answerable"]:
            require(bool(item.get("related_evidence")), f"{case_id}: missing related evidence")
        for i, ev in enumerate(item["gold_evidence"], 1):
            require(ev.get("evidence_id") == f"{case_id}-e{i}", f"{case_id}: inconsistent evidence_id")
    return {
        "pilot_preserved": len(pilot), "pilot_sha256": digest(pilot_path),
        "regression_items": len(regression), "regression_sha256": digest(regression_path),
        "question_duplicates_or_w15_overlap": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("outputs/w16_eval/w16_eval_12.jsonl"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("outputs/w15_offline_512/corpus"))
    parser.add_argument("--w15-questions", type=Path, default=Path("w15-retrieval-demo/questions.jsonl"))
    parser.add_argument("--report", type=Path)
    size_group = parser.add_mutually_exclusive_group()
    size_group.add_argument("--pilot", action="store_true", help="also require four cases of each type")
    size_group.add_argument("--formal", action="store_true", help="check the frozen 100-case split and W15 regression set")
    parser.add_argument("--pilot-data", type=Path, default=Path("outputs/w16_eval/w16_eval_12.jsonl"))
    parser.add_argument("--regression", type=Path, default=Path("outputs/w16_eval/w15_regression_5.jsonl"))
    parser.add_argument("--comparison-dir", type=Path, help="check source-span coverage against W15 indexes")
    parser.add_argument("--verify-raw", action="store_true", help="reparse the saved HTML for cited documents")
    args = parser.parse_args()

    cleaned_path = args.corpus_dir / "cleaned.jsonl"
    manuals = unique_by_doc_id(cleaned_path)
    sources = unique_by_doc_id(args.corpus_dir / "sources.jsonl")
    require(len(manuals) == 30 and sources.keys() == manuals.keys(), "Expected the W15 set of 30 source documents")
    require(all(row["source_url"] == manuals[doc_id]["source_url"] for doc_id, row in sources.items()),
            "Cleaned sources do not match the source manifest")
    corpus_text = "\n\n".join(section["text"] for manual in manuals.values()
                             for section in manual["sections"]).casefold()
    rows = read_jsonl(args.dataset)
    counts = Counter(item["type"] for item in rows)
    require(bool(rows), "Empty evaluation dataset")
    require(not args.pilot or counts == Counter(dict.fromkeys(TYPES, 4)), "Pilot must contain four cases of each type")
    require(len({item["id"] for item in rows}) == len(rows), "Duplicate evaluation ID")
    old_questions = {normalize_question(item["question"]) for item in read_jsonl(args.w15_questions)}
    new_questions = {normalize_question(item["question"]) for item in rows}
    require(len(new_questions) == len(rows) and not old_questions.intersection(new_questions),
            "Duplicate question within W16 or with W15")
    checks = [check_item(item, manuals, corpus_text) for item in rows]
    formal = check_formal(rows, counts, args.pilot_data, args.regression, args.w15_questions) if args.formal else {}
    raw_verified = []
    if args.verify_raw:
        cited = {location["doc_id"] for check in checks
                 for field in ("gold_locations", "related_locations") for location in check.get(field, [])}
        for doc_id in sorted(cited):
            row = sources[doc_id]
            raw = Path(row["raw_path"]).read_bytes()
            require(hashlib.sha256(raw).hexdigest() == row["sha256"], f"{doc_id}: raw snapshot checksum mismatch")
            require(clean_page(row)["sections"] == manuals[doc_id]["sections"],
                    f"{doc_id}: cleaning the saved HTML did not reproduce the cached text")
            raw_verified.append(doc_id)
    coverage = {}
    if args.comparison_dir:
        corpus_hash = digest(cleaned_path)
        for size in (256, 512, 1024):
            directory = args.comparison_dir / f"tokens_{size}"
            meta = json.loads((directory / "index_meta.json").read_text(encoding="utf-8"))
            require(meta["chunk_size"] == size and meta["cleaned_sha256"] == corpus_hash,
                    f"Chunk size {size}: index is unrelated to the evaluation corpus")
            groups = index_chunks(read_jsonl(directory / "nodes.jsonl"))
            by_evidence = {
                ev.get("evidence_id", f'{item["id"]}-e{i}'): chunk_coverage(ev, manuals, groups)
                for item in rows for i, ev in enumerate(item["gold_evidence"], 1)
            }
            statuses = Counter(result["status"] for result in by_evidence.values())
            multi_chunk_cases = []
            for item in rows:
                if item["type"] != "cross_paragraph":
                    continue
                results = [by_evidence[ev.get("evidence_id", f'{item["id"]}-e{i}')]
                           for i, ev in enumerate(item["gold_evidence"], 1)]
                intact_ids = [set(result["chunk_ids"]) if result["status"] == "intact" else set()
                              for result in results]
                if not set.intersection(*intact_ids):
                    multi_chunk_cases.append(item["id"])
            coverage[str(size)] = {
                "intact": statuses["intact"], "split": statuses["split"], "missing": statuses["missing"],
                "split_details": {key: value["chunk_ids"] for key, value in by_evidence.items()
                                  if value["status"] == "split"},
                "missing_details": {key: value for key, value in by_evidence.items()
                                    if value["status"] == "missing"},
                "cross_questions_no_single_chunk_with_all_evidence": multi_chunk_cases,
            }
    report = {
        **formal,
        "data_path": args.dataset.as_posix(), "data_sha256": digest(args.dataset),
        "documents": len(manuals), "sections": sum(len(manual["sections"]) for manual in manuals.values()),
        "cleaned_sha256": digest(cleaned_path),
        "items": len(rows), "type_counts": dict(counts),
        "cross_cases_isolation_reviewed": sum(check["type"] == "cross_paragraph" for check in checks),
        "individual_cross_evidence_checks": sum(check.get("isolated_evidence_items", 0) for check in checks),
        "gold_spans": sum(len(check["gold_locations"]) for check in checks),
        "raw_documents_reparsed": raw_verified, "chunk_coverage": coverage, "checks": checks,
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "checks"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
