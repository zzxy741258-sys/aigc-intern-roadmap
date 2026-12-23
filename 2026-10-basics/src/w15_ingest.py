"""Fetch official manuals, then build and query local vector indexes."""

import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urldefrag


GIT_MANUALS = (
    "merge-base", "rev-parse", "log", "status", "diff", "add", "commit", "branch",
    "switch", "restore", "merge", "rebase", "fetch", "push", "worktree",
)
PYTHON_MANUALS = (
    "json", "pathlib", "argparse", "subprocess", "tempfile", "shlex", "shutil",
    "glob", "fnmatch", "csv", "hashlib", "io", "venv", "contextlib", "textwrap",
)
SOURCES = {
    **{f"git-{name}": f"https://git-scm.com/docs/git-{name}" for name in GIT_MANUALS},
    **{f"python-{name}": f"https://docs.python.org/3.12/library/{name}.html" for name in PYTHON_MANUALS},
}
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
EMBEDDING_PROFILES = {
    "e5": {"passage": "passage: ", "query": "query: ", "pooling": "mean"},
    "bge-m3": {"passage": "", "query": "", "pooling": "cls"},
}
HEADINGS = {f"h{level}" for level in range(1, 7)}
PARAGRAPHS = {"p", "div", "section", "dl", "dt", "dd", "li", "tr", "blockquote"}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def fetch(args):
    import requests

    raw_dir = args.out / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "sources.jsonl"
    previous = {row["doc_id"]: row for row in read_jsonl(manifest)} if manifest.exists() else {}
    doc_ids = ["git-merge-base"] if args.scope == "sample" else list(SOURCES)
    rows = []
    with requests.Session() as session:
        session.trust_env = not args.direct
        session.headers["User-Agent"] = "W15-Official-Manuals/1.0 (local learning project)"
        for doc_id in doc_ids:
            url = SOURCES[doc_id]
            path = raw_dir / f"{doc_id}.html"
            row = {"doc_id": doc_id, "requested_url": url, "raw_path": path.as_posix()}
            saved = previous.get(doc_id, {})
            if path.is_file() and saved.get("status") in {"downloaded", "cached"}:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest == saved.get("sha256"):
                    rows.append({**saved, "status": "cached"})
                    continue
            try:
                with session.get(url, timeout=(8, 30)) as response:
                    response.raise_for_status()
                    if "text/html" not in response.headers.get("Content-Type", ""):
                        raise ValueError("response is not HTML")
                    path.write_bytes(response.content)
                    row.update(
                        status="downloaded",
                        source_url=urldefrag(response.url).url,
                        fetched_at=datetime.now(timezone.utc).isoformat(),
                        bytes=len(response.content),
                        sha256=hashlib.sha256(response.content).hexdigest(),
                    )
            except (requests.RequestException, ValueError) as exc:
                row.update(status="error", error=str(exc))
            print(f"{doc_id}: {row['status']}", flush=True)
            rows.append(row)
    write_jsonl(manifest, rows)
    loaded = sum(row["status"] != "error" for row in rows)
    print(f"Saved {loaded}/{len(rows)} pages to {manifest}", flush=True)
    return loaded == len(rows)


def text_events(tag):
    from bs4 import Comment, NavigableString

    if isinstance(tag, Comment):
        return
    if isinstance(tag, NavigableString):
        yield "text", re.sub(r"\s+", " ", str(tag)).replace("\u200b", "")
        return
    if tag.name in HEADINGS:
        yield "heading", tag
        return
    if tag.name == "pre":
        yield "text", "\n\n" + tag.get_text().strip("\n") + "\n\n"
        return
    if tag.name in PARAGRAPHS:
        yield "text", "\n\n"
    if tag.name == "br":
        yield "text", "\n"
    for child in tag.children:
        yield from text_events(child)
    if tag.name in PARAGRAPHS:
        yield "text", "\n\n"
    if tag.name in {"td", "th"}:
        yield "text", " | "


def clean_page(source):
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(Path(source["raw_path"]).read_bytes(), "lxml")
    is_git = source["doc_id"].startswith("git-")
    selector = "#main" if is_git else ".body[role=main], [role=main] .body"
    root = soup.select_one(selector)
    if root is None:
        raise ValueError(f"{source['doc_id']}: missing {selector}")
    title = soup.title.get_text(" ", strip=True)
    excluded = (
        "页头、站点搜索、侧栏和页内目录、语言和版本选择、页脚"
        if is_git else "页头导航、面包屑、搜索、侧栏目录、前后页链接、页脚"
    )
    decoration = "script, style, noscript, a.headerlink, a.anchor, .copybutton"
    removed = root.select(decoration)
    for tag in removed:
        tag.decompose()
    if is_git:
        # The last unlinked heading is the floating navigation label.
        for tag in root.select(":scope > h3:not([id])"):
            if tag.get_text(strip=True) == source["doc_id"].removeprefix("git-"):
                tag.decompose()

    headings, sections, heading_path, parts = [], [], [], []

    def finish_section():
        text = re.sub(r"\n(?:[ \t]*\n)+", "\n\n", "".join(parts)).strip()
        if text:
            heading, anchor, _ = heading_path[-1] if heading_path else (title, "", 0)
            section = " / ".join(item[0] for item in heading_path) or title
            sections.append({"heading": heading, "section": section, "anchor": anchor, "text": text})
        parts.clear()

    for kind, value in text_events(root):
        if kind == "text":
            parts.append(value)
            continue
        finish_section()
        heading = value.get_text(" ", strip=True)
        level = int(value.name[1])
        anchor = value.get("id") or (
            value.parent.get("id", "") if value.parent.name == "section" else ""
        )
        while heading_path and heading_path[-1][2] >= level:
            heading_path.pop()
        heading_path.append((heading, anchor, level))
        headings.append({"heading": heading, "anchor": anchor})
    finish_section()
    if not headings or not sections:
        raise ValueError(f"{source['doc_id']}: empty manual after cleaning")
    return {
        "doc_id": source["doc_id"], "source_url": source["source_url"], "title": title,
        "selector": selector, "excluded_outside_root": excluded, "inside_root_rules": decoration,
        "inside_root_removed_count": len(removed), "headings": headings, "sections": sections,
    }


def prepare(args):
    from llama_index.core import Document
    from llama_index.core.node_parser import SentenceSplitter
    from transformers import AutoTokenizer

    args.out.mkdir(parents=True, exist_ok=True)
    if args.cleaned:
        cleaned_path = args.cleaned
        manuals = read_jsonl(cleaned_path)
    else:
        sources = read_jsonl(args.out / "sources.jsonl")
        manuals = [clean_page(row) for row in sources if row["status"] != "error"]
        cleaned_path = args.out / "cleaned.jsonl"
        write_jsonl(cleaned_path, manuals)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if not CHUNK_OVERLAP < args.chunk_size <= tokenizer.model_max_length:
        raise ValueError(f"Chunk size must be larger than {CHUNK_OVERLAP} and at most {tokenizer.model_max_length}")

    def token_ids(text):
        return tokenizer.encode(text, add_special_tokens=False, verbose=False)

    splitter = SentenceSplitter(chunk_size=args.chunk_size, chunk_overlap=CHUNK_OVERLAP, tokenizer=token_ids)
    prefix = EMBEDDING_PROFILES[args.embedding]["passage"]
    passage_budget = f"{tokenizer.bos_token}{prefix.rstrip()}{tokenizer.eos_token}"
    rows = []
    for manual in manuals:
        for section_idx, section in enumerate(manual["sections"], start=1):
            text = f"{section['heading']}\n\n{section['text']}"
            # Count the prefix and special tokens against the split budget.
            document = Document(
                text=text, metadata={"budget": passage_budget}, metadata_template="{value}"
            )
            while True:
                chunks = splitter.get_nodes_from_documents([document])
                lengths = [
                    len(tokenizer.encode(prefix + node.text, add_special_tokens=True, truncation=False, verbose=False))
                    for node in chunks
                ]
                overflow = max(lengths) - args.chunk_size
                if overflow <= 0:
                    break
                # SentenceSplitter estimates each fragment's length before joining it.
                document.metadata["budget"] += tokenizer.pad_token * overflow
            url = manual["source_url"]
            for chunk_idx, (node, length) in enumerate(zip(chunks, lengths, strict=True), start=1):
                chunk = node.text
                rows.append({
                    "vector_id": len(rows),
                    "doc_id": manual["doc_id"],
                    "chunk_id": f"{manual['doc_id']}::{section_idx:03d}-{chunk_idx:03d}",
                    "section": section["section"],
                    "source_url": url + (f"#{section['anchor']}" if section["anchor"] else ""),
                    "text_tokens": len(token_ids(chunk)),
                    "embedding_tokens": length,
                    "text": chunk,
                })
    if not rows:
        raise ValueError("No chunks to index")
    write_jsonl(args.out / "nodes.jsonl", rows)
    settings = {
        "chunk_size": args.chunk_size, "chunk_overlap": CHUNK_OVERLAP, "embedding": args.embedding,
        "model_path": args.model.as_posix(), "cleaned_path": cleaned_path.as_posix(),
        "cleaned_sha256": hashlib.sha256(cleaned_path.read_bytes()).hexdigest(),
    }
    (args.out / "prepare_meta.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(rows)} chunks from {len(manuals)} documents", flush=True)


def embed(texts, model_path, embedding, kind, chunk_size):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    profile = EMBEDDING_PROFILES[embedding]
    prefix = profile[kind]
    dtype = torch.float16 if embedding == "bge-m3" and device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(
        model_path, local_files_only=True, dtype=dtype, weights_only=True
    ).to(device).eval()
    position_limit = model.config.max_position_embeddings
    if model.config.model_type == "xlm-roberta":
        # XLM-R starts position IDs above the padding ID.
        position_limit -= model.config.pad_token_id + 1
    capacity = min(tokenizer.model_max_length, position_limit)
    if chunk_size > capacity:
        raise ValueError(f"Chunk size {chunk_size} exceeds model capacity {capacity}")
    batches = []
    lengths = []
    max_padded_length = 0
    with torch.inference_mode():
        for start in range(0, len(texts), 8):
            batch = [prefix + text for text in texts[start:start + 8]]
            inputs = tokenizer(
                batch, add_special_tokens=True, truncation=False, padding=True, return_tensors="pt"
            )
            padded_length = inputs.input_ids.shape[1]
            if padded_length > chunk_size:
                raise ValueError(f"Embedding input has {padded_length} tokens; limit is {chunk_size}")
            lengths.extend(inputs.attention_mask.sum(dim=1).tolist())
            max_padded_length = max(max_padded_length, padded_length)
            inputs = inputs.to(device)
            hidden = model(**inputs).last_hidden_state.float()
            if profile["pooling"] == "cls":
                pooled = hidden[:, 0]
            else:
                mask = inputs.attention_mask.unsqueeze(-1)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            batches.append(torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy())
    vectors = np.ascontiguousarray(np.concatenate(batches), dtype=np.float32)
    if not np.isfinite(vectors).all():
        raise ValueError("Non-finite embedding detected")
    stats = {
        "embedding_device": device, "embedding_dtype": str(dtype), "model_capacity": capacity,
        "max_encoded_tokens": max(lengths), "max_padded_tokens": max_padded_length,
        "encoded_over_512": sum(length > 512 for length in lengths),
    }
    return vectors, lengths, stats


def build_index(args):
    import faiss

    nodes = read_jsonl(args.out / "nodes.jsonl")
    prepare_path = args.out / "prepare_meta.json"
    settings = json.loads(prepare_path.read_text(encoding="utf-8")) if prepare_path.is_file() else {
        "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP, "embedding": "e5",
        "model_path": args.model.as_posix(),
    }
    if args.model.resolve() != Path(settings["model_path"]).resolve():
        raise ValueError("Index model does not match the tokenizer used for cutting")
    if [node["vector_id"] for node in nodes] != list(range(len(nodes))):
        raise ValueError("Node order does not match vector IDs")
    vectors, lengths, stats = embed(
        [node["text"] for node in nodes], args.model, settings["embedding"], "passage", settings["chunk_size"]
    )
    if lengths != [node["embedding_tokens"] for node in nodes]:
        raise ValueError("Actual input lengths differ from the cut-time token counts")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(args.out / "index.faiss"))
    meta = {
        **settings, **stats,
        "documents": len({node["doc_id"] for node in nodes}), "vectors": index.ntotal,
        "dimensions": index.d, "distance": "cosine via normalized inner product",
        "input_format": EMBEDDING_PROFILES[settings["embedding"]],
        "token_count": "local embedding tokenizer; includes configured prefix and special tokens",
        "packages": {name: version(name) for name in ("llama-index-core", "faiss-cpu", "transformers")},
        "index_process_id": os.getpid(),
    }
    (args.out / "index_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Indexed {index.ntotal} vectors x {index.d} dimensions; {stats}", flush=True)


def search(args):
    import faiss

    meta = json.loads((args.out / "index_meta.json").read_text(encoding="utf-8"))
    index = faiss.read_index(str(args.out / "index.faiss"))
    nodes = {node["vector_id"]: node for node in read_jsonl(args.out / "nodes.jsonl")}
    if index.ntotal != meta["vectors"] or set(nodes) != set(range(index.ntotal)):
        raise ValueError("Index and node mapping disagree")
    cases = [row for row in read_jsonl(args.questions) if args.all or row["id"] == args.id]
    case_ids = {row["id"] for row in cases}
    if not cases or len(case_ids) != len(cases) or args.top_k < 1:
        raise ValueError("Expected unique matching question IDs and a positive top-k")
    if args.full_rank_id and args.full_rank_id not in case_ids:
        raise ValueError(f"Full ranking question {args.full_rank_id} was not selected")
    vectors, lengths, stats = embed(
        [row["question"] for row in cases], Path(meta["model_path"]),
        meta.get("embedding", "e5"), "query", meta["chunk_size"],
    )
    result_dir = args.result_dir or args.out
    result_dir.mkdir(parents=True, exist_ok=True)
    print(f"Reloaded {index.ntotal} vectors", flush=True)
    for offset, (case, length) in enumerate(zip(cases, lengths, strict=True)):
        case_id = case["id"]
        full_ranking = case_id == args.full_rank_id
        top_k = min(args.top_k, index.ntotal)
        scores, ids = index.search(vectors[offset:offset + 1], index.ntotal if full_ranking else top_k)
        ranking = [
            {"rank": rank, "score": float(score), "vector_id": int(vector_id)}
            for rank, (score, vector_id) in enumerate(zip(scores[0], ids[0], strict=True), start=1)
        ]
        hits = [{**row, **nodes[row["vector_id"]]} for row in ranking[:top_k]]
        result = {
            "id": case_id, "question": case["question"], "search_process_id": os.getpid(),
            "index_process_id": meta["index_process_id"], "embedding_device": stats["embedding_device"],
            "query_input_tokens": length, "hits": hits,
        }
        path = result_dir / f"hits_{case_id}.jsonl"
        write_jsonl(path, [result])
        if full_ranking:
            write_jsonl(result_dir / f"ranking_{case_id}.jsonl", [
                {**row, "chunk_id": nodes[row["vector_id"]]["chunk_id"]} for row in ranking
            ])
        print(f"Saved {len(hits)} hits to {path}", flush=True)
        for hit in hits:
            print(f"{hit['rank']}  {hit['score']:.6f}  {hit['chunk_id']}  {hit['section']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch_parser = commands.add_parser("fetch")
    fetch_parser.add_argument("--scope", choices=("sample", "corpus"), required=True)
    fetch_parser.add_argument("--direct", action="store_true", help="use a direct HTTPS connection")
    prepare_parser = commands.add_parser("prepare")
    index_parser = commands.add_parser("index")
    search_parser = commands.add_parser("search")
    for command in (fetch_parser, prepare_parser, index_parser, search_parser):
        command.add_argument("--out", type=Path, required=True)
    for command in (prepare_parser, index_parser):
        command.add_argument("--model", type=Path, required=True)
    prepare_parser.add_argument("--cleaned", type=Path, help="reuse an existing cleaned.jsonl")
    prepare_parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    prepare_parser.add_argument("--embedding", choices=EMBEDDING_PROFILES, default="e5")
    search_parser.add_argument("--questions", type=Path, default=Path("w15-retrieval-demo/questions.jsonl"))
    selector = search_parser.add_mutually_exclusive_group()
    selector.add_argument("--id", default="w15-01")
    selector.add_argument("--all", action="store_true")
    search_parser.add_argument("--top-k", type=int, default=5)
    search_parser.add_argument("--result-dir", type=Path, help="write query results separately from the index")
    search_parser.add_argument("--full-rank-id", help="also save every score and ID for one selected question")
    args = parser.parse_args()
    if args.command == "fetch":
        if not fetch(args):
            raise SystemExit(1)
    elif args.command == "prepare":
        prepare(args)
    elif args.command == "index":
        build_index(args)
    else:
        search(args)


if __name__ == "__main__":
    main()
