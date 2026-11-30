"""Ablation study for the FTEC5660 Homework 4 retrieval pipeline.

Run from the repository root:

    python3 ablation.py --data-folder public_test

The script keeps every corpus index in memory (nothing is written to disk) and
prints a markdown table for the report in README.md.
"""
from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Plus

import hw4


def _naive_chunks(file_name: str, html: str) -> list[Document]:
    """The handout's B0 baseline: get_text() + RecursiveCharacterTextSplitter."""
    soup = BeautifulSoup(html, "lxml")
    title = hw4._cell_text(soup.title) if soup.title else ""
    doc_type = hw4._detect_doc_type(soup, title)
    company = hw4._detect_company(soup, title, doc_type)
    fiscal_year = hw4._detect_fiscal_year(soup, title)
    text = soup.get_text(" ", strip=True)
    splitter = RecursiveCharacterTextSplitter(chunk_size=hw4.MAX_CHUNK_CHARS,
                                              chunk_overlap=150)
    chunks: list[Document] = []
    for part in splitter.split_text(text):
        if not part:
            continue
        chunks.append(Document(page_content=part, metadata={
            "source": file_name,
            "company": company,
            "fiscal_year": int(fiscal_year) if fiscal_year is not None else 0,
            "doc_type": doc_type,
            "kind": "naive_chunk",
        }))
    return chunks


def _pool(index: dict, parsed: dict, use_metadata: bool) -> list[int]:
    chunks, infos = index["chunks"], index["infos"]
    if not use_metadata:
        return list(range(len(chunks)))
    keys = [hw4.company_key(name) for name in parsed.get("companies") or []]
    doc_type = parsed.get("doc_type")
    if not keys:
        return [i for i, info in enumerate(infos) if info["doc_type"] == doc_type] or list(range(len(chunks)))
    pool: list[int] = []
    for key in keys:
        part = index["by_company_type"].get((key, doc_type), [])
        if not part:
            part = index["by_company"].get(key, [])
        pool.extend(part)
    return sorted(set(pool))


def _bm25_top(index: dict, question: str, parsed: dict, use_metadata: bool,
              k: int = hw4.MAX_RETRIEVED) -> list[Document]:
    keys = [hw4.company_key(name) for name in parsed.get("companies") or []] if parsed else []
    drop = hw4._query_drop_tokens(question, parsed.get("companies") or []) if parsed else set()
    query = [token for token in hw4._tokenize(question) if token not in drop]
    scores = index["bm25"].get_scores(query) if index.get("bm25") else [0.0] * len(index["chunks"])
    pool = _pool(index, parsed, use_metadata)
    if not pool:
        return []
    ranked = sorted(pool, key=lambda i: float(scores[i]), reverse=True)
    return [index["chunks"][i] for i in ranked[:k]]


def _whitespace_top(chunks: list[Document], bm25: BM25Plus, question: str,
                    k: int = hw4.MAX_RETRIEVED) -> list[Document]:
    """The handout's B0 tokenisation: lower-cased whitespace tokens."""
    query = question.lower().split()
    scores = bm25.get_scores(query)
    ranked = sorted(range(len(chunks)), key=lambda i: float(scores[i]), reverse=True)
    return [chunks[i] for i in ranked[:k]]


def _balanced(index: dict, candidates: list[int], analysis: dict,
              k: int = hw4.MAX_RETRIEVED) -> list[Document]:
    """Take the best candidate per company, then fill the remaining slots."""
    chunks, infos = index["chunks"], index["infos"]
    keys = [hw4.company_key(name) for name in analysis.get("companies") or []]
    selected: list[int] = []
    if len(keys) >= 2:
        for key in keys:
            match = next((i for i in candidates if infos[i]["company_key"] == key), None)
            if match is not None and match not in selected:
                selected.append(match)
    for i in candidates:
        if i not in selected:
            selected.append(i)
    return [chunks[i] for i in selected[:k]]


def _candidate_no_abstention(index: dict, question: str) -> list[Document]:
    analysis = hw4._analyze_query(question)
    candidates = hw4._candidate_indices(index, question, analysis)
    return _balanced(index, candidates, analysis)


def _verifier_no_abstention(index: dict, question: str) -> list[Document]:
    analysis = hw4._analyze_query(question)
    candidates = hw4._candidate_indices(index, question, analysis)
    decision = hw4._llm_verify(question, analysis, candidates, index)
    if decision and decision.get("ids"):
        selected = [candidates[i] for i in decision["ids"] if 0 <= i < len(candidates)]
        if selected:
            return [index["chunks"][i] for i in selected[:hw4.MAX_RETRIEVED]]
    return _balanced(index, candidates, analysis)


def _metrics(index: dict, retrieve_fn, questions: dict, ground_truth: dict,
             parsed: dict | None, use_generation: bool) -> dict:
    retrieved = {qid: list(retrieve_fn(question, qid)) for qid, question in questions.items()}

    def answer(qid: str) -> str:
        try:
            return hw4.generate(questions[qid], retrieved[qid])
        except Exception:
            return ""

    if use_generation:
        with ThreadPoolExecutor(max_workers=8) as pool:
            answers = dict(zip(questions, pool.map(answer, questions)))
    else:
        answers = {qid: "" for qid in questions}

    graded = [qid for qid in questions if qid in ground_truth]
    answerable = [qid for qid in graded if ground_truth[qid]["evidence"]]
    unanswerable = [qid for qid in graded if not ground_truth[qid]["evidence"]]
    recall = sum(hw4.retrieval_hit(retrieved[qid], ground_truth[qid]) for qid in answerable) / max(len(answerable), 1)
    kept = sum(bool(retrieved[qid]) for qid in answerable) / max(len(answerable), 1)
    rejected = sum(not retrieved[qid] for qid in unanswerable) / max(len(unanswerable), 1)
    accuracy = (sum(hw4.answer_correct(answers[qid], ground_truth[qid]) for qid in graded) / len(graded)
                if use_generation else None)
    parse_mean = (sum(hw4.parse_score(parsed[qid], ground_truth[qid]) for qid in graded) / len(graded)
                  if parsed else None)
    return {
        "recall": recall,
        "kept": kept,
        "rejected": rejected,
        "task3": max(0.0, min(1.0, kept + rejected - 1.0)),
        "accuracy": accuracy,
        "parse": parse_mean,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablation study for Homework 4")
    parser.add_argument("--data-folder", default="public_test")
    parser.add_argument("--skip-generation", action="store_true",
                        help="skip generator answers; query analysis/verifier still run")
    parser.add_argument("--output", default="ablation_results.json")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = hw4.load_corpus(folder / "corpus")
    questions = hw4.load_json(folder / "questions.json")
    ground_truth = hw4.load_json(folder / "ground_truth.json")

    table_chunks: list[Document] = []
    naive_chunks: list[Document] = []
    for file_name, html in corpus.items():
        table_chunks.extend(hw4.chunk_document(file_name, html))
        naive_chunks.extend(_naive_chunks(file_name, html))
    table_index = hw4.build_index(table_chunks)
    naive_index = hw4.build_index(naive_chunks)
    naive_bm25 = BM25Plus([chunk.page_content.lower().split() for chunk in naive_chunks])

    parses = {qid: hw4.parse_query(question) for qid, question in questions.items()}
    use_generation = not args.skip_generation

    variants = [
        ("B0 naive", "RecursiveCharacterTextSplitter on get_text()",
         "BM25 top-5 (lower-cased whitespace tokens), no query parsing, never []",
         lambda q, qid: _whitespace_top(naive_chunks, naive_bm25, q),
         False, naive_index),
        ("V1 + table_to_text", "table-aware cell/paragraph chunks",
         "BM25 top-5, no metadata, never []",
         lambda q, qid: _bm25_top(table_index, q, {"companies": [], "doc_type": "annual_report"}, False),
         False, table_index),
        ("V2 + LLM parse/metadata", "table-aware chunks",
         "LLM parse + company/doc-type filter + BM25 top-5, never []",
         lambda q, qid: _bm25_top(table_index, q, parses[qid], True),
         True, table_index),
        ("V3 + multi-query/table groups", "table-aware chunks",
         "LLM parse + rewrites + table-group candidates + balanced top-5, never []",
         lambda q, qid: _candidate_no_abstention(table_index, q),
         True, table_index),
        ("V4 + LLM rerank", "table-aware chunks",
         "V3 + LLM verifier/rerank; ignores answerable=false",
         lambda q, qid: _verifier_no_abstention(table_index, q),
         True, table_index),
        ("V5 full", "table-aware chunks",
         "V4 + LLM answerability/abstention",
         lambda q, qid: hw4.retrieve(table_index, q),
         True, table_index),
    ]

    rows = []
    for name, chunking, retrieval, retrieve_fn, uses_parse, index in variants:
        parsed = parses if uses_parse else None
        values = _metrics(index, retrieve_fn, questions, ground_truth, parsed, use_generation)
        rows.append({"variant": name, "chunking": chunking, "retrieval": retrieval, **values})
        print(f"finished {name}")

    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)

    def pct(value):
        return "-" if value is None else f"{value:.1%}"

    print("\n| Variant | Chunking | Retrieval | Parse | Recall@5 | Kept | Rejected | Task-3 | Answer acc. |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        print(f"| {row['variant']} | {row['chunking']} | {row['retrieval']} | {pct(row['parse'])} | "
              f"{pct(row['recall'])} | {pct(row['kept'])} | {pct(row['rejected'])} | "
              f"{pct(row['task3'])} | {pct(row['accuracy'])} |")
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
