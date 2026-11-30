"""FTEC5660 Homework 4: the retrieval half of a RAG assistant over company reports.

Fill in the five functions marked ### YOUR CODE HERE. You may add imports, constants and helper
functions above them, but do not change the provided code below them (the models, the generator,
the loaders, the runner and the scoring).

    python3 hw4.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
import time
import traceback
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek

load_dotenv()


# =============================================================================
# Your code: add imports, constants and helper functions here.
# =============================================================================

import math
from collections import defaultdict

from bs4 import BeautifulSoup
from rank_bm25 import BM25Plus


# ----------------------------------------------------------------------------- text and tokens

_WS_RE = re.compile(r"\s+")
_YEAR_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
_FY_RE = re.compile(r"\b(?:fy|fiscal(?:\s+year)?|cy|calendar(?:\s+year)?)\s*['\u2019]?(\d{4})\b", re.I)

# Standard English stop words only.  Semantic expansion is done by the LLM at query time,
# not by a hand-written list of domain synonyms.
_STOPWORDS = set("""
a an the and or but if then than so of in on at to for from by with without about into over
under between among during after before as is are was were be been being do does did done have
has had having can could should would may might must will shall this that these those it its
they them their there here which who whom whose what when where why how much many more most less
least other others such no not only own same very just also both each few some any all per via
us we our you your i he she his her him one two three four five six seven eight nine ten
""".split())


_SPELLING = {
    "programme": "program", "programmes": "program",
    "organisation": "organization", "organisations": "organization",
    "labour": "labor", "centre": "center", "centres": "center",
    "defence": "defense", "licence": "license", "licences": "license",
    "analyse": "analyze", "analysed": "analyze", "favour": "favor",
    "behaviour": "behavior", "catalogue": "catalog", "cheque": "check",
}


def _stem(word: str) -> str:
    """Light plural stemming and spelling normalisation; no domain synonym table."""
    word = _SPELLING.get(word.lower(), word.lower())
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith("sses"):
        word = word[:-2]
    elif word.endswith("ses") and len(word) > 4:
        word = word[:-1]
    elif word.endswith("es") and word[:-2].endswith(("x", "z", "ch", "sh")):
        word = word[:-2]
    elif word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    return word


def _tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", str(text or "")).lower()
    text = text.replace("&", " and ").replace("%", " percent ")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    words = re.findall(r"[a-z]+|\d+(?:\.\d+)?", text)
    return [_stem(w) for w in words if w not in _STOPWORDS]


def _phrase_norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text or "")).lower().replace("&", " and ")
    return " " + " ".join(re.findall(r"[a-z0-9]+", text)) + " "


def _phrase_in(norm_text: str, key: str) -> bool:
    if not key:
        return False
    pattern = r"(?<![a-z0-9])" + r"\s+".join(re.escape(w) for w in key.split()) + r"(?![a-z0-9])"
    return re.search(pattern, norm_text) is not None


def _years_in(text: str) -> set[int]:
    return {int(y) for y in _YEAR_RE.findall(str(text or ""))}


def _cell_text(tag) -> str:
    if tag is None:
        return ""
    return _WS_RE.sub(" ", tag.get_text(" ", strip=True)).strip()


def _cell_int(tag, name: str, default: int = 1) -> int:
    try:
        return max(1, int(str(tag.get(name, default)).strip()))
    except (TypeError, ValueError):
        return default


def _split_line(text: str, limit: int) -> list[str]:
    text = _WS_RE.sub(" ", str(text or "")).strip()
    if not text:
        return []
    if len(text) <= limit:
        return [text]
    out: list[str] = []
    current = ""
    for word in text.split():
        if len(current) + 1 + len(word) <= limit:
            current = (current + " " + word).strip()
        else:
            if current:
                out.append(current)
            current = word[:limit]
    if current:
        out.append(current)
    return out or [text[:limit]]


def _split_chunk_text(text: str, limit: int) -> list[str]:
    text = _WS_RE.sub(" ", str(text or "")).strip()
    if not text:
        return []
    if len(text) <= limit:
        return [text]
    parts = re.split(r"(?<=[.!?])\s+", text)
    out: list[str] = []
    current = ""
    for part in parts:
        if len(part) > limit:
            pieces = _split_line(part, limit)
        else:
            pieces = [part]
        for piece in pieces:
            if not current:
                current = piece
            elif len(current) + 1 + len(piece) <= limit:
                current = current + " " + piece
            else:
                out.append(current)
                current = piece
    if current:
        out.append(current)
    return out


# ----------------------------------------------------------------------------- HTML tables

def _table_matrix(table) -> dict:
    """Expand a table into a rectangular grid, keeping row labels and column headers."""
    caption = _cell_text(table.find("caption")) if table.find("caption") else ""
    raw_rows: list[list[dict]] = []
    section_flags: list[bool] = []
    for tr in table.find_all("tr"):
        cells = tr.find_all(["th", "td"], recursive=False)
        if not cells:
            continue
        row = []
        for cell in cells:
            row.append({
                "text": _cell_text(cell),
                "th": cell.name == "th",
                "cs": _cell_int(cell, "colspan", 1),
                "rs": _cell_int(cell, "rowspan", 1),
            })
        raw_rows.append(row)
        section_flags.append(len(cells) == 1 and _cell_int(cells[0], "colspan", 1) >= 2)
    if not raw_rows:
        return {"caption": caption, "headers": [], "body": [], "sections": []}

    grid: list[list[tuple[str, bool]]] = []
    carry: dict[int, tuple[str, bool, int]] = {}
    for row in raw_rows:
        out: dict[int, tuple[str, bool]] = {}
        for col in list(carry):
            text, is_th, remaining = carry[col]
            out[col] = (text, is_th)
            if remaining <= 1:
                del carry[col]
            else:
                carry[col] = (text, is_th, remaining - 1)
        col = 0
        for cell in row:
            while col in out:
                col += 1
            for offset in range(cell["cs"]):
                out[col + offset] = (cell["text"], cell["th"])
                if cell["rs"] > 1:
                    carry[col + offset] = (cell["text"], cell["th"], cell["rs"] - 1)
            col += cell["cs"]
        width = max(out) + 1 if out else 0
        grid.append([out.get(i, ("", False)) for i in range(width)])

    ncols = max((len(row) for row in grid), default=0)
    for row in grid:
        row.extend([("", False)] * (ncols - len(row)))

    header_count = 0
    thead = table.find("thead")
    if thead:
        header_count = len(thead.find_all("tr"))
    elif grid:
        first = [text for text, _ in grid[0] if text]
        if len(first) >= 2 and any(re.search(r"\b(?:19|20)\d{2}\b|\bfy\b", text, re.I) for text in first):
            header_count = 1
    header_count = min(header_count, len(grid))

    headers: list[str] = []
    for col in range(ncols):
        labels: list[str] = []
        for r in range(header_count):
            text = grid[r][col][0]
            if text and (not labels or labels[-1] != text):
                labels.append(text)
        headers.append(" / ".join(labels))

    body = grid[header_count:]
    sections = section_flags[header_count:]
    while len(sections) < len(body):
        sections.append(False)
    return {"caption": caption, "headers": headers, "body": body, "sections": sections[:len(body)]}


def table_to_text(table_html: str) -> str:
    """Task 1.1: turn one HTML <table> into text that keeps every value with its row and its column.

    Put each value on a line (at most 400 characters) together with its row label and its column
    header, e.g. "Revenue | 2025: 2,710.4 | 2024: 2,629.1", one table row per line, keep the text of
    every cell unchanged, and include the caption (it holds the unit) in the output. Do not call the
    LLM here.
    """
    soup = BeautifulSoup(str(table_html or ""), "lxml")
    table = soup.find("table")
    if table is None:
        return _WS_RE.sub(" ", soup.get_text(" ", strip=True)).strip()
    info = _table_matrix(table)
    lines: list[str] = []
    if info["caption"]:
        lines.extend(_split_line(info["caption"], MAX_LINE_CHARS))
    headers, body, sections = info["headers"], info["body"], info["sections"]
    for row, is_section in zip(body, sections):
        texts = [text for text, _ in row if text]
        if not texts:
            continue
        if is_section or len(texts) == 1:
            lines.extend(_split_line(" ".join(texts), MAX_LINE_CHARS))
            continue
        label = row[0][0].strip()
        pairs: list[str] = []
        for col_index in range(1, len(row)):
            value = row[col_index][0].strip()
            if not value:
                continue
            column = headers[col_index].strip() if col_index < len(headers) else ""
            pairs.append(f"{column}: {value}" if column else value)
        if not pairs:
            lines.extend(_split_line(label, MAX_LINE_CHARS))
            continue
        line = f"{label} | " + " | ".join(pairs)
        if len(line) <= MAX_LINE_CHARS:
            lines.append(line)
        else:
            for pair in pairs:
                lines.extend(_split_line(f"{label} | {pair}", MAX_LINE_CHARS))
    return "\n".join(line for line in lines if line)


# ----------------------------------------------------------------------------- document parsing

_REGISTRY: dict[str, Any] = {
    "companies": {},          # company key -> display name
    "brokers": {},            # broker key -> display name
    "coverage": defaultdict(set),   # (company key, doc type) -> set of fiscal years
    "docs": [],
    "stats": {"documents": 0, "chunks": 0, "by_type": defaultdict(int),
              "missing_company": 0, "missing_year": 0, "reported": False},
}
_REGISTRY_LOCK = threading.Lock()


def _detect_doc_type(soup, title: str) -> str:
    """Use the document contract in Appendix A.2, not company-specific wording."""
    if soup.find("div", class_="broker"):
        return "research_report"
    probe = " ".join([title or ""] + [_cell_text(el) for el in soup.find_all(["h1", "h2"])[:4]])
    if re.search(r"\bFY\s*\d{4}\s+results\s+review\b", probe, re.I):
        return "research_report"
    if soup.find("p", class_="speaker") or re.search(
            r"\bearnings\s+(?:conference\s+)?call\b|\bquestion\s+and\s+answer\s+session\b", probe, re.I):
        return "earnings_call"
    if "annual report" in probe.lower() or soup.find("table", class_="income_statement"):
        return "annual_report"
    return "annual_report"


_TICKER_PAREN_RE = re.compile(r"\s*\([^)]*\)\s*$")


def _detect_company(soup, title: str, doc_type: str) -> str:
    h1 = soup.find("h1")
    name = _cell_text(h1) if h1 else ""
    if not name and title:
        parts = [part.strip() for part in title.split("|")]
        if doc_type == "research_report" and len(parts) >= 3:
            name = parts[1]
        elif parts:
            name = parts[0]
    if doc_type in ("earnings_call", "research_report"):
        # The handout defines these <h1> values as "legal name (exchange: ticker)" or
        # "legal name (ticker)".  The trailing parenthetical is a ticker, not the name.
        previous = None
        while name and name != previous:
            previous = name
            name = _TICKER_PAREN_RE.sub("", name).strip()
    return _WS_RE.sub(" ", name).strip()


def _detect_fiscal_year(soup, title: str) -> int | None:
    """Read the year from the period line/headings defined in Appendix A.2."""
    title = title or ""
    patterns = (
        r"\bannual\s+report\D{0,14}((?:19|20)\d{2})",
        r"\bfull[- ]year\D{0,14}((?:19|20)\d{2})",
        r"\bfy\s*['\u2019]?((?:19|20)\d{2})",
        r"\bfiscal(?:\s+year)?\s+(?:ended\s+)?(?:31\s+December\s+)?((?:19|20)\d{2})",
        r"(?:year|period)\s+ended\s+(?:31\s+December\s+)?((?:19|20)\d{2})",
    )
    for pattern in patterns:
        match = re.search(pattern, title, re.I)
        if match:
            return int(match.group(1))

    head_parts: list[str] = []
    for selector in ("h1", "h2"):
        for element in soup.find_all(selector)[:4]:
            head_parts.append(_cell_text(element))
    cover = soup.find("div", class_="cover")
    if cover:
        head_parts.append(_cell_text(cover))
    head = " ".join(head_parts)
    for pattern in patterns:
        match = re.search(pattern, head, re.I)
        if match:
            return int(match.group(1))
    for text in (title, head):
        match = _YEAR_RE.search(text)
        if match:
            return int(match.group(1))
    return None


def _table_column_years(info: dict) -> set[int]:
    years: set[int] = set()
    for header in info.get("headers", []):
        years |= _years_in(header)
    years |= _years_in(info.get("caption", ""))
    return years


def chunk_document(file_name: str, html: str) -> list[Document]:
    """Task 1.2: split one document into chunks of at most MAX_CHUNK_CHARS characters.

    Every chunk needs the metadata "source" (= file_name), "company", "fiscal_year" (an int) and
    "doc_type" (one of DOC_TYPES). Do not call the LLM here.
    """
    soup = BeautifulSoup(html or "", "lxml")
    title = _cell_text(soup.title) if soup.title else ""
    doc_type = _detect_doc_type(soup, title)
    company = _detect_company(soup, title, doc_type)
    fiscal_year = _detect_fiscal_year(soup, title)
    company_registry_name = company

    chunks: list[Document] = []
    seen: set[str] = set()
    table_years: set[int] = set()
    brokers: set[str] = set()

    def add(text: str, kind: str, **extra: Any) -> None:
        for part in _split_chunk_text(text, MAX_CHUNK_CHARS):
            if not part or part in seen:
                continue
            seen.add(part)
            metadata = {
                "source": file_name,
                "company": company_registry_name,
                "fiscal_year": int(fiscal_year) if fiscal_year is not None else 0,
                "doc_type": doc_type,
                "kind": kind,
            }
            metadata.update({key: value for key, value in extra.items() if value not in (None, "")})
            chunks.append(Document(page_content=part, metadata=metadata))

    # Cover page: company, period, ticker, headquarters, industry.
    cover = soup.find("div", class_="cover")
    if cover:
        cover_lines = [_cell_text(el) for el in cover.find_all(["h1", "p"])]
        add(" | ".join(line for line in cover_lines if line), "cover", section="cover")
    else:
        header_bits = []
        h1 = soup.find("h1")
        if h1:
            header_bits.append(_cell_text(h1))
        for h2 in soup.find_all("h2")[:1]:
            header_bits.append(_cell_text(h2))
        broker_div = soup.find("div", class_="broker")
        if broker_div:
            header_bits.append(_cell_text(broker_div))
        if header_bits:
            add(" | ".join(bit for bit in header_bits if bit), "cover", section="cover")

    # Broker publisher of a research report.
    if doc_type == "research_report":
        broker_div = soup.find("div", class_="broker")
        if broker_div:
            broker = _cell_text(broker_div).split("|")[0].strip()
            if broker:
                brokers.add(broker)
        title_parts = [part.strip() for part in title.split("|")]
        if len(title_parts) >= 3 and title_parts[0]:
            brokers.add(title_parts[0])
        add("Publisher: " + " | ".join(sorted(brokers)), "cover", section="publisher")

    current_h2 = ""
    current_h3 = ""

    def section_name() -> str:
        return current_h3 or current_h2

    body = soup.body or soup
    for element in body.find_all(["h2", "h3", "p", "ul", "ol", "table"], recursive=True):
        if element.find_parent(["nav", "footer"]):
            continue
        if element.name in ("p", "ul", "ol") and element.find_parent("div", class_="cover"):
            continue
        if element.name == "h2":
            current_h2 = _cell_text(element)
            current_h3 = ""
            continue
        if element.name == "h3":
            current_h3 = _cell_text(element)
            continue

        section = section_name()

        if element.name == "table":
            info = _table_matrix(element)
            caption = info["caption"]
            table_years |= _table_column_years(info)
            headers, rows, sections = info["headers"], info["body"], info["sections"]
            for row, is_section in zip(rows, sections):
                texts = [text for text, _ in row if text]
                if not texts or is_section or len(texts) == 1:
                    continue
                row_label = row[0][0].strip() or caption or section
                for col_index in range(1, len(row)):
                    value = row[col_index][0].strip()
                    if not value:
                        continue
                    column = headers[col_index].strip() if col_index < len(headers) else ""
                    if not row_label and not column:
                        continue
                    prefix = " | ".join(part for part in (section, caption) if part)
                    cell = f"{row_label} | {column}: {value}" if column else f"{row_label} | {value}"
                    add(prefix + "\n" + cell if prefix else cell, "table_cell",
                        section=section, caption=caption, row=row_label, column=column,
                        column_year=next(iter(sorted(_years_in(column))), None))
            continue

        if element.name == "p":
            text = _cell_text(element)
            if not text or not text.strip():
                continue
            # The cover is already captured above.
            if cover and element.find_parent("div", class_="cover"):
                continue
            if section.lower().strip() == "contents":
                continue
            add(f"{section}\n{text}" if section else text, "paragraph", section=section)
            continue

        # Lists: one chunk per item; skip the table of contents.
        if section.lower().strip() == "contents":
            continue
        for li in element.find_all("li", recursive=False):
            text = _cell_text(li)
            if not text:
                continue
            add(f"{section}\n{text}" if section else text, "list", section=section)

    # Fiscal-year coverage: only years that the document explicitly contains.  The handout
    # says annual tables carry two columns, earnings calls contain the FY2026 guidance, and
    # research tables carry FYxxxxA/E columns, so these are structural facts, not guesses.
    coverage_years: set[int] = set(table_years)
    if fiscal_year is not None:
        coverage_years.add(fiscal_year)
    if doc_type == "annual_report":
        if not table_years and fiscal_year is not None:
            coverage_years.add(fiscal_year - 1)
    elif doc_type in ("earnings_call", "research_report"):
        all_text = _WS_RE.sub(" ", soup.get_text(" ", strip=True))
        coverage_years |= {int(y) for y in re.findall(
            r"\b(?:FY|fiscal(?:\s+year)?)\s*['\u2019]?((?:19|20)\d{2})", all_text, re.I)}

    key = company_key(company_registry_name) if company_registry_name else ""
    with _REGISTRY_LOCK:
        if key:
            _REGISTRY["companies"].setdefault(key, company_registry_name)
            _REGISTRY["coverage"][(key, doc_type)] |= coverage_years
        for broker in brokers:
            _REGISTRY["brokers"].setdefault(company_key(broker), broker)
        _REGISTRY["docs"].append((file_name, company_registry_name, doc_type, fiscal_year))
        stats = _REGISTRY["stats"]
        stats["documents"] += 1
        stats["chunks"] += len(chunks)
        stats["by_type"][doc_type] += 1
        if not company_registry_name:
            stats["missing_company"] += 1
        if fiscal_year is None:
            stats["missing_year"] += 1

    return chunks


# ----------------------------------------------------------------------------- query parsing

def _find_known_companies(question: str) -> list[tuple[str, str]]:
    """Exact registry matches, used only as a validation/supplement for the LLM analysis."""
    norm = _phrase_norm(question)
    hits: list[tuple[int, int, str, str]] = []
    for key, display in _REGISTRY["companies"].items():
        if not key:
            continue
        pattern = r"(?<![a-z0-9])" + r"\s+".join(re.escape(word) for word in key.split()) + r"(?![a-z0-9])"
        for match in re.finditer(pattern, norm):
            hits.append((match.start(), match.end(), key, display))
    hits.sort(key=lambda hit: (hit[0], -(hit[1] - hit[0])))
    chosen: list[tuple[str, str]] = []
    last_end = -1
    for start, end, key, display in hits:
        if start >= last_end:
            chosen.append((key, display))
            last_end = end
    return chosen


def _find_query_year(question: str) -> int | None:
    match = _FY_RE.search(question)
    if match:
        return int(match.group(1))
    years = _YEAR_RE.findall(question)
    if years:
        return int(years[0])
    return None


def _fallback_doc_type(question: str) -> str:
    """Only the doc-type cues explicitly listed in Task 2.2."""
    low = question.lower()
    if re.search(r"\bearnings\s+(?:conference\s+)?call\b", low):
        return "earnings_call"
    if re.search(r"\bresults\s+review\b|\btarget\s+price\b|\bprice\s+target\b|\brating\b|"
                 r"\bforecast\b|\bresearch\s+report\b|\bbroker\b", low):
        return "research_report"
    return "annual_report"


_DOC_TYPE_LABELS = {
    "annual_report": "annual_report", "annual report": "annual_report", "annual": "annual_report",
    "earnings_call": "earnings_call", "earnings call": "earnings_call", "earnings": "earnings_call",
    "research_report": "research_report", "research report": "research_report",
    "research": "research_report",
}


def _extract_json_object(text: str) -> dict | None:
    text = str(text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I).strip()
    text = re.sub(r"\s*```$", "", text).strip()
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except Exception:
        pass
    decoder = json.JSONDecoder()
    for position, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[position:])
            if isinstance(value, dict):
                return value
        except Exception:
            continue
    return None


def _call_llm_json(prompt: str, max_tokens: int) -> dict | None:
    """One retry, then give up.  The callers have explicit deterministic fallbacks."""
    for attempt in range(2):
        try:
            suffix = "\nReturn JSON only. Do not add prose or markdown fences." if attempt else ""
            response = make_llm(temperature=0.0, thinking=False, max_tokens=max_tokens).invoke(prompt + suffix)
            value = _extract_json_object(str(response.content))
            if value is not None:
                return value
        except Exception:
            continue
    return None


def _parse_prompt(question: str) -> str:
    companies = ", ".join(sorted(_REGISTRY["companies"].values())) or "(none known)"
    brokers = ", ".join(sorted(_REGISTRY["brokers"].values())) or "(none known)"
    return (
        "You convert an equity-research question into a retrieval query.\n"
        "Return exactly one JSON object with these keys:\n"
        '{"companies": [string], "fiscal_year": integer|null, '
        '"doc_type": "annual_report"|"earnings_call"|"research_report", '
        '"asked_fact": string, "comparison": boolean, '
        '"answer_kind": "number"|"name"|"unknown", "search_queries": [string]}\n\n'
        "Rules (these are the assignment's Task 2.2 rules):\n"
        "- companies: every company the question asks about, exactly as named in the question. "
        "This includes both companies that are in the known corpus and companies that are "
        "not in the known corpus. A single question may contain both kinds; include all of them in "
        "the same list. First enumerate every company-like entity named in the question, then return "
        "all of them without filtering by the known list. Do not omit a known company just because "
        "another name is unknown. Do not replace an unknown name with a similar known company. Do "
        "not list brokers or audit firms.\n"
        "- fiscal_year: the fiscal year named by the question as an integer; for example FY2024 and "
        "31 December 2024 both give 2024. Use null if no year is named.\n"
        "- doc_type: earnings_call if the question asks about an earnings call; research_report if "
        "it asks about a broker's rating, target price, forecast or results review; otherwise "
        "annual_report.\n"
        "- asked_fact: a short noun phrase naming the quantity or name requested (for example "
        "'net accounts receivable', 'cash and cash equivalents', 'chief financial officer', "
        "'12-month target price'). Do not add a company, year, or document-type phrase. If a term "
        "is ambiguous, resolve it in the context of the requested document type: choose the "
        "meaning that is a reported line item rather than an unrelated financial concept. In an "
        "annual report, a bare 'stock' or 'stock value' normally means inventory, not share price.\n"
        "- comparison: true only when the question compares two or more companies.\n"
        "- answer_kind: number for a numeric fact, name for a person/company/city/firm/rating, "
        "unknown otherwise.\n"
        "- search_queries: 2 to 4 short alternative phrasings of asked_fact, without company, "
        "year, or document-type words. Use your own semantic knowledge; do not use outside facts.\n\n"
        f"Known corpus companies (context only, not a whitelist): {companies}\n"
        f"Known brokers: {brokers}\n"
        f"Question: {question}\n"
        "JSON:"
    )


def _normalise_analysis(raw: dict | None, question: str) -> dict | None:
    if not isinstance(raw, dict):
        return None
    companies_raw = raw.get("companies")
    if isinstance(companies_raw, str):
        companies_raw = [companies_raw]
    companies: list[str] = []
    seen: set[str] = set()
    broker_keys = set(_REGISTRY["brokers"])
    for item in companies_raw or []:
        name = str(item or "").strip()
        key = company_key(name)
        if not key or key in broker_keys or key in seen:
            continue
        seen.add(key)
        companies.append(name)
    fiscal_year = raw.get("fiscal_year")
    if isinstance(fiscal_year, str) and fiscal_year.strip().isdigit():
        fiscal_year = int(fiscal_year.strip())
    elif not isinstance(fiscal_year, int) or isinstance(fiscal_year, bool):
        fiscal_year = None
    doc_type = _DOC_TYPE_LABELS.get(str(raw.get("doc_type") or "").strip().lower())
    asked_fact = _WS_RE.sub(" ", str(raw.get("asked_fact") or "")).strip()
    search_queries_raw = raw.get("search_queries")
    if isinstance(search_queries_raw, str):
        search_queries_raw = [search_queries_raw]
    search_queries: list[str] = []
    for item in search_queries_raw or []:
        text = _WS_RE.sub(" ", str(item or "")).strip()
        if text and text not in search_queries:
            search_queries.append(text)
    answer_kind = str(raw.get("answer_kind") or "unknown").lower()
    if answer_kind not in ("number", "name", "unknown"):
        answer_kind = "unknown"
    return {
        "companies": companies,
        "fiscal_year": fiscal_year,
        "doc_type": doc_type,
        "asked_fact": asked_fact,
        "comparison": bool(raw.get("comparison")) or len(companies) >= 2,
        "answer_kind": answer_kind,
        "search_queries": search_queries[:4],
    }


def _fallback_analysis(question: str) -> dict:
    known = _find_known_companies(question)
    companies = [display for _, display in known]
    return {
        "companies": companies,
        "fiscal_year": _find_query_year(question),
        "doc_type": _fallback_doc_type(question),
        "asked_fact": "",
        "comparison": len(companies) >= 2,
        "answer_kind": "unknown",
        "search_queries": [],
    }


_QUERY_CACHE: dict[str, dict] = {}
_QUERY_CACHE_LOCK = threading.Lock()


def _analyze_query(question: str) -> dict:
    with _QUERY_CACHE_LOCK:
        cached = _QUERY_CACHE.get(question)
    if cached is not None:
        return cached

    raw = _call_llm_json(_parse_prompt(question), max_tokens=450)
    analysis = _normalise_analysis(raw, question) if raw is not None else None
    if analysis is None:
        analysis = _fallback_analysis(question)
    else:
        # The LLM list may contain known companies, unknown companies, or both.  Union in every
        # exact registry company mentioned in the question so the model cannot drop a known company
        # merely because another name is unknown.
        known = _find_known_companies(question)
        existing = {company_key(name) for name in analysis["companies"]}
        for _, display in known:
            key = company_key(display)
            if key and key not in existing:
                analysis["companies"].append(display)
                existing.add(key)
        if analysis["doc_type"] is None:
            analysis["doc_type"] = _fallback_doc_type(question)
        if analysis["fiscal_year"] is None:
            explicit_year = _find_query_year(question)
            if explicit_year is not None:
                analysis["fiscal_year"] = explicit_year
    if analysis["doc_type"] not in DOC_TYPES:
        analysis["doc_type"] = _fallback_doc_type(question)

    with _QUERY_CACHE_LOCK:
        _QUERY_CACHE[question] = analysis
    return analysis


def parse_query(question: str) -> dict:
    """Task 2.2: {"companies": [names], "fiscal_year": int or None, "doc_type": one of DOC_TYPES}.

    Semantic analysis is delegated to deepseek-v4-flash; the model is asked for the exact
    Task 2.2 fields.  The richer analysis is cached for retrieve().
    """
    analysis = _analyze_query(question)
    return {
        "companies": analysis["companies"],
        "fiscal_year": analysis["fiscal_year"],
        "doc_type": analysis["doc_type"],
    }


# ----------------------------------------------------------------------------- indexing and retrieval

def _company_display(key: str) -> str:
    return _REGISTRY["companies"].get(key, key)


def build_index(chunks: list[Document]) -> Any:
    """Task 2: build a lexical index plus structural metadata groups (no semantic keyword lists)."""
    chunks = list(chunks or [])
    with _REGISTRY_LOCK:
        stats = _REGISTRY["stats"]
        if stats["documents"] and not stats["reported"]:
            stats["reported"] = True
            by_type = ", ".join(f"{name}: {count}" for name, count in sorted(stats["by_type"].items()))
            missing = stats["missing_company"] + stats["missing_year"]
            print(f"[chunk] parsed {stats['documents']} documents | {by_type} | "
                  f"{stats['chunks']} chunks | missing metadata: {missing}")
    token_lists = [_tokenize(chunk.page_content) for chunk in chunks]
    bm25 = BM25Plus(token_lists) if token_lists else None

    by_company: dict[str, list[int]] = defaultdict(list)
    by_company_type: dict[tuple[str, str], list[int]] = defaultdict(list)
    table_groups: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    infos: list[dict] = []

    for index, (chunk, tokens) in enumerate(zip(chunks, token_lists)):
        metadata = chunk.metadata or {}
        key = company_key(metadata.get("company", ""))
        doc_type = metadata.get("doc_type", "")
        column_year = as_year(metadata.get("column_year"))
        info = {
            "company_key": key,
            "doc_type": doc_type,
            "fiscal_year": as_year(metadata.get("fiscal_year")),
            "kind": metadata.get("kind", ""),
            "row_tokens": set(_tokenize(metadata.get("row", ""))),
            "section_tokens": set(_tokenize(metadata.get("section", "")))
                              | set(_tokenize(metadata.get("caption", ""))),
            "years": _years_in(chunk.page_content) | ({column_year} if column_year else set()),
        }
        infos.append(info)
        if key:
            by_company[key].append(index)
        by_company_type[(key, doc_type)].append(index)
        if info["kind"] == "table_cell":
            group_key = (str(metadata.get("source", "")), str(metadata.get("section", "")),
                         str(metadata.get("caption", "")))
            table_groups[group_key].append(index)

    print(f"[index] {len(chunks)} chunks | {len(by_company)} companies")
    return {
        "chunks": chunks,
        "tokens": token_lists,
        "bm25": bm25,
        "infos": infos,
        "by_company": dict(by_company),
        "by_company_type": dict(by_company_type),
        "table_groups": dict(table_groups),
    }


def _abstain(reason: str) -> list[Document]:
    print(f"[abstain] {reason}")
    return []


def _coverage_years(key: str, doc_type: str) -> set[int]:
    years = set(_REGISTRY["coverage"].get((key, doc_type), set()))
    if not years:
        for (company, _), other in _REGISTRY["coverage"].items():
            if company == key:
                years |= other
    return years


def _query_drop_tokens(question: str, companies: list[str]) -> set[str]:
    drop: set[str] = set()
    for name in companies:
        drop.update(_tokenize(name))
    norm = _phrase_norm(question)
    for broker_key, broker in _REGISTRY["brokers"].items():
        if _phrase_in(norm, broker_key):
            drop.update(_tokenize(broker))
    return drop


def _query_variants(question: str, analysis: dict) -> list[str]:
    variants = [question, analysis.get("asked_fact", "")]
    variants.extend(analysis.get("search_queries") or [])
    output: list[str] = []
    seen: set[str] = set()
    for variant in variants:
        variant = _WS_RE.sub(" ", str(variant or "")).strip()
        if variant and variant.lower() not in seen:
            seen.add(variant.lower())
            output.append(variant)
    return output


def _variant_bm25_scores(index: dict, question: str, analysis: dict) -> list[float]:
    """Maximum BM25 score over the question, the asked fact and LLM-generated paraphrases."""
    chunks = index["chunks"]
    drop = _query_drop_tokens(question, analysis.get("companies") or [])
    combined = [0.0] * len(chunks)
    if index.get("bm25"):
        for variant in _query_variants(question, analysis):
            tokens = [token for token in _tokenize(variant) if token not in drop]
            if not tokens:
                continue
            scores = index["bm25"].get_scores(tokens)
            for i, value in enumerate(scores):
                combined[i] = max(combined[i], float(value))
    return combined


def _candidate_indices(index: dict, question: str, analysis: dict) -> list[int]:
    chunks, infos = index["chunks"], index["infos"]
    keys = [company_key(name) for name in (analysis.get("companies") or [])]
    doc_type = analysis.get("doc_type")
    fiscal_year = analysis.get("fiscal_year")
    scores = _variant_bm25_scores(index, question, analysis)
    drop = _query_drop_tokens(question, analysis.get("companies") or [])
    query_tokens: set[str] = set()
    for variant in _query_variants(question, analysis):
        query_tokens.update(token for token in _tokenize(variant) if token not in drop)
    metric_tokens: set[str] = set()
    for text in [analysis.get("asked_fact", "")] + list(analysis.get("search_queries") or []):
        metric_tokens.update(token for token in _tokenize(text) if token not in drop)
    if not metric_tokens:
        metric_tokens = query_tokens

    def rank(pool: list[int]) -> list[int]:
        def value(i: int) -> float:
            info = infos[i]
            result = scores[i]
            if fiscal_year is not None:
                if fiscal_year in info["years"]:
                    result += 0.6
                elif info["years"]:
                    result -= 0.25
                if info["fiscal_year"] == fiscal_year:
                    result += 0.3
            if info["kind"] == "table_cell":
                result += 0.05
            return result
        return sorted(pool, key=value, reverse=True)

    selected: list[int] = []
    if keys:
        for key in keys:
            pool = index["by_company_type"].get((key, doc_type), [])
            if not pool:
                pool = index["by_company"].get(key, [])
            ranked = rank(pool)
            take = ranked[:10]

            # Add all cells of the table that best matches the asked fact.  This prevents a
            # generic BM25 hit (for example an employees table containing "sales and marketing")
            # from hiding the income-statement row that actually holds the answer.
            groups: list[tuple[int, int, float, list[int]]] = []
            for group_indices in index["table_groups"].values():
                group = [i for i in group_indices
                         if infos[i]["company_key"] == key and infos[i]["doc_type"] == doc_type]
                if not group:
                    continue
                row_tokens: set[str] = set()
                section_tokens: set[str] = set()
                for i in group:
                    row_tokens.update(infos[i]["row_tokens"])
                    section_tokens.update(infos[i]["section_tokens"])
                row_overlap = len(metric_tokens & row_tokens)
                section_overlap = len(metric_tokens & section_tokens)
                maximum = max(scores[i] for i in group)
                groups.append((row_overlap, section_overlap, maximum, group))
            groups.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
            if groups:
                group_count = 3 if len(keys) == 1 else 1
                for _, _, _, group in groups[:group_count]:
                    if fiscal_year is not None:
                        in_year = [i for i in group if fiscal_year in infos[i]["years"]]
                        group = in_year or group
                    take.extend(sorted(group, key=lambda i: scores[i], reverse=True)[:14])
            else:
                take = ranked[:16]
            selected.extend(take)
    else:
        pool = [i for i, info in enumerate(infos) if info["doc_type"] == doc_type]
        if not pool:
            pool = list(range(len(chunks)))
        selected = rank(pool)[:18]

    unique: list[int] = []
    seen: set[int] = set()
    for i in selected:
        if i not in seen:
            seen.add(i)
            unique.append(i)
    return unique[:60]


def _verify_prompt(question: str, analysis: dict, candidates: list[int], index: dict) -> str:
    chunks, infos = index["chunks"], index["infos"]
    lines = [
        "You verify retrieval for company-report question answering.",
        "",
        f"Question: {question}",
        f"Requested companies: {', '.join(analysis.get('companies') or []) or '(not specified)'}",
        f"Requested fiscal year: {analysis.get('fiscal_year')}",
        f"Requested document type: {analysis.get('doc_type')}",
        f"Asked fact: {analysis.get('asked_fact') or '(not specified)'}",
        f"Equivalent phrasings: {'; '.join(analysis.get('search_queries') or []) or '(none)'}",
        "",
        "Candidate passages:",
    ]
    for position, i in enumerate(candidates, 1):
        chunk = chunks[i]
        info = infos[i]
        metadata = chunk.metadata or {}
        header = " | ".join([
            f"[{position}]",
            f"source: {metadata.get('source', '')}",
            f"company: {metadata.get('company', '')}",
            f"fiscal_year: {metadata.get('fiscal_year', '')}",
            f"doc_type: {metadata.get('doc_type', '')}",
            f"kind: {info.get('kind', '')}",
        ])
        text = _WS_RE.sub(" ", chunk.page_content).strip()
        if len(text) > 800:
            text = text[:800]
        lines.extend([header, text])
    lines.extend([
        "",
        "Rules:",
        "- Select the smallest set of passage IDs that contains the exact answer to the question.",
        "- Judge meaning, not wording. The document may use a different but equivalent label or a "
        "more formal financial term; accept it when it states the requested fact. Do not require the "
        "question's exact words to appear in the passage.",
        "- A passage qualifies only if it states the asked fact for the requested company and fiscal "
        "year. Do not infer, calculate, or use outside knowledge.",
        "- For a total metric, a row labelled as a total in a related table is acceptable when it "
        "states the same quantity for the company/year.",
        "- For a numeric question, prefer an exact table value over a rounded narrative value "
        "('about', 'approximately', 'roughly'). If both are present, select the exact table cell.",
        "- For a comparison, select at least one passage for each requested company.",
        "- If the asked fact is not disclosed in any passage, or every passage is about another "
        "company/year, return answerable false and an empty ids list.",
        "- Prefer the passage that gives the exact printed value or name.",
        'Return JSON only: {"answerable": true|false, "ids": [int], "reason": string}',
    ])
    return "\n".join(lines)


def _normalise_verification(raw: dict | None, count: int) -> dict | None:
    if not isinstance(raw, dict) or "answerable" not in raw:
        return None
    ids: list[int] = []
    raw_ids = raw.get("ids")
    if not isinstance(raw_ids, list):
        raw_ids = []
    for item in raw_ids:
        try:
            value = int(item) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= value < count and value not in ids:
            ids.append(value)
    return {"answerable": bool(raw.get("answerable")), "ids": ids,
            "reason": str(raw.get("reason") or "")}


def _llm_verify(question: str, analysis: dict, candidates: list[int], index: dict) -> dict | None:
    raw = _call_llm_json(_verify_prompt(question, analysis, candidates, index), max_tokens=450)
    return _normalise_verification(raw, len(candidates))


def _best_candidate_position(index: dict, analysis: dict, candidates: list[int],
                             key: str | None = None) -> int | None:
    """Deterministic fallback: rank candidates by metric/row/table/year fit."""
    infos, chunks = index["infos"], index["chunks"]
    metric_tokens: set[str] = set()
    for text in [analysis.get("asked_fact", "")] + list(analysis.get("search_queries") or []):
        metric_tokens.update(_tokenize(text))
    if not metric_tokens:
        metric_tokens.update(_tokenize(analysis.get("asked_fact", "")))
    fiscal_year = analysis.get("fiscal_year")
    best_position: int | None = None
    best_score = float("-inf")
    for position, i in enumerate(candidates):
        info = infos[i]
        if key is not None and info["company_key"] != key:
            continue
        content_tokens = set(index["tokens"][i])
        score = (4.0 * len(metric_tokens & info["row_tokens"])
                 + len(metric_tokens & content_tokens)
                 + 0.5 * len(metric_tokens & info["section_tokens"])
                 + (1.0 if info["kind"] == "table_cell" else 0.0))
        if fiscal_year is not None:
            score += 1.0 if fiscal_year in info["years"] else 0.0
        if score > best_score:
            best_score, best_position = score, position
    return best_position


def retrieve(index: Any, question: str) -> list[Document]:
    """Tasks 2 and 3: at most MAX_RETRIEVED chunks, best first, or [] when unanswerable."""
    if not index or not index.get("chunks"):
        return []
    analysis = _analyze_query(question)
    companies = analysis.get("companies") or []
    fiscal_year = analysis.get("fiscal_year")
    doc_type = analysis.get("doc_type")
    chunks = index["chunks"]
    infos = index["infos"]
    keys = [company_key(name) for name in companies]

    # Explicitly defined abstention: company not in the corpus.
    if companies:
        unknown = [name for name, key in zip(companies, keys) if key not in _REGISTRY["companies"]]
        if unknown:
            return _abstain(f"unknown company {unknown[0]!r}")
        # Explicitly defined abstention: year not covered by the requested documents.
        if fiscal_year is not None:
            for key in keys:
                years = _coverage_years(key, doc_type)
                if years and fiscal_year not in years:
                    return _abstain(f"year {fiscal_year} outside coverage for {_company_display(key)}")

    candidates = _candidate_indices(index, question, analysis)
    if not candidates:
        return _abstain("no candidate chunks for the requested company/document type")

    decision = _llm_verify(question, analysis, candidates, index)
    if decision is None:
        # Graceful degradation if the verifier is unavailable: best candidate per company.
        fallback: list[int] = []
        for key in keys or [None]:
            position = _best_candidate_position(index, analysis, candidates, key)
            if position is not None:
                fallback.append(candidates[position])
        return [chunks[i] for i in fallback[:MAX_RETRIEVED]]

    if not decision["answerable"]:
        return _abstain("verifier found no passage stating the asked fact")

    selected_ids = decision["ids"]
    if not selected_ids:
        # A malformed positive decision: use the top candidate(s) rather than returning nothing.
        selected_ids = candidates[:1]

    # A comparison must contain a passage for every requested company.
    if len(keys) >= 2:
        selected_companies = {infos[candidates[i]]["company_key"] for i in selected_ids}
        for key in keys:
            if key not in selected_companies:
                position = _best_candidate_position(index, analysis, candidates, key)
                if position is not None and position not in selected_ids:
                    selected_ids.append(position)

    selected = [candidates[i] for i in selected_ids]
    return [chunks[i] for i in selected[:MAX_RETRIEVED]]


# =============================================================================
# Provided code below. Do not change it.
# =============================================================================

LLM_MODEL = "deepseek-v4-flash"
DOC_TYPES = ("annual_report", "earnings_call", "research_report")

MAX_CHUNK_CHARS = 1500  # characters per chunk
MAX_RETRIEVED = 5       # chunks per question
TIME_LIMIT_SECONDS = 30 * 60

# USD per 1M tokens, only for the cost estimate that the runner prints.
PRICE_LLM_INPUT, PRICE_LLM_OUTPUT = 0.15, 0.60

# Points (Section 2 of the handout).
POINTS = {"1.1": 8, "1.2": 7, "2.1": 5, "2.2": 10, "2.3": 15, "3": 10, "4": 20}
RECALL_ZERO, RECALL_FULL = 0.50, 0.90  # Task 2.3: 0 points at or below RECALL_ZERO, full points from RECALL_FULL
MAX_LINE_CHARS = 400                   # Task 1.1
MIN_PROBES_FOUND = 0.9                 # Task 1.2


class UsageTracker(BaseCallbackHandler):
    """Counts LLM tokens, for the cost estimate. There is no budget."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.llm_calls = self.llm_input_tokens = self.llm_output_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        tokens_in = tokens_out = 0
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                tokens_in += usage.get("input_tokens", 0)
                tokens_out += usage.get("output_tokens", 0)
        with self._lock:
            self.llm_calls += 1
            self.llm_input_tokens += tokens_in
            self.llm_output_tokens += tokens_out

    def cost(self) -> float:
        return (self.llm_input_tokens * PRICE_LLM_INPUT + self.llm_output_tokens * PRICE_LLM_OUTPUT) / 1e6

    def summary(self) -> dict:
        return {"llm_calls": self.llm_calls, "llm_input_tokens": self.llm_input_tokens,
                "llm_output_tokens": self.llm_output_tokens, "cost_usd": round(self.cost(), 4)}


USAGE = UsageTracker()            # your calls
GENERATOR_USAGE = UsageTracker()  # the generator's calls


def _chat(usage: UsageTracker, temperature: float, thinking: bool, max_tokens: int | None) -> ChatDeepSeek:
    return ChatDeepSeek(
        model=LLM_MODEL,
        api_key=os.environ["DEEPSEEK_API_KEY"],
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=3,
        # Thinking mode ignores `temperature` and its tokens count as output.
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        callbacks=[usage],
    )


def make_llm(temperature: float = 0.0, thinking: bool = False, max_tokens: int | None = None) -> ChatDeepSeek:
    """deepseek-v4-flash. Use it for every LLM call you make (only in parse_query, build_index and retrieve)."""
    return _chat(USAGE, temperature, thinking, max_tokens)


# ----------------------------------------------------------------------------- the generator

GENERATOR_PROMPT = """You answer questions about company reports, using only the context below.

Context:
{context}

Question: {question}

Rules:
- Use only the context. The header of each passage says which document it comes from.
- Check that the passage you use is about the company and the fiscal year that the question asks about.
- If the context does not contain the answer, reply exactly NOT_FOUND.
- For a number, reply with that one number only, in the unit the question asks for, without units, words or other numbers (for example: 1913.4).
- For a name (a person, a company, a city, an audit firm or a rating), reply with the name only.

Answer:"""

_generator: ChatDeepSeek | None = None


def format_context(chunks: list[Document]) -> str:
    """The retrieved chunks as the generator sees them: a header from the metadata, then the text."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.metadata or {}
        header = " | ".join(f"{key}: {str(meta[key])[:100]}"
                            for key in ("source", "company", "fiscal_year", "doc_type") if meta.get(key) not in (None, ""))
        parts.append(f"[{i}] {header}\n{chunk.page_content}")
    return "\n\n".join(parts)


def generate(question: str, chunks: list[Document]) -> str:
    """The fixed generator: deepseek-v4-flash answers from the retrieved chunks only."""
    global _generator
    if not chunks:
        return "NOT_FOUND"
    if _generator is None:
        _generator = _chat(GENERATOR_USAGE, 0.0, False, 64)
    prompt = GENERATOR_PROMPT.format(context=format_context(chunks), question=question)
    return str(_generator.invoke(prompt).content).strip()


# ----------------------------------------------------------------------------- loaders

def load_corpus(folder: str | Path) -> dict[str, str]:
    """{file name: raw HTML} for every .html file in the folder."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.html"))}


def load_json(path: str | Path) -> Any:
    """The parsed file, or None if it does not exist (the private set has no answers)."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- scoring

# One number: optional minus sign, optional thousands separators, optional decimals.
NUMBER_RE = re.compile(r"(?<![\d.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
TITLES = {"mr", "mrs", "ms", "dr", "prof", "professor", "sir"}
LEGAL_SUFFIXES = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}


def parse_number(text: str) -> float | None:
    """The single number in the text, or None if there is not exactly one."""
    found = NUMBER_RE.findall(text.replace("\u2212", "-"))
    if len(found) != 1:
        return None
    return float(found[0].replace(",", ""))


def normalize(text: str) -> str:
    """Lower case, no punctuation, no titles, padded with spaces for whole-word matching."""
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("_", " ")
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", text).split() if w not in TITLES]
    return " " + " ".join(words) + " "


def company_key(name: Any) -> str:
    """A company name without case, punctuation or legal suffix: 'Northgate Robotics Inc.' -> 'northgate robotics'."""
    return " ".join(w for w in normalize(name).split() if w not in LEGAL_SUFFIXES)


def squash(text: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip().casefold()


def as_year(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def answer_correct(answer: str, gold: dict) -> bool:
    answer = str(answer or "")
    said_not_found = " not found " in normalize(answer)
    if gold["type"] == "not_found":
        return said_not_found
    if said_not_found:
        return False
    if gold["type"] == "number":
        value = parse_number(answer)
        if value is None:
            return False
        return abs(value - gold["answer"]) <= max(0.01 * abs(gold["answer"]), 0.05)
    names = [gold["answer"], *gold.get("aliases", [])]
    if not any(normalize(name) in normalize(answer) for name in names):
        return False
    return not any(normalize(other) in normalize(answer) for other in gold.get("reject", []))


def table_score(output: Any, table: dict) -> float:
    """Task 1.1, one table: the share of cells found on a line with their row and column labels and
    without the label of another row, halved if the caption is missing."""
    if not isinstance(output, str) or not table["cells"]:
        return 0.0
    lines = [squash(line) for line in output.splitlines()]
    lines = [line for line in lines if line and len(line) <= MAX_LINE_CHARS]
    labels = {squash(row) for row, _, _ in table["cells"]}

    def kept(row: str, col: str, value: str) -> bool:
        row, col, value = squash(row), squash(col), squash(value)
        others = [o for o in labels if o not in row]  # e.g. "total liabilities" may be in "total liabilities and equity"
        return any(row in line and col in line and value in line and not any(o in line for o in others)
                   for line in lines)

    share = sum(kept(*cell) for cell in table["cells"]) / len(table["cells"])
    return share if squash(table["caption"]) in squash(output) else share / 2


def document_problems(chunks: Any, error: str | None, meta: dict, file_name: str) -> list[str]:
    """Task 1.2, one document: why its chunks fail the checks (an empty list means they pass)."""
    if error:
        return [f"error: {error}"]
    if not isinstance(chunks, list) or not chunks:
        return ["no chunks"]
    if not all(isinstance(c, Document) for c in chunks):
        return ["not a list of Document"]
    problems = []
    longest = max(len(c.page_content) for c in chunks)
    if longest > MAX_CHUNK_CHARS:
        problems.append(f"a chunk has {longest} characters")
    for key, ok in (("source", lambda v: v == file_name),
                    ("company", lambda v: company_key(v) == company_key(meta["company"])),
                    ("fiscal_year", lambda v: as_year(v) == meta["fiscal_year"]),
                    ("doc_type", lambda v: v == meta["doc_type"])):
        wrong = [c.metadata.get(key) for c in chunks if not ok(c.metadata.get(key))]
        if wrong:
            problems.append(f"{key} {wrong[0]!r} (expected {meta.get(key, file_name)!r}) on {len(wrong)} chunk(s)")
    text = squash("\n".join(c.page_content for c in chunks))
    missing = [p for p in meta["probes"] if squash(p) not in text]
    if len(missing) > (1 - MIN_PROBES_FOUND) * len(meta["probes"]):
        problems.append(f"text missing from the chunks: {missing[:3]}")
    return problems


def parse_score(parsed: Any, gold: dict) -> float:
    """Task 2.2, one question: the share of the three fields that are right."""
    if not isinstance(parsed, dict):
        return 0.0
    expected = gold["query"]
    companies = parsed.get("companies")
    if isinstance(companies, str):
        companies = [companies]
    right = 0
    if isinstance(companies, (list, tuple)) and {company_key(c) for c in companies} == {company_key(c) for c in expected["companies"]}:
        right += 1
    if "fiscal_year" in parsed and as_year(parsed["fiscal_year"]) == expected["fiscal_year"] and \
            (parsed["fiscal_year"] is None) == (expected["fiscal_year"] is None):
        right += 1
    if parsed.get("doc_type") == expected["doc_type"]:
        right += 1
    return right / 3


def contains(chunk_text: str, printed: str) -> bool:
    """The fact as printed in the document is in the chunk (a number only as a whole number)."""
    text, printed = squash(chunk_text), squash(printed)
    if re.fullmatch(r"[\d,.%-]+", printed):
        return re.search(rf"(?<![\d.,]){re.escape(printed)}(?![\d]|[.,]\d)", text) is not None
    return printed in text


def retrieval_hit(chunks: list[Document], gold: dict) -> bool:
    """For every fact the question needs, a retrieved chunk of a document that states it contains it."""
    return bool(gold["evidence"]) and all(
        any(c.metadata.get("source") == file and contains(c.page_content, printed)
            for c in chunks for file, printed in group)
        for group in gold["evidence"])


def clip(x: float) -> float:
    return max(0.0, min(1.0, x))


# ----------------------------------------------------------------------------- runner

def main() -> None:
    parser = argparse.ArgumentParser(description="FTEC5660 HW4: retrieval for RAG over company reports")
    parser.add_argument("--data-folder", default="public_test",
                        help="folder with corpus/, questions.json and (optionally) the answer files")
    parser.add_argument("--output", default="results.csv")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = load_corpus(folder / "corpus")
    questions = load_json(folder / "questions.json")
    ground_truth = load_json(folder / "ground_truth.json")
    docs_meta = load_json(folder / "docs.json")
    tables = load_json(folder / "tables.json")
    print(f"{len(corpus)} documents, {len(questions)} questions")
    start = time.perf_counter()
    points: dict[str, float] = {}

    # Task 1.1: tables (no model calls allowed)
    if tables:
        before = USAGE.llm_calls
        scores = []
        for table in tables:
            try:
                scores.append(table_score(table_to_text(table["html"]), table))
            except Exception as e:
                print(f"table_to_text failed on a table of {table['source']}: {e!r}")
                scores.append(0.0)
        if USAGE.llm_calls != before:
            print("WARNING: table_to_text called the LLM, which is not allowed (Task 1.1 = 0).")
            scores = [0.0]
        points["1.1"] = POINTS["1.1"] * sum(scores) / len(scores)
        print(f"\nTask 1.1 table_to_text: {sum(scores) / len(scores):.1%} of the table cells kept with their labels")

    # Task 1.2: chunks (no model calls allowed)
    before = USAGE.llm_calls
    chunks_by_file: dict[str, list] = {}
    errors: dict[str, str] = {}
    for file_name, html in corpus.items():
        try:
            chunks_by_file[file_name] = list(chunk_document(file_name, html) or [])
        except Exception as e:
            traceback.print_exc()
            chunks_by_file[file_name], errors[file_name] = [], repr(e)
    called_models = USAGE.llm_calls != before
    if called_models:
        print("WARNING: chunk_document called the LLM, which is not allowed (Task 1.2 = 0).")
    if docs_meta:
        problems = {f: document_problems(chunks_by_file.get(f), errors.get(f), m, f) for f, m in docs_meta.items()}
        passed = sum(not p for p in problems.values()) / len(problems)
        points["1.2"] = 0.0 if called_models else POINTS["1.2"] * passed
        print(f"Task 1.2 chunk_document: {passed:.1%} of the documents pass")
        for f, p in [(f, p) for f, p in problems.items() if p][:5]:
            print(f"  {f}: {'; '.join(p)}")

    # the chunks that retrieve() may return
    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
                  if isinstance(c, Document) and len(c.page_content) <= MAX_CHUNK_CHARS]
    by_text: dict[str, list[Document]] = {}
    for c in all_chunks:
        by_text.setdefault(c.page_content, []).append(c)
    print(f"{len(all_chunks)} chunks to index")

    # Task 2.2: query parsing
    parsed: dict[str, Any] = {}
    for qid, question in questions.items():
        try:
            parsed[qid] = parse_query(question)
        except Exception as e:
            parsed[qid] = f"error: {e!r}"

    # Tasks 2.1, 2.3 and 3: retrieval
    index = build_index(all_chunks)
    index_seconds = time.perf_counter() - start
    print(f"Index built in {index_seconds:.1f}s | {USAGE.summary()}")
    retrieved: dict[str, list[Document]] = {}
    valid: dict[str, bool] = {}
    for qid, question in questions.items():
        try:
            result = retrieve(index, question)
            ok = isinstance(result, (list, tuple)) and len(result) <= MAX_RETRIEVED
            kept = []
            for chunk in list(result or []) if isinstance(result, (list, tuple)) else []:
                matches = by_text.get(getattr(chunk, "page_content", None), [])
                if not matches:
                    ok = False
                    continue
                source = (getattr(chunk, "metadata", None) or {}).get("source")
                kept.append(next((m for m in matches if m.metadata.get("source") == source), matches[0]))
            retrieved[qid], valid[qid] = kept[:MAX_RETRIEVED], ok
        except Exception:
            traceback.print_exc()
            retrieved[qid], valid[qid] = [], False
    retrieval_seconds = time.perf_counter() - start - index_seconds

    # Task 4: the fixed generator
    def answer(qid: str) -> str:
        try:
            return generate(questions[qid], retrieved[qid])
        except Exception as e:
            print(f"Generator failed on {qid}: {e!r}")
            return ""

    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = dict(zip(questions, pool.map(answer, questions)))
    total_seconds = time.perf_counter() - start

    rows = []
    for qid, question in questions.items():
        sources = sorted({c.metadata.get("source", "") for c in retrieved[qid]})
        row = {"id": qid, "category": "", "question": question, "parsed": json.dumps(parsed[qid], default=str),
               "parse_score": "", "retrieved": ";".join(sources), "valid": valid[qid], "retrieval_hit": "",
               "answer": answers[qid], "correct": "", "expected": ""}
        if ground_truth and qid in ground_truth:
            gold = ground_truth[qid]
            row["category"] = gold["category"]
            row["parse_score"] = round(parse_score(parsed[qid], gold), 3)
            row["retrieval_hit"] = retrieval_hit(retrieved[qid], gold) if gold["evidence"] else ""
            row["correct"] = answer_correct(answers[qid], gold)
            if not row["correct"]:
                row["expected"] = gold["answer"]
        rows.append(row)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")

    if ground_truth:
        graded = [r for r in rows if r["id"] in ground_truth]
        answerable = [r for r in graded if ground_truth[r["id"]]["evidence"]]
        unanswerable = [r for r in graded if not ground_truth[r["id"]]["evidence"]]
        parse_mean = sum(r["parse_score"] for r in graded) / len(graded)
        non_empty = sum(r["valid"] and bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        recall = sum(r["retrieval_hit"] for r in answerable) / max(len(answerable), 1)
        kept = sum(bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        rejected = sum(not r["retrieved"] for r in unanswerable) / max(len(unanswerable), 1)
        accuracy = sum(r["correct"] for r in graded) / len(graded)
        points["2.1"] = POINTS["2.1"] * non_empty
        points["2.2"] = POINTS["2.2"] * parse_mean
        points["2.3"] = POINTS["2.3"] * clip((recall - RECALL_ZERO) / (RECALL_FULL - RECALL_ZERO))
        points["3"] = POINTS["3"] * clip(kept + rejected - 1)
        points["4"] = POINTS["4"] * accuracy
        print(f"Task 2.1 valid, non-empty retrieval on answerable questions: {non_empty:.1%}")
        print(f"Task 2.2 parse_query fields right: {parse_mean:.1%}")
        print(f"Task 2.3 retrieval recall@{MAX_RETRIEVED} on answerable questions: {recall:.1%}")
        print(f"Task 3   answerable questions with chunks: {kept:.1%} | unanswerable questions with []: {rejected:.1%}")
        print(f"Task 4   answer accuracy: {accuracy:.1%}")
        by_category: dict[str, list[tuple]] = {}
        for r in graded:
            by_category.setdefault(r["category"], []).append((r["correct"], r["retrieval_hit"]))
        print("\nBy category       accuracy   recall")
        for category, results in sorted(by_category.items()):
            hits = [h for _, h in results if h != ""]
            recall_text = f"{sum(hits) / len(hits):.1%}" if hits else "-"
            print(f"  {category:<14}{sum(c for c, _ in results) / len(results):>9.1%}{recall_text:>9}")

    if points:
        print("\nEstimated points (the grade uses the private set):")
        for task in POINTS:
            if task in points:
                print(f"  Task {task:<4}{points[task]:6.2f} / {POINTS[task]}")
        print(f"  Total    {sum(points.values()):6.2f} / {sum(POINTS[t] for t in points)}")

    print(f"\nYour usage: {USAGE.summary()}")
    print(f"Generator usage: {GENERATOR_USAGE.summary()}")
    print(f"Time: {total_seconds:.1f}s (index {index_seconds:.1f}s, retrieval {retrieval_seconds:.1f}s)")
    if total_seconds > TIME_LIMIT_SECONDS:
        print(f"WARNING: the run took longer than the {TIME_LIMIT_SECONDS // 60}-minute limit.")


if __name__ == "__main__":
    main()
