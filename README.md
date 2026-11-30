# FTEC5660 Homework 4 — Retrieval for RAG over Company Reports

This repository implements the retrieval half of a RAG assistant over annual reports, earnings-call
transcripts and equity-research reports.

```bash
python3 hw4.py --data-folder public_test
python3 ablation.py --data-folder public_test
```

---

## Homework 4 solution

### Pipeline

```mermaid
flowchart LR
    A[HTML corpus] --> B[Table parser<br/>grid, headers, caption]
    A --> C[Structural metadata<br/>title, h1, cover, sections]
    B --> D[Table-cell chunks<br/>row + column + value]
    C --> E[Narrative chunks<br/>cover, paragraphs, list items]
    D --> F[Corpus registry<br/>companies, brokers,<br/>year coverage]
    E --> F
    F --> G[BM25Plus index<br/>chunks + table groups]
    Q[Question] --> P[LLM query analysis<br/>companies, year, doc type,<br/>asked fact, paraphrases]
    P --> H[Deterministic filters<br/>unknown company,<br/>year coverage]
    G --> I[Multi-query BM25<br/>+ table-group candidates]
    H --> I
    I --> J[LLM verifier/reranker<br/>per company, exact vs rounded]
    J --> K[Answerability decision<br/>and at most 5 chunks]
    K --> L[Fixed generator]
    L --> M[Answer or NOT_FOUND]
```

```text
HTML ──► table grid ──► cell chunks ─┐
   └───► narrative chunks ───────────┼──► registry + BM25 index + table groups
Question ──► LLM analysis ──► explicit filters ──► multi-query BM25 ──► LLM verifier ──► chunks
                                                                                     │
                                                                                     ▼
                                                                              fixed generator
```

HTML documents are parsed structurally: tables become a grid so every value keeps its row label,
column header and caption, while narrative text keeps its section heading. It is chunked at two
granularities: one chunk per table cell, because a table question needs one exact value tied to a
specific year, and section-level narrative chunks, because fact questions about officers, guidance or
ratings depend on surrounding prose. Every chunk carries source, company, fiscal year and document
type; these fields drive filtering, which is essential because similar company names and two-year
table columns make lexical similarity alone unreliable. The index is BM25Plus over chunks plus
table-level groups, keeping retrieval cheap and reproducible while allowing the whole relevant
statement to be considered. An LLM extracts the companies, year, document type, asked fact and
paraphrase queries from the question, because wording varies; deterministic company/year checks
handle clearly impossible questions. Candidates are then reranked by an LLM verifier that prefers
exact table values over rounded narrative, selects one passage per company for comparisons, and
abstains when no candidate states the asked fact. This division — metadata and exact cells for
precision, BM25 for recall and reproducibility, LLM semantics only where wording and answerability
require it — was chosen to generalize beyond the public question wording.

### Ablation study

`ablation.py` builds each configuration in memory. B0 is the handout baseline; each later row
changes one component.

| Variant | Chunking | Retrieval | Parse | Recall@5 | Kept | Rejected | Task-3 | Answer acc. |
|---|---|---|---:|---:|---:|---:|---:|---:|
| B0 naive | `RecursiveCharacterTextSplitter` on `get_text()` | BM25 top-5 (lower-cased whitespace tokens), no parsing, never `[]` | – | 39.1% | 100.0% | 0.0% | 0.0% | 48.3% |
| V1 + `table_to_text` | table-aware cell/paragraph chunks | BM25 top-5, no metadata, never `[]` | – | 8.7% | 100.0% | 0.0% | 0.0% | 30.0% |
| V2 + LLM parse/metadata | table-aware chunks | LLM parse + company/doc-type filter + BM25 top-5, never `[]` | 100.0% | 97.8% | 100.0% | 35.7% | 35.7% | 100.0% |
| V3 + multi-query/table groups | table-aware chunks | parse + paraphrases + table-group candidates + balanced top-5, never `[]` | 100.0% | 78.3% | 100.0% | 35.7% | 35.7% | 95.0% |
| V4 + LLM rerank | table-aware chunks | V3 + LLM verifier/rerank; ignores `answerable=false` | 100.0% | 100.0% | 100.0% | 35.7% | 35.7% | 100.0% |
| V5 full | table-aware chunks | V4 + LLM answerability/abstention | 100.0% | 100.0% | 100.0% | **100.0%** | **100.0%** | **100.0%** |

- **B0 → V1:** table-aware chunks alone reduce recall to 8.7%. Short cells are precise, but without
  company/document filtering BM25 often returns a cell from the wrong company or table.
- **V1 → V2:** LLM parsing plus metadata filtering is the largest gain: recall 8.7% → 97.8% and
  accuracy 30% → 100%. Similar company names and overlapping year columns make this filtering
  necessary.
- **V2 → V3:** paraphrases and table-group candidates without a verifier reduce recall to 78.3% and
  accuracy to 95.0%. Extra lexical matches such as “Sales and marketing” can outrank the requested
  total, and a fixed top-5 cannot resolve the ambiguity.
- **V3 → V4:** the LLM reranker restores recall and accuracy to 100%. It selects exact table values
  over rounded narrative and keeps one passage per company in comparisons.
- **V4 → V5:** LLM answerability raises rejected from 35.7% to 100% while kept remains 100%, which is
  the Task 3 gain. Without it, undisclosed facts still receive passages.

### Error analysis

The full pipeline makes no errors on `public_test`: 60/60 answers, 46/46 retrieval hits, and 14/14
unanswerable questions rejected, for a total of **75.00 / 75**.

V2 has one retrieval miss on comparison q023: its five BM25 chunks are dominated by
cash-flow-statement cells from one company, so the exact balance-sheet cells for both companies are
not all present. The generator still answers correctly, which is why V2 accuracy is 100% while recall
is 97.8%. V3 has three comparison errors (q022, q023, q031): its expanded candidate list contains the
right tables but the fixed top-5 is unbalanced or selects a segment/narrative passage instead of the
requested total. The verifier in V4/V5 fixes this. V1 shows the other extreme: short table cells
without metadata are frequently retrieved from the wrong company or table, giving only 8.7% recall
and 30% accuracy.

Several risks remain:
- LLM output can vary slightly between runs.
- Retrieval may miss unusual table layouts or metrics whose wording does not overlap the question.
- Private documents may use a different ticker format.
- A single-company question may require more facts than fit in five chunks.
- Unusual merged table columns may produce imperfect labels.
The main mitigations are deterministic company/year filters, table-group expansion, a preference for exact table values, and a best-candidate fallback.
