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
flowchart TD
    A[HTML corpus] --> B[Table parser]
    A --> C[Metadata parser]
    B --> D[Table-cell chunks]
    C --> E[Narrative chunks]
    D --> F[Corpus registry]
    E --> F
    F --> G[BM25 index + table groups]
    Q[Question] --> P[LLM query analysis]
    P --> H[Company/year filters]
    G --> I[Candidate chunks]
    H --> I
    I --> J[LLM verifier/reranker]
    J --> K[Top chunks or abstain]
    K --> L[Fixed generator]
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

| Variant | Parse | Recall@5 | Kept | Rejected | Task-3 | Answer acc. |
|---|---:|---:|---:|---:|---:|---:|
| B0 naive | – | 39.1% | 100.0% | 0.0% | 0.0% | 48.3% |
| V1 + table chunks | – | 8.7% | 100.0% | 0.0% | 0.0% | 30.0% |
| V2 + metadata | 100.0% | 97.8% | 100.0% | 35.7% | 35.7% | 100.0% |
| V3 + paraphrases/table groups | 100.0% | 78.3% | 100.0% | 35.7% | 35.7% | 95.0% |
| V4 + LLM rerank | 100.0% | 100.0% | 100.0% | 35.7% | 35.7% | 100.0% |
| V5 full | 100.0% | 100.0% | 100.0% | **100.0%** | **100.0%** | **100.0%** |

Variant definitions:

- **B0** — `get_text()` + `RecursiveCharacterTextSplitter`; BM25 top-5 over the whole corpus;
  no query parsing; never returns `[]`.
- **V1** — B0 + `table_to_text`; one chunk per table cell plus narrative chunks; no metadata
  filtering.
- **V2** — V1 + LLM query parsing and company/document-type metadata filtering; still BM25 top-5
  and never returns `[]`.
- **V3** — V2 + LLM paraphrase queries and table-group candidate expansion; balanced top-5; still
  never returns `[]`.
- **V4** — V3 + LLM verifier/reranker; uses the verifier's selected IDs but ignores
  `answerable=false`.
- **V5** — V4 + LLM answerability/abstention; this is the full submitted pipeline.

Ablation analysis:

**B0 → V1: add table-aware chunks.**
Recall falls from 39.1% to 8.7%. Cell chunks are precise once the right table is found, but without
company/document filtering BM25 often returns a cell from another company or another table. Table
chunking improves precision, not retrieval scope.

**V1 → V2: add LLM parsing and metadata filtering.**
This is the largest gain: recall rises from 8.7% to 97.8% and answer accuracy from 30% to 100%.
Company and document-type filtering removes the wrong-company and wrong-document passages that
dominate the unfiltered BM25 ranking.

**V2 → V3: add paraphrases and table-group candidates.**
Recall falls from 97.8% to 78.3% and accuracy from 100% to 95.0%. V3 enlarges the candidate pool but
adds no semantic selector. Expanded lexical queries promote generic matches — for example, “Sales
and marketing” can outrank the revenue row in a sales question — and table groups add many plausible
rows. The final top-5 is still chosen lexically, so high-scoring wrong rows can displace the
requested total.

**V3 → V4: add the LLM verifier/reranker.**
Recall and accuracy return to 100%. Given the same candidate pool, the verifier selects the passage
that actually states the requested fact, prefers exact table values over rounded narrative, and
keeps one passage per company in comparisons.

**V4 → V5: add LLM answerability/abstention.**
Rejected rises from 35.7% to 100% while kept remains 100%. The verifier can now return
`answerable=false` when no candidate states the asked fact, which removes the remaining
unanswerable questions and earns the Task 3 gain.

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

The main mitigations are deterministic company/year filters, table-group expansion, a preference for
exact table values, and a best-candidate fallback.
