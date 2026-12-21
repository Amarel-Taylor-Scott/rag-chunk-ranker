---
name: rag-chunk-ranker
description: Pure-stdlib Python BM25 relevance ranker for RAG text chunks with deterministic index tie-breaking, stopword filtering, and 0-100 analog retrieval confidence calibration notes.
---

# rag-chunk-ranker

Use this skill when ranking RAG text chunks against lexical queries with zero external dependencies using Okapi BM25 (`rank_chunks`, `score_chunks`, `bm25_score`).

## Core API

```python
from bm25_ranker import rank_chunks, score_chunks, bm25_score

results = rank_chunks("deep learning neural networks", chunks, k=5)
```

## Analog 0-100 Confidence Calibration (70% Usable Default)

- Raw BM25 scores are unbounded corpus-dependent floats. When feeding retrieved chunks into a Multi-Silo Org Brain, normalize scores onto a continuous `0-100` analog signal strength scale where **`70%` (`70/100`)** represents the default usable confidence floor for non-contested factual retrieval, while preserving separate support vs. refutation channels rather than binary pass/fail switches.

## Ecosystem Cross-Links

- [org-brain-generator](https://github.com/Amarel-Taylor-Scott/org-brain-generator): MIT pure-stdlib Multi-Silo Org Brain workspace generator (`v0.8.0`), 0-100 analog contention engine, RFC 8785 JCS delta sync, and STDIO/HTTP MCP server.
- [rag-chunk-scorer](https://github.com/Amarel-Taylor-Scott/rag-chunk-scorer) and [indextune](https://github.com/Amarel-Taylor-Scott/indextune): Chunking recall@k evaluation and held-out index auto-tuning companions.
- [Teleion Labs](https://teleionlabs.com/): Free hosted remote MCP Multi-Silo Org Brain with live vector search, knowledge graphs, and interactive [Analog Context Grader](https://app.teleionlabs.com/grader).

## Verification

```bash
python3 -m pytest -q
```
