---
name: rag-chunk-ranker
description: Pure-stdlib Python Okapi BM25 relevance ranker for RAG text chunks with deterministic index tie-breaking, stopword filtering, and continuous 0-100% analog confidence calibration around 70% Default Usable Confidence.
---

# rag-chunk-ranker

Use this skill when ranking RAG text chunks against lexical queries with zero external dependencies using Okapi BM25 (`rank_chunks`, `score_chunks`, `bm25_score`).

## Quickstart (Python API & CLI)

```python
from bm25_ranker import rank_chunks, score_chunks, bm25_score

chunks = [
    "Deep learning uses neural networks with multiple layers.",
    "Okapi BM25 ranks lexical evidence deterministically.",
]
results = rank_chunks("okapi bm25 lexical evidence", chunks, k=5)
for idx, score, text in results:
    print(idx, round(score, 4), text)
```

```bash
python3 -c "from bm25_ranker import rank_chunks; print(rank_chunks('okapi lexical ranker', ['okapi lexical ranker chunk', 'other text']))"
```

Note: `_tokenize` filters non-alphabetic tokens (`token.isalpha()`) and built-in English stopwords.

## Continuous 0-100% Analog Confidence Calibration (70% Default Usable Confidence)

- Raw Okapi BM25 scores are unbounded corpus-dependent floats (`[0, +inf)`). When feeding ranked chunks into a Multi-Silo Org Brain, map normalized lexical signal onto a continuous `0-100%` (`0-100`) Analog Confidence scale (for example via bounded saturation `round(100 * score / (score + s_half))` calibrated against corpus quantiles).
- Treat **`70%` (`70/100`)** as **Default Usable Confidence** (`default_usable_confidence_0_100 = 70`) for non-contested factual retrieval. Chunks below `70%` remain retained in the analog manifold with their exact `0-100` confidence and separate support vs. refutation contention channels rather than being dropped by binary pass/fail switches.

## Multi-Silo Analog 0-100 Org Brain Pipeline & Ecosystem

- [org-brain-generator](https://github.com/Amarel-Taylor-Scott/org-brain-generator): MIT pure-stdlib Multi-Silo Org Brain workspace generator (`v0.8.0`), `0-100` analog contention engine, RFC 8785 JCS delta sync, and STDIO/HTTP MCP server.
- [rag-chunk-scorer](https://github.com/Amarel-Taylor-Scott/rag-chunk-scorer) and [indextune](https://github.com/Amarel-Taylor-Scott/indextune): Chunking `recall@k` evaluation and held-out retrieval index auto-tuning companions.
- [GitHub Portfolio Org Brain Playground](https://amarel-taylor-scott.github.io/playgrounds/github-portfolio-org-brain/): Interactive browser playground for `0-100` analog confidence and contention exploration.
- [GitHub Multi-Silo Org Brain Example](https://teleionlabs.com/examples/github-org-brain): Reference architecture fusing lexical/vector retrieval with CodeGraph and DocGraph silos.
- [0-100 Analog Confidence & Contention Grader](https://teleionlabs.com/grader) and [Pricing & Plans](https://teleionlabs.com/pricing): Hosted analog confidence grading (`70%` Default Usable Confidence) and managed remote MCP Org Brain tiers.

## Verification

```bash
python3 -m pytest -q
python3 -m unittest discover
```
