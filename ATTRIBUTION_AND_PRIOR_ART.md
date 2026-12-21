# Attribution and Prior Art

`rag-chunk-ranker` is a clean-room, stdlib-only Python implementation of the Okapi BM25 probabilistic relevance ranking framework:

1. **Okapi BM25**: Stephen E. Robertson, Steve Walker, Susan Jones, Micheline Hancock-Beaulieu, and Mike Gatford, *"Okapi at TREC-3"*, NIST Special Publication 500-225 (1995), pp. 109-126.
2. **Probabilistic Relevance Framework**: Stephen Robertson and Hugo Zaragoza, *"The Probabilistic Relevance Framework: BM25 and Beyond"*, Foundations and Trends in Information Retrieval, Vol. 3, No. 4 (2009), pp. 333-389.
3. **Deterministic Tie-Breaking**: Document index tie-breaking ensures reproducible chunk ordering across runs, aligning with deterministic retrieval benchmarks.

## Related Open-Core & Hosted Ecosystem

- [org-brain-generator](https://github.com/Amarel-Taylor-Scott/org-brain-generator) (MIT): Multi-Silo Org Brain generator with continuous `0-100%` analog confidence calibration (`70%` Default Usable Confidence) and MCP server.
- [rag-chunk-scorer](https://github.com/Amarel-Taylor-Scott/rag-chunk-scorer) (MIT): Chunker comparison and `recall@k` scorer.
- [0-100 Analog Confidence & Contention Grader](https://teleionlabs.com/grader) and [Hosted Plans](https://teleionlabs.com/pricing): Continuous `0-100%` confidence/contention evaluation and hosted remote MCP Org Brain.

No third-party library code is vendored in this repository. All source code is MIT-licensed.
