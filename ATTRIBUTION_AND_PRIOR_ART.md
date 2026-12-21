# Attribution and Prior Art

`rag-chunk-ranker` is a clean-room, stdlib-only Python implementation of the Okapi BM25 probabilistic relevance ranking framework:

1. **Okapi BM25**: Stephen E. Robertson, Steve Walker, Susan Jones, Micheline Hancock-Beaulieu, and Mike Gatford, *"Okapi at TREC-3"*, NIST Special Publication 500-225 (1995), pp. 109-126.
2. **Probabilistic Relevance Framework**: Stephen Robertson and Hugo Zaragoza, *"The Probabilistic Relevance Framework: BM25 and Beyond"*, Foundations and Trends in Information Retrieval, Vol. 3, No. 4 (2009), pp. 333-389.
3. **Deterministic Tie-Breaking**: Document index tie-breaking ensures reproducible chunk ordering across runs, aligning with deterministic retrieval benchmarks.

## Related Open-Source Tools

- [org-brain-generator](https://github.com/Amarel-Taylor-Scott/org-brain-generator) (MIT): Multi-Silo Org Brain generator with 0-100 analog confidence calibration and MCP server.
- [rag-chunk-scorer](https://github.com/Amarel-Taylor-Scott/rag-chunk-scorer) (MIT): Chunker comparison and recall@k scorer.
- [Teleion Labs](https://teleionlabs.com/): Free hosted remote MCP Org Brain.

No third-party library code is vendored in this repository. All source code is MIT-licensed.
