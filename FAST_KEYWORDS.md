High-Throughput Keyword Extraction

Overview
- `fast_keyword_extract.py` implements GPU-accelerated, batched keyword extraction over large HTML corpora.
- It uses a fast SentenceTransformer on the GPU plus a compact n‑gram candidate generator and MMR.
- Target throughput: 10k pages < 10 minutes (≈16.7 pages/sec) on RTX 4090 + i9 + fast SSD.

Quick Start
- Install deps (once): `pip install sentence-transformers scikit-learn beautifulsoup4 lxml torch`
- Run: `python fast_keyword_extract.py <HTML_ROOT> --out out/keywords.tsv`
  - Example: `python fast_keyword_extract.py output/Aztekweb/20250905_141437 --batch 128 --top_n 12 --ngram_max 2 --vec_max_features 600`
- Output: TSV with `file_path<TAB>kw1, kw2, ...`

Recommended Settings
- Model: `sentence-transformers/all-MiniLM-L6-v2` (default) or `BAAI/bge-small-en-v1.5` (quality↑, still fast)
- Batch sizes (4090): `--batch 128` or `256` for larger corpora
- Candidates per doc: `--vec_max_features 400..800`
- N‑grams: `--ngram_max 2` (speed/quality balance)

Notes
- The extractor removes boilerplate (scripts, nav/header/footer/aside) before analysis.
- Very small pages are skipped by default: `--min_doc_chars 200`.
- MMR diversity: `--diversity 0.7` (good default; lower to increase topical focus).

Throughput Guidance
- With a 4090, FP16 embeddings and 600 candidates/doc, ~50–150k phrase embeddings/sec is typical.
- For 10k pages: aim for ≤600 candidates/page and batch size ≥128.

Refinement (Optional)
- For premium quality, re-run a small subset (e.g., top landing pages) through an LLM-based re-ranker.
- Keep this out of the main bulk run to preserve throughput.

