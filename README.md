# SEO Topic Modeling & Content Pillar Pipeline

An end-to-end Python pipeline for SEO-oriented topic modeling. This project crawls websites, extracts high-value keywords, builds content pillars using seeded BERTopic, and generates AI-driven topic descriptions.

## 🚀 Overview

The pipeline consists of four main stages:
1.  **Crawl:** Collect HTML pages from a sitemap or by crawling a website.
2.  **Extract:** Identify high-relevance keywords and keyphrases from each page using transformer-based models (KeyBERT/MMR) or LLMs (Ollama).
3.  **Model:** Group pages into SEO-friendly "Content Pillars" using BERTopic, seeded with navigation menu labels for better alignment with site structure.
4.  **Describe & Assign:** Generate SEO descriptions for each pillar and map all site pages to their most relevant topics.

## 🛠️ Key Components

| Module | Description |
| :--- | :--- |
| `content_pillar_etl.py` | **Main Orchestrator.** Coordinates the full Crawl -> Extract -> Topic Model pipeline. |
| `crawler.py` | Multi-threaded website crawler using standard libraries. Saves HTML to JSONL. |
| `fast_keyword_extract.py` | High-throughput keyword extractor using `sentence-transformers` and MMR diversity. |
| `topic_modeling.py` | Core BERTopic implementation with "Nav-Seeding" and expansion logic. |
| `assign_pages_to_topics.py` | Maps pages to topics using blended embedding similarity (Text + Keywords). |
| `topic_descriptions.py` | Generates SEO descriptions for topics via Ollama/LLM. |
| `keyword_extractor.py` | Standalone KeyBERT-based keyword extraction utility. |
| `ollama_keyword_extract.py` | Pure LLM-based keyword extraction using Ollama. |

## 📦 Installation

Ensure you have Python 3.12+ installed.

```bash
# Install core dependencies
pip install .

# Install with all optional features (BERTopic, LLM, Fast Parsing)
pip install ".[all]"
```

*Note: For the fastest performance, `selectolax` and `orjson` are recommended (included in `[fast]` or `[all]`).*

## 📖 Usage Instructions

### 1. Unified Pipeline (Recommended)
The easiest way to run the full process is via `content_pillar_etl.py`. Configure your settings in `config.toml`.

```bash
python content_pillar_etl.py --config config.toml --start_url https://example.com
```

### 2. Standalone Crawling
```bash
python crawler.py https://example.com --max-pages 500 --workers 10
```

### 3. Fast Keyword Extraction
Extract keywords from a folder of HTML files or a JSONL crawl result.

```bash
python fast_keyword_extract.py ./output/MySite --top_n 15 --format jsonl
```

### 4. Topic Modeling
Run BERTopic on a sitemap or local HTML folder.

```bash
python topic_modeling.py --sitemap https://example.com/sitemap.xml --out ./out
```

### 5. Assignment & Descriptions
After generating topics, use these scripts to finalize your content strategy:

```bash
# Generate SEO descriptions for topics
python topic_descriptions.py --input out/seed_topic_map.json --model qwen2.5:3b-instruct

# Assign pages to topics based on similarity
python assign_pages_to_topics.py --seeds out/seed_topic_map.json --pages pages.csv
```

## ⚙️ Configuration

Copy `config.example.toml` to `config.toml` and adjust the parameters:

-   `[etl]`: Crawl limits, workers, and input/output paths.
-   `[extractor]`: Keyword extraction settings (n-grams, diversity, model).
-   `[topics]`: BERTopic settings (min topic size, seed expansion thresholds).

## 💡 Code Guidance

-   **Adding New Extractors:** Implement your logic in a new script or add a method to `KeywordExtractor` in `keyword_extractor.py`.
-   **Customizing Seeds:** Modify `extract_nav_anchors` in `topic_modeling.py` to change how initial topic seeds are discovered.
-   **Blending Vectors:** Adjust weights (`W_NAME`, `W_KEYS`, etc.) in `assign_pages_to_topics.py` to tune how pages are matched to pillars.

## 📄 License
MIT
