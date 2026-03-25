from __future__ import annotations
import argparse
import json
import logging
import os
from pathlib import Path
from typing import List, Tuple

logger = logging.getLogger(__name__)

import fast_keyword_extract as fke
from fast_keyword_extract import ExtractConfig, find_html_files, load_texts_parallel
from helpers import load_config, coalesce, parse_phrases, latest_crawl_path, rebuild_url
from crawler import Crawler
import topic_modeling as tm


def extract_to_jsonl(
    crawl_path: str,
    out_jsonl: str,
    cfg: ExtractConfig,
    readers: int | None = None,
    refine: str = "none",
    refine_model: str = "qwen2.5:3b-instruct",
    refine_num_ctx: int = 8192,
    refine_temperature: float = 0.1,
    refine_keep_alive: str = "300m",
    refine_max_tokens: int = 200,
    ensure_phrases: list[str] | None = None,
    html_parser: str = "auto",
    early_text_tokens: int | None = None,
) -> Tuple[int, float]:
    from time import perf_counter

    html_paths = find_html_files(crawl_path)
    t0 = perf_counter()
    texts = load_texts_parallel(
        html_paths,
        max_workers=readers or min(32, (os.cpu_count() or 8)),
        parser=html_parser,
        early_tokens=early_text_tokens,
    )

    # Filter small docs
    keep = [i for i, t in enumerate(texts) if len(t) >= cfg.min_doc_chars]
    kept_paths = [html_paths[i] for i in keep]
    kept_texts = [texts[i] for i in keep]

    extractor = fke.FastKeywordExtractor(cfg)
    cache = fke.CandidateEmbeddingCache(device=extractor._embed.device)
    refiner = None
    if refine != "none":
        refiner = fke.OllamaRefiner(refine_model, num_ctx=refine_num_ctx, temperature=refine_temperature, keep_alive=refine_keep_alive)

    out = Path(out_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(out, "w", encoding="utf-8") as f:
        for i in range(0, len(kept_texts), cfg.batch_size):
            chunk = kept_texts[i : i + cfg.batch_size]
            cpaths = kept_paths[i : i + cfg.batch_size]
            kws_batch = extractor.extract_batch_with_cache(chunk, cache)
            if refiner is not None:
                refined: List[List[str]] = []
                for j, kws in enumerate(kws_batch):
                    if refine == "low":
                        refined.append(refiner.refine_low(kws, cfg.top_n))
                    elif refine == "medium":
                        ctx = fke._first_tokens(chunk[j], refine_max_tokens)
                        refined.append(refiner.refine_medium(ctx, kws, cfg.top_n))
                    elif refine == "high":
                        ctx = fke._first_tokens(chunk[j], refine_max_tokens)
                        refined.append(refiner.refine_high(ctx, cfg.top_n))
                    else:
                        refined.append(kws)
                kws_batch = refined
            # Ensure phrases if present in text
            if ensure_phrases:
                lower_texts = [t.lower() for t in chunk]
                norm_phrases = [(p, p.lower()) for p in ensure_phrases]
                for j in range(len(kws_batch)):
                    kws_set = set(kws_batch[j])
                    ensured_order: list[str] = []
                    for original, lowerp in norm_phrases:
                        if lowerp in lower_texts[j] and original not in kws_set:
                            ensured_order.append(original)
                    if ensured_order:
                        kws_batch[j] = (ensured_order + kws_batch[j])[: cfg.top_n]
            for p, kws in zip(cpaths, kws_batch):
                url = rebuild_url(str(p), crawl_path)
                f.write(json.dumps({"url": url, "keywords": kws}, ensure_ascii=False) + "\n")
                count += 1

    elapsed = perf_counter() - t0
    return count, elapsed


def _parse_cli() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Content pillar ETL: extract keywords to JSONL using fast extractor.")
    ap.add_argument("--config", default="config.toml", help="Path to config file (TOML or JSON)")
    ap.add_argument("--company", default=None, help="Company folder under output/ (overrides config)")
    ap.add_argument("--root", default=None, help="Root output folder containing crawls (overrides config)")
    ap.add_argument("--out", default=None, help="Destination JSONL path (overrides config)")
    ap.add_argument("--jsonl_in", default=None, help="Optional path to crawl JSONL with {url, html}")
    # Crawl controls
    ap.add_argument("--start_url", default=None, help="If provided (or in config), run crawler first to gather pages")
    ap.add_argument("--crawl_max_pages", type=int, default=None)
    ap.add_argument("--crawl_max_depth", type=int, default=None)
    ap.add_argument("--crawl_workers", type=int, default=None)
    ap.add_argument("--crawl_delay", type=float, default=None)
    ap.add_argument("--crawl_include_query", type=str, default=None)
    ap.add_argument("--crawl_no_robots", type=str, default=None)
    # Optional overrides
    ap.add_argument("--readers", type=int, default=None)
    ap.add_argument("--html_parser", choices=["auto","selectolax","lxml","bs4"], default=None)
    ap.add_argument("--early_text_tokens", type=int, default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--top_n", type=int, default=None)
    ap.add_argument("--ngram_min", type=int, default=None)
    ap.add_argument("--ngram_max", type=int, default=None)
    ap.add_argument("--vec_max_features", type=int, default=None)
    ap.add_argument("--vec_max_df", type=float, default=None)
    ap.add_argument("--diversity", type=float, default=None)
    ap.add_argument("--min_doc_chars", type=int, default=None)
    ap.add_argument("--pos_filter", choices=["none", "noun_phrases", "compound_phrases"], default=None)
    ap.add_argument("--pos_max_len", type=int, default=None)
    ap.add_argument("--keep_stopwords", type=str, default=None)
    ap.add_argument("--pre_trim_tokens", type=int, default=None)
    ap.add_argument("--aggressive_stopwords", type=str, default=None)
    ap.add_argument("--mmr_preselect", type=int, default=None)
    ap.add_argument("--mmr_preselect_multiplier", type=int, default=None)
    ap.add_argument("--cand_batch", type=int, default=None)
    ap.add_argument("--doc_embed_batch", type=int, default=None)
    ap.add_argument("--cand_prefilter_top_k", type=int, default=None)
    ap.add_argument("--use_corpus_cache", type=str, default=None)
    ap.add_argument("--ensure_phrases", default=None, help="Comma-separated list or JSON array of phrases (overrides config)")
    # Refinement
    ap.add_argument("--refine", choices=["none", "low", "medium", "high"], default=None)
    ap.add_argument("--refine_model", default=None)
    ap.add_argument("--max_tokens", type=int, default=None)
    ap.add_argument("--ollama_num_ctx", type=int, default=None)
    ap.add_argument("--ollama_temperature", type=float, default=None)
    ap.add_argument("--ollama_keep_alive", default=None)
    # Topic modeling (Step 3)
    ap.add_argument("--no_topics", action="store_true", help="Skip topic modeling (BERTopic) step")
    ap.add_argument("--topics_out", default=None, help="Output directory for topic modeling artifacts")
    ap.add_argument("--topic_embedding_model", default=None, help="Embedding model for seed expansion & BERTopic")
    ap.add_argument("--topics_limit", type=int, default=None, help="Max pages from JSONL to use for topic modeling")
    ap.add_argument("--topics_per_class", action="store_true", help="Enable topics_per_class using weak nav labels")
    ap.add_argument("--topics_min_df", type=int, default=None, help="Min DF for vocab when expanding seeds (default: 3)")
    ap.add_argument("--topics_per_seed", type=int, default=None, help="Expanded terms per seed (default: 7)")
    ap.add_argument("--topics_min_sim", type=float, default=None, help="Min cosine similarity for expansion (default: 0.35)")
    ap.add_argument("--topics_min_topic_size", type=int, default=None, help="BERTopic min_topic_size (default: 25)")
    ap.add_argument("--topics_diversity", type=float, default=None, help="Topic diversity (default: 0.4)")
    ap.add_argument("--verbose", action="store_true", help="Enable INFO-level logging")
    ap.add_argument("--debug", action="store_true", help="Enable DEBUG-level logging")
    return ap.parse_args()


if __name__ == "__main__":
    args = _parse_cli()
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )
    cfg_file = load_config(args.config)
    etl_cfg = cfg_file.get("etl", {}) if isinstance(cfg_file, dict) else {}
    ext_cfg = cfg_file.get("extractor", {}) if isinstance(cfg_file, dict) else {}
    topics_cfg = cfg_file.get("topics", {}) if isinstance(cfg_file, dict) else {}

    company = coalesce(args.company, etl_cfg.get("company"), "aztekweb")
    root = coalesce(args.root, etl_cfg.get("root"), "output")
    out_path = coalesce(args.out, etl_cfg.get("out"), "out/url_keywords.jsonl")
    # Determine a crawl path upfront (latest run for company under root)
    crawl_path = latest_crawl_path(root, company)

    def _bool(val, default):
        if val is None:
            return default
        if isinstance(val, bool):
            return val
        s = str(val).strip().lower()
        return s in ("1","true","t","yes","y")

    cfg = ExtractConfig(
        model_name=coalesce(args.model, ext_cfg.get("model"), "sentence-transformers/all-MiniLM-L6-v2"),
        batch_size=int(coalesce(args.batch, ext_cfg.get("batch"), 384)),
        top_n=int(coalesce(args.top_n, ext_cfg.get("top_n"), 25)),
        ngram_min=int(coalesce(args.ngram_min, ext_cfg.get("ngram_min"), 1)),
        ngram_max=int(coalesce(args.ngram_max, ext_cfg.get("ngram_max"), 5)),
        vectorizer_max_features=int(coalesce(args.vec_max_features, ext_cfg.get("vec_max_features"), 300)),
        vectorizer_max_df=float(coalesce(args.vec_max_df, ext_cfg.get("vec_max_df"), 1.0)),
        vectorizer_stop_words=None if _bool(args.keep_stopwords, bool(ext_cfg.get("keep_stopwords", True))) else "english",
        diversity=float(coalesce(args.diversity, ext_cfg.get("diversity"), 0.7)),
        use_mmr=True,
        min_doc_chars=int(coalesce(args.min_doc_chars, ext_cfg.get("min_doc_chars"), 200)),
        pos_filter=coalesce(args.pos_filter, ext_cfg.get("pos_filter"), "none"),
        pos_max_len=int(coalesce(args.pos_max_len, ext_cfg.get("pos_max_len"), 5)),
        preselect_k=int(coalesce(args.mmr_preselect, ext_cfg.get("mmr_preselect"), 50)),
        preselect_multiplier=int(coalesce(args.mmr_preselect_multiplier, ext_cfg.get("mmr_preselect_multiplier"), 5)),
        pre_trim_tokens=int(coalesce(args.pre_trim_tokens, ext_cfg.get("pre_trim_tokens"), 400)),
        aggressive_stopwords=_bool(args.aggressive_stopwords, bool(ext_cfg.get("aggressive_stopwords", True))),
        keep_connectors=True,
        cand_batch_size=int(coalesce(args.cand_batch, ext_cfg.get("cand_batch"), 2048)),
        doc_embed_batch_size=int(coalesce(args.doc_embed_batch, ext_cfg.get("doc_embed_batch"), 512)),
        cand_prefilter_top_k=int(coalesce(args.cand_prefilter_top_k, ext_cfg.get("cand_prefilter_top_k"), 200)),
    )

    # Step 1: Crawl if a start URL is provided via CLI or config
    start_url = coalesce(args.start_url, etl_cfg.get("start_url"))
    jsonl_in = args.jsonl_in
    if start_url and not jsonl_in:
        def _bool2(val, default):
            if val is None:
                return default
            if isinstance(val, bool):
                return val
            return str(val).strip().lower() in ("1","true","t","yes","y")

        c_max_pages = int(coalesce(args.crawl_max_pages, etl_cfg.get("crawl_max_pages"), 10000))
        c_max_depth = int(coalesce(args.crawl_max_depth, etl_cfg.get("crawl_max_depth"), 5))
        c_workers = int(coalesce(args.crawl_workers, etl_cfg.get("crawl_workers"), 24))
        c_delay = float(coalesce(args.crawl_delay, etl_cfg.get("crawl_delay"), 0.0))
        c_include_query = _bool2(args.crawl_include_query, bool(etl_cfg.get("crawl_include_query", False)))
        c_no_robots = _bool2(args.crawl_no_robots, bool(etl_cfg.get("crawl_no_robots", False)))

        crawler = Crawler(
            start_url=start_url,
            out_dir=root,
            max_pages=c_max_pages,
            max_depth=c_max_depth,
            delay=c_delay,
            respect_robots=not c_no_robots,
            ignore_query=not c_include_query,
            workers=c_workers,
            write_jsonl=True,
        )
        saved, run_dir = crawler.crawl()
        candidate = os.path.join(run_dir, "pages.jsonl")
        if os.path.isfile(candidate):
            jsonl_in = candidate
        crawl_path = run_dir

    # Prefer JSONL input if provided or present under crawl path
    if not jsonl_in:
        candidate = os.path.join(crawl_path, "pages.jsonl")
        if os.path.isfile(candidate):
            jsonl_in = candidate
    if jsonl_in:
        count, elapsed = fke.run_over_jsonl(
            jsonl_in,
            out_path,
            cfg,
            readers=int(coalesce(args.readers, etl_cfg.get("readers"), 32)),
            use_corpus_cache=_bool(args.use_corpus_cache, bool(ext_cfg.get("use_corpus_cache", False))),
            refine_mode=coalesce(args.refine, etl_cfg.get("refine"), "none"),
            refine_model=coalesce(args.refine_model, etl_cfg.get("refine_model"), "qwen2.5:3b-instruct"),
            refine_num_ctx=int(coalesce(args.ollama_num_ctx, etl_cfg.get("ollama_num_ctx"), 8192)),
            refine_temperature=float(coalesce(args.ollama_temperature, etl_cfg.get("ollama_temperature"), 0.1)),
            refine_keep_alive=coalesce(args.ollama_keep_alive, etl_cfg.get("ollama_keep_alive"), "300m"),
            refine_max_tokens=int(coalesce(args.max_tokens, etl_cfg.get("max_tokens"), 200)),
            out_format=coalesce(ext_cfg.get("format"), "jsonl"),
            ensure_phrases=parse_phrases(coalesce(args.ensure_phrases, etl_cfg.get("ensure_phrases"))),
            html_parser=coalesce(args.html_parser, etl_cfg.get("html_parser"), "auto"),
            early_text_tokens=int(coalesce(args.early_text_tokens, etl_cfg.get("early_text_tokens"), 800)),
        )
    else:
        count, elapsed = extract_to_jsonl(
            crawl_path,
            out_path,
            cfg,
            readers=int(coalesce(args.readers, etl_cfg.get("readers"), 32)),
            refine=coalesce(args.refine, etl_cfg.get("refine"), "none"),
            refine_model=coalesce(args.refine_model, etl_cfg.get("refine_model"), "qwen2.5:3b-instruct"),
            refine_num_ctx=int(coalesce(args.ollama_num_ctx, etl_cfg.get("ollama_num_ctx"), 8192)),
            refine_temperature=float(coalesce(args.ollama_temperature, etl_cfg.get("ollama_temperature"), 0.1)),
            refine_keep_alive=coalesce(args.ollama_keep_alive, etl_cfg.get("ollama_keep_alive"), "300m"),
            refine_max_tokens=int(coalesce(args.max_tokens, etl_cfg.get("max_tokens"), 200)),
            ensure_phrases=parse_phrases(coalesce(args.ensure_phrases, etl_cfg.get("ensure_phrases"))),
            html_parser=coalesce(args.html_parser, etl_cfg.get("html_parser"), "auto"),
            early_text_tokens=int(coalesce(args.early_text_tokens, etl_cfg.get("early_text_tokens"), 800)),
        )
    rate = count / max(1e-6, elapsed)
    logger.info("Wrote %d URLs to %s in %.2fs (~%.2f pages/sec)", count, out_path, elapsed, rate)
    print(f"Wrote {count} URLs to {out_path} in {elapsed:.2f}s (~{rate:.2f} pages/sec)")
    target = 10000 / (10 * 60)
    logger.debug("Target: %.2f pages/sec", target)
    # Profiling removed per defaults

    # ----------------------------
    # Step 3: Topic modeling (BERTopic) using pages.jsonl
    # ----------------------------
    if not args.no_topics:
        # Prefer using keywords from Step 2 to avoid reparsing pages
        use_keywords = bool(topics_cfg.get("use_keywords", True))
        topics_out_dir = Path(coalesce(args.topics_out, topics_cfg.get("out"), str(Path(out_path).parent / "topics")))
        embed_model = coalesce(
            args.topic_embedding_model,
            topics_cfg.get("embedding_model"),
            ext_cfg.get("model"),
            "all-MiniLM-L6-v2",
        )
        limit = coalesce(args.topics_limit, topics_cfg.get("limit"))
        min_df = int(coalesce(args.topics_min_df, topics_cfg.get("min_df"), 3))
        per_seed = int(coalesce(args.topics_per_seed, topics_cfg.get("per_seed"), 7))
        min_sim = float(coalesce(args.topics_min_sim, topics_cfg.get("min_sim"), 0.35))
        min_topic_size = int(coalesce(args.topics_min_topic_size, topics_cfg.get("min_topic_size"), 25))
        diversity = float(coalesce(args.topics_diversity, topics_cfg.get("diversity"), 0.4))
        topics_per_class = bool(args.topics_per_class or bool(topics_cfg.get("topics_per_class", False)))

        # Check heavy deps availability
        has_st = getattr(tm, "SentenceTransformer", None) is not None
        has_bt = getattr(tm, "BERTopic", None) is not None
        if not (has_st and has_bt):
            logger.warning("[topics] Skipping: bertopic/sentence-transformers not installed")
        else:
            seed_source = topics_cfg.get("seed_source", "keywords" if use_keywords else "nav").lower()
            pages: List[tm.Page] = []
            seed_candidates: List[str] = []

            if use_keywords and os.path.isfile(out_path):
                # Build docs from extracted keywords to avoid re-parsing HTML
                url_list: List[str] = []
                docs: List[str] = []
                kw_counter: dict[str, int] = {}
                with open(out_path, "r", encoding="utf-8") as f:
                    for i, line in enumerate(f):
                        try:
                            rec = json.loads(line)
                        except Exception:
                            continue
                        u = rec.get("url"); kws = rec.get("keywords")
                        if not u or not isinstance(kws, list) or not kws:
                            continue
                        url_list.append(u)
                        # Join phrases into a pseudo-document
                        docs.append(" \n".join(str(k) for k in kws))
                        for k in kws:
                            try:
                                kw_counter[str(k)] = kw_counter.get(str(k), 0) + 1
                            except Exception:
                                pass
                        if limit is not None and len(docs) >= int(limit):
                            break
                # Create Pages with keyword text
                pages = [tm.Page(url=u, title="", text=t, nav_path=[]) for u, t in zip(url_list, docs)]
                # Seeds from frequent keywords if requested
                if seed_source == "keywords" and kw_counter:
                    seed_candidates = [k for k, _ in sorted(kw_counter.items(), key=lambda kv: (-kv[1], kv[0]))][:50]

            # If not using keywords, or fallback to HTML-based pipeline
            if not pages:
                pages_jsonl = jsonl_in or os.path.join(crawl_path, "pages.jsonl")
                if not pages_jsonl or not os.path.isfile(pages_jsonl):
                    logger.warning("[topics] Skipping: no inputs for topic modeling")
                else:
                    html_texts: List[str] = []
                    urls: List[str] = []
                    with open(pages_jsonl, "r", encoding="utf-8") as f:
                        for i, line in enumerate(f):
                            try:
                                rec = json.loads(line)
                            except Exception:
                                continue
                            u = rec.get("url"); h = rec.get("html")
                            if not u or not h:
                                continue
                            urls.append(u)
                            html_texts.append(h)
                            if limit is not None and len(html_texts) >= int(limit):
                                break
                    if not html_texts:
                        logger.warning("[topics] Skipping: no HTML content available")
                    else:
                        if seed_source == "nav":
                            seed_candidates = tm.extract_nav_anchors(html_texts)
                        # Build pages
                        pages = [tm.extract_page(u, h) for u, h in zip(urls, html_texts)]

            if pages:
                # Build vocab on the documents
                docs = [p.text for p in pages]
                _vec, vocab = tm.build_vocab(docs, ngram_range=(1, 2), min_df=min_df)
                # Merge/expand seeds
                embedder = tm.SentenceTransformer(embed_model)
                if not seed_candidates:
                    # Fallback: derive seeds from top vocab terms
                    seed_candidates = vocab[:30]
                merged_labels, alias_map = tm.merge_similar_nav_labels(seed_candidates, embedder)
                seed_map = tm.expand_seeds_with_embeddings(merged_labels, vocab, embedder, per_seed=per_seed, min_sim=min_sim)

                # Persist seeds and run topic model
                topics_out_dir.mkdir(parents=True, exist_ok=True)
                with open(topics_out_dir / "seed_topic_map.json", "w", encoding="utf-8") as f:
                    json.dump(seed_map, f, ensure_ascii=False, indent=2)
                with open(topics_out_dir / "seed_alias_map.json", "w", encoding="utf-8") as f:
                    json.dump(alias_map, f, ensure_ascii=False, indent=2)

                # If topics_per_class requested and pages constructed from keywords, approximate nav_path from URL
                if topics_per_class:
                    try:
                        import urllib.parse as _urlparse
                        def _nav_from_url(u: str) -> List[str]:
                            path = _urlparse.urlparse(u).path
                            segs = [tm.normalize_anchor(s) for s in path.split("/") if s and not s.isdigit()]
                            segs = [s for s in segs if s and s not in tm.STOP_ANCHOR]
                            return segs[:3]
                        pages = [tm.Page(url=p.url, title=p.title, text=p.text, nav_path=_nav_from_url(p.url)) for p in pages]
                    except Exception:
                        pass

                tm.run_bertopic(
                    pages,
                    seed_topic_map=seed_map,
                    embedding_model=embed_model,
                    topics_per_class=topics_per_class,
                    diversity=diversity,
                    min_topic_size=min_topic_size,
                    out_dir=topics_out_dir,
                )
                logger.info("[topics] Wrote topic artifacts to %s", topics_out_dir)
                print(f"[topics] Wrote topic artifacts to {topics_out_dir}")
    else:
        logger.info("[topics] Skipped via --no_topics")
