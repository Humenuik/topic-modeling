#!/usr/bin/env python3
"""
Nav‑Seeded BERTopic Pipeline (end‑to‑end)

End‑to‑end script that:
1) Collects HTML pages via either a sitemap or a local folder of HTML files
2) Extracts navigation anchor text to propose seed topics
3) Expands each seed with semantically similar terms from the site vocabulary
4) Runs BERTopic with guided seeding to produce SEO‑friendly topics
5) Optionally performs topics‑per‑class using nav buckets as weak labels
6) Exports CSVs and interactive HTML visualizations

Usage examples:
  python nav_seeded_bertopic.py --sitemap https://example.com/sitemap.xml --out ./out
  python nav_seeded_bertopic.py --html-root ./site_html --out ./out --topics-per-class

Requirements (install):
  pip install beautifulsoup4 lxml requests tldextract unidecode nltk sentence-transformers bertopic umap-learn hdbscan scikit-learn pandas

Notes:
- The embedding model defaults to "all-MiniLM-L6-v2". You can change with --embedding-model.
- For offline environments, pre‑download sentence‑transformers and point to a local dir.
- This script avoids heavy crawling. For large sites, feed a curated sitemap.
"""
from __future__ import annotations
import argparse
import csv
import dataclasses
import html
import io
import itertools
import json
import math
import os
import re
import sys
import time
import urllib.parse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Set

import numpy as np
import pandas as pd
import requests
import tldextract
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from unidecode import unidecode

# Optional heavy imports gated to when needed
try:
    from sentence_transformers import SentenceTransformer
    from bertopic import BERTopic
    from bertopic.representation import MaximalMarginalRelevance
except Exception as e:
    SentenceTransformer = None  # type: ignore
    BERTopic = None  # type: ignore


# -----------------------------
# Utilities
# -----------------------------
STOP_ANCHOR = set(
    s.lower()
    for s in [
        "home",
        "about",
        "about us",
        "company",
        "solutions",
        "services",
        "products",
        "platform",
        "resources",
        "blog",
        "news",
        "careers",
        "pricing",
        "contact",
        "contact us",
        "get started",
        "sign in",
        "login",
        "log in",
        "sign up",
        "learn more",
        "more",
        "help",
        "support",
        "docs",
        "documentation",
        "our work",
        "privacy",
        "privacy policy",
        "terms",
        "terms and conditions",
        "terms & conditions",
        "shipping",
        "shipping policy",
        "policies",
        "older"
    ]
)

OTHER_LABEL = 'other'

LEGAL_MODIFIERS = {
    "terms", "term", "policy", "policies", "privacy", "gdpr", "ccpa",
    "eula", "agreement", "agreements", "legal", "compliance", "disclaimer",
    "cookies", "cookie"
}

# Stopwords for label normalization (lightweight, keep it short)
LABEL_STOP = {
    "and", "or", "the", "a", "an", "of", "for", "to", "in", "on", "with",
    "our", "your"
}

WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[\-\_][A-Za-z0-9]+)?")
SPACE_RE = re.compile(r"\s+")

def tokenize_label(label: str) -> List[str]:
    # same normalization as anchors, then simple token split
    s = normalize_anchor(label)
    toks = [t for t in s.split() if t not in LABEL_STOP]
    return toks

def is_legalish(label: str) -> bool:
    toks = set(tokenize_label(label))
    return any(t in LEGAL_MODIFIERS for t in toks)

def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0

def merge_similar_nav_labels(
    labels: List[str],
    embedder: SentenceTransformer,
    sim_thresh: float = 0.82,      # cosine on sentence embeddings
    jaccard_thresh: float = 0.6,   # token-level overlap
) -> Tuple[List[str], Dict[str, str]]:
    """
    Returns (canonical_labels, alias_map). alias_map maps original -> canonical.
    Any label that is legal-ish will be mapped to OTHER_LABEL immediately.
    """
    if not labels:
        return [], {}

    # First, route legal-ish to OTHER
    routed_other = {lbl for lbl in labels if is_legalish(lbl)}
    keep = [lbl for lbl in labels if lbl not in routed_other]

    # Early exit
    alias_map: Dict[str, str] = {}
    for lbl in routed_other:
        alias_map[lbl] = OTHER_LABEL

    if not keep:
        return [OTHER_LABEL], alias_map

    # Embeddings
    vecs = embedder.encode(keep, show_progress_bar=False, normalize_embeddings=True)
    # Precompute tokens
    toks = [set(tokenize_label(lbl)) for lbl in keep]

    # Union-Find helpers
    parent = list(range(len(keep)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    # Pairwise checks (quadratic in number of labels, fine for <= 200)
    for i in range(len(keep)):
        for j in range(i + 1, len(keep)):
            # Token overlap as a cheap short-circuit
            if jaccard(toks[i], toks[j]) >= jaccard_thresh:
                union(i, j)
                continue
            # Embedding similarity
            sim = float(np.dot(vecs[i], vecs[j]))
            if sim >= sim_thresh:
                union(i, j)

    # Group by root
    groups: Dict[int, List[int]] = {}
    for i in range(len(keep)):
        r = find(i)
        groups.setdefault(r, []).append(i)

    def canonical_of(indices: List[int]) -> str:
        # Prefer label with more meaningful tokens, then by length
        def score(lbl: str) -> Tuple[int, int]:
            tt = tokenize_label(lbl)
            return (len(tt), len(lbl))
        candidates = [keep[i] for i in indices]
        candidates.sort(key=score, reverse=True)
        return candidates[0]

    canon_labels: List[str] = []
    for gidx, idxs in groups.items():
        canon = canonical_of(idxs)
        canon_labels.append(canon)
        for i in idxs:
            alias_map[keep[i]] = canon

    # Add the previously routed legal-ish labels
    if routed_other:
        if OTHER_LABEL not in canon_labels:
            canon_labels.append(OTHER_LABEL)

    return sorted(set(canon_labels), key=lambda s: (s != OTHER_LABEL, s)), alias_map


def norm_text(s: str) -> str:
    s = unidecode(html.unescape(s or "")).strip().lower()
    s = SPACE_RE.sub(" ", s)
    return s


def normalize_anchor(a: str) -> str:
    s = norm_text(a)
    s = s.replace("&", " and ")
    s = " ".join(WORD_RE.findall(s))
    s = SPACE_RE.sub(" ", s).strip()
    # collapse to max 3 words
    parts = s.split()
    if len(parts) > 5:
        s = " ".join(parts[:5])
    return s


def looks_menu_tag(tag) -> bool:
    if tag.name in {"nav", "menu"}:
        return True
    # common CSS class hints
    cls = " ".join(tag.get("class", []))
    hints = ["menu", "nav", "navbar", "global-nav", "site-nav", "main-nav", "header-nav"]
    if any(h in cls for h in hints):
        return True
    # ARIA roles
    role = tag.get("role", "").lower()
    if role in {"navigation", "menubar"}:
        return True
    return False


@dataclass
class Page:
    url: str
    title: str
    text: str
    nav_path: List[str]  # best guess of bucket names in URL path


# -----------------------------
# Collection
# -----------------------------

def fetch(url: str, timeout: int = 20) -> Optional[str]:
    try:
        r = requests.get(url, timeout=timeout, headers={"User-Agent": "nav-seeded-bertopic/1.0"})
        if r.status_code == 200 and r.headers.get("content-type", "").startswith("text"):
            return r.text
    except Exception:
        return None
    return None


def parse_sitemap(sitemap_url: str) -> List[str]:
    xml = fetch(sitemap_url)
    if not xml:
        return []
    soup = BeautifulSoup(xml, "lxml-xml")
    locs = [loc.get_text().strip() for loc in soup.find_all("loc")]
    # de‑duplicate while preserving order
    seen = set()
    urls = []
    for u in locs:
        if u not in seen:
            seen.add(u)
            urls.append(u)
    return urls


def load_local_html(root: Path) -> List[str]:
    htmls = []
    for p in root.rglob("*.html"):
        try:
            htmls.append(p.read_text(errors="ignore"))
        except Exception:
            pass
    return htmls


# -----------------------------
# Extraction
# -----------------------------

def extract_page(url: str, html_text: str) -> Page:
    soup = BeautifulSoup(html_text, "lxml")
    # title
    title_el = soup.find("title")
    title = norm_text(title_el.get_text()) if title_el else ""

    # main text: basic heuristic, remove script/style/nav/header/footer
    for t in soup(["script", "style", "noscript"]):
        t.decompose()
    for t in soup.find_all(["nav", "header", "footer"]):
        t.decompose()

    body_text = norm_text(" ".join(x.get_text(" ") for x in soup.find_all(["main", "article", "section", "body"])) or soup.get_text(" "))

    # nav buckets by URL path segments
    path = urllib.parse.urlparse(url).path
    segments = [normalize_anchor(s) for s in path.split("/") if s and not s.isdigit()]
    segments = [s for s in segments if s and s not in STOP_ANCHOR]

    return Page(url=url, title=title, text=body_text, nav_path=segments[:3])


def extract_nav_anchors(html_texts: Sequence[str]) -> List[str]:
    anchors: Counter[str] = Counter()
    for h in html_texts:
        soup = BeautifulSoup(h, "lxml")
        # candidate menus
        menu_roots = [t for t in soup.find_all(True) if looks_menu_tag(t)]
        if not menu_roots:
            # fallback: any a[role=menuitem]
            menu_roots = soup.find_all("a", attrs={"role": "menuitem"})

        for root in menu_roots:
            links = root.find_all("a") if hasattr(root, "find_all") else [root]
            for a in links:
                txt = a.get_text(" ").strip()
                if not txt:
                    continue
                norm = normalize_anchor(txt)
                if norm and norm not in STOP_ANCHOR:
                    anchors[norm] += 1

    # Most frequent first
    seeds = [a for a, _ in anchors.most_common()]
    # de‑duplicate near duplicates (simple containment rule)
    dedup: List[str] = []
    for s in seeds:
        if not any(s != t and (s in t or t in s) for t in dedup):
            dedup.append(s)
    return dedup[:50]


# -----------------------------
# Vocabulary building for seed expansion
# -----------------------------

def build_vocab(docs: Sequence[str], ngram_range=(1, 2), min_df: int = 3, max_features: int = 50000) -> Tuple[CountVectorizer, List[str]]:
    vec = CountVectorizer(ngram_range=ngram_range, stop_words="english", min_df=min_df, max_features=max_features)
    vec.fit(docs)
    vocab = vec.get_feature_names_out().tolist()
    return vec, vocab


def expand_seeds_with_embeddings(
    seeds: List[str],
    vocab: List[str],
    embedder: SentenceTransformer,
    per_seed: int = 7,
    min_sim: float = 0.35,
) -> Dict[str, List[str]]:
    seed_texts = [s for s in seeds]
    vocab_texts = [v.replace("_", " ") for v in vocab]
    seed_vecs = embedder.encode(seed_texts, show_progress_bar=False, normalize_embeddings=True)
    vocab_vecs = embedder.encode(vocab_texts, show_progress_bar=False, normalize_embeddings=True)

    sim = cosine_similarity(seed_vecs, vocab_vecs)
    expansions: Dict[str, List[str]] = {}
    for i, s in enumerate(seeds):
        idxs = np.argsort(-sim[i])[: per_seed * 3]  # over-sample then filter by threshold
        chosen = []
        for j in idxs:
            term = vocab_texts[j]
            if sim[i, j] < min_sim:
                continue
            if term in STOP_ANCHOR:
                continue
            if term == s:
                continue
            # keep to 1–2 words mostly
            if len(term.split()) > 3:
                continue
            chosen.append(term)
            if len(chosen) >= per_seed:
                break
        # ensure the seed itself is included first
        expansions[s] = [s] + chosen
    return expansions


# -----------------------------
# Weak labels from nav path
# -----------------------------

def assign_nav_bucket(page: Page, candidate_seeds: List[str]) -> Optional[str]:
    # Use URL path segments and title to pick the nearest matching seed by substring
    hay = " ".join(page.nav_path + [page.title])
    best = None
    best_len = 0
    for s in candidate_seeds:
        if s and s in hay:
            if len(s) > best_len:
                best = s
                best_len = len(s)
    return best


# -----------------------------
# BERTopic run
# -----------------------------

def run_bertopic(
    pages: List[Page],
    seed_topic_map: Dict[str, List[str]],
    embedding_model: str = "all-MiniLM-L6-v2",
    topics_per_class: bool = False,
    diversity: float = 0.4,
    min_topic_size: int = 25,
    out_dir: Path = Path("./out"),
) -> BERTopic:
    assert BERTopic is not None and SentenceTransformer is not None, "Please install bertopic and sentence-transformers"

    out_dir.mkdir(parents=True, exist_ok=True)

    docs = [p.text for p in pages]
    urls = [p.url for p in pages]

    embedder = SentenceTransformer(embedding_model)
    vectorizer = CountVectorizer(ngram_range=(1, 2), stop_words="english")

    seed_topic_list = list(seed_topic_map.values()) + [[OTHER_LABEL, "misc", "general"]]

    representation_model = MaximalMarginalRelevance(diversity=0.2)
    topic_model = BERTopic(
        embedding_model=embedder,
        vectorizer_model=vectorizer,
        seed_topic_list=seed_topic_list,
        min_topic_size=min_topic_size,
        nr_topics="auto",
        representation_model=representation_model,
        calculate_probabilities=True,
        verbose=False,
    )

    if topics_per_class:
        # class labels from nav assignment
        seed_names = list(seed_topic_map.keys())
        y = [assign_nav_bucket(p, seed_names) or "other" for p in pages]
        topic_model = BERTopic(
            embedding_model=embedder,
            vectorizer_model=vectorizer,
            seed_topic_list=seed_topic_list,
            min_topic_size=min_topic_size,
            nr_topics="auto",
            representation_model=representation_model,
            calculate_probabilities=True,
            verbose=False,
            n_gram_range=(1, 2),
            topics_per_class=True,
        )
        topics, probs = topic_model.fit_transform(docs, y=y)
    else:
        topics, probs = topic_model.fit_transform(docs)

    # Export topics
    df_topics = topic_model.get_topic_info()
    df_topics.to_csv(out_dir / "topics_overview.csv", index=False)

    # Document to topic mapping
    df_docs = pd.DataFrame({
        "url": urls,
        "topic": topics,
        "prob": [float(p.max()) if p is not None and len(p) else np.nan for p in probs],
    })
    df_docs.to_csv(out_dir / "document_topics.csv", index=False)

    # Build topic id -> name mapping for human-readable pillars
    topic_id_to_name: Dict[int, str] = {}
    if "Name" in df_topics.columns:
        for _, row in df_topics.iterrows():
            tid = int(row["Topic"]) if row["Topic"] is not None else -1
            name = str(row["Name"]) if row.get("Name") is not None else ""
            topic_id_to_name[tid] = name
    else:
        for tid in df_topics["Topic"].tolist():
            words = topic_model.get_topic(tid)
            if words:
                name = ", ".join(w for w, _ in words[:4])
            else:
                name = "Other"
            topic_id_to_name[int(tid)] = name
    # Ensure outlier topic -1 has a sensible label
    topic_id_to_name.setdefault(-1, "Other")

    # Save mapping
    with open(out_dir / "topic_names.json", "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in topic_id_to_name.items()}, f, ensure_ascii=False, indent=2)

    # Create a page -> pillar (name) CSV for convenience
    df_docs_named = df_docs.copy()
    df_docs_named["pillar"] = [topic_id_to_name.get(int(t), "Other") for t in df_docs_named["topic"]]
    df_docs_named[["url", "pillar", "prob"]].to_csv(out_dir / "page_pillars.csv", index=False)

    # Representations per topic
    reps = []
    for tid in df_topics["Topic"].tolist():
        words = topic_model.get_topic(tid)
        if not words:
            continue
        for w, score in words:
            reps.append({"topic": tid, "word": w, "score": score})
    pd.DataFrame(reps).to_csv(out_dir / "topic_words.csv", index=False)

    # Visualizations
    try:
        topic_model.visualize_topics().write_html(str(out_dir / "viz_topics.html"))
        topic_model.visualize_hierarchy().write_html(str(out_dir / "viz_hierarchy.html"))
        topic_model.visualize_barchart(top_n_topics=20).write_html(str(out_dir / "viz_barchart.html"))
    except Exception:
        pass

    return topic_model


# -----------------------------
# Main driver
# -----------------------------

def main():
    ap = argparse.ArgumentParser(description="Nav‑seeded BERTopic pipeline")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--sitemap", help="Sitemap URL to pull pages from")
    src.add_argument("--html-root", type=Path, help="Local folder with .html files")
    ap.add_argument("--limit", type=int, default=5000, help="Max pages to process")
    ap.add_argument("--embedding-model", default="all-MiniLM-L6-v2", help="SentenceTransformer model name or local path")
    ap.add_argument("--min-df", type=int, default=3, help="Min document frequency for vocab")
    ap.add_argument("--per-seed", type=int, default=7, help="Expanded terms per seed")
    ap.add_argument("--min-sim", type=float, default=0.35, help="Min cosine similarity threshold for expansion")
    ap.add_argument("--min-topic-size", type=int, default=25)
    ap.add_argument("--diversity", type=float, default=0.4)
    ap.add_argument("--topics-per-class", action="store_true", help="Enable topics_per_class with weak nav labels")
    ap.add_argument("--out", type=Path, default=Path("./out"))
    ap.add_argument("--dump-seeds", action="store_true", help="Only extract and expand seeds, then exit")

    args = ap.parse_args()

    # 1) Gather HTML and pages
    html_texts: List[str] = []
    urls: List[str] = []

    if args.sitemap:
        urls = parse_sitemap(args.sitemap)[: args.limit]
        print(f"Loaded {len(urls)} URLs from sitemap")
        for i, u in enumerate(urls, 1):
            h = fetch(u)
            if not h:
                continue
            html_texts.append(h)
            if i % 50 == 0:
                print(f"Fetched {i}/{len(urls)}")
    else:
        html_texts = load_local_html(args.html_root)
        print(f"Loaded {len(html_texts)} local HTML files")

    if not html_texts:
        print("No HTML content found. Exiting.")
        sys.exit(1)

    # 2) Extract nav anchors and propose seeds
    nav_seeds = extract_nav_anchors(html_texts)
    print(f"Found {len(nav_seeds)} raw nav seeds: {nav_seeds[:12]}{'...' if len(nav_seeds) > 12 else ''}")


    # 3) Build pages and vocab for expansion
    pages: List[Page] = []
    if args.sitemap and urls:
        for u, h in zip(urls, html_texts):
            pages.append(extract_page(u, h))
    else:
        # fake URL for local files
        for i, h in enumerate(html_texts):
            pages.append(extract_page(f"file:///{i}.html", h))

    docs = [p.text for p in pages]
    vec, vocab = build_vocab(docs, ngram_range=(1, 2), min_df=args.min_df)

    # 4) Expand seeds with embeddings
    if SentenceTransformer is None:
        print("sentence-transformers not available. Please install.")
        sys.exit(2)

    embedder = SentenceTransformer(args.embedding_model)
    merged_labels, alias_map = merge_similar_nav_labels(nav_seeds, embedder)
    with open(args.out / "seed_alias_map.json", "w", encoding="utf-8") as f:
        json.dump(alias_map, f, ensure_ascii=False, indent=2)

    seed_map = expand_seeds_with_embeddings(merged_labels, vocab, embedder, per_seed=args.per_seed, min_sim=args.min_sim)

    # Persist preliminary seeds
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "seed_topic_map.json", "w", encoding="utf-8") as f:
        json.dump(seed_map, f, ensure_ascii=False, indent=2)

    if args.dump_seeds:
        print(f"Wrote seeds to {args.out / 'seed_topic_map.json'}")
        return

    # 5) Run BERTopic with guided seeds
    model = run_bertopic(
        pages,
        seed_topic_map=seed_map,
        embedding_model=args.embedding_model,
        topics_per_class=args.topics_per_class,
        diversity=args.diversity,
        min_topic_size=args.min_topic_size,
        out_dir=args.out,
    )

    print("\nDone. Outputs saved:")
    for p in [
        "seed_topic_map.json",
        "topics_overview.csv",
        "document_topics.csv",
        "topic_words.csv",
        "viz_topics.html",
        "viz_hierarchy.html",
        "viz_barchart.html",
    ]:
        fp = args.out / p
        if fp.exists():
            print(f"  - {fp}")


if __name__ == "__main__":
    main()
