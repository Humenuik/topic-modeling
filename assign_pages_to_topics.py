from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

try:
    from keyword_extractor import KeywordExtractor, clean_keywords
    HAVE_LOCAL_EXTRACTOR = True
except Exception:
    HAVE_LOCAL_EXTRACTOR = False

logger = logging.getLogger(__name__)

# -----------------------
# Model and weights
# -----------------------
DEFAULT_MODEL = "all-MiniLM-L6-v2"

# Topic vector blend weights
W_NAME = 0.40
W_KEYS = 0.35
W_DESC = 0.25

# Page vector blend weights
W_DOC = 0.50
W_PKEYS = 0.50

# Assignment thresholds
TOP1_MIN_SIM = 0.42
MULTILABEL_MARGIN = 0.04
ABSOLUTE_MULTI_MIN = 0.50

OTHER_LABEL = "other"

LEGAL_TOKENS = {
    "terms", "term", "policy", "policies", "privacy", "gdpr", "ccpa", "eula",
    "agreement", "legal", "compliance", "disclaimer", "cookies", "cookie",
    "shipping", "returns",
}


# -----------------------
# Helpers
# -----------------------
def norm(s: str) -> str:
    """Normalize whitespace in a string."""
    return re.sub(r"\s+", " ", (s or "").strip())


def embed(embedder: SentenceTransformer, texts: List[str]) -> np.ndarray:
    """Encode texts with the sentence transformer, returning normalized vectors."""
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    return embedder.encode(texts, show_progress_bar=False, normalize_embeddings=True)


def centroid(vecs: np.ndarray) -> np.ndarray:
    """Compute the normalized centroid of a set of vectors."""
    if vecs.size == 0:
        return np.zeros((1, 384), dtype=np.float32)
    if vecs.ndim == 1:
        vecs = vecs[None, :]
    c = vecs.mean(axis=0, keepdims=True)
    n = np.linalg.norm(c, axis=1, keepdims=True)
    return c / np.clip(n, 1e-8, None)


def tokenize_kw_field(s: str) -> List[str]:
    """Parse a delimited keyword field into a deduplicated list."""
    if not isinstance(s, str) or not s.strip():
        return []
    parts = re.split(r"[,\|\;]", s)
    out = [norm(p.lower()) for p in parts if norm(p)]
    seen: set[str] = set()
    keep: list[str] = []
    for x in out:
        if x not in seen:
            seen.add(x)
            keep.append(x)
    return keep


def looks_legalish(text: str) -> bool:
    """Check whether text contains legal/policy-related tokens."""
    t = text.lower()
    return any(tok in t for tok in LEGAL_TOKENS)


# -----------------------
# Load topics and descriptions
# -----------------------
def load_topics(
    seed_path: Path, desc_path: Path
) -> Dict[str, Dict[str, List[str] | str]]:
    """Load seed topic map and description CSV into a unified dict."""
    seed = json.loads(seed_path.read_text(encoding="utf-8"))
    desc_df = pd.read_csv(desc_path)
    desc_map = {
        norm(r["topic"]).lower(): norm(r["description"])
        for _, r in desc_df.iterrows()
    }
    topics: Dict[str, Dict[str, List[str] | str]] = {}
    for tname, keys in seed.items():
        tn = norm(tname).lower()
        topics[tn] = {
            "name": tn,
            "keywords": [norm(k.lower()) for k in keys],
            "description": desc_map.get(tn, ""),
        }
    return topics


# -----------------------
# Build topic vectors
# -----------------------
def build_topic_vectors(
    embedder: SentenceTransformer, topics: Dict[str, Dict]
) -> Dict[str, np.ndarray]:
    """Create blended embedding vectors for each topic."""
    vecs: Dict[str, np.ndarray] = {}
    for tname, data in topics.items():
        if tname == OTHER_LABEL:
            continue
        name_vec = embed(embedder, [data["name"]])
        key_text = ", ".join(data["keywords"][:15])
        key_vec = embed(embedder, [key_text]) if key_text else np.zeros_like(name_vec)
        desc_vec = (
            embed(embedder, [data["description"]])
            if data["description"]
            else np.zeros_like(name_vec)
        )
        topic_vec = W_NAME * name_vec + W_KEYS * key_vec + W_DESC * desc_vec
        n = np.linalg.norm(topic_vec, axis=1, keepdims=True)
        vecs[tname] = topic_vec / np.clip(n, 1e-8, None)
    return vecs


# -----------------------
# Build page vector
# -----------------------
def build_page_vector(
    embedder: SentenceTransformer, text: str, page_keywords: List[str]
) -> np.ndarray:
    """Create a blended embedding vector for a page from its text and keywords."""
    doc_vec = embed(embedder, [text])
    key_vecs = (
        embed(embedder, page_keywords)
        if page_keywords
        else np.zeros((0, doc_vec.shape[1]), dtype=np.float32)
    )
    key_cent = centroid(key_vecs)
    blend = W_DOC * doc_vec + W_PKEYS * key_cent
    n = np.linalg.norm(blend, axis=1, keepdims=True)
    return blend / np.clip(n, 1e-8, None)


# -----------------------
# Assignment
# -----------------------
def rank_topics(
    page_vec: np.ndarray, topic_vecs: Dict[str, np.ndarray]
) -> List[Tuple[str, float]]:
    """Rank topics by cosine similarity to a page vector."""
    names = list(topic_vecs.keys())
    mat = np.vstack([topic_vecs[n] for n in names])
    sims = cosine_similarity(page_vec, mat)[0]
    return sorted(zip(names, sims), key=lambda x: x[1], reverse=True)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for assigning pages to topics."""
    ap = argparse.ArgumentParser(
        description="Assign pages to content pillar topics via embedding similarity"
    )
    ap.add_argument(
        "--seeds",
        default="out/seed_topic_map.json",
        help="Path to seed_topic_map.json (default: out/seed_topic_map.json)",
    )
    ap.add_argument(
        "--descriptions",
        default="out/topic_descriptions.csv",
        help="Path to topic_descriptions.csv (default: out/topic_descriptions.csv)",
    )
    ap.add_argument(
        "--pages",
        default="pages.csv",
        help="Pages CSV with columns: url, text [, keywords] (default: pages.csv)",
    )
    ap.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"SentenceTransformer model (default: {DEFAULT_MODEL})",
    )
    ap.add_argument(
        "--out-dir",
        default=".",
        help="Output directory for results (default: current directory)",
    )
    ap.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    ap.add_argument("--debug", action="store_true", help="Enable debug logging")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )

    seed_path = Path(args.seeds)
    desc_path = Path(args.descriptions)
    pages_path = Path(args.pages)
    out_dir = Path(args.out_dir)

    for p, label in [(seed_path, "seeds"), (desc_path, "descriptions"), (pages_path, "pages")]:
        if not p.exists():
            logger.error("%s file not found: %s", label, p)
            sys.exit(1)

    topics = load_topics(seed_path, desc_path)
    embedder = SentenceTransformer(args.model)
    topic_vecs = build_topic_vectors(embedder, topics)

    df = pd.read_csv(pages_path)

    extractor = (
        KeywordExtractor()
        if HAVE_LOCAL_EXTRACTOR
        and ("keywords" not in df.columns or not df["keywords"].notna().any())
        else None
    )

    topic_to_urls: Dict[str, List[str]] = {t: [] for t in topic_vecs}
    topic_to_urls[OTHER_LABEL] = []
    per_page: list[tuple[str, str, float, str]] = []

    for _, row in df.iterrows():
        url = str(row["url"])
        text = norm(str(row["text"]))

        if looks_legalish(text):
            topic_to_urls[OTHER_LABEL].append(url)
            per_page.append((url, OTHER_LABEL, 1.0, "legal-trigger"))
            continue

        if "keywords" in row and isinstance(row["keywords"], str) and row["keywords"].strip():
            page_kws = tokenize_kw_field(row["keywords"])
        elif extractor is not None:
            kws = extractor.extract(text, top_n=12)
            page_kws = clean_keywords(kws) if callable(clean_keywords) else list(dict.fromkeys(kws))
        else:
            page_kws = []

        pvec = build_page_vector(embedder, text, page_kws)
        ranked = rank_topics(pvec, topic_vecs)

        best_topic, best_sim = ranked[0]
        if best_sim < TOP1_MIN_SIM:
            topic_to_urls[OTHER_LABEL].append(url)
            per_page.append((url, OTHER_LABEL, float(best_sim), "below-min"))
            continue

        assigned = {best_topic}
        reasons = [f"{best_topic}:{best_sim:.3f}"]

        for t, s in ranked[1:]:
            if s >= max(best_sim - MULTILABEL_MARGIN, ABSOLUTE_MULTI_MIN):
                assigned.add(t)
                reasons.append(f"{t}:{s:.3f}")

        for t in assigned:
            topic_to_urls[t].append(url)
        per_page.append(
            (url, ";".join(sorted(assigned)), float(best_sim), ",".join(reasons))
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    urls_out = out_dir / "topic_to_urls.json"
    assignments_out = out_dir / "page_topic_assignments.csv"

    urls_out.write_text(
        json.dumps(topic_to_urls, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame(
        per_page, columns=["url", "assigned_topics", "top1_sim", "reason"]
    ).to_csv(assignments_out, index=False)

    logger.info("Wrote %s and %s", urls_out, assignments_out)
    print(f"Wrote {urls_out} and {assignments_out}")


if __name__ == "__main__":
    main()
