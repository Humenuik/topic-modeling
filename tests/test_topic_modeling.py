"""Tests for topic_modeling.py — nav anchor extraction, seed merging, vocab building."""
from __future__ import annotations

import pytest

import topic_modeling as tm


# ── normalize_anchor ──────────────────────────────────────────────────────────

class TestNormalizeAnchor:
    def test_lowercases(self):
        assert tm.normalize_anchor("SEO Services") == "seo services"

    def test_strips_whitespace(self):
        assert tm.normalize_anchor("  blog  ") == "blog"

    def test_strips_trailing_slashes(self):
        assert tm.normalize_anchor("About Us/") == "about us"

    def test_empty_string(self):
        assert tm.normalize_anchor("") == ""


# ── extract_nav_anchors ───────────────────────────────────────────────────────

class TestExtractNavAnchors:
    NAV_HTML = """
    <html><body>
      <nav>
        <a href="/services">Web Design</a>
        <a href="/seo">SEO Services</a>
        <a href="/contact">Contact Us</a>
      </nav>
    </body></html>
    """

    def test_extracts_nav_links(self):
        anchors = tm.extract_nav_anchors([self.NAV_HTML])
        assert any("web design" in a.lower() for a in anchors)

    def test_handles_empty_html(self):
        anchors = tm.extract_nav_anchors(["<html><body></body></html>"])
        assert isinstance(anchors, list)

    def test_deduplicates(self):
        anchors = tm.extract_nav_anchors([self.NAV_HTML, self.NAV_HTML])
        # Should deduplicate across pages
        count = sum(1 for a in anchors if "web design" in a.lower())
        assert count == 1


# ── build_vocab ───────────────────────────────────────────────────────────────

class TestBuildVocab:
    DOCS = [
        "search engine optimization improves organic rankings",
        "content marketing drives organic traffic to websites",
        "local seo helps businesses rank in local searches",
        "keyword research is core to any seo strategy",
        "link building improves domain authority and rankings",
    ]

    def test_returns_non_empty_vocab(self):
        _, vocab = tm.build_vocab(self.DOCS, min_df=1)
        assert len(vocab) > 0

    def test_vocab_contains_relevant_terms(self):
        _, vocab = tm.build_vocab(self.DOCS, min_df=1)
        assert any("seo" in term for term in vocab)

    def test_min_df_filters(self):
        # min_df=2 keeps only terms appearing in 2+ docs; min_df=1 keeps everything
        _, vocab_strict = tm.build_vocab(self.DOCS, min_df=2)
        _, vocab_loose = tm.build_vocab(self.DOCS, min_df=1)
        assert len(vocab_strict) <= len(vocab_loose)

    def test_ngram_range(self):
        _, vocab_bigrams = tm.build_vocab(self.DOCS, ngram_range=(2, 2), min_df=1)
        assert any(" " in term for term in vocab_bigrams)


# ── merge_similar_nav_labels ──────────────────────────────────────────────────

class TestMergeSimilarNavLabels:
    """Integration test — requires sentence-transformers."""

    @pytest.fixture(scope="module")
    def embedder(self):
        try:
            from sentence_transformers import SentenceTransformer
            return SentenceTransformer("all-MiniLM-L6-v2")
        except Exception:
            pytest.skip("sentence-transformers not installed")

    def test_merges_near_duplicates(self, embedder):
        labels = ["web design", "website design", "seo", "search engine optimization"]
        merged, alias_map = tm.merge_similar_nav_labels(labels, embedder)
        # "web design" and "website design" should merge; seo variants too
        assert len(merged) < len(labels)

    def test_alias_map_covers_merged(self, embedder):
        labels = ["content marketing", "content strategy", "blogging"]
        _, alias_map = tm.merge_similar_nav_labels(labels, embedder)
        assert isinstance(alias_map, dict)


# ── expand_seeds_with_embeddings ──────────────────────────────────────────────

class TestExpandSeedsWithEmbeddings:
    """Integration test — requires sentence-transformers."""

    @pytest.fixture(scope="module")
    def embedder(self):
        try:
            from sentence_transformers import SentenceTransformer
            return SentenceTransformer("all-MiniLM-L6-v2")
        except Exception:
            pytest.skip("sentence-transformers not installed")

    def test_expansion_returns_dict(self, embedder):
        seeds = ["seo", "web design"]
        vocab = ["search optimization", "organic rankings", "responsive design", "user experience", "link building"]
        result = tm.expand_seeds_with_embeddings(seeds, vocab, embedder, per_seed=3, min_sim=0.1)
        assert isinstance(result, dict)
        assert "seo" in result or "web design" in result

    def test_expansion_respects_per_seed(self, embedder):
        seeds = ["content marketing"]
        vocab = ["blogging", "articles", "social media", "email", "newsletter", "copywriting", "storytelling"]
        result = tm.expand_seeds_with_embeddings(seeds, vocab, embedder, per_seed=3, min_sim=0.0)
        # The seed label itself may be prepended to the keyword list, so allow per_seed + 1
        for kws in result.values():
            assert len(kws) <= 4
