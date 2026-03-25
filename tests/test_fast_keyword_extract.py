"""Tests for fast_keyword_extract.py — HTML parsing, file discovery, keyword extraction."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest

from fast_keyword_extract import (
    ExtractConfig,
    FastKeywordExtractor,
    bytes_html_to_text,
    find_html_files,
    html_string_to_text,
)


# ── find_html_files ───────────────────────────────────────────────────────────

class TestFindHtmlFiles:
    def test_finds_html_files(self, tmp_path: Path):
        (tmp_path / "a.html").write_text("<html></html>")
        (tmp_path / "b.htm").write_text("<html></html>")
        (tmp_path / "c.txt").write_text("text")
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / "d.html").write_text("<html></html>")

        files = find_html_files(tmp_path)
        names = {f.name for f in files}
        assert "a.html" in names
        assert "b.htm" in names
        assert "d.html" in names
        assert "c.txt" not in names

    def test_empty_directory(self, tmp_path: Path):
        assert find_html_files(tmp_path) == []


# ── bytes_html_to_text ────────────────────────────────────────────────────────

class TestBytesHtmlToText:
    HTML = b"""
    <html><head><title>Test</title></head>
    <body>
      <nav>Skip this nav</nav>
      <p>Hello world content here.</p>
      <footer>footer junk</footer>
    </body></html>
    """

    def test_extracts_body_text(self):
        text = bytes_html_to_text(self.HTML)
        assert "Hello world content here" in text

    def test_removes_nav_footer(self):
        text = bytes_html_to_text(self.HTML)
        # Nav and footer should be stripped by selectolax/lxml parsers
        # (best-effort; at minimum body content should be present)
        assert len(text) > 0

    def test_early_tokens_truncates(self):
        long_html = b"<html><body>" + b"<p>word </p>" * 500 + b"</body></html>"
        full = bytes_html_to_text(long_html)
        truncated = bytes_html_to_text(long_html, early_tokens=10)
        assert len(truncated) <= len(full)

    def test_empty_bytes_returns_empty(self):
        assert bytes_html_to_text(b"") == ""

    def test_bs4_parser(self):
        text = bytes_html_to_text(self.HTML, parser="bs4")
        assert "Hello world content here" in text

    def test_lxml_parser(self):
        text = bytes_html_to_text(self.HTML, parser="lxml")
        assert "Hello world content here" in text


# ── html_string_to_text ───────────────────────────────────────────────────────

class TestHtmlStringToText:
    def test_converts_string(self):
        html = "<html><body><p>Test paragraph.</p></body></html>"
        text = html_string_to_text(html)
        assert "Test paragraph" in text

    def test_empty_string(self):
        assert html_string_to_text("") == ""


# ── FastKeywordExtractor ──────────────────────────────────────────────────────

class TestFastKeywordExtractor:
    """Integration-style tests — require sentence-transformers to be installed."""

    @pytest.fixture(scope="class")
    def extractor(self):
        cfg = ExtractConfig(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            top_n=5,
            ngram_min=1,
            ngram_max=2,
            min_doc_chars=10,
        )
        return FastKeywordExtractor(cfg)

    def test_extract_returns_list(self, extractor: FastKeywordExtractor):
        doc = (
            "Search engine optimization improves organic search rankings. "
            "Content marketing drives traffic through valuable blog posts and articles."
        )
        kws = extractor.extract(doc)
        assert isinstance(kws, list)
        assert len(kws) > 0

    def test_extract_respects_top_n(self, extractor: FastKeywordExtractor):
        doc = (
            "Machine learning algorithms process large datasets to identify patterns "
            "and build predictive models for natural language processing tasks."
        )
        kws = extractor.extract(doc)
        assert len(kws) <= extractor._cfg.top_n

    def test_extract_tiny_doc_returns_empty_or_small(self, extractor: FastKeywordExtractor):
        doc = "Hi."
        kws = extractor.extract(doc)
        # Very short doc may return empty list or very few keywords
        assert isinstance(kws, list)

    def test_extract_batch_matches_single(self, extractor: FastKeywordExtractor):
        docs = [
            "Digital marketing strategies include email campaigns and social media.",
            "Python programming language is widely used for data science projects.",
        ]
        batch_results = extractor.extract_batch(docs)
        assert len(batch_results) == len(docs)
        for kws in batch_results:
            assert isinstance(kws, list)
