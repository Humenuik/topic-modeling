"""Tests for helpers.py — config loading, coalesce, parse_phrases, rebuild_url."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from helpers import coalesce, load_config, parse_phrases, rebuild_url


# ── coalesce ──────────────────────────────────────────────────────────────────

class TestCoalesce:
    def test_returns_first_non_none(self):
        assert coalesce(None, None, 3) == 3

    def test_returns_first_value_when_all_set(self):
        assert coalesce(1, 2, 3) == 1

    def test_returns_none_when_all_none(self):
        assert coalesce(None, None) is None

    def test_falsy_non_none_returned(self):
        # 0 and "" are falsy but are not None — should be returned
        assert coalesce(None, 0) == 0
        assert coalesce(None, "") == ""


# ── load_config ───────────────────────────────────────────────────────────────

class TestLoadConfig:
    def test_missing_path_returns_empty(self):
        assert load_config("/nonexistent/path/config.toml") == {}

    def test_loads_json_config(self, tmp_path: Path):
        cfg = {"etl": {"company": "acme"}, "topics": {"min_df": 3}}
        p = tmp_path / "cfg.json"
        p.write_text(json.dumps(cfg))
        loaded = load_config(str(p))
        assert loaded["etl"]["company"] == "acme"
        assert loaded["topics"]["min_df"] == 3

    def test_loads_toml_config(self, tmp_path: Path):
        toml_text = '[etl]\ncompany = "widgetco"\n\n[topics]\nmin_df = 5\n'
        p = tmp_path / "cfg.toml"
        p.write_bytes(toml_text.encode())
        loaded = load_config(str(p))
        assert loaded["etl"]["company"] == "widgetco"

    def test_returns_empty_on_invalid_json(self, tmp_path: Path):
        p = tmp_path / "bad.json"
        p.write_text("{not valid json")
        assert load_config(str(p)) == {}


# ── parse_phrases ─────────────────────────────────────────────────────────────

class TestParsePhrases:
    def test_none_returns_none(self):
        assert parse_phrases(None) is None

    def test_empty_string_returns_none(self):
        assert parse_phrases("") is None
        assert parse_phrases("   ") is None

    def test_comma_separated(self):
        result = parse_phrases("content marketing, SEO, link building")
        assert result == ["content marketing", "SEO", "link building"]

    def test_json_array_string(self):
        result = parse_phrases('["topic a", "topic b"]')
        assert result == ["topic a", "topic b"]

    def test_list_passthrough(self):
        result = parse_phrases(["a", "b"])
        assert result == ["a", "b"]

    def test_tuple_passthrough(self):
        result = parse_phrases(("x", "y"))
        assert result == ["x", "y"]


# ── rebuild_url ───────────────────────────────────────────────────────────────

class TestRebuildUrl:
    def test_basic_rebuild(self):
        crawl = "/output/aztekweb/run1"
        file = "/output/aztekweb/run1/aztekweb.com/about/index.html"
        url = rebuild_url(file, crawl)
        assert url == "https://aztekweb.com/about"

    def test_handles_windows_backslashes(self):
        crawl = r"C:\output\run1"
        file = r"C:\output\run1\example.com\blog\index.html"
        url = rebuild_url(file, crawl)
        assert url.startswith("https://")
        assert "blog" in url
        assert "index.html" not in url
