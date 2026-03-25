from __future__ import annotations
from pathlib import Path
from typing import Any, Optional, Sequence, List

import json

try:
    import tomllib  # Python 3.11+
except Exception:  # pragma: no cover
    tomllib = None  # type: ignore


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a TOML or JSON config file. Returns empty dict if missing.

    Supports TOML via stdlib tomllib (Python 3.11+). If TOML not available,
    expects a JSON file instead.
    """
    if not path:
        path = "config.toml"
    p = Path(path)
    if not p.exists():
        return {}
    try:
        if p.suffix.lower() == ".toml":
            if tomllib is None:
                raise RuntimeError("tomllib not available to parse TOML config")
            with open(p, "rb") as f:
                return tomllib.load(f)
        # JSON fallback
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def coalesce(*values):
    """Return the first non-None value from *values, or None if all are None."""
    for v in values:
        if v is not None:
            return v
    return None


def parse_phrases(value: Optional[str] | Sequence[str] | None) -> Optional[List[str]]:
    """Parse phrases from a CLI string or list from config.

    Accepts JSON array string, comma-separated string, list/tuple, or None.
    """
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [str(x) for x in value]
    s = str(value).strip()
    if not s:
        return None
    if s.startswith("["):
        try:
            arr = json.loads(s)
            if isinstance(arr, list):
                return [str(x) for x in arr]
        except Exception:
            return None
    return [part.strip() for part in s.split(",") if part.strip()]


def latest_crawl_path(output_root: str, company: str) -> str:
    """Return the most recently modified subdirectory under output_root/company."""
    base = Path(output_root) / company
    candidates = [d for d in base.iterdir() if d.is_dir()]
    if not candidates:
        return str(base)
    latest = max(candidates, key=lambda d: d.stat().st_mtime)
    return str(latest)


def rebuild_url(file_path: str, crawl_path: str) -> str:
    """Reconstruct an https:// URL from a local HTML file path relative to crawl_path."""
    url_file_path = file_path.replace(crawl_path, "").replace("\\", "/").replace("/index.html", "")
    url_file_path = f"https:/{url_file_path}"
    return url_file_path

