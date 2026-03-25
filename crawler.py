from __future__ import annotations
import logging
import os
import re
import time
from collections import deque
from datetime import datetime, timezone
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.request import Request, urlopen, build_opener, HTTPSHandler, HTTPHandler
from urllib.error import URLError, HTTPError
import urllib.robotparser as robotparser
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import threading
import gzip
import xml.etree.ElementTree as ET

logger = logging.getLogger(__name__)


class _LinkExtractor(HTMLParser):
    """Minimal HTML link extractor using the standard library.

    Extracts href values from <a> tags.
    """

    def __init__(self):
        super().__init__()
        self.links = set()

    def handle_starttag(self, tag, attrs):
        if tag.lower() != 'a':
            return
        for (k, v) in attrs:
            if k.lower() == 'href' and v:
                self.links.add(v)


class Crawler:
    """Crawl a website from a single URL and write pages to JSONL.

    Features:
    - Same-site restriction (default)
    - robots.txt respect (default)
    - Depth and page limits
    - Optional delay between requests
    - Pure standard library (no external deps)
    """

    def __init__(
        self,
        start_url: str,
        out_dir: str = "output",
        *,
        user_agent: str = "SiteCrawler/1.0 (+https://example.com)",
        max_pages: int = 1000,
        max_depth: int = 5,
        delay: float = 0.0,
        same_netloc_only: bool = True,
        respect_robots: bool = True,
        ignore_query: bool = True,
        timeout: int = 20,
        workers: int = 10,
        write_jsonl: bool = True,
        jsonl_filename: str = "pages.jsonl",
    ):
        self.start_url = ""
        self.out_dir = out_dir
        self.user_agent = user_agent
        self.max_pages = max_pages
        self.max_depth = max_depth
        self.delay = delay
        self.same_netloc_only = same_netloc_only
        self.respect_robots = respect_robots
        self.ignore_query = ignore_query
        self.timeout = timeout
        self.workers = max(1, int(workers))

        # Normalize start URL now without relying on self.start_url as base
        normalized_start = self._normalize_url(start_url, base=start_url)
        if not normalized_start:
            raise ValueError("Invalid start URL")
        self.start_url = normalized_start
        self._start_parts = urlsplit(self.start_url)
        if not self._start_parts.scheme.startswith("http"):
            raise ValueError("Only http(s) URLs are supported")

        # Derive company and run directory
        self.company_name = self._company_from_netloc(self._start_parts.netloc)
        self.timestamp_dir = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self._run_dir = os.path.join(self.out_dir, self.company_name, self.timestamp_dir)

        self._visited = set()
        self._robots_cache = {}
        self._robots_lock = threading.Lock()

        # Pre-configure opener to allow setting headers easily
        self._opener = build_opener(HTTPHandler(), HTTPSHandler())
        # JSONL writing
        self._jsonl_enabled = bool(write_jsonl)
        self._jsonl_lock = threading.Lock()
        self._jsonl_filename = jsonl_filename
        self._jsonl_path = None

    # ------------------------- Public API -------------------------

    def crawl(self):
        """Crawl starting at start_url and write JSONL (url, html)."""
        os.makedirs(self._run_dir, exist_ok=True)
        if self._jsonl_enabled:
            self._jsonl_path = os.path.join(self._run_dir, self._jsonl_filename)
            # ensure empty file
            try:
                with open(self._jsonl_path, 'w', encoding='utf-8') as _:
                    pass
            except Exception:
                self._jsonl_enabled = False
        seeds = {self.start_url}
        seeds |= self._discover_from_sitemaps()
        queue = deque((u, 0) for u in seeds)

        pages_saved = 0

        def submit_more(executor, futures):
            nonlocal pages_saved
            while len(futures) < self.workers and queue and pages_saved < self.max_pages:
                url, depth = queue.popleft()
                canon = self._canonical_key(url)
                if canon in self._visited:
                    continue
                if depth > self.max_depth:
                    continue
                if self.respect_robots and not self._allowed_by_robots(url):
                    continue
                self._visited.add(canon)
                futures.add(executor.submit(self._process_url, url, depth))

        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            futures = set()
            submit_more(executor, futures)
            while futures and pages_saved < self.max_pages:
                done, futures = wait(futures, return_when=FIRST_COMPLETED)
                for fut in done:
                    try:
                        result = fut.result()
                    except Exception:
                        continue
                    pages_saved += 1 if result.get('saved') else 0
                    next_depth = result.get('depth', 0) + 1
                    for link in result.get('links', []):
                        if pages_saved >= self.max_pages:
                            break
                        key = self._canonical_key(link)
                        if key not in self._visited:
                            queue.append((link, next_depth))
                submit_more(executor, futures)

        return pages_saved, self._run_dir

    # ------------------------- Internals -------------------------

    def _fetch(self, url: str):
        req = Request(url, headers={"User-Agent": self.user_agent})
        with self._opener.open(req, timeout=self.timeout) as resp:
            content_type = resp.headers.get('Content-Type', '')
            data = resp.read()
            final_url = resp.geturl()  # after redirects
            return data, content_type, final_url

    @staticmethod
    def _is_html(content_type: str) -> bool:
        if not content_type:
            return False
        # match e.g. text/html; charset=UTF-8
        return content_type.lower().startswith('text/html') or 'html' in content_type.lower()

    def _extract_links(self, html_bytes: bytes, base_url: str):
        try:
            html_text = html_bytes.decode('utf-8', errors='ignore')
        except Exception:
            return set()
        parser = _LinkExtractor()
        try:
            parser.feed(html_text)
        except Exception:
            # In case of malformed HTML, return what was parsed so far
            pass
        # Resolve relative URLs against base
        resolved = set()
        for href in parser.links:
            resolved.add(urljoin(base_url, href))
        return resolved

    def _allowed_by_robots(self, url: str) -> bool:
        parts = urlsplit(url)
        root = f"{parts.scheme}://{parts.netloc}"
        rp = self._robots_cache.get(root)
        if rp is None:
            with self._robots_lock:
                rp = self._robots_cache.get(root)
                if rp is None:
                    rp = robotparser.RobotFileParser()
                    rp.set_url(urljoin(root, '/robots.txt'))
                    try:
                        rp.read()
                    except Exception:
                        # If robots cannot be read, default to allow
                        pass
                    self._robots_cache[root] = rp
        try:
            return rp.can_fetch(self.user_agent, url)
        except Exception:
            return True

    def _normalize_url(self, url: str, base: str | None = None) -> str | None:
        if not url:
            return None
        # Resolve relative against base if provided
        absolute = urljoin(base if base is not None else '', url)
        parts = urlsplit(absolute)
        if parts.scheme not in ("http", "https"):
            return None
        # Drop fragment
        if self.ignore_query:
            parts = parts._replace(fragment='', query='')
        else:
            parts = parts._replace(fragment='')
        # Normalize path: remove duplicate slashes
        path = re.sub(r'/+', '/', parts.path or '/')
        parts = parts._replace(path=path)
        return urlunsplit(parts)

    def _canonical_key(self, url: str) -> str:
        parts = urlsplit(url)
        if self.ignore_query:
            parts = parts._replace(fragment='', query='')
        else:
            parts = parts._replace(fragment='')
        path = re.sub(r'/+', '/', parts.path or '/')
        parts = parts._replace(path=path)
        return urlunsplit(parts)

    # Removed file path helper methods (_url_to_filepath, _sanitize_path, _sanitize_filename)

    def _process_url(self, url: str, depth: int) -> dict:
        """Fetch a URL, save HTML if applicable, and extract internal links.
        Returns dict: {saved: bool, depth: int, links: set[str]}.
        """
        try:
            html, content_type, final_url = self._fetch(url)
        except (URLError, HTTPError):
            return {"saved": False, "depth": depth, "links": set()}

        if not html or not self._is_html(content_type):
            return {"saved": False, "depth": depth, "links": set()}

        # Append to JSONL (single artifact)
        saved = False
        if self._jsonl_enabled:
            try:
                text = html.decode('utf-8', errors='ignore')
                rec = {"url": final_url, "html": text}
                with self._jsonl_lock:
                    with open(self._jsonl_path, 'a', encoding='utf-8') as jf:
                        import json as _json
                        jf.write(_json.dumps(rec, ensure_ascii=False) + "\n")
                saved = True
            except Exception:
                pass

        links = set()
        for link in self._extract_links(html, final_url):
            absolute = self._normalize_url(link, base=final_url)
            if not absolute:
                continue
            if not absolute.startswith(('http://', 'https://')):
                continue
            if self.same_netloc_only and urlsplit(absolute).netloc != self._start_parts.netloc:
                continue
            if self.respect_robots and not self._allowed_by_robots(absolute):
                continue
            links.add(absolute)

        if self.delay > 0:
            time.sleep(self.delay)

        return {"saved": saved, "depth": depth, "links": links}

    # ------------------------- Discovery -------------------------

    def _discover_from_sitemaps(self) -> set:
        """Return additional internal URLs discovered from sitemaps and robots.txt."""
        discovered = set()
        root = f"{self._start_parts.scheme}://{self._start_parts.netloc}"

        # Gather sitemap endpoints
        sitemap_urls = set()
        # From robots.txt
        robots_url = urljoin(root, '/robots.txt')
        try:
            data, ctype, _ = self._fetch(robots_url)
        except Exception:
            data = None
        if data:
            try:
                text = data.decode('utf-8', errors='ignore')
            except Exception:
                text = ''
            for line in text.splitlines():
                if line.lower().startswith('sitemap:'):
                    sm = line.split(':', 1)[1].strip()
                    sm_norm = self._normalize_url(sm, base=root)
                    if sm_norm:
                        sitemap_urls.add(sm_norm)

        # Common sitemap locations
        for path in ('/sitemap.xml', '/sitemap_index.xml', '/sitemap.xml.gz'):
            sitemap_urls.add(urljoin(root, path))

        seen = set()

        def parse_sitemap(url: str, depth: int = 0):
            if url in seen or depth > 2:
                return
            seen.add(url)
            try:
                data, ctype, _ = self._fetch(url)
            except Exception:
                return
            if not data:
                return
            # Decompress gzipped content
            try:
                if url.endswith('.gz') or ('gzip' in (ctype or '').lower()):
                    data = gzip.decompress(data)
            except Exception:
                pass
            try:
                root_el = ET.fromstring(data)
            except Exception:
                return
            loc_elems = root_el.findall('.//{*}loc')
            if not loc_elems:
                return
            is_index = root_el.tag.endswith('sitemapindex')
            for loc in loc_elems:
                href = (loc.text or '').strip()
                if not href:
                    continue
                href_norm = self._normalize_url(href, base=root)
                if not href_norm:
                    continue
                if urlsplit(href_norm).netloc != self._start_parts.netloc:
                    continue
                if is_index:
                    parse_sitemap(href_norm, depth + 1)
                else:
                    if not self.respect_robots or self._allowed_by_robots(href_norm):
                        discovered.add(href_norm)

        for sm in list(sitemap_urls):
            parse_sitemap(sm, 0)

        return discovered

    @staticmethod
    def _company_from_netloc(netloc: str) -> str:
        """Derive a company-like name from a host.

        Examples:
        - www.aztekweb.com -> Aztekweb
        - app.acme-inc.co.uk -> AcmeInc
        """
        host = (netloc or '').split(':', 1)[0].lower()
        labels = [p for p in host.split('.') if p]
        if not labels:
            return 'Site'
        common_prefixes = {'www', 'm', 'app'}
        while labels and labels[0] in common_prefixes:
            labels.pop(0)
        multi_suffixes = {
            'co.uk', 'ac.uk', 'gov.uk', 'org.uk',
            'com.au', 'net.au', 'org.au',
            'co.nz', 'com.br', 'com.mx', 'com.tr', 'com.cn', 'com.sg', 'com.hk', 'com.sa', 'com.ar'
        }
        company_label = ''
        if len(labels) >= 3 and (labels[-2] + '.' + labels[-1]) in multi_suffixes:
            company_label = labels[-3]
        elif len(labels) >= 2:
            company_label = labels[-2]
        else:
            company_label = labels[0]
        # Normalize: split on hyphens/underscores, title case, join without spaces
        parts = re.split(r'[-_]+', company_label)
        name = ''.join(p.capitalize() for p in parts if p)
        return name or 'Site'


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Crawl a website and write JSONL ({url, html})")
    parser.add_argument('url', help='Starting URL to crawl')
    parser.add_argument('--out', default='output', help='Output directory (default: output)')
    parser.add_argument('--max-pages', type=int, default=1000, help='Maximum pages to save')
    parser.add_argument('--max-depth', type=int, default=5, help='Maximum crawl depth')
    parser.add_argument('--delay', type=float, default=0.0, help='Delay between requests in seconds')
    parser.add_argument('--no-robots', action='store_true', help='Ignore robots.txt')
    parser.add_argument('--include-query', action='store_true', help='Treat different query strings as unique pages')
    parser.add_argument('--workers', type=int, default=10, help='Concurrent fetch workers (default: 10)')
    parser.add_argument('--no-jsonl', action='store_true', help='Do not write pages.jsonl (JSONL is on by default)')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose logging')
    parser.add_argument('--debug', action='store_true', help='Enable debug logging')
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )

    crawler = Crawler(
        args.url,
        out_dir=args.out,
        max_pages=args.max_pages,
        max_depth=args.max_depth,
        delay=args.delay,
        respect_robots=not args.no_robots,
        ignore_query=not args.include_query,
        workers=args.workers,
        write_jsonl=not args.no_jsonl,
    )
    saved = crawler.crawl()
    logger.info("Saved %s page(s) to '%s'", saved, crawler._run_dir)
    print(f"Saved {saved} page(s) to '{crawler._run_dir}'.")
    if crawler._jsonl_enabled and crawler._jsonl_path:
        print(f"JSONL: {crawler._jsonl_path}")
