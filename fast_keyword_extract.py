from __future__ import annotations
import argparse
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, List, Sequence, Tuple, Dict, Optional

logger = logging.getLogger(__name__)

import torch
from bs4 import BeautifulSoup
from torch.nn import functional as F
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sentence_transformers import SentenceTransformer
import numpy as np
try:
    import nltk
    from nltk import pos_tag, word_tokenize
    _NLTK_AVAILABLE = True
except Exception:
    _NLTK_AVAILABLE = False
try:
    import ollama  # type: ignore
    _OLLAMA_AVAILABLE = True
except Exception:
    _OLLAMA_AVAILABLE = False
import json
import re
try:
    import orjson as _orjson  # type: ignore
except Exception:
    _orjson = None


# ----------------------
# HTML loading utilities
# ----------------------
PARSER = "lxml"
WORD_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'\-]+")
_STOPWORDS_BASE = set(ENGLISH_STOP_WORDS)
_STOPWORDS_AGGR = _STOPWORDS_BASE | {
    "page","pages","menu","home","contact","contacts","privacy","policy","policies","terms","conditions","cookie","cookies","login","subscribe","unsubscribe","read","more","learn","back","top","skip","nav","navigation","share","click","submit","search","results","next","previous","close","open","copyright","year","all","rights","reserved","sitemap","map","index","press","media","news","blog",
}


def find_html_files(base_path: str | os.PathLike, exts: Sequence[str] = (".html", ".htm", ".xhtml")) -> List[Path]:
    """Recursively find all HTML files under base_path with the given extensions."""
    base = Path(base_path)
    files: List[Path] = []
    for root, _, filenames in os.walk(base):
        for name in filenames:
            if any(name.lower().endswith(e) for e in exts):
                files.append(Path(root) / name)
    return files


def html_to_text(path: Path, *, parser: str = "auto", early_tokens: Optional[int] = None) -> str:
    """Read an HTML file from disk and return its visible text content."""
    with open(path, "rb") as f:
        data = f.read()
    return bytes_html_to_text(data, parser=parser, early_tokens=early_tokens)


def bytes_html_to_text(data: bytes, *, parser: str = "auto", early_tokens: Optional[int] = None) -> str:
    """Convert raw HTML bytes to plain visible text.

    Tries selectolax (fastest), then lxml, then bs4 as fallbacks.
    Pass early_tokens to stop extraction after N whitespace-delimited tokens.
    """
    # Prefer selectolax if requested/available; else lxml; else bs4
    if parser in ("auto", "selectolax"):
        try:
            from selectolax.parser import HTMLParser  # type: ignore

            text = data.decode("utf-8", errors="ignore")
            tree = HTMLParser(text)
            root = tree.root
            if root is None:
                return ""
            # Remove boilerplate nodes
            for css in ("script,style,noscript,nav,header,footer,aside"):
                for n in root.css(css):
                    n.decompose()
            # Early accumulation of tokens while traversing text nodes
            tokens: List[str] = []
            limit = early_tokens or 0
            for node in root.traverse():
                if node.tag == "-text":
                    s = node.text(strip=True)
                    if not s:
                        continue
                    parts = s.split()
                    if limit:
                        need = max(0, limit - len(tokens))
                        if need <= 0:
                            break
                        if len(parts) > need:
                            tokens.extend(parts[:need])
                            break
                        tokens.extend(parts)
                    else:
                        tokens.extend(parts)
            if tokens:
                return " ".join(tokens)
            # fallback to full text if no tokens gathered
            txt = root.text(separator=" ")
            return " ".join(txt.split())
        except Exception:
            # Fallback to lxml/bs4 if selectolax unavailable or failed
            pass
    if parser in ("auto", "lxml"):
        try:
            from lxml import html as lxml_html  # type: ignore

            text = data.decode("utf-8", errors="ignore")
            doc = lxml_html.fromstring(text)
            # Drop boilerplate via XPath
            for bad in doc.xpath("//script|//style|//noscript|//nav|//header|//footer|//aside"):
                bad.getparent().remove(bad)
            tokens: List[str] = []
            limit = early_tokens or 0
            for chunk in doc.itertext():
                if not chunk:
                    continue
                parts = chunk.split()
                if limit:
                    need = max(0, limit - len(tokens))
                    if need <= 0:
                        break
                    if len(parts) > need:
                        tokens.extend(parts[:need])
                        break
                    tokens.extend(parts)
                else:
                    tokens.extend(parts)
            return " ".join(tokens)
        except Exception:
            # Fallback to BeautifulSoup
            pass
    # Fallback: BeautifulSoup
    try:
        soup = BeautifulSoup(data, PARSER)
        for t in soup(["script", "style", "noscript"]):
            t.decompose()
        for t in soup.find_all(["nav", "header", "footer", "aside"]):
            t.decompose()
        if early_tokens:
            tokens: List[str] = []
            for chunk in soup.stripped_strings:
                parts = chunk.split()
                need = max(0, early_tokens - len(tokens))
                if need <= 0:
                    break
                if len(parts) > need:
                    tokens.extend(parts[:need])
                    break
                tokens.extend(parts)
            return " ".join(tokens)
        text = soup.get_text(" ")
        return " ".join(text.split())
    except Exception:
        return ""


def load_texts_parallel(
    paths: Sequence[Path],
    max_workers: int = min(32, (os.cpu_count() or 8)),
    *,
    parser: str = "auto",
    early_tokens: Optional[int] = None,
) -> List[str]:
    """Load and parse HTML files in parallel, returning a list of plain text strings."""
    texts: List[str] = [""] * len(paths)

    def _task(idx_path: Tuple[int, Path]) -> Tuple[int, str]:
        i, p = idx_path
        try:
            txt = html_to_text(p, parser=parser, early_tokens=early_tokens)
            if not txt:
                # Robust fallback chain regardless of explicit parser
                for fallback in ("lxml", "bs4"):
                    if parser == fallback:
                        continue
                    txt = html_to_text(p, parser=fallback, early_tokens=early_tokens)
                    if txt:
                        break
            return i, txt
        except Exception:
            return i, ""

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_task, ip): ip[0] for ip in enumerate(paths)}
        for fut in as_completed(futs):
            i, txt = fut.result()
            texts[i] = txt
    return texts


def html_string_to_text(s: str, *, parser: str = "auto", early_tokens: Optional[int] = None) -> str:
    """Convert an HTML string to plain text (encodes to bytes then delegates to bytes_html_to_text)."""
    try:
        b = s.encode("utf-8", errors="ignore")
    except Exception:
        return ""
    return bytes_html_to_text(b, parser=parser, early_tokens=early_tokens)


def parse_html_strings_parallel(
    html_strings: Sequence[str],
    max_workers: int = min(32, (os.cpu_count() or 8)),
    *,
    parser: str = "auto",
    early_tokens: Optional[int] = None,
) -> List[str]:
    texts: List[str] = [""] * len(html_strings)
    def _task(idx_html: Tuple[int, str]) -> Tuple[int, str]:
        i, s = idx_html
        try:
            return i, html_string_to_text(s, parser=parser, early_tokens=early_tokens)
        except Exception:
            return i, ""
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_task, ih): ih[0] for ih in enumerate(html_strings)}
        for fut in as_completed(futs):
            i, txt = fut.result()
            texts[i] = txt
    return texts


def _iter_jsonl_records(path: str | os.PathLike):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                if _orjson is not None:
                    obj = _orjson.loads(line)
                else:
                    obj = json.loads(line)
                url = obj.get("url") or obj.get("URL") or obj.get("path")
                html = obj.get("html") or obj.get("content") or obj.get("body")
                if url and isinstance(html, str):
                    yield url, html
            except Exception:
                continue


def run_over_jsonl(
    jsonl_path: str | os.PathLike,
    out_path: str | os.PathLike,
    cfg: ExtractConfig,
    readers: int | None = None,
    *,
    use_corpus_cache: bool = True,
    refine_mode: str = "none",
    refine_model: str = "qwen2.5:3b-instruct",
    refine_num_ctx: int = 8192,
    refine_temperature: float = 0.1,
    refine_keep_alive: str = "300m",
    refine_max_tokens: int = 200,
    out_format: str = "tsv",
    ensure_phrases: Optional[List[str]] = None,
    html_parser: str = "auto",
    early_text_tokens: Optional[int] = None,
    read_chunk: int = 2000,
) -> Tuple[int, float]:
    """Extract keywords from a JSONL file of {url, html} records and write results.

    Returns (page_count, elapsed_seconds).
    """
    t0 = time.perf_counter()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    extractor = FastKeywordExtractor(cfg)
    cache = CandidateEmbeddingCache(device=extractor._embed.device) if use_corpus_cache else None
    refiner = None
    if refine_mode != "none" and _OLLAMA_AVAILABLE:
        refiner = OllamaRefiner(refine_model, num_ctx=refine_num_ctx, temperature=refine_temperature, keep_alive=refine_keep_alive)
    total = 0
    with open(out, "w", encoding="utf-8") as fo:
        batch_urls: List[str] = []
        batch_html: List[str] = []
        def _flush_batch(urls: List[str], htmls: List[str]):
            nonlocal total
            if not urls:
                return
            texts = parse_html_strings_parallel(htmls, max_workers=readers or min(32, (os.cpu_count() or 8)), parser=html_parser, early_tokens=early_text_tokens)
            # Filter tiny docs
            keep = [i for i, t in enumerate(texts) if len(t) >= cfg.min_doc_chars]
            kept_urls = [urls[i] for i in keep]
            kept_texts = [texts[i] for i in keep]
            # Extract in cfg.batch_size blocks
            for i in range(0, len(kept_texts), cfg.batch_size):
                chunk = kept_texts[i : i + cfg.batch_size]
                curl = kept_urls[i : i + cfg.batch_size]
                if cache is not None:
                    res = extractor.extract_batch_with_cache(chunk, cache)
                else:
                    res = extractor.extract_batch(chunk)
                # Optional refinement per doc
                if refiner is not None:
                    refined: List[List[str]] = []
                    for j, kws in enumerate(res):
                        if refine_mode == "low":
                            refined.append(refiner.refine_low(kws, cfg.top_n))
                        elif refine_mode == "medium":
                            ctx = _first_tokens(chunk[j], refine_max_tokens)
                            refined.append(refiner.refine_medium(ctx, kws, cfg.top_n))
                        elif refine_mode == "high":
                            ctx = _first_tokens(chunk[j], refine_max_tokens)
                            refined.append(refiner.refine_high(ctx, cfg.top_n))
                        else:
                            refined.append(kws)
                    res = refined
                # Ensure phrases if present in text
                if ensure_phrases:
                    norm_phr = [(p, p.lower()) for p in ensure_phrases]
                    lower_texts = [t.lower() for t in chunk]
                    for j in range(len(res)):
                        ensured = [p for p, lp in norm_phr if lp in lower_texts[j]]
                        for k in res[j]:
                            if k not in ensured:
                                ensured.append(k)
                        res[j] = ensured[: cfg.top_n]
                # Write
                if out_format == "jsonl":
                    if _orjson is not None:
                        for u, kws in zip(curl, res):
                            fo.write(_orjson.dumps({"url": u, "keywords": kws}).decode("utf-8"))
                            fo.write("\n")
                    else:
                        for u, kws in zip(curl, res):
                            fo.write(json.dumps({"url": u, "keywords": kws}, ensure_ascii=False) + "\n")
                else:
                    for u, kws in zip(curl, res):
                        fo.write(f"{u}\t{', '.join(kws)}\n")
                total += len(curl)
        # Stream JSONL with read timing
        for url, html in _iter_jsonl_records(jsonl_path):
            batch_urls.append(url)
            batch_html.append(html)
            if len(batch_urls) >= read_chunk:
                _flush_batch(batch_urls, batch_html)
                batch_urls.clear()
                batch_html.clear()
        # Flush tail
        _flush_batch(batch_urls, batch_html)
    elapsed = time.perf_counter() - t0
    return total, elapsed


# ----------------------
# Core extractor
# ----------------------
@dataclass
class ExtractConfig:
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    device: str | None = None  # "cuda" if available
    fp16: bool = True
    batch_size: int = 128  # docs per batch
    top_n: int = 12
    ngram_min: int = 1
    ngram_max: int = 2
    vectorizer_max_features: int = 600
    vectorizer_max_df: float = 1.0
    vectorizer_stop_words: Optional[str] = "english"  # None to keep stopwords
    diversity: float = 0.7
    use_mmr: bool = True
    min_doc_chars: int = 200  # skip very tiny pages
    pos_filter: str = "none"  # none | noun_phrases | compound_phrases
    pos_max_len: int = 5
    preselect_k: Optional[int] = None  # MMR preselect size per doc before MMR
    preselect_multiplier: int = 5      # Fallback: top_n * multiplier
    pre_trim_tokens: Optional[int] = None  # Trim to first N tokens after stop removal
    aggressive_stopwords: bool = False
    keep_connectors: bool = True  # Keep 'and', 'of', 'to' during pre-trim
    cand_batch_size: int = 1024  # sequences per batch for candidate embeddings
    doc_embed_batch_size: int = 256  # sequences per batch for doc embeddings
    cand_prefilter_top_k: Optional[int] = None  # keep top-K candidates by count before embedding


class FastKeywordExtractor:
    def __init__(self, cfg: ExtractConfig):
        self.cfg = cfg
        self._embed = self._load_embedder()
        self._vectorizer = CountVectorizer(
            ngram_range=(cfg.ngram_min, cfg.ngram_max),
            stop_words=cfg.vectorizer_stop_words,
            max_features=cfg.vectorizer_max_features,
            max_df=cfg.vectorizer_max_df,
        )

    @staticmethod
    def _trim_for_candidates(
        text: str,
        max_tokens: Optional[int],
        aggressive: bool,
        keep_connectors: bool,
    ) -> str:
        if not max_tokens:
            return text
        # Tokenize (letters, allow internal hyphen/apostrophe)
        toks = WORD_TOKEN_RE.findall(text)
        base_stop = _STOPWORDS_AGGR if aggressive else _STOPWORDS_BASE
        connectors = {"and","of","to"}
        if keep_connectors:
            base_stop = base_stop - connectors
        kept: List[str] = []
        for t in toks:
            tl = t.lower()
            if tl in base_stop:
                continue
            kept.append(tl)
            if len(kept) >= max_tokens:
                break
        return " ".join(kept)

    def _prep_docs(self, docs: List[str]) -> List[str]:
        if self.cfg.pre_trim_tokens:
            return [
                self._trim_for_candidates(
                    d, self.cfg.pre_trim_tokens, self.cfg.aggressive_stopwords, self.cfg.keep_connectors
                ) for d in docs
            ]
        return docs

    def _load_embedder(self) -> SentenceTransformer:
        device = self.cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
        # Older sentence-transformers doesn't accept torch_dtype kwarg; set dtype after load
        model = SentenceTransformer(self.cfg.model_name, device=device)
        if device == "cuda" and self.cfg.fp16:
            try:
                first = model._first_module()  # Transformer module
                if hasattr(first, "auto_model"):
                    first.auto_model = first.auto_model.to(dtype=torch.float16)
            except Exception:
                pass
        return model

    @staticmethod
    def _encode(
        embedder: SentenceTransformer,
        texts: List[str],
        batch_size: int,
        normalize: bool = True,
    ) -> torch.Tensor:
        try:
            return embedder.encode(
                texts,
                batch_size=batch_size,
                convert_to_tensor=True,
                normalize_embeddings=normalize,
                show_progress_bar=False,
            )
        except TypeError:
            tens = embedder.encode(
                texts,
                batch_size=batch_size,
                convert_to_tensor=True,
                show_progress_bar=False,
            )
            return F.normalize(tens, p=2, dim=-1) if normalize else tens

    def _candidates_for_doc(self, doc: str) -> List[str]:
        # Optional POS-based candidates (noun phrases)
        if self.cfg.pos_filter in {"noun_phrases", "compound_phrases"} and _NLTK_AVAILABLE:
            try:
                tokens = word_tokenize(doc)
                tagged = pos_tag(tokens)
                # Allowed POS for nouny phrases
                allow = {"NN", "NNS", "NNP", "NNPS", "JJ"}
                connectors = {"CC", "IN", "TO"} if self.cfg.pos_filter == "compound_phrases" else set()
                words: List[str] = [w for w, t in tagged]
                tags: List[str] = [t for w, t in tagged]
                cands: Dict[str, int] = {}
                max_len = max(1, min(self.cfg.pos_max_len, self.cfg.ngram_max))
                for L in range(1, max_len + 1):
                    for i in range(0, max(0, len(words) - L + 1)):
                        window = words[i : i + L]
                        window_tags = tags[i : i + L]
                        # accept if all tags are allowed or connectors; and not start/end with connector
                        if all((t in allow) or (t in connectors) for t in window_tags):
                            if connectors:
                                if window_tags[0] in connectors or window_tags[-1] in connectors:
                                    continue
                            phrase = " ".join(window).lower()
                            if re.search(r"[a-zA-Z]", phrase):
                                cands[phrase] = cands.get(phrase, 0) + 1
                # Cap by frequency
                if len(cands) > self.cfg.vectorizer_max_features:
                    items = sorted(cands.items(), key=lambda x: (-x[1], x[0]))[: self.cfg.vectorizer_max_features]
                    return [k for k, _ in items]
                return list(cands.keys())
            except Exception:
                pass
        # Default: CountVectorizer per doc
        try:
            X = self._vectorizer.fit_transform([doc])
            feats = self._vectorizer.get_feature_names_out()
            if X.shape[1] == 0:
                return []
            if self.cfg.cand_prefilter_top_k and self.cfg.cand_prefilter_top_k < len(feats):
                counts = X.toarray().ravel()
                k = self.cfg.cand_prefilter_top_k
                order = np.argsort(-counts)[:k]
                return [str(feats[i]) for i in order]
            return feats.tolist()
        except Exception:
            return []

    @staticmethod
    def _mmr_select(
        doc_sim: torch.Tensor,  # (M,)
        cand_emb: torch.Tensor,  # (M, D) normalized
        top_n: int,
        diversity: float,
    ) -> List[int]:
        # Maximal Marginal Relevance
        selected: List[int] = []
        if doc_sim.numel() == 0:
            return selected
        # Start with argmax similarity
        idx = int(torch.argmax(doc_sim).item())
        selected.append(idx)
        if top_n <= 1:
            return selected
        # Precompute candidate-candidate sims lazily
        for _ in range(1, min(top_n, doc_sim.numel())):
            rest = [i for i in range(doc_sim.numel()) if i not in selected]
            if not rest:
                break
            rest_emb = cand_emb[rest]
            sel_emb = cand_emb[selected]
            # (len(rest), len(selected)) -> take max over selected
            inter = rest_emb @ sel_emb.T
            max_div, _ = torch.max(inter, dim=1)
            mmr_score = diversity * doc_sim[rest] - (1 - diversity) * max_div
            next_idx = int(torch.argmax(mmr_score).item())
            selected.append(rest[next_idx])
        return selected

    def extract_batch(self, docs: List[str], profiler: Optional["Profiler"] = None) -> List[List[str]]:
        # 1) Build candidates per doc (CPU)
        docs_proc = self._prep_docs(docs)
        doc_cands: List[List[str]] = [self._candidates_for_doc(d) for d in docs_proc]
        # 2) Deduplicate candidate strings across the batch for fewer embeddings
        uniq: List[str] = []
        index: dict[str, int] = {}
        per_doc_idx: List[List[int]] = []
        per_doc_counts: List[int] = []
        for cands in doc_cands:
            per_doc_counts.append(len(cands))
            idxs: List[int] = []
            for c in cands:
                if c not in index:
                    index[c] = len(uniq)
                    uniq.append(c)
                idxs.append(index[c])
            per_doc_idx.append(idxs)
        if profiler:
            profiler.add_candidates(per_doc_counts, len(uniq))

        # 3) Encode docs and unique candidates on GPU
        if len(uniq) == 0:
            return [[] for _ in docs]
        doc_emb = self._encode(self._embed, docs_proc, self.cfg.doc_embed_batch_size, normalize=True)  # (N, D)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        cand_emb_all = self._encode(self._embed, uniq, self.cfg.cand_batch_size, normalize=True)  # (U, D)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        # 4) Score per doc and select with MMR
        out: List[List[str]] = []
        for i, idxs in enumerate(per_doc_idx):
            if not idxs:
                out.append([])
                continue
            cemb_all = cand_emb_all[idxs]  # (M, D)
            d = doc_emb[i]  # (D,)
            sim_all = cemb_all @ d  # (M,)
            # Preselect top-K candidates to reduce MMR cost
            M = sim_all.numel()
            k0 = min(M, self.cfg.preselect_k or (self.cfg.top_n * self.cfg.preselect_multiplier))
            if k0 < M:
                pre = torch.topk(sim_all, k=k0)
                cemb = cemb_all[pre.indices]
                sim = pre.values
                idx_map = pre.indices.tolist()
            else:
                cemb = cemb_all
                sim = sim_all
                idx_map = list(range(M))
            if self.cfg.use_mmr and cemb.shape[0] > 1:
                sel = self._mmr_select(sim, cemb, self.cfg.top_n, self.cfg.diversity)
                # Map back to original per-doc indices
                sel = [idx_map[s] for s in sel]
            else:
                topk = min(self.cfg.top_n, sim.numel())
                sel = (torch.topk(sim, k=topk).indices.tolist())
                sel = [idx_map[s] for s in sel]
            chosen = [doc_cands[i][j] for j in sel]
            out.append(chosen)
        return out

    def extract_batch_with_cache(self, docs: List[str], cache: "CandidateEmbeddingCache", profiler: Optional["Profiler"] = None) -> List[List[str]]:
        # 1) Build candidates per doc (CPU)
        docs_proc = self._prep_docs(docs)
        doc_cands: List[List[str]] = [self._candidates_for_doc(d) for d in docs_proc]
        # 2) Deduplicate candidate strings across the batch to minimize cache additions
        uniq: List[str] = []
        seen: set[str] = set()
        per_doc_idx: List[List[int]] = []
        per_doc_counts: List[int] = []
        for cands in doc_cands:
            per_doc_counts.append(len(cands))
            idxs: List[int] = []
            for c in cands:
                if c not in seen:
                    seen.add(c)
                    uniq.append(c)
            # After we grow cache with uniq, we will map indices below
            per_doc_idx.append([])  # fill later
        # 3) Grow cache with new uniques and map per-doc indices
        cache.add_and_get_indices(uniq, self._embed, self.cfg.batch_size)
        for i, cands in enumerate(doc_cands):
            per_doc_idx[i] = [cache.index[c] for c in cands if c in cache.index]

        if cache.emb is None:
            return [[] for _ in docs]
        # Encode docs
        doc_emb = self._encode(self._embed, docs_proc, self.cfg.doc_embed_batch_size, normalize=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        out: List[List[str]] = []
        for i, idxs in enumerate(per_doc_idx):
            if not idxs:
                out.append([])
                continue
            cemb_all = cache.emb[idxs]
            d = doc_emb[i]
            sim_all = cemb_all @ d
            M = sim_all.numel()
            k0 = min(M, self.cfg.preselect_k or (self.cfg.top_n * self.cfg.preselect_multiplier))
            if k0 < M:
                pre = torch.topk(sim_all, k=k0)
                cemb = cemb_all[pre.indices]
                sim = pre.values
                idx_map = pre.indices.tolist()
            else:
                cemb = cemb_all
                sim = sim_all
                idx_map = list(range(M))
            if self.cfg.use_mmr and cemb.shape[0] > 1:
                sel = self._mmr_select(sim, cemb, self.cfg.top_n, self.cfg.diversity)
                sel = [idx_map[s] for s in sel]
            else:
                topk = min(self.cfg.top_n, sim.numel())
                sel = torch.topk(sim, k=topk).indices.tolist()
                sel = [idx_map[s] for s in sel]
            chosen = [doc_cands[i][j] for j in sel]
            out.append(chosen)
        return out


class CandidateEmbeddingCache:
    """Corpus-level candidate embedding cache to avoid re-encoding repeats.
    Maintains a growing embedding matrix on device.
    """

    def __init__(self, device: str):
        self.device = device
        self.index: Dict[str, int] = {}
        self.emb: Optional[torch.Tensor] = None  # (U, D)
        self.dim: Optional[int] = None
        self.last_added_count: int = 0

    def add_and_get_indices(
        self,
        strings: List[str],
        embedder: SentenceTransformer,
        batch_size: int,
    ):
        self.last_added_count = 0
        new: List[str] = []
        idxs: List[int] = []
        for s in strings:
            if s in self.index:
                idxs.append(self.index[s])
            else:
                new.append(s)
        if new:
            self.last_added_count = len(new)
            # Normalize embeddings for cosine similarity
            try:
                new_emb = embedder.encode(
                    new,
                    batch_size=max(256, batch_size),
                    convert_to_tensor=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            except TypeError:
                new_emb = embedder.encode(
                    new,
                    batch_size=max(256, batch_size),
                    convert_to_tensor=True,
                    show_progress_bar=False,
                )
                new_emb = F.normalize(new_emb, p=2, dim=-1)
            if self.emb is None:
                self.emb = new_emb
                self.dim = new_emb.shape[1]
                start = 0
            else:
                start = int(self.emb.shape[0])
                self.emb = torch.cat([self.emb, new_emb], dim=0)
            for i, s in enumerate(new):
                self.index[s] = start + i
        # Re-map all strings to their indices
        idxs = [self.index[s] for s in strings if s in self.index]
        return idxs


class Profiler:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self.times: Dict[str, float] = {}
        self.counts: Dict[str, int] = {}
        self.candidate_counts: List[int] = []
        self.unique_counts: List[int] = []

    def add_time(self, key: str, dt: float):
        if not self.enabled:
            return
        self.times[key] = self.times.get(key, 0.0) + dt

    def add_count(self, key: str, n: int = 1):
        if not self.enabled:
            return
        self.counts[key] = self.counts.get(key, 0) + n

    def add_candidates(self, per_doc: List[int], unique: int):
        if not self.enabled:
            return
        self.candidate_counts.extend(per_doc)
        self.unique_counts.append(unique)

    def summary(self) -> Dict[str, object]:
        if not self.enabled:
            return {}
        import statistics as stats
        cand_stats = {}
        if self.candidate_counts:
            xs = self.candidate_counts
            cand_stats = {
                "count": len(xs),
                "min": min(xs),
                "max": max(xs),
                "mean": sum(xs) / len(xs),
                "median": stats.median(xs),
            }
        uniq_stats = {}
        if self.unique_counts:
            us = self.unique_counts
            uniq_stats = {
                "batches": len(us),
                "min": min(us),
                "max": max(us),
                "mean": sum(us) / len(us),
                "median": stats.median(us),
            }
        return {
            "times": self.times,
            "counts": self.counts,
            "candidates": cand_stats,
            "unique_per_batch": uniq_stats,
        }


def _first_tokens(text: str, max_tokens: int) -> str:
    words = text.split()
    return " ".join(words[:max_tokens])


def _safe_parse_json_array(s: str) -> List[str]:
    s = s.strip()
    s = s.replace("```json", "```").replace("```", "")
    try:
        obj = json.loads(s)
        if isinstance(obj, list):
            return [str(x).strip() for x in obj if str(x).strip()]
    except Exception:
        pass
    m = re.search(r"\[(?:.|\s)*\]", s)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, list):
                return [str(x).strip() for x in obj if str(x).strip()]
        except Exception:
            pass
    return []


class OllamaRefiner:
    def __init__(self, model: str, num_ctx: int = 8192, temperature: float = 0.1, keep_alive: str = "300m"):
        self.model = model
        self.options = {"num_ctx": num_ctx, "temperature": temperature}
        self.keep_alive = keep_alive

    def _chat(self, content: str) -> List[str]:
        if not _OLLAMA_AVAILABLE:
            return []
        try:
            resp = ollama.chat(
                model=self.model,
                messages=[{"role": "user", "content": content}],
                options=self.options,
                keep_alive=self.keep_alive,
            )
            text = resp.get("message", {}).get("content", "")
            return _safe_parse_json_array(text)
        except Exception:
            return []

    def refine_low(self, keywords: List[str], top_n: int) -> List[str]:
        prompt = (
            "You are an SEO keyword expert. Re-rank and prune the following keyword list "
            "to the top {top_n} most relevant and diverse keywords. Return JSON array only.\n\n"
            f"Keywords: {json.dumps(keywords)}"
        ).format(top_n=top_n)
        out = self._chat(prompt)
        return out[:top_n] if out else keywords[:top_n]

    def refine_medium(self, context: str, keywords: List[str], top_n: int) -> List[str]:
        prompt = (
            "You are an SEO keyword expert. Given the page excerpt and existing keywords, "
            "re-rank and prune to the top {top_n} keywords most aligned with the excerpt. "
            "Return JSON array only.\n\nExcerpt:\n" + context + "\n\nKeywords: " + json.dumps(keywords)
        ).format(top_n=top_n)
        out = self._chat(prompt)
        return out[:top_n] if out else keywords[:top_n]

    def refine_high(self, context: str, top_n: int) -> List[str]:
        prompt = (
            "You are an SEO keyword expert. Read the excerpt and extract the top {top_n} "
            "useful, relevant keywords and keyphrases (2–5 words preferred). Return JSON array only.\n\n"
            "Excerpt:\n" + context
        ).format(top_n=top_n)
        out = self._chat(prompt)
        return out[:top_n] if out else out


def run_over_folder(
    base_path: str | os.PathLike,
    out_path: str | os.PathLike,
    cfg: ExtractConfig,
    readers: int | None = None,
    *,
    use_corpus_cache: bool = True,
    refine_mode: str = "none",  # none|low|medium|high
    refine_model: str = "qwen2.5:3b-instruct",
    refine_num_ctx: int = 8192,
    refine_temperature: float = 0.1,
    refine_keep_alive: str = "300m",
    refine_max_tokens: int = 200,
    out_format: str = "tsv",  # tsv|jsonl
    ensure_phrases: Optional[List[str]] = None,
    html_parser: str = "auto",
    early_text_tokens: Optional[int] = None,
) -> Tuple[int, float]:
    """Extract keywords from all HTML files under base_path and write results.

    Returns (page_count, elapsed_seconds).
    """
    paths = find_html_files(base_path)
    if not paths:
        raise SystemExit(f"No HTML files found under {base_path}")

    t0 = time.perf_counter()
    texts = load_texts_parallel(
        paths,
        max_workers=readers or min(32, (os.cpu_count() or 8)),
        parser=html_parser,
        early_tokens=early_text_tokens,
    )
    # profiling removed
    # Filter tiny docs for speed/quality
    keep: List[int] = [i for i, t in enumerate(texts) if len(t) >= cfg.min_doc_chars]
    kept_paths = [paths[i] for i in keep]
    kept_texts = [texts[i] for i in keep]

    extractor = FastKeywordExtractor(cfg)
    cache = CandidateEmbeddingCache(device=extractor._embed.device) if use_corpus_cache else None
    refiner = None
    if refine_mode != "none" and _OLLAMA_AVAILABLE:
        refiner = OllamaRefiner(refine_model, num_ctx=refine_num_ctx, temperature=refine_temperature, keep_alive=refine_keep_alive)
    batch = cfg.batch_size
    results: List[List[str]] = []
    for i in range(0, len(kept_texts), batch):
        chunk = kept_texts[i : i + batch]
        # profiling removed
        if cache is not None:
            res = extractor.extract_batch_with_cache(chunk, cache)
        else:
            res = extractor.extract_batch(chunk)
        # Optional refinement per doc
        if refiner is not None:
            refined: List[List[str]] = []
            for j, kws in enumerate(res):
                if refine_mode == "low":
                    refined.append(refiner.refine_low(kws, cfg.top_n))
                elif refine_mode == "medium":
                    ctx = _first_tokens(chunk[j], refine_max_tokens)
                    refined.append(refiner.refine_medium(ctx, kws, cfg.top_n))
                elif refine_mode == "high":
                    ctx = _first_tokens(chunk[j], refine_max_tokens)
                    refined.append(refiner.refine_high(ctx, cfg.top_n))
                else:
                    refined.append(kws)
            res = refined
        # Ensure phrases if present in text
        if ensure_phrases:
            lower_texts = [t.lower() for t in chunk]
            norm_phrases = [(p, p.lower()) for p in ensure_phrases]
            for j in range(len(res)):
                kws_set = set(res[j])
                for original, lowerp in norm_phrases:
                    if lowerp in lower_texts[j]:
                        kws_set.add(original)
                # keep order: ensure phrases first, then existing order
                ensured = [p for p, lp in norm_phrases if lp in lower_texts[j]]
                for k in res[j]:
                    if k not in ensured:
                        ensured.append(k)
                res[j] = ensured[: cfg.top_n]
        results.extend(res)

    assert len(results) == len(kept_paths)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        if out_format == "jsonl":
            for p, kws in zip(kept_paths, results):
                rec = {"path": str(p), "keywords": kws}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        else:
            for p, kws in zip(kept_paths, results):
                joined = ", ".join(kws)
                f.write(f"{p}\t{joined}\n")

    elapsed = time.perf_counter() - t0
    return len(kept_paths), elapsed


def _parse_cli() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="High-throughput keyword extraction over a folder of HTML files",
    )
    ap.add_argument("base_path", help="Folder root containing HTML files")
    ap.add_argument("--out", default="out/keywords.tsv", help="Output TSV path (file\tkeywords)")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2", help="SentenceTransformer model")
    ap.add_argument("--batch", type=int, default=128, help="Docs per batch (GPU-bound)")
    ap.add_argument("--top_n", type=int, default=12, help="Keywords per page")
    ap.add_argument("--ngram_min", type=int, default=1, help="Min n-gram length")
    ap.add_argument("--ngram_max", type=int, default=2, help="Max n-gram length")
    ap.add_argument("--vec_max_features", type=int, default=600, help="Limit candidate phrases per doc")
    ap.add_argument("--vec_max_df", type=float, default=1.0, help="Ignore too-frequent phrases (set <1 only if fitting across multiple docs)")
    ap.add_argument("--diversity", type=float, default=0.7, help="MMR diversity")
    ap.add_argument("--readers", type=int, default=None, help="Parallel HTML readers (CPU)")
    ap.add_argument("--min_doc_chars", type=int, default=200, help="Skip tiny pages below this size")
    ap.add_argument("--pos_filter", choices=["none", "noun_phrases", "compound_phrases"], default="none", help="Optional POS-based candidate filter")
    ap.add_argument("--pos_max_len", type=int, default=5, help="Max tokens in POS-based phrases")
    ap.add_argument("--keep_stopwords", action="store_true", help="Keep stopwords in vectorizer candidates (to allow phrases with 'and', 'of', etc.)")
    ap.add_argument("--pre_trim_tokens", type=int, default=None, help="Trim to first N tokens after stopword removal for candidate generation & doc embeddings")
    ap.add_argument("--aggressive_stopwords", action="store_true", help="Use an expanded stopword list during pre-trim")
    ap.add_argument("--mmr_preselect", type=int, default=None, help="Preselect top-K per doc by cosine sim before MMR (default top_n * 5)")
    ap.add_argument("--mmr_preselect_multiplier", type=int, default=5, help="If --mmr_preselect is not set, use top_n * multiplier")
    ap.add_argument("--cand_batch", type=int, default=1024, help="Candidate embedding batch size")
    ap.add_argument("--doc_embed_batch", type=int, default=256, help="Doc embedding batch size")
    ap.add_argument("--cand_prefilter_top_k", type=int, default=None, help="Keep only top-K candidates per doc by frequency before embedding")
    ap.add_argument("--no_corpus_cache", action="store_true", help="Disable corpus-level candidate embedding cache")
    ap.add_argument("--refine", choices=["none", "low", "medium", "high"], default="none", help="Refine keywords via Ollama")
    ap.add_argument("--refine_model", default="qwen2.5:3b-instruct", help="Ollama model for refinement")
    ap.add_argument("--max_tokens", type=int, default=200, help="Max tokens from page excerpt for refinement")
    ap.add_argument("--ollama_num_ctx", type=int, default=8192, help="Ollama num_ctx")
    ap.add_argument("--ollama_temperature", type=float, default=0.1, help="Ollama temperature")
    ap.add_argument("--ollama_keep_alive", default="300m", help="Ollama keep_alive duration")
    ap.add_argument("--format", choices=["tsv", "jsonl"], default="tsv", help="Output format")
    ap.add_argument("--ensure_phrases", default=None, help="Comma-separated list or JSON array of phrases to include if present in page text")
    # profiling flags removed
    ap.add_argument("--html_parser", choices=["auto","selectolax","lxml","bs4"], default="auto", help="HTML parsing backend")
    ap.add_argument("--early_text_tokens", type=int, default=None, help="Stop HTML text extraction after N whitespace tokens (speeds parsing)")
    ap.add_argument("--verbose", action="store_true", help="Enable INFO-level logging")
    ap.add_argument("--debug", action="store_true", help="Enable DEBUG-level logging")
    return ap.parse_args()


def main() -> None:
    args = _parse_cli()
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )
    cfg = ExtractConfig(
        model_name=args.model,
        batch_size=args.batch,
        top_n=args.top_n,
        ngram_min=args.ngram_min,
        ngram_max=args.ngram_max,
        vectorizer_max_features=args.vec_max_features,
        vectorizer_max_df=args.vec_max_df,
        vectorizer_stop_words=None if args.keep_stopwords else "english",
        diversity=args.diversity,
        use_mmr=True,
        min_doc_chars=args.min_doc_chars,
        pos_filter=args.pos_filter,
        pos_max_len=args.pos_max_len,
        preselect_k=args.mmr_preselect,
        preselect_multiplier=args.mmr_preselect_multiplier,
        pre_trim_tokens=args.pre_trim_tokens,
        aggressive_stopwords=args.aggressive_stopwords,
        keep_connectors=True,
        cand_batch_size=args.cand_batch,
        doc_embed_batch_size=args.doc_embed_batch,
        cand_prefilter_top_k=args.cand_prefilter_top_k,
    )
    def _parse_phrases(s: Optional[str]) -> Optional[List[str]]:
        if not s:
            return None
        st = s.strip()
        if st.startswith("["):
            try:
                arr = json.loads(st)
                if isinstance(arr, list):
                    return [str(x) for x in arr]
            except Exception:
                return None
        # comma separated
        return [p.strip() for p in st.split(",") if p.strip()]

    count, elapsed = run_over_folder(
        args.base_path,
        args.out,
        cfg,
        readers=args.readers,
        use_corpus_cache=not args.no_corpus_cache,
        refine_mode=args.refine,
        refine_model=args.refine_model,
        refine_num_ctx=args.ollama_num_ctx,
        refine_temperature=args.ollama_temperature,
        refine_keep_alive=args.ollama_keep_alive,
        refine_max_tokens=args.max_tokens,
        out_format=args.format,
        ensure_phrases=_parse_phrases(args.ensure_phrases),
        # HTML parse controls
        html_parser=args.html_parser,
        early_text_tokens=args.early_text_tokens,
    )
    rate = count / max(1e-6, elapsed)
    logger.info("Processed %d pages in %.2fs (~%.2f pages/sec)", count, elapsed, rate)
    print(f"Processed {count} pages in {elapsed:.2f}s  (~{rate:.2f} pages/sec)")
    required = 10000 / (10 * 60)
    feas = "OK" if rate >= required else "SLOW"
    logger.debug("Target: %.2f pages/sec => %s", required, feas)
    # Profiling output removed


if __name__ == "__main__":
    # Avoid tokenizers parallelism warning clutter
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
