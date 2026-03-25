from __future__ import annotations
import argparse
import requests
import transformers
import torch
from bs4 import BeautifulSoup
from typing import List
from keybert import KeyLLM, KeyBERT
from keybert.llm import TextGeneration
from transformers import AutoTokenizer, AutoModelForCausalLM


def fetch_text(url: str, timeout: int = 15) -> str:
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.content, 'html.parser')
    text = soup.get_text(separator=' ')
    return ' '.join(text.split())


def load_text_from_file(path: str) -> str:
    with open(path, 'rb') as f:
        data = f.read()
    try:
        text = data.decode('utf-8', errors='ignore')
    except Exception:
        text = data.decode('latin-1', errors='ignore')

    lower_path = path.lower()
    if any(lower_path.endswith(ext) for ext in ('.html', '.htm', '.xhtml')) or ('<' in text and '>' in text):
        soup = BeautifulSoup(text, 'html.parser')
        text = soup.get_text(separator=' ')
    return ' '.join(text.split())


def to_csv_line(keywords):
    parts = []
    for kw in keywords:
        if isinstance(kw, (list, tuple)):
            parts.append(str(kw[0]))
        else:
            parts.append(str(kw))
    return ', '.join(parts)


def clean_keywords(kws, min_len: int = 2, max_words: int = 4):
    import re

    def flatten(items):
        for it in items:
            if isinstance(it, (list, tuple)) and it:
                if isinstance(it[0], str) and (len(it) == 2 and not isinstance(it[1], str)):
                    yield it[0]
                else:
                    for s in it:
                        if isinstance(s, str):
                            yield s
            elif isinstance(it, str):
                yield it

    stop = {"the", "and", "or", "for", "with", "to", "of", "a", "in", "on", "by", "at", "us", "button"}

    def split_candidates(text: str):
        text = text.replace("\r", "\n")
        text = re.sub(r"[\t\u2022\u2023\u25E6\u2043\u2219\*]+", "\n", text)
        parts = re.split(r"\n+|\s[\-\u2013\u2014]\s|\s\|\s|;", text)
        for p in parts:
            p = p.strip().strip("-•*·—–|")
            if p:
                yield p

    seen_ci = set()
    results = []
    for raw in flatten(kws):
        for cand in split_candidates(raw):
            cand = re.sub(r"^[^A-Za-z]+|[^A-Za-z'&\-\s]+$", "", cand).strip()
            if not cand or "." in cand:
                continue
            words = cand.split()
            if len(cand) < min_len or len(words) == 0 or len(words) > max_words:
                continue
            content = [w.lower() for w in words if w.lower() not in stop]
            if len(content) == 0:
                continue
            if sum(ch.isalpha() for ch in cand) < 2:
                continue
            key = cand.lower()
            if key not in seen_ci:
                seen_ci.add(key)
                results.append(cand)
    return results


class KeywordExtractor:
    def __init__(self, model_name: str = "qwen3:1.7b", temperature: float = 0.7, use_cleaner: bool = True):
        self.model_name = model_name
        self.temperature = temperature
        self.use_cleaner = use_cleaner
        self._generator = None
        self._tokenizer = None
        self._model = None
        self._pipeline = None
        self._kwllm = None

    def _build_llm_generator(self):
        # load once; let HF place on GPU if available
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype="auto",
            device_map="auto"  # needs accelerate installed
        ).eval()
        self._pipeline = transformers.pipeline(
            task='text-generation',
            model=self._model,
            tokenizer=self._tokenizer,
            # don't pass device if using device_map; HF routes automatically
            temperature=self.temperature,
        )
        self._generator = self._pipeline  # keep for backward compatibility
        self._kwllm = KeyLLM(llm=TextGeneration(self._generator))

    def _ensure_generator(self):
        if self._generator is None:
            self._build_llm_generator()

    def extract_many(
            self,
            docs: List[str],
            top_n: int = 15,
            keyphrase_ngram_range=(2, 5),
            stop_words="english",
            use_mmr=True,
            mmr_diversity=0.7,
            batch_size: int = 64
    ) -> List[List[str]]:
        """
        Batched keyword extraction. Returns a list of keyword lists, one per doc.
        """

        kb = KeyBERT(model='all-MiniLM-L6-v2')
        out: List[List[str]] = []
        N = len(docs)
        for i in range(0, N, batch_size):
            chunk = docs[i:i + batch_size]
            # KeyBERT supports list input; we get a list of [(kw,score),...] per doc
            results = kb.extract_keywords(
                chunk,
                keyphrase_ngram_range=keyphrase_ngram_range,
                stop_words=stop_words,
                use_mmr=use_mmr,
                diversity=mmr_diversity,
                top_n=top_n,
            )
            # results is List[List[Tuple[str, float]]]
            for pairs in results:
                out.append([w for (w, _) in pairs])
        return out

    def extract(self, text: str, top_n: int = 50, threshold: float | None = None):
        try:
            self._ensure_generator()
            kw_llm = self._kwllm  # reuse
            try:
                kws = kw_llm.extract_keywords(text, threshold=threshold) if threshold is not None \
                    else kw_llm.extract_keywords(text)
            except TypeError:
                kws = kw_llm.extract_keywords(text)
        except Exception:
            kb = KeyBERT(model='all-MiniLM-L6-v2')
            kb_kws = kb.extract_keywords(
                text,
                keyphrase_ngram_range=(1, 2),
                stop_words='english',
                use_mmr=True,
                diversity=0.7,
                top_n=top_n,
            )
            if self.use_cleaner:
                kb_kws = clean_keywords(kb_kws)
            if top_n:
                kb_kws = kb_kws[:top_n]
            return kb_kws

    def extract_from_url(self, url: str, top_n: int = 15, threshold: float | None = None, timeout: int = 15):
        text = fetch_text(url, timeout=timeout)
        if not text:
            return []
        return self.extract(text, top_n=top_n, threshold=threshold)

    def extract_from_file(self, path: str, top_n: int = 15, threshold: float | None = None):
        text = load_text_from_file(path)
        if not text:
            return []
        return self.extract(text, top_n=top_n, threshold=threshold)


def _run_cli():
    parser = argparse.ArgumentParser(description="Extract keywords from a URL or file")
    parser.add_argument("input", nargs='?', default="https://www.aztekweb.com", help="URL or file path")
    parser.add_argument("--source", choices=["url", "file"], default="url", help="Discovery medium")
    parser.add_argument("--top_n", type=int, default=15, help="Number of keywords to return")
    parser.add_argument("--threshold", type=float, default=None, help="KeyLLM clustering threshold (optional)")
    parser.add_argument("--no-clean", action='store_true', help="Disable keyword cleaning")
    parser.add_argument("--csv", action='store_true', help="Print CSV line instead of list")
    args = parser.parse_args()

    extractor = KeywordExtractor(use_cleaner=not args.no_clean)

    if args.source == 'url':
        kws = extractor.extract_from_url(args.input, top_n=args.top_n, threshold=args.threshold)
    else:
        kws = extractor.extract_from_file(args.input, top_n=args.top_n, threshold=args.threshold)

    if args.csv:
        print(to_csv_line(kws))
    else:
        print(kws)


if __name__ == '__main__':
    _run_cli()

