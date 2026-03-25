from __future__ import annotations
import json
import re
from typing import List, Iterable, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import ollama
from bs4 import BeautifulSoup

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# ---- one-time NLTK setup (do this once per process) ----
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
STOP_WORDS = set(stopwords.words('english'))
STOP_WORDS.update(["skip", "ohio", "meanwhile", "whether", "'re", "help"])

SYSTEM_MESSAGE = """You are an SEO professional specializing in keyword research and content analysis.
Your task is to read the provided text and extract a list of useful, relevant keywords
that would help optimize the page for search engines.

Guidelines:
- Focus on meaningful keywords and keyphrases that reflect the main topics, entities, and user intents.
- Prefer multi-word phrases (2–4 words) when they represent common search queries (e.g., “digital marketing strategy” instead of “digital”).
- Exclude stopwords, filler words, and brand names unless they are critical search terms.
- Prioritize terms with commercial, informational, or navigational value.
- Remove duplicates and output each keyword only once.
- Return only a clean JSON array of keyword strings (no explanations, no formatting outside JSON).
"""

PARSER = "lxml"

def file_to_text(html_file: str) -> str:
    with open(html_file, 'rb') as f:
        data = f.read()
    soup = BeautifulSoup(data, PARSER)
    return ' '.join(soup.get_text(' ').split())

def preprocess_text_to_words(text: str) -> str:
    tokens = word_tokenize(text.lower())
    filtered = [t for t in tokens if t not in STOP_WORDS]
    return " ".join(filtered[:600])

def chunk_text(text: str, max_words: int = 600) -> Iterable[str]:
    words = text.split()
    for i in range(0, len(words), max_words):
        yield " ".join(words[i:i + max_words])

def safe_parse_json_array(s: str) -> List[str]:
    """
    Be tolerant of minor formatting issues: strip code-fence, try to locate first [...] block.
    """
    s = s.strip()
    s = s.replace("```json", "```").replace("```", "")
    # Try direct parse
    try:
        obj = json.loads(s)
        if isinstance(obj, list):
            return [str(x).strip() for x in obj]
    except Exception:
        pass
    # Fallback: extract the first [...] span
    m = re.search(r"\[(?:.|\s)*\]", s)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, list):
                return [str(x).strip() for x in obj]
        except Exception:
            pass
    return []

class LLMKeywordExtractor:
    """
    Reuses the same Ollama model across calls and keeps it alive.
    Can process a single file or many files with a small worker pool.
    """
    def __init__(
        self,
        model: str = "seo-keyworder-v2",  # faster & more stable than gemma3:270m
        num_ctx: int = 8192,
        temperature: float = 0.1,
        keep_alive: str = "300m",
        max_words_per_chunk: int = 2000
    ):
        self.model = model
        self.options = {"num_ctx": num_ctx, "temperature": temperature}
        self.keep_alive = keep_alive
        self.max_words_per_chunk = max_words_per_chunk

    def _extract_from_text(self, text: str) -> List[str]:
        text = preprocess_text_to_words(text)
        keywords: List[str] = []
        for chunk in chunk_text(text, self.max_words_per_chunk):
            resp = ollama.chat(
                model=self.model,
                messages=[
                    {"role": "user", "content": chunk}
                ],
                options=self.options,
                keep_alive=self.keep_alive  # <-- keep model loaded between calls
            )
            # NOTE: resp["message"]["content"] for ollama python client
            content = resp["message"]["content"]
            kws = safe_parse_json_array(content)
            keywords.extend(kws)

        # dedupe and filter for 2–5 word phrases
        keywords = sorted(set(k.strip() for k in keywords if k.strip()))
        keywords = [k for k in keywords if 1 < len(k.split()) < 6]
        return keywords

    def extract_from_file(self, html_path: str) -> List[str]:
        return self._extract_from_text(file_to_text(html_path))

    def extract_many_files(
        self,
        html_files: List[str],
        max_workers: int = 4
    ) -> List[Tuple[str, List[str]]]:
        """
        Processes multiple files with a small thread pool.
        The model remains loaded thanks to keep_alive.
        Returns a list of (file, keywords).
        """
        results: List[Tuple[str, List[str]]] = []
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(self.extract_from_file, f): f for f in html_files}
            for fut in as_completed(futs):
                f = futs[fut]
                try:
                    kws = fut.result()
                except Exception as e:
                    kws = []
                results.append((f, kws))
        return results

# Example Usage
#if __name__ == "__main__":
    # SINGLE FILE
    #path_to_file = r"E:\Python Projects\Topic Modeling\output\Aztekweb\20250905_141437\www.aztekweb.com\index.html"
    #extractor = LLMKeywordExtractor(
    #    model="qwen2.5:3b-instruct",   # or "llama3.1:8b-instruct", "mistral:7b-instruct"
    #    num_ctx=8192,
    #    keep_alive="30m",
    #    max_words_per_chunk=2000
    #)
    #kws = extractor.extract_from_file(path_to_file)
    #print(kws)

    # MANY FILES (example)
    # files = [...]
    # results = extractor.extract_many_files(files, max_workers=4)
    # for f, kw in results:
    #     print(f, kw)
