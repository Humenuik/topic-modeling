import os

from transformers import pipeline
import json
import re
from typing import List, Iterable, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import datetime
import ollama
import glob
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
    return " ".join(filtered)

if __name__ == '__main__':
    from huggingface_hub import login
    login(token=os.getenv("HUGGINGFACE_TOKEN"))
    html_files = glob.glob('output\\**\\*.html', recursive=True)
    pipe = pipeline("text-generation", model="mistralai/Mistral-7B-Instruct-v0.3")
    for html_file in html_files:
        file_text = file_to_text(html_file)
        processed_text = preprocess_text_to_words(file_text)
        start_time = datetime.datetime.now()
        messages = [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": processed_text},
        ]
        print(pipe(messages))
        print(f'Processing took {datetime.datetime.now() - start_time}')