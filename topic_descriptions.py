from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gpt-oss:20b"
DEFAULT_OLLAMA_URL = "http://localhost:11434/api/generate"
OTHER_DESC = (
    "This category contains essential informational pages regarding our business "
    "operations, policies, and legal notices. It includes key documents such as our "
    "Terms of Service, Privacy Policy, and details on Shipping and Returns. Use this "
    "section to understand the framework of our business and your rights as a customer."
)

SYSTEM_MSG = (
    "You are a senior SEO strategist. Write clear, concise topic descriptions for a "
    "website. No em dashes. Two to four sentences. 120 to 180 words. Describe content "
    "types, user intent, and example page types. Avoid legal or corporate fluff."
)


def build_prompt(topic: str, seeds: list[str]) -> str:
    """Build an LLM prompt for generating a topic description."""
    seeds_str = ", ".join(sorted(set(seeds))[:8])
    return (
        f"{SYSTEM_MSG}\n\n"
        f"Topic: {topic}\n"
        f"Seed terms: {seeds_str}\n\n"
        "Write one paragraph that defines the topic, lists page types that belong, "
        "notes primary searcher intents, and suggests 2 to 4 internal link targets "
        "by generic names."
    )


def clean(x: str) -> str:
    """Normalize whitespace and replace em dashes."""
    x = x.replace("\u2014", "-")
    return re.sub(r"\s+", " ", x).strip()


def generate_descriptions(
    seed_map: dict[str, list[str]],
    *,
    model: str = DEFAULT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
) -> list[tuple[str, str]]:
    """Generate topic descriptions via Ollama for each seed topic.

    Returns a list of (topic_name, description) tuples.
    """
    rows: list[tuple[str, str]] = []
    for topic, seeds in seed_map.items():
        if topic != "other":
            prompt = build_prompt(topic, seeds)
            resp = requests.post(
                ollama_url,
                json={"model": model, "prompt": prompt, "stream": False},
            )
            resp.raise_for_status()
            out = resp.json()["response"]
            rows.append((topic, clean(out)))
        else:
            rows.append((topic, clean(OTHER_DESC)))
    return rows


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for topic description generation."""
    ap = argparse.ArgumentParser(
        description="Generate SEO topic descriptions via Ollama"
    )
    ap.add_argument(
        "--input",
        default="out/seed_topic_map.json",
        help="Path to seed_topic_map.json (default: out/seed_topic_map.json)",
    )
    ap.add_argument(
        "--output",
        default="out/topic_descriptions.csv",
        help="Output CSV path (default: out/topic_descriptions.csv)",
    )
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model (default: {DEFAULT_MODEL})")
    ap.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help="Ollama API URL")
    ap.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    ap.add_argument("--debug", action="store_true", help="Enable debug logging")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )

    in_path = Path(args.input)
    out_path = Path(args.output)

    if not in_path.exists():
        logger.error("Input file not found: %s", in_path)
        sys.exit(1)

    data = json.loads(in_path.read_text(encoding="utf-8"))
    logger.info("Loaded %d topics from %s", len(data), in_path)

    rows = generate_descriptions(data, model=args.model, ollama_url=args.ollama_url)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["topic", "description"])
        w.writerows(rows)

    logger.info("Wrote %d descriptions to %s", len(rows), out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
