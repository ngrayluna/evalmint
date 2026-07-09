"""Fetch docs pages and attach source excerpts for judge evaluation.

This is the documentation enrichment step between URL preprocessing and the
LLM judge. It reads records, ensures URL-normalized source fields exist, fetches
unique docs pages into a cache, extracts readable text, and attaches a bounded
`content_excerpt` plus `content_fetch` metadata to each normalized source.

Example:
    python tools/enrich_sources.py \
        --input subset_dataset.json \
        --output subset_dataset_enriched.json \
        --cache .cache/docs_pages.json
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.process_urls import load_records, process_record, write_records


DEFAULT_CACHE_PATH = PROJECT_ROOT / ".cache" / "docs_pages.json"
DEFAULT_TIMEOUT_SECONDS = 15
DEFAULT_MAX_EXCERPT_CHARS = 8000
DEFAULT_USER_AGENT = "EvalMintDocsJudge/0.1"
LOCALIZED_DOCS_PREFIXES = {"fr", "ja", "ko"}

SKIP_TAGS = {"script", "style", "noscript", "svg", "canvas", "nav", "footer", "header"}
BLOCK_TAGS = {
    "article",
    "aside",
    "blockquote",
    "br",
    "dd",
    "div",
    "dl",
    "dt",
    "figcaption",
    "figure",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "li",
    "main",
    "ol",
    "p",
    "pre",
    "section",
    "table",
    "td",
    "th",
    "tr",
    "ul",
}
WORD_RE = re.compile(r"[a-zA-Z0-9_.$:/-]+")
BOILERPLATE_LINES = {
    "/llms.txt",
    "Assistant",
    "Documentation Index",
    "Fetch the complete documentation index at:",
    "No",
    "Raise issue",
    "Responses are generated using AI and may contain mistakes.",
    "Skip to main content",
    "Suggest edits",
    "Was this page helpful?",
    "Yes",
}
STOPWORDS = {
    "about",
    "after",
    "also",
    "and",
    "are",
    "can",
    "does",
    "for",
    "from",
    "how",
    "into",
    "not",
    "that",
    "the",
    "this",
    "use",
    "user",
    "with",
    "you",
    "your",
}


@dataclass(frozen=True)
class FetchResult:
    status: str
    url: str
    final_url: str | None = None
    http_status: int | None = None
    fetched_at: str | None = None
    title: str | None = None
    text: str | None = None
    text_sha256: str | None = None
    error: str | None = None

    def to_cache_record(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "url": self.url,
            "final_url": self.final_url,
            "http_status": self.http_status,
            "fetched_at": self.fetched_at,
            "title": self.title,
            "text": self.text,
            "text_sha256": self.text_sha256,
            "error": self.error,
        }


class ReadableTextExtractor(HTMLParser):
    """Small stdlib HTML-to-text extractor for docs pages."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title_parts: list[str] = []
        self.skip_depth = 0
        self.in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in SKIP_TAGS:
            self.skip_depth += 1
            return
        if tag == "title":
            self.in_title = True
        if tag in BLOCK_TAGS and self.parts and not self.parts[-1].endswith("\n"):
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in SKIP_TAGS and self.skip_depth:
            self.skip_depth -= 1
            return
        if tag == "title":
            self.in_title = False
        if tag in BLOCK_TAGS and self.parts and not self.parts[-1].endswith("\n"):
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self.skip_depth:
            return
        text = data.strip()
        if not text:
            return
        if self.in_title:
            self.title_parts.append(text)
        self.parts.append(text)
        self.parts.append(" ")

    @property
    def title(self) -> str | None:
        title = normalize_whitespace(" ".join(self.title_parts))
        return title or None

    @property
    def text(self) -> str:
        return normalize_text("\n".join(self.parts))


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def is_boilerplate_line(line: str) -> bool:
    return normalize_whitespace(line) in BOILERPLATE_LINES


def normalize_text(text: str) -> str:
    lines = [normalize_whitespace(line) for line in text.splitlines()]
    paragraphs: list[str] = []
    previous = ""
    for line in lines:
        if not line:
            continue
        if is_boilerplate_line(line):
            continue
        if line == previous:
            continue
        paragraphs.append(line)
        previous = line
    return "\n\n".join(paragraphs)


def extract_readable_text(page_html: str) -> tuple[str | None, str]:
    extractor = ReadableTextExtractor()
    extractor.feed(page_html)
    extractor.close()
    return extractor.title, extractor.text


def evaluation_url_for_source(url: str) -> dict[str, Any]:
    """Return the English docs URL to use for evaluation, preserving provenance."""
    parsed = urlparse(url)
    path_parts = [part for part in parsed.path.split("/") if part]

    if path_parts and path_parts[0] in LOCALIZED_DOCS_PREFIXES:
        locale = path_parts[0]
        rewritten_path = "/" + "/".join(path_parts[1:])
        if parsed.path.endswith("/") and rewritten_path != "/":
            rewritten_path += "/"
        evaluation_url = urlunparse(
            (
                parsed.scheme,
                parsed.netloc,
                rewritten_path or "/",
                parsed.params,
                parsed.query,
                parsed.fragment,
            )
        )
        return {
            "evaluation_url": evaluation_url,
            "source_locale": locale,
            "locale_rewritten_for_evaluation": True,
            "original_canonical_url": url,
        }

    return {
        "evaluation_url": url,
        "source_locale": "en",
        "locale_rewritten_for_evaluation": False,
        "original_canonical_url": url,
    }


def fetch_page(
    url: str,
    *,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    user_agent: str = DEFAULT_USER_AGENT,
) -> FetchResult:
    try:
        response = requests.get(
            url,
            headers={"User-Agent": user_agent},
            timeout=timeout,
            allow_redirects=True,
        )
    except requests.RequestException as exc:
        return FetchResult(
            status="error",
            url=url,
            fetched_at=utc_now_iso(),
            error=f"{type(exc).__name__}: {exc}",
        )

    content_type = response.headers.get("content-type", "")
    if response.status_code >= 400:
        return FetchResult(
            status="error",
            url=url,
            final_url=response.url,
            http_status=response.status_code,
            fetched_at=utc_now_iso(),
            error=f"http_status_{response.status_code}",
        )

    if "html" not in content_type.lower() and response.text.lstrip().startswith("<") is False:
        return FetchResult(
            status="error",
            url=url,
            final_url=response.url,
            http_status=response.status_code,
            fetched_at=utc_now_iso(),
            error=f"non_html_content_type:{content_type or 'unknown'}",
        )

    title, text = extract_readable_text(response.text)
    text_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return FetchResult(
        status="ok",
        url=url,
        final_url=response.url,
        http_status=response.status_code,
        fetched_at=utc_now_iso(),
        title=title,
        text=text,
        text_sha256=text_sha256,
    )


def load_cache(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError(f"Expected cache at {path} to contain a JSON object.")
    return data


def save_cache(path: Path, cache: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(cache, file, ensure_ascii=False, indent=2, sort_keys=True)
        file.write("\n")


def terms_for_matching(*parts: str | None) -> set[str]:
    terms: set[str] = set()
    for part in parts:
        if not part:
            continue
        for match in WORD_RE.finditer(part.lower()):
            term = match.group(0).strip("-_.$:/")
            if len(term) >= 3 and term not in STOPWORDS:
                terms.add(term)
    return terms


def paragraphs_from_text(text: str) -> list[str]:
    return [paragraph.strip() for paragraph in re.split(r"\n{2,}", text) if paragraph.strip()]


def score_paragraph(paragraph: str, terms: set[str]) -> tuple[int, int]:
    paragraph_terms = terms_for_matching(paragraph)
    overlap = paragraph_terms.intersection(terms)
    return len(overlap), min(len(paragraph), 10000)


def truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    truncated = text[: max_chars - 3].rstrip()
    return f"{truncated}..."


def build_excerpt(
    page_record: dict[str, Any],
    *,
    query: str | None,
    response: str | None,
    source_title: str | None,
    source_url: str | None,
    max_chars: int,
) -> str | None:
    text = page_record.get("text")
    if not text:
        return None

    terms = terms_for_matching(query, response, source_title)
    paragraphs = paragraphs_from_text(text)
    intro = paragraphs[:3]
    remaining = paragraphs[3:]

    scored = sorted(
        remaining,
        key=lambda paragraph: score_paragraph(paragraph, terms),
        reverse=True,
    )

    selected: list[str] = []
    seen: set[str] = set()
    header_parts = [
        f"Source title: {source_title or page_record.get('title') or 'Unknown'}",
        f"Source URL: {source_url or page_record.get('final_url') or page_record.get('url')}",
        "Note: This excerpt was fetched from current documentation for judge evaluation.",
    ]
    selected.extend(header_parts)

    for paragraph in [*intro, *scored]:
        normalized = normalize_whitespace(paragraph)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        selected.append(normalized)
        if len("\n\n".join(selected)) >= max_chars:
            break

    return truncate_text("\n\n".join(selected), max_chars)


def content_fetch_metadata(
    page_record: dict[str, Any] | None,
    *,
    excerpt: str | None,
    strategy: str,
    original_canonical_url: str | None = None,
    evaluation_url: str | None = None,
    source_locale: str | None = None,
    locale_rewritten_for_evaluation: bool = False,
    evaluation_fetch_fallback_to_original: bool = False,
    attempted_evaluation_url: str | None = None,
) -> dict[str, Any]:
    if not page_record:
        return {
            "status": "skipped",
            "error": "missing_or_invalid_url",
            "original_canonical_url": original_canonical_url,
            "evaluation_url": evaluation_url,
            "source_locale": source_locale,
            "locale_rewritten_for_evaluation": locale_rewritten_for_evaluation,
            "evaluation_fetch_fallback_to_original": evaluation_fetch_fallback_to_original,
            "attempted_evaluation_url": attempted_evaluation_url,
            "excerpt_strategy": strategy,
            "excerpt_char_count": 0,
        }

    return {
        "status": page_record.get("status"),
        "http_status": page_record.get("http_status"),
        "final_url": page_record.get("final_url"),
        "fetched_url": page_record.get("url"),
        "original_canonical_url": original_canonical_url,
        "evaluation_url": evaluation_url,
        "source_locale": source_locale,
        "locale_rewritten_for_evaluation": locale_rewritten_for_evaluation,
        "evaluation_fetch_fallback_to_original": evaluation_fetch_fallback_to_original,
        "attempted_evaluation_url": attempted_evaluation_url,
        "fetched_at": page_record.get("fetched_at"),
        "text_sha256": page_record.get("text_sha256"),
        "error": page_record.get("error"),
        "excerpt_strategy": strategy,
        "excerpt_char_count": len(excerpt or ""),
    }


def fetch_or_get_cached(
    url: str,
    *,
    cache: dict[str, dict[str, Any]],
    timeout: int,
    user_agent: str,
    refresh: bool,
    sleep_seconds: float,
) -> tuple[dict[str, Any], bool]:
    if not refresh and url in cache:
        return cache[url], True

    if sleep_seconds:
        time.sleep(sleep_seconds)

    result = fetch_page(url, timeout=timeout, user_agent=user_agent)
    cache[url] = result.to_cache_record()
    return cache[url], False


def ensure_url_processed(record: dict[str, Any]) -> dict[str, Any]:
    required_fields = {
        "normalized_sources",
        "response_links",
        "source_url_validity",
        "response_link_source_match",
    }
    if required_fields.issubset(record):
        return dict(record)
    return process_record(record)


def enrich_record(
    record: dict[str, Any],
    *,
    cache: dict[str, dict[str, Any]],
    timeout: int,
    user_agent: str,
    refresh: bool,
    sleep_seconds: float,
    max_excerpt_chars: int,
) -> tuple[dict[str, Any], dict[str, int]]:
    processed = ensure_url_processed(record)
    enriched_sources: list[dict[str, Any]] = []
    stats = {
        "sources": 0,
        "cache_hits": 0,
        "fetched": 0,
        "fetch_ok": 0,
        "fetch_errors": 0,
        "excerpts_attached": 0,
        "locale_rewrites": 0,
        "locale_fallbacks_to_original": 0,
        "skipped_sources": 0,
    }

    for source in processed.get("normalized_sources", []):
        stats["sources"] += 1
        enriched_source = dict(source)
        url = source.get("canonical_url") or source.get("normalized_url")

        if not url or not source.get("is_valid", True):
            stats["skipped_sources"] += 1
            enriched_source["content_excerpt"] = None
            enriched_source["content_fetch"] = content_fetch_metadata(
                None,
                excerpt=None,
                strategy="intro_plus_keyword_overlap",
            )
            enriched_sources.append(enriched_source)
            continue

        evaluation = evaluation_url_for_source(url)
        evaluation_url = evaluation["evaluation_url"]
        source_locale = evaluation["source_locale"]
        locale_rewritten = evaluation["locale_rewritten_for_evaluation"]
        original_canonical_url = evaluation["original_canonical_url"]
        if locale_rewritten:
            stats["locale_rewrites"] += 1

        enriched_source["evaluation_url"] = evaluation_url
        enriched_source["source_locale"] = source_locale
        enriched_source["locale_rewritten_for_evaluation"] = locale_rewritten
        enriched_source["original_canonical_url"] = original_canonical_url

        page_record, cache_hit = fetch_or_get_cached(
            evaluation_url,
            cache=cache,
            timeout=timeout,
            user_agent=user_agent,
            refresh=refresh,
            sleep_seconds=sleep_seconds,
        )

        if cache_hit:
            stats["cache_hits"] += 1
        else:
            stats["fetched"] += 1

        if page_record.get("status") == "ok":
            stats["fetch_ok"] += 1
        else:
            stats["fetch_errors"] += 1

        fallback_to_original = False
        attempted_evaluation_url = None
        if (
            page_record.get("status") != "ok"
            and locale_rewritten
            and original_canonical_url != evaluation_url
        ):
            fallback_to_original = True
            attempted_evaluation_url = evaluation_url
            stats["locale_fallbacks_to_original"] += 1
            page_record, cache_hit = fetch_or_get_cached(
                original_canonical_url,
                cache=cache,
                timeout=timeout,
                user_agent=user_agent,
                refresh=refresh,
                sleep_seconds=sleep_seconds,
            )
            if cache_hit:
                stats["cache_hits"] += 1
            else:
                stats["fetched"] += 1
            if page_record.get("status") == "ok":
                stats["fetch_ok"] += 1
            else:
                stats["fetch_errors"] += 1

        excerpt = build_excerpt(
            page_record,
            query=processed.get("query"),
            response=processed.get("response"),
            source_title=source.get("title"),
            source_url=page_record.get("url") or evaluation_url,
            max_chars=max_excerpt_chars,
        )
        if excerpt:
            stats["excerpts_attached"] += 1

        enriched_source["content_excerpt"] = excerpt
        enriched_source["content_fetch"] = content_fetch_metadata(
            page_record,
            excerpt=excerpt,
            strategy="intro_plus_keyword_overlap",
            original_canonical_url=original_canonical_url,
            evaluation_url=evaluation_url,
            source_locale=source_locale,
            locale_rewritten_for_evaluation=locale_rewritten,
            evaluation_fetch_fallback_to_original=fallback_to_original,
            attempted_evaluation_url=attempted_evaluation_url,
        )
        enriched_sources.append(enriched_source)

    processed["normalized_sources"] = enriched_sources
    return processed, stats


def combine_stats(stats_list: list[dict[str, int]]) -> dict[str, int]:
    combined: dict[str, int] = {}
    for stats in stats_list:
        for key, value in stats.items():
            combined[key] = combined.get(key, 0) + value
    return combined


def enrich_records(
    records: list[dict[str, Any]],
    *,
    cache: dict[str, dict[str, Any]],
    timeout: int,
    user_agent: str,
    refresh: bool,
    sleep_seconds: float,
    max_excerpt_chars: int,
    limit: int | None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    enriched: list[dict[str, Any]] = []
    stats_list: list[dict[str, int]] = []

    for index, record in enumerate(records):
        if limit is not None and index >= limit:
            break
        enriched_record, stats = enrich_record(
            record,
            cache=cache,
            timeout=timeout,
            user_agent=user_agent,
            refresh=refresh,
            sleep_seconds=sleep_seconds,
            max_excerpt_chars=max_excerpt_chars,
        )
        enriched.append(enriched_record)
        stats_list.append(stats)

    stats = combine_stats(stats_list)
    stats["records"] = len(enriched)
    stats["cache_entries"] = len(cache)
    return enriched, stats


def default_output_path(input_path: Path) -> Path:
    return input_path.with_name(f"{input_path.stem}_enriched{input_path.suffix}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input JSON/CSV dataset. URL-processed files are preferred but not required.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON/CSV path. Defaults to INPUT stem plus _enriched.",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=DEFAULT_CACHE_PATH,
        help="JSON cache of fetched documentation page text.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of records to enrich for testing.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="HTTP timeout in seconds.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="Optional delay before each uncached fetch.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Refetch pages even if they already exist in the cache.",
    )
    parser.add_argument(
        "--max-excerpt-chars",
        type=int,
        default=DEFAULT_MAX_EXCERPT_CHARS,
        help="Maximum characters attached as content_excerpt per source.",
    )
    parser.add_argument(
        "--user-agent",
        default=DEFAULT_USER_AGENT,
        help="HTTP User-Agent for docs page fetches.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = args.output or default_output_path(args.input)

    records = load_records(args.input)
    cache = load_cache(args.cache)
    enriched, stats = enrich_records(
        records,
        cache=cache,
        timeout=args.timeout,
        user_agent=args.user_agent,
        refresh=args.refresh,
        sleep_seconds=args.sleep,
        max_excerpt_chars=args.max_excerpt_chars,
        limit=args.limit,
    )

    write_records(output_path, enriched)
    save_cache(args.cache, cache)

    summary = {
        **stats,
        "input": str(args.input),
        "output": str(output_path),
        "cache": str(args.cache),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
