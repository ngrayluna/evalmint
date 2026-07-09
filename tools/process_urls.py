"""Normalize documentation URLs for EvalMint judge inputs.

This script is the deterministic preprocessing step before the LLM judge:

- parse the support bot's `sources` field
- canonicalize partial W&B docs paths against https://docs.wandb.ai
- extract suggested documentation links from the response
- compute URL hygiene metrics and response/source link matching

It preserves the original dataset columns and appends URL-processing columns.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urljoin, urlparse, urlunparse


BASE_DOCS_URL = "https://docs.wandb.ai"
DEFAULT_STEM = "pre_processed_2025-11-02_to_2026-05-29"
DEFAULT_INPUT_DIR = Path(__file__).resolve().parents[1] / "PreProcessed"


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from schemas import ResponseLinkSourceMatch, SourceUrlValidity
except ImportError:  # pragma: no cover - keeps helper usable outside the repo.
    ResponseLinkSourceMatch = None
    SourceUrlValidity = None


STANDARD_MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)\s]+)\)")
SUGGESTIONS_LINK_RE = re.compile(r"\([^)]+\)\[([^\]\s]+)\]")
RAW_URL_RE = re.compile(r"https?://[^\s)\]}>,`\"']+")


@dataclass(frozen=True)
class NormalizedUrl:
    raw_url: str
    canonical_url: str | None
    normalized_url: str | None
    url_kind: str
    is_valid: bool
    error: str | None = None


def normalize_url(raw_url: Any, base_docs_url: str = BASE_DOCS_URL) -> NormalizedUrl:
    """Convert absolute or partial docs URLs into canonical comparable URLs."""
    raw = "" if raw_url is None else str(raw_url).strip()
    if not raw:
        return NormalizedUrl(
            raw_url=raw,
            canonical_url=None,
            normalized_url=None,
            url_kind="empty",
            is_valid=False,
            error="empty_url",
        )

    parsed = urlparse(raw)
    if parsed.scheme and parsed.scheme not in {"http", "https"}:
        return NormalizedUrl(
            raw_url=raw,
            canonical_url=None,
            normalized_url=None,
            url_kind="unsupported_scheme",
            is_valid=False,
            error=f"unsupported_scheme:{parsed.scheme}",
        )

    if parsed.scheme in {"http", "https"}:
        canonical = raw
        url_kind = "absolute"
    elif raw.startswith("//"):
        canonical = f"https:{raw}"
        url_kind = "protocol_relative"
    else:
        if any(ch.isspace() for ch in raw):
            return NormalizedUrl(
                raw_url=raw,
                canonical_url=None,
                normalized_url=None,
                url_kind="malformed_relative",
                is_valid=False,
                error="relative_url_contains_whitespace",
            )
        canonical = urljoin(base_docs_url.rstrip("/") + "/", raw.lstrip("/"))
        url_kind = "partial"

    canonical_parts = urlparse(canonical)
    if canonical_parts.scheme not in {"http", "https"} or not canonical_parts.netloc:
        return NormalizedUrl(
            raw_url=raw,
            canonical_url=None,
            normalized_url=None,
            url_kind=url_kind,
            is_valid=False,
            error="canonicalization_failed",
        )

    normalized_path = canonical_parts.path.rstrip("/") or "/"
    normalized = urlunparse(
        (
            canonical_parts.scheme.lower(),
            canonical_parts.netloc.lower(),
            normalized_path,
            "",
            "",
            "",
        )
    )

    return NormalizedUrl(
        raw_url=raw,
        canonical_url=canonical,
        normalized_url=normalized,
        url_kind=url_kind,
        is_valid=True,
    )


def parse_sources(value: Any) -> list[dict[str, Any]]:
    """Parse `sources` from JSON, Python-literal, list, dict, or empty values."""
    if value is None:
        return []

    if isinstance(value, list):
        return [item if isinstance(item, dict) else {"url": item} for item in value]

    if isinstance(value, dict):
        return [value]

    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return []

    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(text)
        except (ValueError, SyntaxError, TypeError, json.JSONDecodeError):
            continue
        return parse_sources(parsed)

    return [{"url": text, "parse_error": "sources_field_not_structured"}]


def normalize_sources(
    sources_value: Any,
    base_docs_url: str = BASE_DOCS_URL,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    sources = parse_sources(sources_value)
    normalized_sources: list[dict[str, Any]] = []
    partial_count = 0
    malformed_count = 0
    canonicalization_failed_count = 0
    valid_count = 0

    for source in sources:
        raw_url = source.get("url") if isinstance(source, dict) else source
        normalized = normalize_url(raw_url, base_docs_url=base_docs_url)

        if normalized.url_kind == "partial":
            partial_count += 1
        if not normalized.is_valid:
            malformed_count += 1
            if normalized.error == "canonicalization_failed":
                canonicalization_failed_count += 1
        else:
            valid_count += 1

        source_record = dict(source) if isinstance(source, dict) else {"url": source}
        source_record.update(asdict(normalized))
        normalized_sources.append(source_record)

    metrics = {
        "source_url_count": len(sources),
        "valid_source_url_count": valid_count,
        "partial_source_url_count": partial_count,
        "malformed_source_url_count": malformed_count,
        "canonicalization_failed_count": canonicalization_failed_count,
    }

    if SourceUrlValidity is not None:
        SourceUrlValidity(**metrics)

    return normalized_sources, metrics


def extract_response_links(response: Any, base_docs_url: str = BASE_DOCS_URL) -> list[dict[str, Any]]:
    text = "" if response is None else str(response)
    raw_links: list[str] = []

    for pattern in (STANDARD_MARKDOWN_LINK_RE, SUGGESTIONS_LINK_RE, RAW_URL_RE):
        raw_links.extend(match.group(1) if pattern is not RAW_URL_RE else match.group(0) for match in pattern.finditer(text))

    seen: set[str] = set()
    extracted: list[dict[str, Any]] = []
    for raw_link in raw_links:
        if raw_link in seen:
            continue
        seen.add(raw_link)
        extracted.append(asdict(normalize_url(raw_link, base_docs_url=base_docs_url)))

    return extracted


def compute_response_link_source_match(
    normalized_sources: list[dict[str, Any]],
    response_links: list[dict[str, Any]],
) -> str:
    if not response_links:
        value = "no_response_links"
    else:
        source_urls = {
            source["normalized_url"]
            for source in normalized_sources
            if source.get("is_valid") and source.get("normalized_url")
        }
        response_urls = {
            link["normalized_url"]
            for link in response_links
            if link.get("is_valid") and link.get("normalized_url")
        }

        if response_urls and response_urls.issubset(source_urls):
            value = "all_response_links_match_sources"
        elif response_urls and response_urls.intersection(source_urls):
            value = "some_response_links_match_sources"
        else:
            value = "no_response_links_match_sources"

    if ResponseLinkSourceMatch is not None:
        ResponseLinkSourceMatch(value)

    return value


def process_record(record: dict[str, Any], base_docs_url: str = BASE_DOCS_URL) -> dict[str, Any]:
    normalized_sources, source_url_validity = normalize_sources(
        record.get("sources"),
        base_docs_url=base_docs_url,
    )
    response_links = extract_response_links(
        record.get("response"),
        base_docs_url=base_docs_url,
    )
    response_link_source_match = compute_response_link_source_match(
        normalized_sources,
        response_links,
    )

    processed = dict(record)
    processed["normalized_sources"] = normalized_sources
    processed["response_links"] = response_links
    processed["source_url_validity"] = source_url_validity
    processed["response_link_source_match"] = response_link_source_match
    return processed


def load_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def load_json_records(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None

    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        for value in parsed.values():
            if isinstance(value, list):
                return value
        return [parsed]

    decoder = json.JSONDecoder()
    records: list[dict[str, Any]] = []
    index = 0
    while index < len(text):
        while index < len(text) and text[index].isspace():
            index += 1
        if index >= len(text):
            break
        record, next_index = decoder.raw_decode(text, index)
        if not isinstance(record, dict):
            raise ValueError(f"Expected JSON object at character {index}, got {type(record)}")
        records.append(record)
        index = next_index
    return records


def load_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".csv":
        return load_csv(path)
    if path.suffix.lower() in {".json", ".jsonl", ".ndjson"}:
        return load_json_records(path)
    raise ValueError(f"Unsupported input format: {path.suffix}")


def json_for_cell(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    fieldnames: list[str] = []
    for record in records:
        for key in record:
            if key not in fieldnames:
                fieldnames.append(key)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            row = {
                key: json_for_cell(value) if isinstance(value, (list, dict)) else value
                for key, value in record.items()
            }
            writer.writerow(row)


def write_json(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, indent=2)
        file.write("\n")


def write_records(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".csv":
        write_csv(path, records)
    elif path.suffix.lower() in {".json", ".jsonl", ".ndjson"}:
        write_json(path, records)
    else:
        raise ValueError(f"Unsupported output format: {path.suffix}")


def output_path_for(input_path: Path, output_dir: Path | None, suffix: str) -> Path:
    parent = output_dir if output_dir is not None else input_path.parent
    return parent / f"{input_path.stem}{suffix}{input_path.suffix}"


def summarize(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    total = 0
    source_urls = 0
    valid_sources = 0
    partial_sources = 0
    malformed_sources = 0
    canonicalization_failures = 0
    match_counts: dict[str, int] = {}

    for record in records:
        total += 1
        validity = record["source_url_validity"]
        source_urls += validity["source_url_count"]
        valid_sources += validity["valid_source_url_count"]
        partial_sources += validity["partial_source_url_count"]
        malformed_sources += validity["malformed_source_url_count"]
        canonicalization_failures += validity["canonicalization_failed_count"]
        match_value = record["response_link_source_match"]
        match_counts[match_value] = match_counts.get(match_value, 0) + 1

    return {
        "records": total,
        "source_urls": source_urls,
        "valid_source_urls": valid_sources,
        "partial_source_urls": partial_sources,
        "malformed_source_urls": malformed_sources,
        "canonicalization_failures": canonicalization_failures,
        "response_link_source_match": match_counts,
    }


def process_file(input_path: Path, output_path: Path, base_docs_url: str) -> dict[str, Any]:
    records = load_records(input_path)
    processed = [process_record(record, base_docs_url=base_docs_url) for record in records]
    write_records(output_path, processed)
    summary = summarize(processed)
    summary["input"] = str(input_path)
    summary["output"] = str(output_path)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        action="append",
        help="Input CSV/JSON file. Can be passed more than once.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory used by --default-dataset.",
    )
    parser.add_argument(
        "--default-dataset",
        action="store_true",
        help="Process the default EvalMint pre_processed CSV and JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory. Defaults to each input file's directory.",
    )
    parser.add_argument(
        "--suffix",
        default="_url_processed",
        help="Suffix added before the output file extension.",
    )
    parser.add_argument(
        "--base-docs-url",
        default=BASE_DOCS_URL,
        help="Base documentation URL for partial source and response links.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_paths = list(args.input or [])

    if args.default_dataset:
        input_paths.extend(
            [
                args.input_dir / f"{DEFAULT_STEM}.csv",
                args.input_dir / f"{DEFAULT_STEM}.json",
            ]
        )

    if not input_paths:
        raise SystemExit("Pass --input PATH or --default-dataset.")

    summaries = []
    for input_path in input_paths:
        output_path = output_path_for(input_path, args.output_dir, args.suffix)
        summaries.append(process_file(input_path, output_path, args.base_docs_url))

    print(json.dumps(summaries, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
