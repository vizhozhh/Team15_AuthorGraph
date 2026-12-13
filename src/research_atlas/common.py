"""Shared utilities, paths and formatting helpers for Research Atlas Public."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

COLOURS = {
    "Author": "#60a5fa",
    "Paper": "#cbd5e1",
    "Organization": "#fbbf24",
    "Topic": "#34d399",
    "ArxivCategory": "#38bdf8",
    "OpenAlexTopic": "#a855f7",
    "Method": "#a78bfa",
    "Task": "#fb7185",
    "Dataset": "#22d3ee",
    "Community": "#f97316",
}


def load_env(path: Path | str | None = None) -> None:
    target = Path(path) if path is not None else ROOT / ".env"
    if target.exists():
        for line in target.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() and not key.strip().startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path | str) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path | str, rows, fields=None) -> None:
    rows = list(rows)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0] if rows else {}))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(target)


def read_jsonl(path: Path | str) -> list[dict]:
    target = Path(path)
    if not target.exists():
        return []
    with target.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path: Path | str, value) -> None:
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_jsonl(path: Path | str, rows) -> None:
    write_text(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def write_text(path: Path | str, value: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(value, encoding="utf-8")
    tmp.replace(target)


def normalise(text) -> str:
    text = unicodedata.normalize("NFKD", str(text)).casefold().replace("đ", "d")
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.findall(r"[a-z0-9]+", text))


def vn_number(value, digits=0) -> str:
    """Vietnamese separators: 10.866 and 6,51."""
    return f"{value:,.{digits}f}".replace(",", "\0").replace(".", ",").replace("\0", ".")
