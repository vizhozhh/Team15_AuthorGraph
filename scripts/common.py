"""Shared helpers: project paths, .env loading, atomic writes."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
RESULTS = ROOT / "results"
EVAL = ROOT / "eval"
EDGES = ROOT / "edges"


def load_env(path=ROOT / ".env"):
    """Minimal .env reader: KEY=value lines; real environment variables take precedence."""
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and not key.strip().startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def write_text_atomic(path, text):
    """Write-then-rename so an interrupted run never leaves a corrupt file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def save_json(path, data):
    write_text_atomic(path, json.dumps(data, ensure_ascii=False, indent=2))


def load_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    write_text_atomic(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


# Windows consoles default to cp1252; report text is Vietnamese
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")


def iter_records(path):
    """Read a JSON array written by export_dataset.py one record at a time. Each closes with "}" alone on a line."""
    with path.open(encoding="utf-8") as f:
        lines = []
        for line in f:
            stripped = line.rstrip("\n")
            if stripped in ("[", "]"):
                continue
            lines.append(line)
            if stripped in ("}", "},"):
                yield json.loads("".join(lines).rstrip().rstrip(","))
                lines = []
