"""T1 Hygiene & Security tests for Research-Atlas-Public."""
from __future__ import annotations

from pathlib import Path
import os
import py_compile
import re
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_BYTES = 50 * 1024 * 1024  # 50 MB safety threshold (well below GitHub's 100 MB limit)
SECRET_PATTERNS = (
    re.compile(r"sk-or-v1-[A-Za-z0-9]{16,}"),
    re.compile(r"(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]{20,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{30,}"),
)
EMAIL = re.compile(r"\b[A-Za-z0-9_.+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
LOCAL_DIRS = {".git", ".venv", "venv", "env", "__pycache__", ".pytest_cache",
              ".ipynb_checkpoints", ".idea", ".vscode", "docker", "release-assets"}
TEXT_EXTENSIONS = {".py", ".json", ".jsonl", ".csv", ".cypher", ".yml", ".yaml", ".txt",
                   ".md", ".ipynb", ".html", ".toml", ".example"}


def release_files():
    for folder, directories, files in os.walk(ROOT):
        directories[:] = [name for name in directories if name not in LOCAL_DIRS]
        for name in files:
            path = Path(folder) / name
            if name not in {".env", ".DS_Store", "Thumbs.db"} and path.suffix not in {
                ".env", ".pyc", ".pyo", ".log", ".tmp", ".lock", ".swp", ".swo"
            }:
                yield path


def release_text(path):
    name = path.relative_to(ROOT).as_posix()
    if path.suffix in TEXT_EXTENSIONS:
        yield name, path.read_text(encoding="utf-8")
    elif path.suffix == ".zip":
        with ZipFile(path) as archive:
            for member in archive.infolist():
                if member.is_dir():
                    continue
                member_path = Path(member.filename)
                assert member_path.name != ".env" and member_path.suffix != ".env", f"{name} contains an env file"
                if member_path.suffix in TEXT_EXTENSIONS or member_path.name == "LICENSE":
                    yield f"{name}/{member.filename}", archive.read(member).decode("utf-8")


def test_no_env_secrets_file():
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert {".env", "*.env", ".venv/", "release-assets/"} <= set(ignore)
    assert (ROOT / ".env.example").is_file()


def test_no_oversized_files():
    oversized = [
        (str(p.relative_to(ROOT)), p.stat().st_size)
        for p in release_files()
        if p.stat().st_size > MAX_FILE_BYTES
    ]
    assert not oversized, f"Files exceeding 50 MB: {oversized}"


def test_no_personal_paths_or_secrets():
    path_leaks = []
    secret_leaks = []
    contact_leaks = []
    for p in release_files():
        if p.name == "test_public_hygiene.py":
            continue
        for name, content in release_text(p):
            if "/Users/" in content:
                path_leaks.append(name)
            if any(pat.search(content) for pat in SECRET_PATTERNS):
                secret_leaks.append(name)
            # crawl/ holds the data-collection scripts. Their comments quote fake addresses
            # as parsing examples, so only the email check is skipped there.
            if not name.startswith("crawl/") and EMAIL.search(content):
                contact_leaks.append(name)
    assert not path_leaks, f"Personal paths found in: {path_leaks}"
    assert not secret_leaks, f"Potential secret tokens found in: {secret_leaks}"
    assert not contact_leaks, f"Email addresses found in: {contact_leaks}"


def test_markdown_local_links():
    missing = []
    for path in release_files():
        if path.suffix != ".md":
            continue
        for target in re.findall(r"(?<!!)\[[^\]\n]+\]\(([^)\n]+)\)", path.read_text(encoding="utf-8")):
            url = urlsplit(target.strip("<>"))
            if url.scheme or not url.path:
                continue
            link = (path.parent / unquote(url.path)).resolve()
            if not link.is_relative_to(ROOT) or not link.exists():
                missing.append((path.relative_to(ROOT).as_posix(), target))
    assert not missing, f"Broken local Markdown links: {missing}"


def test_standalone_imports_and_syntax():
    legacy_imports = []
    for p in [ROOT / "app.py", *(ROOT / "src/research_atlas").glob("*.py")]:
        py_compile.compile(str(p), doraise=True)
        text = p.read_text(encoding="utf-8")
        if re.search(r"^\s*(?:from|import)\s+(?:btl_v2|research_graph)\b", text, re.M):
            legacy_imports.append(str(p.relative_to(ROOT)))
    assert not legacy_imports, f"Non-standalone imports found in: {legacy_imports}"
