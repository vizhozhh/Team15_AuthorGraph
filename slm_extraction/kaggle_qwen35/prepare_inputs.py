"""Build the frozen Kaggle benchmark inputs without network access."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import tempfile
import zipfile
from pathlib import Path


SCIER_REPO = "https://github.com/edzq/SciER"
SCIER_REVISION = "db347813de379eb200e0813bbfee350d67e7c701"
SCIER_SPLITS = {
    "train": (5575, "b31c78f33cc307e6826411a99f3e59fc9d0e3ec212d4ab89ef394745596643ad"),
    "dev": (713, "cfe9ecb7b93b562d88c68e487e610b7a32ec8d90a927b0a6921b8c3d4fc32578"),
    "test": (854, "a90aba6c52c43ff4f5762d79121ac35379bd220c6172ae2b04ca8b27043f4115"),
    "test_ood": (580, "1db0d82a47271504af83abd5a0d5eced9735be3eca69a3a614b27625ce3ec345"),
}
ASIA_SNAPSHOT = "4c4c6518cd4d23187bda5a352e6265ea71107de0643101b7cb8c9fb42909cdee"
ASIA_REFERENCE_COUNT = 84
ASIA_TEST_REFERENCE_SHA = "dac8048879c7ddd07861b4c63f8b2996d50e100600c1fc08c6823ad3859d64e7"
EMAIL = re.compile(r"[A-Za-z0-9_.+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()


def redact_scier_contacts(data: bytes) -> tuple[bytes, int]:
    lines = []
    redactions = 0
    for line in data.splitlines(keepends=True):
        if line.strip() and b"@" in line:
            record = json.loads(line)
            updated, count = EMAIL.subn(lambda match: "█" * len(match[0]), record["sentence"])
            if count:
                record["sentence"] = updated
                line = json_bytes(record)
                redactions += count
        lines.append(line)
    return b"".join(lines), redactions


def scier_benchmark_inputs(upstream: Path) -> tuple[dict, dict]:
    files = {}
    splits = {}
    for name, (expected_count, expected_sha) in SCIER_SPLITS.items():
        path = upstream / "SciER" / "LLM" / (name + ".jsonl")
        data = path.read_bytes()
        count = len([line for line in data.splitlines() if line.strip()])
        if digest(data) != expected_sha or count != expected_count:
            raise ValueError(f"Sai SHA-256 hoặc số dòng SciER đóng băng: {path}")
        distributed, removed = redact_scier_contacts(data)
        files[f"scier/{name}.jsonl"] = distributed
        splits[name] = {"sentences": count, "upstream_sha256": expected_sha,
                        "sha256": digest(distributed), "contact_redactions": removed}
    files["scier/LICENSE"] = (upstream / "LICENSE").read_bytes()
    files["scier/SOURCE.md"] = (
        "# SciER LLM benchmark\n\n"
        f"Repository {SCIER_REPO} at revision `{SCIER_REVISION}`.\n\n"
        "The public `SciER/LLM` files mask contact email addresses in sentence text. "
        "Original and distributed hashes are recorded in the manifest. "
        "Upstream license text is included in `LICENSE`.\n\n"
        "Qi Zhang, Zhijia Chen, Huitong Pan, Cornelia Caragea, Longin Jan Latecki, and Eduard Dragut. "
        "SciER: An Entity and Relation Extraction Dataset for Datasets, Methods, and Tasks in Scientific Documents "
        "(EMNLP 2024). "
        "https://aclanthology.org/2024.emnlp-main.726/\n"
    ).encode()
    source = {"repository": SCIER_REPO, "commit": SCIER_REVISION, "format": "SciER/LLM", "splits": splits}
    return files, source


def asia_benchmark_inputs(graph_path: Path, reference_path: Path) -> tuple[dict, dict]:
    with gzip.open(graph_path, "rt", encoding="utf-8") as stream:
        graph = json.load(stream)
    if graph["metadata"]["snapshot_sha256"] != ASIA_SNAPSHOT:
        raise ValueError("Snapshot nền không phải đồ thị Châu Á v5 đã khóa")
    articles = {node["paper_id"]: node for node in graph["nodes"] if node["type"] == "Paper"}

    reference_raw = reference_path.read_bytes()
    reference_lines = []
    paper_lines = []
    seen = set()
    field_names = {"title", "abstract", "fulltext"}
    for line in reference_raw.splitlines(keepends=True):
        if not line.strip():
            continue
        reference = json.loads(line)
        if reference["split"] != "test":
            continue
        paper_id = reference["paper_id"]
        if paper_id in seen or paper_id not in articles:
            raise ValueError(f"Paper ID bị trùng hoặc thiếu trong đồ thị v5: {paper_id}")
        if (reference["status"], reference["reference_type"]) != ("auto_labeled", "source_only_antigravity"):
            raise ValueError(f"Loại tham chiếu khác cohort đã khóa: {paper_id}")
        seen.add(paper_id)
        article = articles[paper_id]
        fields = article["fields"]
        if set(fields) - field_names or fields.get("title") != article["title"]:
            raise ValueError(f"Trường văn bản sai cấu trúc: {paper_id}")
        # Reproduce research_graph.review.text_hash without runtime dependencies.
        text_sha = digest(json_bytes(fields).removesuffix(b"\n"))
        if text_sha != reference["text_sha256"] or article["year"] != reference["year"]:
            raise ValueError(f"Văn bản/năm công bố khác tham chiếu đã khóa: {paper_id}")
        reference_lines.append(line if line.endswith(b"\n") else line + b"\n")
        paper_lines.append(json_bytes({
            "paper_id": paper_id,
            "year": article["year"],
            "url": article["url"],
            "title": article["title"],
            "fields": fields,
        }))
    if len(seen) != ASIA_REFERENCE_COUNT:
        raise ValueError(f"Cohort Châu Á cần đúng {ASIA_REFERENCE_COUNT} bài test, tìm thấy {len(seen)}")
    test_reference = b"".join(reference_lines)
    if digest(test_reference) != ASIA_TEST_REFERENCE_SHA:
        raise ValueError("Hash các nhãn Châu Á khác bộ 84 bài test đã khóa")
    files = {
        "asia/papers.jsonl": b"".join(paper_lines),
        "asia/reference.jsonl": test_reference,
        "asia/SOURCE.md": (
            "# Asia regression cohort\n\n"
            "The 84 frozen `test` articles from the BTL Asia research graph (v5). "
            "Article URLs and public arXiv metadata are included in `papers.jsonl`. "
            "Article rights follow their respective arXiv records.\n\n"
            "`reference.jsonl` preserves the original BTL `source_only_antigravity` annotations. "
            "They are model-generated references used for regression agreement. "
            "Each exact input field dictionary was checked against the corresponding reference hash.\n"
        ).encode(),
    }
    source = {
        "paper_count": len(seen),
        "split": "test",
        "graph_snapshot_sha256": ASIA_SNAPSHOT,
        "source_reference_file_sha256": digest(reference_raw),
        "reference_type": "source_only_antigravity",
        "text_hash_verified_count": len(seen),
        "text_hash_field": "text_sha256",
    }
    return files, source


def baseline_inputs(results: Path) -> dict:
    scier = json.loads(
        (results / "v7/scier/evaluation_v7.json").read_bytes()
    )["conservative_clause_rules"]
    asia = json.loads((results / "v5/collab/evaluation_test_regression.json").read_bytes())
    if asia["papers_scored"] != ASIA_REFERENCE_COUNT or asia["graph_snapshot"] != ASIA_SNAPSHOT:
        raise ValueError("Số liệu đối chứng Châu Á khác snapshot và cohort đã khóa")
    return {
        "baseline/scier_v7_metrics.json": json_bytes({
            "source": "BTL v7 conservative clause rules, lexicon from train only",
            "splits": {
                split: {key: metrics[key] for key in ("micro", "by_relation")}
                for split, metrics in scier.items()
            },
        }),
        "baseline/asia_v5_metrics.json": json_bytes({
            key: asia[key] for key in (
                "papers_scored", "split", "graph_snapshot", "reference_status", "independence",
                "definition", "relations_micro", "by_relation",
            )
        }),
    }


def write_bundle(output: Path, files: dict[str, bytes]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        staging = Path(stream.name)
    try:
        with zipfile.ZipFile(staging, "w") as archive:
            for path, payload in sorted(files.items()):
                entry = zipfile.ZipInfo(path, date_time=(1980, 1, 1, 0, 0, 0))
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                archive.writestr(entry, payload, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        staging.chmod(0o644)
        staging.replace(output)
    finally:
        staging.unlink(missing_ok=True)


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=here.parent, help="BTL project directory")
    parser.add_argument("--output", type=Path, default=here / "btl_qwen35_inputs.zip")
    args = parser.parse_args()
    results = args.repo / "results/research_asia"

    scier_files, scier_source = scier_benchmark_inputs(results / "v5/scier/upstream")
    asia_files, asia_source = asia_benchmark_inputs(
        results / "v5/collab/knowledge_graph.json.gz",
        results / "v1/labels/evaluation/antigravity/reference_antigravity.jsonl",
    )
    files = {**scier_files, **asia_files, **baseline_inputs(results)}
    files["manifest.json"] = json_bytes({
        "schema": "btl-qwen35-inputs",
        "schema_version": 1,
        "files": {path: digest(payload) for path, payload in files.items()},
        "sources": {"scier": scier_source, "asia": asia_source},
    })
    write_bundle(args.output, files)
    print(f"{args.output}  sha256={digest(args.output.read_bytes())}")


if __name__ == "__main__":
    main()
