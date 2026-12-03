"""Run from the BTL root. Only the score step loads a KG."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def dump(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def save_json(path, value):
    dump(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def save_jsonl(path, rows):
    dump(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: JSON không hợp lệ") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: cần một object")
            yield row


def load_inputs(output):
    from research_graph.review import text_hash

    sample_path = output / "evaluation/paper_sample.jsonl"
    samples = {}
    for row in read_jsonl(sample_path):
        pid = row["paper_id"]
        if pid in samples or row["split"] not in {"tune", "test"}:
            raise ValueError(f"ID trùng hoặc split sai: {pid}")
        if text_hash(row["fields"]) != row["text_sha256"]:
            raise ValueError(f"Văn bản mẫu đã đổi: {pid}")
        samples[pid] = row
    if not samples:
        raise ValueError("Tệp mẫu rỗng")
    signature = hashlib.sha256(sample_path.read_bytes()).hexdigest()
    return samples, signature


def order_key(paper):
    return hashlib.sha256(f"antigravity-audit-v1:{paper['paper_id']}".encode()).hexdigest()


def prepare(job, samples, signature):
    for folder in ("input/a", "input/b", "labels_a", "labels_b"):
        (job / folder).mkdir(parents=True, exist_ok=True)
    test_by_year = defaultdict(list)
    for sample in samples.values():
        if sample["split"] == "test":
            test_by_year[sample["year"]].append(sample)
    audit = [
        paper for year in sorted(test_by_year)
        for paper in sorted(test_by_year[year], key=order_key)[:2]
    ]
    manifest = {
        "sample_sha256": signature,
        "sample_count": len(samples),
        "split_counts": dict(Counter(row["split"] for row in samples.values())),
        "paper_ids_a": list(samples),
        "paper_ids_b": [row["paper_id"] for row in audit],
    }
    path = job / "manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Manifest đã khác. Dùng thư mục --job mới.")
    for role, rows in (("a", list(samples.values())), ("b", audit)):
        for split in ("tune", "test"):
            subset = [row for row in rows if row["split"] == split]
            for offset in range(0, len(subset), 6):
                batch = subset[offset:offset + 6]
                save_jsonl(job / "input" / role / f"{split}-{offset // 6 + 1:02}.jsonl", [
                    {"paper_id": row["paper_id"], "fields": row["fields"]}
                    for row in batch
                ])
    save_json(path, manifest)
    return manifest


def check_record(row, sample, role, model, prompt_version):
    from research_graph.extraction import canonical_name
    from research_graph.review import validate_annotation

    pid = sample["paper_id"]
    if row.get("paper_id") != pid:
        raise ValueError("Sai paper_id trong phản hồi")
    labels = row.get("labels")
    if row.get("status") != "complete" or not isinstance(labels, list):
        raise ValueError(f"cần status=complete và labels dạng mảng: {pid}")
    empty_reason = row.get("empty_reason", "")
    if not labels and (not isinstance(empty_reason, str) or not empty_reason.strip()):
        raise ValueError(f"labels=[] cần empty_reason: {pid}")
    checked = validate_annotation(sample, labels)
    seen = set()
    for span in checked["spans"]:
        key = (span["type"], canonical_name(span["type"], span["name"]))
        if not key[1] or key in seen:
            raise ValueError(f"{pid}: tên rỗng hoặc concept bị gán hai lần: {key}")
        seen.add(key)
        source = sample["fields"][span["source_field"]]
        evidence = span.get("evidence")
        if not isinstance(evidence, str) or not evidence.strip() or evidence not in source:
            raise ValueError(f"{pid}: evidence phải nguyên văn trong source_field: {key}")
        if span["mention"] not in evidence:
            raise ValueError(f"{pid}: evidence phải chứa mention: {key}")
        span["evidence_start"] = source.index(evidence)
        span["start"] = span["evidence_start"] + evidence.index(span["mention"])
        span["end"] = span["start"] + len(span["mention"])
        span["evidence_end"] = span["evidence_start"] + len(evidence)
    return {
        **checked,
        "paper_id": pid, "year": sample["year"], "split": sample["split"],
        "text_sha256": sample["text_sha256"], "status": "auto_labeled",
        "reference_type": "source_only_antigravity",
        "reviewer": f"Antigravity-{role.upper()}",
        "model": model, "prompt_version": prompt_version,
        "empty_reason": empty_reason,
    }


def check_labels(job, role, expected, samples, model, prompt_version):
    api_state = job / f"openrouter_{role}.json"
    if api_state.exists():
        config = json.loads(api_state.read_text(encoding="utf-8"))["configuration"]
        if (model, prompt_version) != (config["model"], config["prompt_version"]):
            raise ValueError(f"Model hoặc phiên bản prompt của lượt {role} không khớp log API.")
    records = {}
    for path in sorted((job / f"labels_{role}").glob("*.jsonl")):
        for row in read_jsonl(path):
            pid = row.get("paper_id")
            if not isinstance(pid, str) or pid not in expected or pid in records:
                raise ValueError(f"{path}: ID ngoài danh sách hoặc trùng: {pid}")
            records[pid] = check_record(row, samples[pid], role, model, prompt_version)
    return records


def label_api(job, manifest, samples, role, split, max_requests, prompt_version, prompt_doc):
    from research_graph.slm import OpenRouterSLM, SLMError, SLMRateLimitError

    if max_requests < 1:
        raise ValueError("--max-requests phải dương")
    guide = prompt_doc.read_text(encoding="utf-8")
    prompt = guide.split("```text\n", 1)[1].split("\n```", 1)[0]
    prompt += ("\nGiao diện API gửi một bài mỗi lần. Trả đúng một object JSON theo định dạng trên, "
               "chứa paper_id, status và labels. Nếu labels rỗng, thêm empty_reason.")
    client = OpenRouterSLM(timeout=115)
    expected = set(manifest[f"paper_ids_{role}"])
    state_path = job / f"openrouter_{role}.json"
    run_config = {
        "model": client.model,
        "prompt_version": prompt_version,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
    }
    previous = json.loads(state_path.read_text()) if state_path.exists() else None
    done = check_labels(job, role, expected, samples, client.model, prompt_version)
    if (done and not previous) or (previous and previous["configuration"] != run_config):
        raise ValueError("Vai trò đã có nhãn khác cấu hình. Chọn lượt hoặc thư mục --job mới.")
    if len(done) == len(expected):
        print("Đã có nhãn đầy đủ cho lượt", role)
        return
    queue = [
        (job / f"labels_{role}" / batch.name, paper)
        for batch in sorted((job / "input" / role).glob(f"{split}-*.jsonl"))
        for paper in read_jsonl(batch)
        if paper["paper_id"] not in done
    ]
    if not queue:
        print(f"Lượt {role} đã đủ nhãn hoặc không có bài trong split {split}")
        return
    recent_failures = {r["paper_id"] for r in (previous or {}).get("failures_this_run", [])}
    queue.sort(key=lambda item: item[1]["paper_id"] in recent_failures)
    if not client.configured:
        raise ValueError("Thiếu OPENROUTER_API_KEY")
    client.check_available()
    requests = 0
    failures = []
    stopped = "done"

    def save_progress():
        save_json(state_path, {
            "configuration": run_config, "status": stopped, "split": split,
            "attempted_this_run": requests, "labeled": len(done),
            "expected": len(expected), "failures_this_run": failures,
        })

    save_progress()
    stopped = "requests_finished"
    for target, paper in queue:
        if requests >= max_requests:
            save_progress()
            return
        pid = paper["paper_id"]
        requests += 1
        try:
            row, _ = client.complete_json(prompt, paper, max_tokens=20000)
            done[pid] = check_record(row, samples[pid], role, client.model, prompt_version)
        except SLMRateLimitError:
            stopped = "rate_limited"
            save_progress()
            return
        except (SLMError, ValueError) as error:
            failures.append({"paper_id": pid, "reason": str(error)})
            continue
        prior_rows = list(read_jsonl(target)) if target.exists() else []
        save_jsonl(target, [*prior_rows, row])
        save_progress()
    stopped = "complete" if len(done) == len(expected) else "partial"
    save_progress()
    print(f"Lượt {role}: {len(done)}/{len(expected)} bài, model {client.model}")


def paired_agreement(a, b, audit_ids):
    from research_graph.evaluation import scores
    from research_graph.extraction import canonical_name

    common = [pid for pid in audit_ids if pid in a and pid in b]

    def keys(reference, pid, category):
        return {
            (pid, row.get("relation"), row["type"], canonical_name(row["type"], row["name"]))
            for row in reference[pid][category]
        }

    report = {"paired_papers": len(common), "audit_target": len(audit_ids)}
    for category in ("entities", "relations"):
        left = set().union(*(keys(a, pid, category) for pid in common))
        right = set().union(*(keys(b, pid, category) for pid in common))
        report[category] = scores(left, right)
    disagreements = [
        {"paper_id": pid, "a_only": sorted(keys(a, pid, "relations") - keys(b, pid, "relations")),
         "b_only": sorted(keys(b, pid, "relations") - keys(a, pid, "relations"))}
        for pid in common if keys(a, pid, "relations") != keys(b, pid, "relations")
    ]
    return report, disagreements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "label-api", "validate", "audit", "score"))
    parser.add_argument("--output", type=Path, default=Path("results/research"))
    parser.add_argument("--job", type=Path)
    parser.add_argument("--role", choices=("a", "b"), default="a")
    parser.add_argument("--max-requests", type=int, default=12)
    parser.add_argument("--prompt-doc", type=Path, default=Path("data/evaluation/ANTIGRAVITY_ANNOTATION.md"))
    parser.add_argument("--model-a")
    parser.add_argument("--model-b")
    parser.add_argument("--prompt-version", default="antigravity-v1")
    parser.add_argument("--split", choices=("tune", "test"), default="test")
    parser.add_argument("--allow-partial", action="store_true", help="Chạy thử trên các ID đã hoàn tất")
    args = parser.parse_args()
    output = args.output
    job = args.job or output / "evaluation/antigravity"
    samples, signature = load_inputs(output)
    if args.stage == "prepare":
        manifest = prepare(job, samples, signature)
        print(manifest["split_counts"], "B audit:", len(manifest["paper_ids_b"]))
        return

    manifest = json.loads((job / "manifest.json").read_text(encoding="utf-8"))
    if manifest["sample_sha256"] != signature:
        raise ValueError("Hash mẫu đã đổi so với manifest.")
    if args.stage == "label-api":
        label_api(job, manifest, samples, args.role, args.split, args.max_requests, args.prompt_version, args.prompt_doc)
        return
    if not args.model_a:
        parser.error("Ghi model bằng --model-a (dùng unknown nếu giao diện không hiển thị).")
    a = check_labels(job, "a", set(manifest["paper_ids_a"]), samples, args.model_a, args.prompt_version)
    a_missing = sorted(set(manifest["paper_ids_a"]) - a.keys())
    summary = {
        "reference_type": "source_only_antigravity",
        "papers_labeled_a": len(a), "sample_count": len(samples), "missing_a": a_missing,
        "labeled_by_split_a": dict(Counter(row["split"] for row in a.values())),
        "labeled_by_year_a": dict(Counter(row["year"] for row in a.values())),
    }
    save_json(job / "label_coverage.json", summary)
    print({k: v for k, v in summary.items() if k != "missing_a"})
    if args.stage == "validate":
        return
    if args.stage == "audit":
        if not args.model_b:
            parser.error("Ghi model của lượt B bằng --model-b.")
        b = check_labels(job, "b", set(manifest["paper_ids_b"]), samples, args.model_b, args.prompt_version)
        agreement, disagreements = paired_agreement(a, b, manifest["paper_ids_b"])
        agreement.update(model_a=args.model_a, model_b=args.model_b, prompt_version=args.prompt_version)
        save_json(job / "annotation_agreement.json", agreement)
        save_jsonl(job / "audit_disagreements.jsonl", disagreements)
        print(agreement)
        return

    if a_missing and not args.allow_partial:
        raise ValueError(f"Còn thiếu {len(a_missing)} bài. Dùng --allow-partial chỉ để chạy thử.")
    if not any(row["split"] == args.split for row in a.values()):
        raise ValueError(f"Chưa có nhãn cho split {args.split}.")
    from research_graph.evaluation import evaluate_gold
    from research_graph.knowledge import load_graph

    reference = job / ("reference_partial.jsonl" if a_missing else "reference_antigravity.jsonl")
    save_jsonl(reference, (a[pid] for pid in manifest["paper_ids_a"] if pid in a))
    result = {"scope": "agreement with source-only AI reference", "reference_file": reference.name,
              "split": args.split, "is_partial": bool(a_missing), "coverage": summary, "variants": {}}
    for variant, path in {
        "current": output / "knowledge_graph.json.gz",
        "previous": output / "before_improvements/knowledge_graph.json.gz",
    }.items():
        if variant == "previous" and not path.exists():
            continue
        graph = load_graph(path)
        result["variants"][variant] = evaluate_gold(graph, reference, "auto_labeled", args.split)
        del graph
    suffix = "_partial" if a_missing else ""
    save_json(job / f"evaluation_{args.split}{suffix}.json", result)
    for variant, run in result["variants"].items():
        print(variant, run["papers_scored"], run["entities_micro"], run["relations_micro"])


if __name__ == "__main__":
    main()
