"""Build source-backed second-round packets without first-round votes."""

from collections import Counter, defaultdict
from contextlib import closing
import csv, json, re, sqlite3, sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from research_atlas.common import ROOT, read_jsonl, sha256, write_json, write_jsonl
from research_atlas.social import rows as social_rows
from ai_review import packet, INSTRUCTIONS, token

OUT = ROOT / "evaluation/second_review"
DATA = ROOT / "data/focus3155"
CONTEXT = {"COLLEAGUE_OF", "FORMER_SAME_ORG"}
CITATIONS = {"CITES", "SELF_CITES", "MUTUAL_CITES", "CO_CITED"}


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def read_sources(db, base):
    def records(kind):
        return (json.loads(r[0]) for r in db.execute("select props from records where kind=?", (kind,)))

    papers = {r["paperId"]: r for r in records("papers")}
    byline = defaultdict(list)
    affiliation = defaultdict(set)
    people = defaultdict(set)
    source = {}
    for r in table(base / "data/dataset/authorships.csv"):
        key = ("paper:arxiv:" + r["arxiv_id"], "author:legacy:" + r["author_id"], int(r["position"]))
        source[key] = {f: r[f] for f in ["openalex_id", "orcid"] if r[f]}
    for r in records("authorships"):
        p, a = r["paper_id"], r["author_id"]
        people[a].add(p)
        for o in r["organization_ids"]:
            affiliation[a, o].add(p)
        byline[p].append(
            dict(
                author=a,
                name=r["raw_name"],
                position=r["position"],
                orgs=r["organization_ids"],
                top_orgs=r["top_organization_ids"],
                countries=r["countries"],
                record=r["authorship_id"],
                **source.get((p, a, r["position"]), {}),
            )
        )

    def paper(pid):
        info = papers[pid]
        return dict(
            id=pid,
            title=info["title"],
            year=info["year"],
            byline=sorted(byline[pid], key=lambda r: r["position"]),
        )

    return paper, affiliation, people


def cited_records(base, needed):
    result = defaultdict(list)
    cited = defaultdict(list)
    for r in table(base / "data/dataset/ref_authors.csv"):
        p = "paper:arxiv:" + r["arxiv_id"]
        if p in needed and r["author_id"] and "author:legacy:" + r["author_id"] in needed[p]:
            cited[p, r["ref_index"]].append(dict(author="author:legacy:" + r["author_id"], name=r["name"]))
    for r in table(base / "data/dataset/references.csv"):
        p = "paper:arxiv:" + r["arxiv_id"]
        authors = cited.get((p, r["ref_index"]))
        if authors:
            result[p].append(
                dict(
                    ref_index=r["ref_index"],
                    title=r["title"],
                    doi=r["doi"],
                    source=r["source"],
                    matched=authors,
                )
            )
    return result


def context(paper, affiliation, a, b, org, subset=None):
    ids = [affiliation[x, org] for x in (a, b)]
    if subset is not None:
        ids = [s & subset for s in ids]
    if not all(ids):
        return None
    years = [{paper(p)["year"] for p in ps} for ps in ids]
    overlap = sorted(years[0] & years[1])
    return dict(
        kind="COLLEAGUE_OF" if overlap else "FORMER_SAME_ORG",
        overlap=overlap,
        weight=len(overlap) or 1,
        ids=sorted(ids[0] | ids[1]),
    )


def expand(base):
    snapshot = base / "BTL-V2/data/curated/base5000_v1"
    manifest = json.loads((DATA / "manifest.json").read_text())
    if sha256(snapshot / "manifest.json") != manifest["source_manifest_sha256"]:
        raise ValueError("Wrong parent snapshot")
    focus = {p["paperId"] for p in read_jsonl(DATA / "papers.jsonl")}
    paired = read_jsonl(ROOT / ".local_review/ai/paired.jsonl")
    needed = defaultdict(set)
    for x in paired:
        e = x["item"]["evidence"]
        if e.get("relation") in CITATIONS:
            for p in e["paper_ids"]:
                needed[p].update((e["source"], e["target"]))
    refs = cited_records(base, needed)
    checks = []
    counts = Counter()
    cases = []
    with closing(
        sqlite3.connect((snapshot / "graph.sqlite").resolve().as_uri() + "?immutable=1&mode=ro", uri=True)
    ) as db:
        paper, affiliation, people = read_sources(db, base)
        for x in paired:
            row = x["item"]
            group = row["task"]
            if group not in ("relations", "identity", "bridges"):
                continue
            e = row["evidence"]
            ids = set(e["paper_ids"])
            extra = {}
            if group == "relations":
                kind, a, b = e["relation"], e["source"], e["target"]
                edge = db.execute(
                    "SELECT kind,source,target,context,props FROM edges WHERE id=?",
                    (row["id"].split(":", 1)[1],),
                ).fetchone()
                if not edge or edge[:3] != (kind, a, b):
                    raise ValueError(row["id"])
                props = json.loads(edge[4])
                if kind in CONTEXT:
                    org = edge[3]
                    extra["organization"] = org
                    ids.update(affiliation[a, org] | affiliation[b, org])
                    if x["ai_status"] == "both_reject":
                        checks.append(
                            dict(
                                id=row["id"],
                                a=a,
                                b=b,
                                organization=org,
                                original=kind,
                                base=context(paper, affiliation, a, b, org),
                                focus=context(paper, affiliation, a, b, org, focus),
                                legacy_only=props["validation_status"] == "legacy_only",
                            )
                        )
                if kind == "PART_OF":
                    extra["parent_registry_row"] = props.get("legacy_properties")
                    extra["source_note"] = "Dòng CSV kế thừa. Chưa có đối chứng ROR độc lập."
                if kind in CITATIONS:
                    extra["references"] = {
                        p: [r for r in refs[p] if any(t["author"] in {a, b} for t in r["matched"])]
                        for p in sorted(ids)
                    }
                    if any(extra["references"].values()):
                        counts["citation_csv"] += 1
                    events = []
                    for eid in e["event_ids"]:
                        value = db.execute(
                            "SELECT props FROM records WHERE kind='citation_events' AND id=?", (eid,)
                        ).fetchone()
                        if value:
                            event = json.loads(value[0])
                            events.append(
                                {
                                    k: event[k]
                                    for k in (
                                        "citation_id",
                                        "citing_paper",
                                        "cited_paper",
                                        "cited_authors",
                                        "methods",
                                    )
                                }
                            )
                    extra["events"] = events
                    if events:
                        counts["citation_events"] += 1
                    if events or any(extra["references"].values()):
                        counts["citations_with_records"] += 1
                if kind == "AFFILIATED_WITH":
                    ids.update(affiliation[a, b])
            else:
                ids.update(people[e["author_id"]])
            extra["papers"] = [paper(p) for p in sorted(ids)]
            if ids:
                counts[group + "_with_byline"] += 1
            cases.append(dict(id=row["id"], task=group, evidence={**e, "source_records": extra}))
    wanted = {(min(c["a"], c["b"]), max(c["a"], c["b"]), c["organization"]): c for c in checks}
    for r in social_rows():
        if r["kind"] not in CONTEXT:
            continue
        c = wanted.get((r["a"], r["b"], r["props"]["organization_id"]))
        if c:
            if "published" in c:
                raise ValueError("Duplicate context")
            c["published"] = dict(
                kind=r["kind"],
                overlap=r["props"]["overlap_years"],
                weight=r["props"]["weight"],
                ids=r["props"]["paper_ids"],
            )
    if any(c.get("published") != c["focus"] for c in checks):
        raise ValueError("Unresolved Focus context mismatch")
    stats = dict(
        n=len(cases),
        coverage=dict(counts),
        rejected_context=len(checks),
        legacy_only=sum(c["legacy_only"] for c in checks),
        base_changed=sum(bool(c["base"]) and c["base"]["kind"] != c["original"] for c in checks),
        focus_found=sum(bool(c["focus"]) for c in checks),
        focus_changed=sum(bool(c["focus"]) and c["focus"]["kind"] != c["original"] for c in checks),
        focus_missing=sum(c["focus"] is None for c in checks),
    )
    write_json(ROOT / "reports/review_context.json", dict(summary=stats, checks=checks))
    write_jsonl(ROOT / ".local_review/ai/expanded.jsonl", cases)
    print(stats)
    return cases


def group_cases(enriched):
    material = []
    for name in sorted({r["task"] for r in enriched}):
        group = sorted([r for r in enriched if r["task"] == name], key=lambda x: token(x["id"]))
        # Keep long identity records in small batches.
        size = 2 if name in ("bridges", "identity") else 10
        for i in range(0, len(group), size):
            material.append((f"{name}_{i // size + 1:03}", group[i : i + size]))
    return material


def export(cases):
    OUT.mkdir(parents=True, exist_ok=True)
    units = (
        (ROOT / "docs/11_HOP_DONG_BASE5000.md")
        .read_text()
        .split("## Đơn vị trọng số")[1]
        .split("## Phép chiếu")[0]
    )
    material = group_cases(cases)
    for v in "AB":
        with ZipFile(OUT / f"evidence_{v}.zip", "w") as z:
            note = INSTRUCTIONS.format(version=v).replace(
                "Bắt đầu với 00_pilot.jsonl.", "Vòng bổ sung. Mỗi tệp là một lô mới."
            )
            note += (
                "\nBộ quan hệ, định danh và cầu nối thuộc Base5000. Các cặp ngữ nghĩa thuộc Focus3155. Dùng source_records để đối chiếu. Với semantic, xét cả quote và đoạn bổ sung. method_only hay target_only chỉ cung cấp ngữ cảnh một đầu. same_sentence cũng chưa bảo đảm quan hệ. Vị trí ký bắt đầu từ 0. Một ID đã gán vẫn có thể sai. Hồ sơ thiếu chi tiết vẫn chọn uncertain.\n"
                + units
            )
            z.writestr(ZipInfo("HUONG_DAN.md"), note.encode(), compress_type=ZIP_DEFLATED)
            for batch, rows in packet(v, material):
                lines = "".join(
                    json.dumps(dict(id=k, task=r["task"], evidence=r["evidence"]), ensure_ascii=False) + "\n"
                    for k, r in rows
                )
                if re.search(r"[\w.]+@[\w.]+\.\w+", lines):
                    raise ValueError("Contact in packet")
                z.writestr(ZipInfo(batch + ".jsonl"), lines.encode(), compress_type=ZIP_DEFLATED)
    write_json(
        OUT / "manifest.json",
        dict(items=len(cases), batches=len(material), hashes={f.name: sha256(f) for f in OUT.glob("*.zip")}),
    )
    return material


if __name__ == "__main__":
    export(expand(Path(sys.argv[1])))
