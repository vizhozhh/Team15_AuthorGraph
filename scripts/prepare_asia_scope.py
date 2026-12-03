import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

import networkx as nx

from research_graph.knowledge import add_paper_citations, load_text_overlay, text_fields
from research_graph.review import text_hash
from research_graph.storage import ROOT, csv_rows, normalise, paper_id, split_list, write_csv, write_json

ASIA = {
    "central": "KZ KG TJ TM UZ".split(),
    "eastern": "CN HK MO KP JP MN KR TW".split(),
    "south_eastern": "BN KH ID LA MY MM PH SG TH TL VN".split(),
    "southern": "AF BD BT IN IR MV NP PK LK".split(),
    "western": "AM AZ BH CY GE IQ IL JO KW LB OM QA SA PS SY TR AE YE".split(),
}
ASIA_CODES = {code for codes in ASIA.values() for code in codes}
YEARS = range(2015, 2027)
SEED = "asia-v1-42"
LEGACY_JSONL = (
    "results/research/evaluation/paper_sample.jsonl",
    "results/research/evaluation/antigravity/reference_antigravity.jsonl",
    "results/research/evaluation/automatic_reference.jsonl",
    "results/research/evaluation/codex_reference.jsonl",
    "results/research/evaluation/pilot_inputs.jsonl",
    "data/evaluation/ai_development.jsonl",
)
LEGACY_SOURCE = "data/evaluation/source_review_labels.json"
COAUTHOR_FIELDS = ["source", "target", "weight", "fractionalWeight", "firstYear", "lastYear", "evidence"]
CITES_FIELDS = ["source", "target", "weight", "citationSource", "evidence"]


def ror_key(value):
    return value.strip().rstrip("/").rsplit("/", 1)[-1].lower()


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def projection(destination, members, papers, authors, affiliations, full_group_sizes, eligible, citations):
    author_papers = defaultdict(list)
    pair_papers = defaultdict(list)
    for pid, group in members.items():
        for aid in group:
            author_papers[aid].append(pid)
        if pid in eligible:
            for pair in combinations(sorted(group), 2):
                pair_papers[pair].append(pid)

    author_rows = []
    for aid, pids in sorted(author_papers.items()):
        years = [int(papers[pid]["year"]) for pid in pids]
        countries = {code for pid in pids for code in affiliations[pid][aid]}
        author_rows.append(dict(authorId=aid, name=authors[aid]["name"], nPapers=len(pids),
                                countries=";".join(sorted(countries)), firstYear=min(years), lastYear=max(years)))

    coauthors = []
    for (a, b), pids in sorted(pair_papers.items()):
        years = [int(papers[pid]["year"]) for pid in pids]
        fractional = sum(1 / (full_group_sizes[pid] - 1) for pid in pids)
        coauthors.append(dict(source=a, target=b, weight=len(pids), fractionalWeight=round(fractional, 4),
                              firstYear=min(years), lastYear=max(years), evidence=";".join(sorted(pids))))

    citing_papers = defaultdict(set)
    citation_weights = Counter()
    for source, target in citations:
        for a, b in product(members[source], members[target]):
            if a != b:
                citation_weights[a, b] += 1
                citing_papers[a, b].add(source)
    cites = [dict(source=a, target=b, weight=weight, citationSource="scoped_paper_references",
                  evidence=";".join(sorted(citing_papers[a, b])))
             for (a, b), weight in sorted(citation_weights.items())]

    write_csv(destination / "edges/authors.csv", author_rows)
    write_csv(destination / "edges/COAUTHOR_WITH.csv", coauthors, COAUTHOR_FIELDS)
    write_csv(destination / "edges/CITES.csv", cites, CITES_FIELDS)
    graph = nx.Graph()
    graph.add_nodes_from(author_papers)
    graph.add_edges_from(pair_papers)
    lcc = max(map(len, nx.connected_components(graph)), default=0)
    return dict(papers=len(papers), authors=len(graph), coauthor_pairs=len(pair_papers),
                citation_author_pairs=len(cites), isolates=nx.number_of_isolates(graph),
                lcc_authors=lcc, lcc_fraction=lcc / len(graph))


def main(run):
    source = ROOT / "data/dataset"
    overlay_path = ROOT / "data/enrichment/paper_texts.jsonl"
    org_path = ROOT / "edges/organizations.csv"
    author_path = ROOT / "edges/authors.csv"
    corrections_path = ROOT / "data/enrichment/asia_affiliation_corrections.json"
    paper_path = source / "papers_5000.csv"
    authorship_path = source / "authorships.csv"
    refs_path = source / "references.csv"
    inputs = [paper_path, authorship_path, org_path, author_path, refs_path, overlay_path, corrections_path,
              *(ROOT / p for p in LEGACY_JSONL), ROOT / LEGACY_SOURCE]
    input_hashes = {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in inputs}
    paper_rows = list(csv_rows(paper_path))
    papers = {paper_id(r["arxiv_id"]): r for r in paper_rows}
    if len(papers) != len(paper_rows):
        raise ValueError("Paper ID trùng sau chuẩn hóa")
    authors = {r["authorId"]: r for r in csv_rows(author_path)}
    orgs = {ror_key(r["rorId"]): r for r in csv_rows(org_path)}
    overlay = load_text_overlay(overlay_path)
    corrections = json.loads(corrections_path.read_text(encoding="utf-8"))
    by_authorship = {(row["paper_id"], row["author_id"]): row for row in corrections}
    if len(by_authorship) != len(corrections):
        raise ValueError("Trùng bản hiệu chỉnh cơ quan trên cùng tác giả và bài")

    by_paper = defaultdict(dict)
    country_by_paper = defaultdict(set)
    source_authorships = defaultdict(list)
    missing_country = 0
    for row in csv_rows(authorship_path):
        pid, aid = paper_id(row["arxiv_id"]), row["author_id"]
        if pid not in papers or aid not in authors:
            raise ValueError(f"Authorship mồ côi: {pid}, {aid}")
        rors = sorted({ror_key(value) for value in split_list(row["ror_ids"])})
        correction = by_authorship.pop((pid, aid), None)
        if correction:
            corrected = sorted(correction["ror_ids"])
            if (row["name_in_paper"] != correction["name_in_paper"]
                    or rors not in (sorted(correction["expected_ror_ids"]), corrected)
                    or not set(corrected) <= orgs.keys()):
                raise ValueError(f"Cần kiểm tra lại bằng chứng cơ quan: {pid}, {aid}")
            rors = corrected
        linked = [orgs[ror] for ror in rors if ror in orgs]
        countries = {org["country"].strip().upper() for org in linked if org["country"].strip()}
        missing_country += not countries
        by_paper[pid].setdefault(aid, set()).update(countries)
        country_by_paper[pid].update(countries)
        source_authorships[pid].append(dict(arxiv_id=pid, author_id=aid, position=row["position"],
                                            role=row["role"], ror_ids=";".join(org["rorId"] for org in linked)))
    if by_authorship:
        raise ValueError(f"Hiệu chỉnh cơ quan không khớp với dữ liệu: {sorted(by_authorship)}")

    region = {pid: {a for a, codes in by_paper[pid].items() if codes & ASIA_CODES}
              for pid in sorted(papers) if country_by_paper[pid] & ASIA_CODES}
    selected = {pid: {**papers[pid], "arxiv_id": pid} for pid in region}
    if not selected:
        raise ValueError("Không có bài đủ điều kiện trong phạm vi đã chọn")
    everyone = {pid: set(by_paper[pid]) for pid in region}
    group_sizes = {pid: len(group) for pid, group in everyone.items()}
    pair_eligible = {pid for pid in region if len(source_authorships[pid]) <= 50}

    legacy = {paper_id(pid) for pid in json.loads((ROOT / LEGACY_SOURCE).read_text(encoding="utf-8"))}
    for filename in LEGACY_JSONL:
        with (ROOT / filename).open(encoding="utf-8-sig") as stream:
            legacy.update(paper_id(json.loads(line)["paper_id"]) for line in stream if line.strip())
    legacy_titles = {normalise(papers[pid]["title"]) for pid in legacy if pid in papers}
    scoped_overlay = {pid: {key: overlay[pid][key] for key in ("abstract", "source") if key in overlay[pid]}
                      for pid in selected if pid in overlay}
    fields_by_pid = {pid: text_fields(paper, scoped_overlay.get(pid)) for pid, paper in selected.items()}
    buckets = defaultdict(list)
    for pid, paper in selected.items():
        fields = fields_by_pid[pid]
        if pid not in legacy and normalise(fields["title"]) not in legacy_titles and "abstract" in fields:
            buckets[int(paper["year"])].append(pid)
    sample, sampled_titles = [], set()
    for year in YEARS:
        count = 0
        for pid in sorted(buckets[year], key=lambda x: (sha256(f"{SEED}:{x}".encode()).hexdigest(), x)):
            fields = fields_by_pid[pid]
            title = normalise(fields["title"])
            if title in sampled_titles:
                continue
            sampled_titles.add(title)
            sample.append(dict(paper_id=pid, year=year, split="tune" if count < 3 else "test",
                               fields=fields, text_sha256=text_hash(fields), status="pending",
                               entities=None, relations=None))
            count += 1
            if count == 10:
                break
        if count != 10:
            raise ValueError(f"Năm {year} chỉ có {count} bài mới đủ điều kiện. Duyệt lại thiết kế mẫu.")

    run.mkdir(parents=True, exist_ok=False)
    collab = run / "source/collab"
    memberships = [row for pid in selected for row in source_authorships[pid]]
    used_rors = {ror_key(ror) for row in memberships for ror in split_list(row["ror_ids"])}
    collab_refs = collab / "data/dataset/references.csv"
    ref_rows = [{**r, "arxiv_id": paper_id(r["arxiv_id"])} for r in csv_rows(refs_path)
                if paper_id(r["arxiv_id"]) in selected]
    write_csv(collab / "data/dataset/papers_5000.csv", selected.values())
    write_csv(collab / "data/dataset/authorships.csv", memberships)
    write_json(collab / "data/dataset/geographic_scope.json", {
        "name": "Châu Á", "country_codes": sorted(ASIA_CODES), "complete_through_year": 2025,
        "affiliation_corrections": corrections,
    })
    write_csv(collab / "edges/organizations.csv", (orgs[ror] for ror in sorted(used_rors)),
              list(next(iter(orgs.values()))))
    write_csv(collab_refs, ref_rows, ["arxiv_id", "ref_index", "title", "year", "doi", "source", "authors"])
    write_jsonl(collab / "data/enrichment/paper_texts.jsonl",
                (dict(arxiv_id=pid, **row) for pid, row in scoped_overlay.items()))

    citation_graph = nx.MultiDiGraph()
    citation_graph.add_nodes_from("paper:" + pid for pid in selected)
    add_paper_citations(citation_graph, selected, collab_refs)
    citations = sorted((a.removeprefix("paper:"), b.removeprefix("paper:")) for a, b in citation_graph.edges())
    counts = {
        name: projection(run / "source" / name, members, selected, authors, by_paper,
                         group_sizes, pair_eligible, citations)
        for name, members in (("internal", region), ("collab", everyone))
    }
    write_csv(run / "paper_author_geo.csv", (
        dict(paper_id=pid, author_id=aid, countries=";".join(sorted(codes)),
             has_asia=int(bool(codes & ASIA_CODES)), has_outside_asia=int(bool(codes - ASIA_CODES)),
             country_unknown=int(not codes))
        for pid in selected for aid, codes in sorted(by_paper[pid].items())
    ))
    sample_path = run / "labels/evaluation/paper_sample.jsonl"
    write_jsonl(sample_path, sample)
    write_json(run / "scope_manifest.json", dict(
        scope_version="asia-v2", country_policy=ASIA, project_code_override="TW", affiliation_corrections=corrections,
        source_sha256=input_hashes, source_papers=len(papers), source_authorships=sum(map(len, source_authorships.values())),
        source_authorships_missing_country=missing_country, source_papers_no_known_country=sum(not c for c in country_by_paper.values()),
        papers_by_year=dict(Counter(p["year"] for p in selected.values())),
        papers_by_country=dict(sorted(Counter(code for pid in selected for code in country_by_paper[pid]).items())),
        asia_papers_with_known_outside_affiliation=sum(bool(country_by_paper[pid] - ASIA_CODES) for pid in selected),
        asia_papers_with_distinct_cross_region_coauthors=sum(
            any(a != b for a in region[pid] for b, codes in by_paper[pid].items() if codes - ASIA_CODES)
            for pid in selected),
        asia_papers_eligible_only_via_tw=sum((country_by_paper[pid] & ASIA_CODES) == {"TW"} for pid in selected),
        papers_excluded_from_coauthor_pairs_over_50_rows=len(selected) - len(pair_eligible),
        papers_with_abstract=sum("abstract" in fields for fields in fields_by_pid.values()),
        scoped_paper_citations=len(citations), counts=counts,
        excluded_legacy_ids=sorted(legacy), sample_seed=SEED,
        eligible_sample_pool_by_year={year: len(buckets[year]) for year in YEARS},
        sample_splits=dict(Counter(r["split"] for r in sample)), sample_sha256=sha256(sample_path.read_bytes()).hexdigest(),
    ))
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    main(parser.parse_args().run.resolve())
