"""Deterministic Focus-only projections. No legacy edge weights enter this build."""

from collections import Counter, defaultdict
from itertools import combinations, product
import gzip
import json

from .common import ROOT, read_csv, read_jsonl, sha256, write_json
from .corpus import VIEW, load_artifacts
from .aliases import identity_report

OUT = ROOT / "data/social"
ORG_TYPES = {"COLLABORATES_WITH", "PART_OF"}
TYPES = ORG_TYPES | {
    "CO_CITED",
    "MUTUAL_CITES",
    "SELF_CITES",
    "FIRST_WITH_LAST",
    "FREQUENT_COAUTHOR",
    "CROSS_ORG_COAUTHOR",
    "INTERNATIONAL_COAUTHOR",
    "COLLEAGUE_OF",
    "FORMER_SAME_ORG",
}


def registry_subset(edges):
    orgs = {r["id"] for r in read_jsonl(VIEW / "organizations.jsonl")}
    records = {"org:ror:" + o["rorId"]: o for o in read_csv(edges / "organizations.csv")}
    parent = {"org:ror:" + r["source"]: "org:ror:" + r["target"] for r in read_csv(edges / "PART_OF.csv")}
    links = {}
    for node in sorted(orgs):
        path = set()
        while node in parent:
            if node in path:
                raise ValueError("Cycle in ROR hierarchy")
            path.add(node)
            links[node] = parent[node]
            node = parent[node]
    extra = [
        dict(id=k, name=records[k]["name"], country=records[k]["country"])
        for k in sorted(set(links.values()) - orgs)
    ]
    write_json(
        OUT / "registry.json",
        dict(
            parents=links,
            extra=extra,
            source_hashes={f: sha256(edges / f) for f in ("PART_OF.csv", "organizations.csv")},
        ),
    )


def citation_pairs(events, byline):
    directed = defaultdict(list)
    cited = defaultdict(lambda: defaultdict(dict))
    for c in events:
        src, dst = c["citing_paper"], c["cited_paper"]
        if not c["target_resolved"] or not byline.get(src) or not byline.get(dst) or src == dst:
            raise ValueError("Citation outside Focus")
        for b in byline[dst]:
            cited[src][b][dst] = c["citation_id"]
            for a in byline[src]:
                directed[a, b].append((src, dst, c["citation_id"]))
    for (a, b), events_ab in sorted(directed.items()):
        if a == b:
            kind, support, weight = "SELF_CITES", events_ab, len(events_ab)
        elif a < b and (b, a) in directed:
            reverse = directed[b, a]
            kind, support, weight = "MUTUAL_CITES", events_ab + reverse, min(len(events_ab), len(reverse))
        else:
            continue
        yield (
            kind,
            a,
            b,
            dict(
                weight=weight,
                paper_ids=sorted({p for e in support for p in e[:2]}),
                event_ids=[e[2] for e in support],
                forward=len(events_ab),
                reverse=len(support) - len(events_ab),
            ),
        )
    pairs = defaultdict(list)
    for src, mapping in sorted(cited.items()):
        for a, b in combinations(sorted(mapping), 2):
            # Same cited paper alone cannot support a co-citation.
            witness = next(((x, y) for x, y in product(sorted(mapping[a]), sorted(mapping[b])) if x != y), None)
            if witness:
                x, y = witness
                pairs[a, b].append((src, mapping[a][x], mapping[b][y]))
    for (a, b), w in sorted(pairs.items()):
        if len(w) >= 2:
            yield (
                "CO_CITED",
                a,
                b,
                dict(weight=len(w), paper_ids=[r[0] for r in w], event_ids=[e for r in w for e in r[1:]]),
            )


def projections(papers, observations, events, registry):
    teams = defaultdict(list)
    contexts = defaultdict(lambda: defaultdict(set))
    org_papers = defaultdict(set)
    support = defaultdict(Counter)
    for r in observations:
        p, a = r["paper_id"], r["author_id"]
        teams[p].append(r)
        for o in r["organization_ids"]:
            contexts[o][a].add(p)
            org_papers[o].add(p)
    if teams.keys() != papers.keys():
        raise ValueError("Incomplete byline")
    byline = {}
    for pid, team in sorted(teams.items()):
        team.sort(key=lambda r: r["position"])
        byline[pid] = {r["author_id"] for r in team}
        if len(byline[pid]) != len(team) or [r["position"] for r in team] != list(range(len(team))):
            raise ValueError(f"Ambiguous byline {pid}")
        if not 2 <= len(team) <= 50:
            continue
        support["FIRST_WITH_LAST", team[0]["author_id"], team[-1]["author_id"]][pid] += 1
        for x, y in combinations(team, 2):
            a, b = sorted([x["author_id"], y["author_id"]])
            support["FREQUENT_COAUTHOR", a, b][pid] += 1
            left, right = set(x["top_organization_ids"]), set(y["top_organization_ids"])
            if left and right and left.isdisjoint(right):
                support["CROSS_ORG_COAUTHOR", a, b][pid] += 1
                for u, v in product(left, right):
                    support["COLLABORATES_WITH", *sorted([u, v])][pid] += 1
            c, d = set(x["countries"]) - {"", None}, set(y["countries"]) - {"", None}
            if c and d and c.isdisjoint(d):
                support["INTERNATIONAL_COAUTHOR", a, b][pid] += 1
    for (kind, a, b), counts in sorted(support.items()):
        if kind == "FREQUENT_COAUTHOR" and (len(counts) < 3 or len({papers[p] for p in counts}) < 2):
            continue
        props = dict(weight=len(counts), paper_ids=sorted(counts))
        if kind == "COLLABORATES_WITH":
            props["author_events"] = sum(counts.values())
        yield kind, a, b, props
    del support
    yield from citation_pairs(events, byline)
    parent = registry["parents"]
    evidence = defaultdict(set)
    for node, ids in org_papers.items():
        seen = set()
        while node in parent:
            if node in seen:
                raise ValueError("Registry cycle")
            seen.add(node)
            evidence[node].update(ids)
            node = parent[node]
    for child, org in sorted(parent.items()):
        yield (
            "PART_OF",
            child,
            org,
            dict(weight=1, paper_ids=sorted(evidence[child]), provenance="legacy_ROR_parent_not_reverified"),
        )
    for org, people in sorted(contexts.items()):
        years = {a: {papers[p] for p in ps} for a, ps in people.items()}
        for a, b in combinations(sorted(people), 2):
            overlap = sorted(years[a] & years[b])
            kind = "COLLEAGUE_OF" if overlap else "FORMER_SAME_ORG"
            yield (
                kind,
                a,
                b,
                dict(
                    weight=len(overlap) or 1,
                    organization_id=org,
                    paper_ids=sorted(people[a] | people[b]),
                    overlap_years=overlap,
                    inferred_context=True,
                ),
            )


def build():
    load_artifacts()
    registry = json.loads((OUT / "registry.json").read_text(encoding="utf-8"))
    authors = read_jsonl(VIEW / "authors.jsonl")
    author_ids = {a["id"] for a in authors}
    orgs = {o["id"] for o in read_jsonl(VIEW / "organizations.jsonl") + registry["extra"]}
    papers = {p["paperId"]: p["year"] for p in read_jsonl(VIEW / "papers.jsonl")}
    events = read_jsonl(VIEW / "citation_events.jsonl")
    obs = read_jsonl(VIEW / "authorships.jsonl")
    ambiguous = identity_report(authors)
    write_json(OUT / "identity_conflicts.json", ambiguous)
    flags = {i for r in ambiguous for i in r["author_ids"]} | {
        a["id"] for a in authors if a.get("identity_flags")
    }
    counts = Counter()
    stage = OUT / "edges.tmp"
    with gzip.GzipFile(str(stage), "wb", compresslevel=5, mtime=0) as stream:
        for i, (kind, a, b, props) in enumerate(projections(papers, obs, events, registry)):
            endpoints = orgs if kind in ORG_TYPES else author_ids
            if (
                a not in endpoints
                or b not in endpoints
                or (a == b) != (kind == "SELF_CITES")
                or not props["paper_ids"]
                or not set(props["paper_ids"]) <= papers.keys()
            ):
                raise ValueError((kind, a, b))
            props["sequence"] = i
            if a in flags or b in flags:
                props["identity_review_required"] = True
            record = dict(kind=kind, a=a, b=b, props=props)
            stream.write((json.dumps(record, separators=(",", ":")) + "\n").encode())
            counts[kind] += 1
    if counts.keys() != TYPES:
        raise ValueError(counts)
    stage.replace(OUT / "edges.jsonl.gz")
    manifest = dict(
        focus_sha256=sha256(VIEW / "manifest.json"),
        papers=len(papers),
        additional_parents=len(registry["extra"]),
        identity_conflicts=len(ambiguous),
        edge_counts=dict(sorted(counts.items())),
        total=sum(counts.values()),
        files={n: sha256(OUT / n) for n in ("edges.jsonl.gz", "identity_conflicts.json", "registry.json")},
    )
    write_json(OUT / "manifest.json", manifest)
    return manifest


def artifacts():
    info = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    if info["focus_sha256"] != sha256(VIEW / "manifest.json") or any(
        sha256(OUT / n) != s for n, s in info["files"].items()
    ):
        raise ValueError("Social projection mismatch")
    return info, json.loads((OUT / "registry.json").read_text(encoding="utf-8"))["extra"]


def rows():
    with gzip.open(OUT / "edges.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)
