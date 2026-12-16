"""Check projected edges against Focus paper records and compute dashboard summaries."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from research_atlas.aliases import canonical_entities
from research_atlas.common import ROOT, read_jsonl, write_json, sha256
from research_atlas.insights import build_view, trend_significance, VENUES, PERIOD_ENDS
from research_atlas.search_data import FocusCorpus
from research_atlas.semantic import load_relations, load_mentions
from research_atlas.social import artifacts, rows, VIEW, OUT


def audit():
    info, extra = artifacts()
    corpus = FocusCorpus()
    obs = read_jsonl(VIEW / "authorships.jsonl")
    by_id = {r["citation_id"]: r for r in corpus.citation_events.values()}
    positions = {(r["paper_id"], r["author_id"]): r["position"] for r in obs}
    top = {(r["paper_id"], r["author_id"]): set(r["top_organization_ids"]) for r in obs}
    countries = {(r["paper_id"], r["author_id"]): set(r["countries"]) - {"", None} for r in obs}
    parents = json.loads((OUT / "registry.json").read_text())["parents"]
    affiliations = defaultdict(set)
    for (p, org), authors in corpus.affiliations.items():
        for a in authors:
            affiliations[a, org].add(p)
    years = {p: v["year"] for p, v in corpus.papers.items()}
    graph = nx.Graph()
    counts, flagged = Counter(), Counter()
    for i, row in enumerate(rows()):
        k, a, b, e = (row[x] for x in ("kind", "a", "b", "props"))
        ids = e["paper_ids"]
        assert e["sequence"] == i and ids and len(ids) == len(set(ids)) and all(p in years for p in ids)
        counts[k] += 1
        if e.get("identity_review_required"):
            flagged[k] += 1
        if k in ("FORMER_SAME_ORG", "COLLEAGUE_OF"):
            org = e["organization_id"]
            left, right = affiliations[a, org], affiliations[b, org]
            assert left and right and left | right == set(ids)
            common = {years[p] for p in left} & {years[p] for p in right}
            assert sorted(common) == e["overlap_years"] and bool(common) == (k == "COLLEAGUE_OF")
        elif k == "COLLABORATES_WITH":
            weight = 0
            for p in ids:
                teams = [top[p, x] for x in corpus.byline[p]]
                n = sum(a in u and b in v and u.isdisjoint(v) for u in teams for v in teams)
                assert n > 0
                weight += n
            assert weight == e["author_events"] and len(ids) == e["weight"]
            graph.add_edge(a, b, events=weight, papers=ids)
        elif k == "PART_OF":
            assert parents[a] == b
            for p in ids:
                orgs = set(corpus.paper_orgs[p])
                for _ in range(len(parents)):
                    more = {parents[o] for o in orgs if o in parents} - orgs
                    if not more:
                        break
                    orgs.update(more)
                assert a in orgs
        elif k in ("MUTUAL_CITES", "SELF_CITES", "CO_CITED"):
            refs = [(by_id[t]["citing_paper"], by_id[t]["cited_paper"]) for t in e["event_ids"]]
            if k == "CO_CITED":
                assert len(ids) >= 2 and len(refs) == 2 * len(ids)
                for p, (s, x), (t, y) in zip(ids, refs[::2], refs[1::2]):
                    assert s == t == p and x != y and a in corpus.byline[x] and b in corpus.byline[y]
            else:
                assert (a == b) == (k == "SELF_CITES") and set(ids) == {p for pair in refs for p in pair}
                assert e["forward"] and (e["reverse"] or a == b)
                for j, (src, dst) in enumerate(refs):
                    x, y = (a, b) if j < e["forward"] else (b, a)
                    assert x in corpus.byline[src] and y in corpus.byline[dst]
        else:
            if k == "FREQUENT_COAUTHOR":
                assert len(ids) >= 3 and len({years[p] for p in ids}) >= 2
            for p in ids:
                assert {a, b} <= corpus.byline[p]
                if k == "FIRST_WITH_LAST":
                    assert positions[p, a] == 0 and positions[p, b] + 1 == len(corpus.byline[p])
                if k in ("CROSS_ORG_COAUTHOR", "INTERNATIONAL_COAUTHOR"):
                    source = countries if k == "INTERNATIONAL_COAUTHOR" else top
                    x, y = source[p, a], source[p, b]
                    assert x and y and x.isdisjoint(y)
    assert counts == info["edge_counts"]
    components = sorted(nx.connected_components(graph), key=len, reverse=True)
    ranked = sorted(graph.edges(data=True), key=lambda e: (-len(e[2]["papers"]), -e[2]["events"], e[0], e[1]))
    orgs = {**corpus.organizations, **{r["id"]: r["name"] for r in extra}}
    pairs = [dict(a=orgs[a], b=orgs[b], **props) for a, b, props in ranked[:10]]
    entities = canonical_entities(load_relations(corpus.papers), load_mentions(corpus.papers))
    trends = {}
    for venue in VENUES:
        for end in PERIOD_ENDS:
            view = build_view(corpus, venue, end)
            t = trend_significance(view)
            trends[f"{venue} {end}"] = {name: dict(p=p, q=q) for name, (p, q) in t.items() if q <= 0.05}
    report = dict(
        focus_sha256=sha256(VIEW / "manifest.json"),
        verified=dict(counts),
        identity_review_required=dict(flagged),
        source_ids=sum(len(e["source_ids"]) for e in entities),
        canonical_nodes=len(entities),
        merged=[e for e in entities if len(e["source_ids"]) > 1],
        organization_network=dict(
            nodes=len(graph),
            edges=graph.size(),
            components=len(components),
            largest=len(components[0]),
            top=pairs,
        ),
        significant=trends,
    )
    write_json(ROOT / "reports/social_focus3155.json", report)
    print(sum(counts.values()), len(graph), graph.size(), len(components), len(components[0]))
    print({k: list(v) for k, v in trends.items()})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions to run this audit")
    audit()
